"""In-run statistics across checkpoints and restarts.

A statistics-bearing checkpoint is the standalone restart file
(``writers.write_restart_file`` with ``statistics=``, written to a temporary
file and renamed into place).  At every checkpoint the set commits generation
N of its store, then the restart naming N is published, then generation N-1 is
retired, so a kill at any instant leaves one complete pair (restart,
generation).  A resume (``build_statistics_set(..., start_step_i=S,
restart=load_restart(...)["statistics"])``) is checked in ``preflight``,
before any writer exists: the compatibility record, the job, the realization,
the particle range, the planned steps, the step and the clock origin, which
is taken from the restart.  The trajectory file's own restart block never
holds statistics.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import pytest

from kelp.core.config import AppConfig, DataConfig, MeshConfig, NumericsConfig, TimeConfig
from kelp.core.particles import ParticleStatus, make_state
from tests import _gen_statistics_dormant_baseline as gen
from tests import _stats_synth as synth
from tests._bitwise import assert_bitwise

ALIVE = int(ParticleStatus.ALIVE)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)
DT = 3600.0
#: A line crossed twice by a particle moving east along 5 N from 4.0 E (at
#: about 3.1 h and 12.3 h with u = 0.3 m/s): two legs of a cap.
CAP = [[4.03, 4.9], [4.03, 5.1], [4.12, 5.1], [4.12, 4.9]]
#: A line no particle reaches.
FAR = [[6.8, 3.2], [6.8, 3.4]]
GRID = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}
#: Counts by cohort (with a follow-up cutoff) and crossings with the
#: per-particle summary and the row log.
SECTION = {
    "cohorts": {"by": ["release_time"]},
    "items": [
        {"name": "n", "type": "counts", "by": ["cohort"], "min_follow_up_days": 0.1},
        {"name": "x", "type": "crossings", "by": ["line"], "per_particle": True, "log": True,
         "lines": {"inline": [{"name": "cap", "coords": CAP}]}},
    ],
}


class _Killed(Exception):
    """A simulated kill of the process at a commit point."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _init():
    """Five particles; three released at step 0, two later (steps 1 and 5)."""
    rs = np.array([0, 2, 0, 5, 1], dtype=np.int32)
    st = make_state(np.array([4.0, 4.5, 5.0, 3.6, 4.05]), np.array([5.0, 4.4, 5.6, 3.7, 5.0]))
    return st.replace(release_step=rs,
                      status=np.where(rs > 0, NOT_RELEASED, ALIVE).astype(np.int32))


def _numerics(integrator="euler", dt=DT, **kw):
    return NumericsConfig(dt=dt, integrator=integrator, temporal_interp=True, **kw)


def _config(case, numerics, tmp_path, *, section=None, n_steps=16, **top):
    from kelp.statistics.config import parse_statistics
    raw = dict(SECTION if section is None else section)
    raw.update(top)
    return AppConfig(mode=case.mode, numerics=numerics, mesh=MeshConfig(type="fesom2"),
                     time=TimeConfig(start_time_idx=0, n_steps=n_steps),
                     statistics=parse_statistics(raw, Path(tmp_path)))


def _set(case, cfg, *, store, n_particles=5, planned_steps=None, **kw):
    from kelp.statistics.collection import build_statistics_set
    kw.setdefault("particle_offset", 0)
    return build_statistics_set(
        cfg, case.mesh, case.ds, n_particles=n_particles,
        planned_steps=cfg.time.n_steps if planned_steps is None else planned_steps,
        output_path=None if store is None else str(store), **kw)


def _leg(case, cfg, init, *, store, restart, n_steps, start_step_i=0, R=None, path=None,
         checkpoint_freq=4, planned_steps=None, particle_offset=0, realization_id=0,
         t_start=0.0, stats=True, wet_streak=None, particle_weights=None):
    """One leg of a run: a set built for the leg (``R``: the restart's
    statistics; ``particle_weights`` passed to ``build_statistics_set``) and
    one ``synth.run`` call; the leg starts at ``t_start + start_step_i * dt``
    as the leg driver computes it."""
    dt = float(cfg.numerics.dt)
    sim_time_start = (t_start + start_step_i * dt) if (start_step_i or t_start) else None
    s = None
    if stats:
        s = _set(case, cfg, store=store, start_step_i=start_step_i, restart=R,
                 planned_steps=planned_steps, particle_offset=particle_offset,
                 realization_id=realization_id, particle_weights=particle_weights)
    out = synth.run(case, init, cfg.numerics, n_steps=n_steps, stats=s, path=path,
                    start_step_i=start_step_i, checkpoint_freq=checkpoint_freq,
                    restart_path=None if (restart is None or not stats) else str(restart),
                    particle_offset=particle_offset, realization_id=realization_id,
                    sim_time_start=sim_time_start, wet_streak=wet_streak)
    out["stats"] = s
    return out


def _resume(case, cfg, restart, *, store, n_steps, **kw):
    """The leg after ``restart``: its state, ``start_step_i = step_i + 1``."""
    from kelp.writers import load_restart
    r = load_restart(str(restart))
    return _leg(case, cfg, r["state"], store=store, restart=restart, n_steps=n_steps,
                start_step_i=r["step_i"] + 1, R=r["statistics"], wet_streak=r["wet_streak"],
                **kw)


def _gens(store):
    from kelp.statistics.store import complete_generations
    return complete_generations(str(store))


def _root(store):
    import zarr
    return dict(zarr.open_group(str(store), mode="r").attrs)


def _named(restart):
    """``(generation, step)`` the standalone restart names."""
    from kelp.writers import load_restart
    meta = load_restart(str(restart))["statistics"]["meta"]
    return meta["generation"], meta["step"]


def _table(store, item, name, n=None):
    from kelp.statistics.store import read_generation
    return read_generation(str(store), n)["tables"][item][name][0]


def _kill_at(monkeypatch, point, nth, *, on_rows=None):
    """Replace the store's ``_fault``: raise :class:`_Killed` at the ``nth``
    call with ``point``; ``on_rows(k)`` is called at the k-th ``rows`` call."""
    from kelp.statistics import store as sstore
    seen = {}

    def fault(p):
        seen[p] = seen.get(p, 0) + 1
        if p == "rows" and on_rows is not None:
            on_rows(seen[p])
        if p == point and seen[p] == nth:
            raise _Killed(p)
    monkeypatch.setattr(sstore, "_fault", fault)
    return seen


def _payload_capture(monkeypatch):
    """Record every payload ``StatisticsSet.commit`` returns."""
    from kelp.statistics.collection import StatisticsSet
    got = []
    orig = StatisticsSet.commit

    def commit(self, g_last):
        p = orig(self, g_last)
        got.append(p)
        return p
    monkeypatch.setattr(StatisticsSet, "commit", commit)
    return got


def _nc_layout(path):
    import netCDF4
    with netCDF4.Dataset(str(path)) as ds:
        return ({k: len(d) for k, d in ds.dimensions.items()},
                {k: v.dimensions for k, v in ds.variables.items()}, set(ds.ncattrs()))


#: Euler angles of the rotated frame of :func:`_extras_case` (``mesh.rotation:
#: fesom2``).
ANGLES = (50.0, 15.0, -90.0)


def _extras_case():
    """A 3-D run with everything a restart carries beside the state.

    The stranding case of the golden 3-D runs (a shallow strip that falls
    dry and rewets, beaching with resuspension on; three wet steps before a
    stranded particle is resuspended, so the wet streak of steps 8 and 9 is
    not zero), with ``mode.uv_vertical: linear``, on a mesh taken as given in
    the rotated frame :data:`ANGLES` (identity vector factors, as the reader
    would rotate u/v with them).  Returns ``(case, init, numerics)``.
    """
    from kelp.core.config import BeachingConfig
    from tests._gen_golden_3d import RUN_DT, _init_state

    def depth(lon, lat):
        d = np.full(np.shape(lon), 90.0)
        d[(lon == 5.5) & (lat >= 4.5) & (lat <= 5.5)] = 1.0
        return d
    eta = [0.0, -0.45, -0.85, -0.85, -0.45, 0.0, 0.3, 0.0]
    case = synth.case_3d(n_time=len(eta), eta=eta, depth=depth)
    case = dataclasses.replace(case, mode=dataclasses.replace(case.mode, uv_vertical="linear"))
    m = case.mesh
    m.rotation_angles = ANGLES
    m._vec_rot_factors = {"node": (np.ones(m.n_nodes), np.zeros(m.n_nodes)),
                          "element": (np.ones(m.n_elements), np.zeros(m.n_elements))}
    lon = np.concatenate([np.repeat([5.22, 5.3, 5.45, 5.6], 3), [4.3, 4.7]])
    lat = np.concatenate([np.tile([4.6, 5.0, 5.4], 4), [4.8, 5.2]])
    z = np.concatenate([np.tile([0.2, 0.5, 0.8], 4), [30.0, 60.0]])
    beach = BeachingConfig(
        enabled=True, criteria=["depth", "stochastic"], depth_min=0.3, use_eta=True,
        t_beach=10800.0, resuspension="auto_or_stochastic", t_resuspend=7200.0,
        min_wet_steps=3, seed=4242)
    numerics = NumericsConfig(dt=RUN_DT, integrator="rk2", uv_interp="barycentric",
                              w_interp="barycentric", temporal_interp=True, beaching=beach)
    return case, _init_state(m, lon, lat, z), numerics


def _write_labels(path, values_offset=0):
    """A label file on the cell centres of :data:`GRID` (``lab``: (lat, lon) int32)."""
    import xarray as xr
    c = 3.25 + 0.5 * np.arange(8)
    lab = (np.arange(64, dtype=np.int32).reshape(8, 8) + values_offset) % 5
    xr.Dataset({"lab": (("lat", "lon"), lab)}, coords={"lon": c, "lat": c}).to_netcdf(path)
    return str(path)


# ---------------------------------------------------------------------------
# The standalone restart file
# ---------------------------------------------------------------------------

def test_standalone_restart_roundtrip(tmp_path, monkeypatch):
    from kelp.writers import load_restart, write_restart_file
    case = synth.case_2d(n_time=12)
    cfg = _config(case, _numerics(), tmp_path, n_steps=8)
    got = _payload_capture(monkeypatch)
    _leg(case, cfg, _init(), store=tmp_path / "a.zarr", restart=tmp_path / "a_r.nc",
         n_steps=8, checkpoint_freq=4)
    payload = got[0]
    arrays = payload["arrays"]
    assert set(arrays) == {"_set", "x"}
    assert arrays["x"]["count"].dims == ("particle", "line")
    assert arrays["_set"]["cohort"].data.dtype == np.int32
    st = load_restart(str(tmp_path / "a_r.nc"))["state"]
    out = tmp_path / "copy.nc"
    write_restart_file(str(out), st, 3, 4, statistics=payload)
    r = load_restart(str(out))["statistics"]
    meta = dict(r["meta"])
    spec = meta.pop("arrays")
    assert meta == json.loads(json.dumps(payload["meta"]))
    assert spec == {item: {name: {"dims": list(a.dims), "dtype": a.data.dtype.str}
                           for name, a in d.items()} for item, d in arrays.items()}
    assert set(r["arrays"]) == set(arrays)
    for item, d in arrays.items():
        assert set(r["arrays"][item]) == set(d)
        for name, a in d.items():
            assert_bitwise(r["arrays"][item][name], a.data, f"{item}.{name}")
    # NaN fractions of the empty summary entries and the int8 directions survive
    assert np.isnan(r["arrays"]["x"]["first_frac"]).any()
    assert r["arrays"]["x"]["first_direction"].dtype == np.int8


def test_two_crossing_items_with_different_line_counts(tmp_path):
    from kelp.writers import load_restart
    case = synth.case_2d(n_time=20)
    section = {"items": [
        {"name": "a", "type": "crossings", "by": ["line"], "per_particle": True,
         "lines": {"inline": [{"name": "cap", "coords": CAP}]}},
        {"name": "b", "type": "crossings", "by": ["line"], "per_particle": True,
         "lines": {"inline": [{"name": "cap", "coords": CAP}, {"name": "far", "coords": FAR}]}},
    ]}
    cfg = _config(case, _numerics(), tmp_path, section=section, n_steps=16)
    restart = tmp_path / "r.nc"
    _leg(case, cfg, _init(), store=tmp_path / "l1.zarr", restart=restart, n_steps=8)
    dims, vars_, _ = _nc_layout(restart)
    assert dims["restart_stats_dim__a__line"] == 1
    assert dims["restart_stats_dim__b__line"] == 2
    assert vars_["restart_stats__b__count"] == ("trajectory", "restart_stats_dim__b__line")
    r = load_restart(str(restart))["statistics"]
    assert r["arrays"]["a"]["count"].shape == (5, 1)
    assert r["arrays"]["b"]["count"].shape == (5, 2)
    assert r["arrays"]["a"]["count"][0, 0] == 1 and r["arrays"]["b"]["count"][0, 0] == 1
    _resume(case, cfg, restart, store=tmp_path / "l2.zarr", n_steps=8)
    assert _table(tmp_path / "l2.zarr", "a", "count")[0, 0] == 2
    assert _table(tmp_path / "l2.zarr", "b", "count")[0, 0] == 2
    assert _table(tmp_path / "l2.zarr", "b", "count")[0, 1] == 0


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_trajectory_file_identical_with_statistics_and_checkpoints(ext, tmp_path):
    from kelp.writers import load_restart
    case = synth.case_2d(n_time=12)
    numerics = _numerics()
    plain = tmp_path / f"plain{ext}"
    synth.run(case, _init(), numerics, n_steps=8, path=plain, checkpoint_freq=4)
    cfg = _config(case, numerics, tmp_path, n_steps=8)
    with_stats = tmp_path / f"stats{ext}"
    restart = tmp_path / "stats_restart.nc"
    _leg(case, cfg, _init(), store=tmp_path / "s.zarr", restart=restart, n_steps=8,
         path=with_stats, checkpoint_freq=4)
    a, b = gen.read_file(str(with_stats)), gen.read_file(str(plain))
    assert sorted(a["vars"]) == sorted(b["vars"])
    assert any(k.startswith("restart_") for k in b["vars"])
    assert json.dumps(a["attrs"], sort_keys=True) == json.dumps(b["attrs"], sort_keys=True)
    assert json.dumps(a["var_attrs"], sort_keys=True) == \
        json.dumps(b["var_attrs"], sort_keys=True)
    for name in b["vars"]:
        assert a["vars"][name]["dims"] == b["vars"][name]["dims"], name
        assert_bitwise(a["vars"][name]["data"], b["vars"][name]["data"], name)
    assert load_restart(str(with_stats))["statistics"] is None
    assert restart.exists()
    assert load_restart(str(restart))["statistics"]["meta"]["step"] == 7


def test_no_statistics_no_new_restart_content(tmp_path):
    from kelp.writers import load_restart, write_restart_file
    st = make_state(np.array([4.0, 5.0]), np.array([5.0, 5.0])).replace(
        release_step=np.array([0, 3], dtype=np.int32))
    st = st.replace(release_lon=st.lon.copy(), release_lat=st.lat.copy(),
                    release_z=st.z.copy())
    path = tmp_path / "r.nc"
    write_restart_file(str(path), st, 5, 6, wet_streak=np.zeros(2, dtype=np.int32),
                       rotation_angles=(50.0, 15.0, -90.0), particle_offset=3,
                       uv_vertical="linear")
    dims, vars_, attrs = _nc_layout(path)
    assert dims == {"trajectory": 2}
    assert set(vars_) == {
        "restart_lon", "restart_lat", "restart_z", "restart_status", "restart_nearest_node",
        "restart_step_i", "restart_file_idx", "restart_valid", "restart_release_step",
        "restart_release_lon", "restart_release_lat", "restart_release_z",
        "restart_wet_streak"}
    assert attrs == {"restart_rotation_alpha", "restart_rotation_beta", "restart_rotation_gamma",
                     "restart_particle_offset", "restart_uv_vertical", "restart_optional"}
    r = load_restart(str(path))
    assert r["statistics"] is None
    assert r["step_i"] == 5 and r["file_idx"] == 6


def test_statistics_restart_carries_the_run_extras(tmp_path, monkeypatch):
    """The standalone restart of a statistics checkpoint carries the shard's
    particle offset, the beaching wet streak, the frame's rotation angles and
    ``mode.uv_vertical`` — at every checkpoint step and at the final step,
    equal to the trajectory file's embedded block written at the same step."""
    import shutil

    from kelp import tracking
    from kelp.writers import load_restart
    case, init, numerics = _extras_case()
    P, offset = init.n_particles, 7
    traj, restart = tmp_path / "t.zarr", tmp_path / "r.nc"
    embedded = {}
    orig = tracking._statistics_checkpoint

    def checkpoint(stats, restart_path, state, step_i, *a, **k):
        orig(stats, restart_path, state, step_i, *a, **k)
        shutil.copy(restart_path, tmp_path / f"r{step_i}.nc")
        embedded[step_i] = load_restart(str(traj))     # written just before, same site
    monkeypatch.setattr(tracking, "_statistics_checkpoint", checkpoint)
    section = {"grids": GRID,
               "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
    s = synth.stats_for(section, case, tmp_path, n_particles=P, planned_steps=10,
                        numerics=numerics, particle_offset=offset,
                        output_path=str(tmp_path / "a.zarr"))
    synth.run(case, init, numerics, n_steps=10, stats=s, path=traj, checkpoint_freq=3,
              restart_path=str(restart), particle_offset=offset)
    assert sorted(embedded) == [2, 5, 8, 9]            # checkpoints 2, 5, 8 and the final step
    assert embedded[8]["wet_streak"].any() and embedded[9]["wet_streak"].any()
    for step, emb in embedded.items():
        r = load_restart(str(tmp_path / f"r{step}.nc"))
        assert r["step_i"] == emb["step_i"] == step
        assert r["statistics"]["meta"]["step"] == step
        assert r["particle_offset"] == emb["particle_offset"] == offset, step
        assert r["rotation_angles"] == emb["rotation_angles"] == ANGLES, step
        assert r["uv_vertical"] == emb["uv_vertical"] == "linear", step
        assert r["wet_streak"] is not None and r["wet_streak"].shape == (P,), step
        assert_bitwise(r["wet_streak"], emb["wet_streak"], f"wet_streak of step {step}")
        for k in ("lon", "lat", "z", "status"):
            assert_bitwise(getattr(r["state"], k), getattr(emb["state"], k), f"{k} of {step}")
    assert load_restart(str(restart))["step_i"] == 9


# ---------------------------------------------------------------------------
# Resume checks (all in preflight, before any writer)
# ---------------------------------------------------------------------------

_REFUSALS = {
    "integrator": r"run\.numerics\.integrator differs",
    "seed": r"run\.numerics\.diffusion\.seed differs",
    "n_steps": r"(run\.time\.n_steps|planned_steps) differs",
    "planned_steps": r"planned_steps differs",
    "job": r"(?<![.\w])job differs",
    "item_option": r"statistics\.items differs",
    "labels_file": r"provenance\.labels\.lab differs",
    "boxes_swapped": r"statistics\.labels\.sec\.boxes differs",
    "realization": r"(?<![.\w])realization differs",
    "particle_offset": r"particle_range differs",
    "no_statistics": r"written without statistics",
    "step_off_by_one": r"global step 9",
    "origin": r"origin",
    "resolved": r"resolved\.kelp_version differs",
    "data_stat": r"data_stat\.data\.ncinput differs",
}


@pytest.mark.parametrize("name", sorted(_REFUSALS))
def test_resume_refusals(name, tmp_path, monkeypatch):
    from kelp.statistics.collection import StatisticsSet
    from kelp.writers import load_restart
    case = synth.case_2d(n_time=30)
    labels = _write_labels(tmp_path / "labels.nc")
    section = dict(SECTION, grids=GRID, labels={
        "lab": {"grid": "g", "file": labels, "var": "lab"},
        "sec": {"grid": "g", "boxes": {"a": [3, 5, 3, 7], "b": [4, 7, 3, 7]}}})
    section["items"] = list(SECTION["items"]) + [
        {"name": "nl", "type": "counts", "by": ["label"], "labels": "lab"},
        {"name": "ns", "type": "counts", "by": ["label"], "labels": "sec"}]
    numerics = _numerics("rk2")
    cfg = _config(case, numerics, tmp_path, section=section, n_steps=16)
    forcing = tmp_path / "forcing.nc"
    if name == "data_stat":                 # a forcing file the configuration names
        case.ds.to_netcdf(forcing)
        cfg = dataclasses.replace(cfg, data=DataConfig(ncinput=str(forcing)))
    restart = tmp_path / "r.nc"
    _leg(case, cfg, _init(), store=tmp_path / "l1.zarr", restart=restart, n_steps=8,
         t_start=DT if name == "origin" else 0.0)
    r = load_restart(str(restart))
    R, S = r["statistics"], r["step_i"] + 1
    assert S == 8
    kw = {}
    cfg2 = cfg
    if name == "integrator":
        cfg2 = dataclasses.replace(cfg, numerics=_numerics("euler"))
    elif name == "seed":
        cfg2 = dataclasses.replace(cfg, numerics=dataclasses.replace(
            numerics, diffusion=dataclasses.replace(numerics.diffusion, seed=7)))
    elif name == "n_steps":
        cfg2 = _config(case, numerics, tmp_path, section=section, n_steps=24)
    elif name == "planned_steps":
        kw["planned_steps"] = 24
    elif name == "job":
        cfg2 = _config(case, numerics, tmp_path, section=section, n_steps=16, job=1)
    elif name == "item_option":
        items = [dict(it) for it in section["items"]]
        items[1]["max_piece_km"] = 4.0
        cfg2 = _config(case, numerics, tmp_path, section=dict(section, items=items))
    elif name == "labels_file":
        os.remove(labels)
        _write_labels(labels, values_offset=1)
        cfg2 = _config(case, numerics, tmp_path, section=section)
    elif name == "boxes_swapped":
        cfg2 = _config(case, numerics, tmp_path, section=dict(section, labels=dict(
            section["labels"], sec={"grid": "g", "boxes": {"b": [4, 7, 3, 7],
                                                           "a": [3, 5, 3, 7]}})))
    elif name == "realization":
        kw["realization_id"] = 1
    elif name == "particle_offset":
        kw["particle_offset"] = 1
    elif name == "no_statistics":
        R = None
    elif name == "step_off_by_one":
        S += 1
    elif name == "resolved":
        # the same configuration under another installed kelp version
        import kelp
        monkeypatch.setattr(kelp, "__version__", f"{kelp.__version__}+other")
    elif name == "data_stat":
        # the forcing file replaced in place by one of another size
        os.remove(forcing)
        case.ds.isel(time=slice(0, 12)).to_netcdf(forcing)

    def _begin(self, **k):
        raise AssertionError("begin was reached: the resume was not refused by preflight")

    monkeypatch.setattr(StatisticsSet, "begin", _begin)
    seg = tmp_path / "seg.nc"
    with pytest.raises(ValueError, match=_REFUSALS[name]):
        _leg(case, cfg2, r["state"], store=tmp_path / "l2.zarr", restart=restart,
             n_steps=16 + 8 * (name in ("n_steps", "planned_steps")) - S, start_step_i=S,
             R=R, path=seg, **kw)
    assert not seg.exists()                 # the segment's writer was never created
    assert not (tmp_path / "l2.zarr").exists()


def test_resume_refusal_names_both_values(tmp_path):
    from kelp.writers import load_restart
    case = synth.case_2d(n_time=20)
    cfg = _config(case, _numerics("rk2"), tmp_path, n_steps=16)
    restart = tmp_path / "r.nc"
    _leg(case, cfg, _init(), store=tmp_path / "l1.zarr", restart=restart, n_steps=8)
    r = load_restart(str(restart))
    cfg2 = dataclasses.replace(cfg, numerics=_numerics("euler"))
    with pytest.raises(ValueError) as exc:
        _leg(case, cfg2, r["state"], store=tmp_path / "l2.zarr", restart=restart, n_steps=8,
             start_step_i=8, R=r["statistics"])
    msg = str(exc.value)
    assert "'rk2'" in msg and "'euler'" in msg


# ---------------------------------------------------------------------------
# The index of the restart, the dropped statistics, the stored clock origin
# ---------------------------------------------------------------------------

def _discrete_run(case, init, numerics, *, start_time_idx, n_steps, start_step_i=0,
                  stats=None, path=None, restart_path=None, checkpoint_freq=0):
    from kelp.tracking import run_single_realization
    from kelp.writers import TrajectoryWriter
    n_time = int(case.ds.sizes["time"])
    kw = dict(start_time_idx=start_time_idx, n_steps=n_steps, n_time_total=n_time,
              on_exhausted="cycle", checkpoint_freq=checkpoint_freq, temporal_interp=False,
              file_times=case.file_times, file_dt=case.file_dt, start_step_i=start_step_i)
    if stats is not None:
        stats.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=numerics,
                        ds=case.ds, sim_time_start=None, start_time_idx=start_time_idx,
                        file_times=case.file_times, n_time_total=n_time,
                        on_exhausted="cycle", temporal_interp=False, dt=float(numerics.dt),
                        direction=1, start_step_i=start_step_i, n_steps=n_steps,
                        particle_offset=0, realization_id=0)
        kw.update(stats=stats, restart_path=restart_path)
    writer = None
    if path is not None:
        writer = TrajectoryWriter(str(path), init.n_particles)
        writer.open()
    try:
        return run_single_realization(case.mesh, case.ds, case.reader, init, case.mode,
                                      numerics, writer=writer, **kw).to_arrays()
    finally:
        if writer is not None:
            writer.close()


def test_checkpoint_index_after_a_cycle_wrap(tmp_path, monkeypatch):
    import shutil

    from kelp.statistics import store as sstore
    from kelp.writers import load_restart
    case = synth.case_2d(n_time=6)
    # a velocity that changes from record to record: the record read matters
    u = 0.1 + 0.05 * np.arange(6)[:, None] * np.ones((1, case.ds.sizes["elem"]))
    case = dataclasses.replace(case, ds=case.ds.assign(u=(("time", "elem"), u)))
    numerics = NumericsConfig(dt=DT, integrator="euler", temporal_interp=False)
    cfg = _config(case, numerics, tmp_path, n_steps=10)
    traj, restart = tmp_path / "t.zarr", tmp_path / "r.nc"
    seen = {}

    def fault(p):
        if p == "retire" and "embedded" not in seen:     # the checkpoint of step 7
            seen["embedded"] = load_restart(str(traj))
            shutil.copy(restart, tmp_path / "r7.nc")
    monkeypatch.setattr(sstore, "_fault", fault)
    s = _set(case, cfg, store=tmp_path / "a.zarr")
    uncut = _discrete_run(case, _init(), numerics, start_time_idx=0, n_steps=10, stats=s,
                          path=traj, restart_path=str(restart), checkpoint_freq=4)
    del uncut
    monkeypatch.setattr(sstore, "_fault", lambda p: None)
    r7 = load_restart(str(tmp_path / "r7.nc"))
    assert r7["step_i"] == 7 and seen["embedded"]["step_i"] == 7
    assert r7["file_idx"] == seen["embedded"]["file_idx"] == 7      # unwrapped
    # the final restart: step 9 is no checkpoint step, so the last executed
    # step is published after the loop, with the unwrapped index of the
    # trajectory file's final block (wrapped it would be 9 % 6 = 3)
    r9, embedded9 = load_restart(str(restart)), load_restart(str(traj))
    assert r9["step_i"] == embedded9["step_i"] == 9
    assert r9["file_idx"] == embedded9["file_idx"] == 9
    ref = _discrete_run(case, _init(), numerics, start_time_idx=0, n_steps=10)
    s2 = _set(case, cfg, store=tmp_path / "b.zarr", start_step_i=8,
              restart=r7["statistics"])
    rec = _discrete_run(case, r7["state"], numerics, start_time_idx=r7["file_idx"] + 1,
                        n_steps=2, start_step_i=8, stats=s2,
                        restart_path=str(tmp_path / "b_r.nc"), checkpoint_freq=4)
    for k in ("lon", "lat", "status"):
        assert_bitwise(rec[k], ref[k][8:10], k)
    assert _root(tmp_path / "b.zarr")["t_g0_hex"] == _root(tmp_path / "a.zarr")["t_g0_hex"]


def test_dropping_statistics_on_resume_is_allowed(tmp_path):
    case = synth.case_2d(n_time=20)
    cfg = _config(case, _numerics(), tmp_path, n_steps=16)
    restart = tmp_path / "r.nc"
    _leg(case, cfg, _init(), store=tmp_path / "l1.zarr", restart=restart, n_steps=8)
    with_stats = _resume(case, cfg, restart, store=tmp_path / "l2.zarr", n_steps=8,
                         checkpoint_freq=0)["record"].to_arrays()
    plain = _resume(case, cfg, restart, store=tmp_path / "l3.zarr", n_steps=8,
                    checkpoint_freq=0, stats=False)["record"].to_arrays()
    assert not (tmp_path / "l3.zarr").exists()
    assert (tmp_path / "l2.zarr").exists()
    for k in ("lon", "lat", "z", "status", "time"):
        assert_bitwise(plain[k], with_stats[k], k)


def test_resume_uses_the_stored_t_g0(tmp_path, capsys):
    case = synth.case_2d(n_time=72)
    dt = 8640.1
    cfg = _config(case, _numerics(dt=dt), tmp_path, n_steps=16)
    t_start = 86400.0                                  # record 24
    restart = tmp_path / "r.nc"
    _leg(case, cfg, _init(), store=tmp_path / "l1.zarr", restart=restart, n_steps=8,
         checkpoint_freq=8, t_start=t_start)
    _resume(case, cfg, restart, store=tmp_path / "l2.zarr", n_steps=8, checkpoint_freq=8,
            t_start=t_start)
    first, second = _root(tmp_path / "l1.zarr"), _root(tmp_path / "l2.zarr")
    recomputed = float.hex((t_start + 8 * dt) - 8 * dt * 1)
    with capsys.disabled():
        print(f"\n  recomputed origin {recomputed} vs stored {first['t_g0_hex']}: "
              f"{'differs' if recomputed != first['t_g0_hex'] else 'equal'} here")
    assert first["t_g0_hex"] == float.hex(t_start)
    assert second["t_g0_hex"] == first["t_g0_hex"]
    assert second["resumed_from"]["step"] == 7


# ---------------------------------------------------------------------------
# The pairing of restart and generation at every kill point
# ---------------------------------------------------------------------------

_POINTS = ("rows", "snapshot", "record", "restart", "retire")


def _killed_leg(case, cfg, tmp_path, monkeypatch, point, *, writer):
    """The first leg (8 of 12 steps, checkpoints every 4), killed at ``point``
    of its second checkpoint; returns the restart's bytes before that
    checkpoint began."""
    restart = tmp_path / "r.nc"
    before = {}

    def on_rows(k):
        if k == 2:
            before["bytes"] = restart.read_bytes()
    if point is not None:
        _kill_at(monkeypatch, point, 1 if point == "retire" else 2, on_rows=on_rows)
        with pytest.raises(_Killed):
            _leg(case, cfg, _init(), store=tmp_path / "l1.zarr", restart=restart, n_steps=8,
                 path=(tmp_path / "t.nc") if writer else None)
        monkeypatch.undo()
    else:
        _kill_at(monkeypatch, None, 0, on_rows=on_rows)
        _leg(case, cfg, _init(), store=tmp_path / "l1.zarr", restart=restart, n_steps=8,
             path=(tmp_path / "t.nc") if writer else None)
        monkeypatch.undo()
    return restart, before["bytes"]


@pytest.mark.parametrize("writer", [True, False])
@pytest.mark.parametrize("point", list(_POINTS) + [None])
def test_pairing_at_the_kill_points(point, writer, tmp_path, monkeypatch):
    from kelp.writers import load_restart
    case = synth.case_2d(n_time=16)
    cfg = _config(case, _numerics(), tmp_path, n_steps=12)
    restart, before = _killed_leg(case, cfg, tmp_path, monkeypatch, point, writer=writer)
    r = load_restart(str(restart))
    store = tmp_path / "l1.zarr"
    want = {"rows": ([1], 1), "snapshot": ([1], 1), "record": ([1, 2], 1),
            "restart": ([1, 2], 1), "retire": ([1, 2], 2), None: ([2], 2)}[point]
    assert _gens(store) == want[0]
    assert _named(restart) == (want[1], 4 * want[1] - 1)
    assert r["step_i"] == 4 * want[1] - 1
    assert r["statistics"]["meta"]["store_uuid"] == _root(store)["store_uuid"]
    if point == "restart":
        assert restart.read_bytes() == before


@pytest.mark.parametrize("point", _POINTS)
def test_resume_after_a_kill_starts_at_the_next_step(point, tmp_path, monkeypatch):
    from kelp.statistics.store import read_generation
    from kelp.writers import load_restart
    case = synth.case_2d(n_time=16)
    cfg = _config(case, _numerics(), tmp_path, n_steps=12)
    restart, _ = _killed_leg(case, cfg, tmp_path, monkeypatch, point, writer=True)
    meta = load_restart(str(restart))["statistics"]["meta"]
    S = meta["step"] + 1
    assert S == (8 if point == "retire" else 4)
    _resume(case, cfg, restart, store=tmp_path / "l2.zarr", n_steps=12 - S)
    root = _root(tmp_path / "l2.zarr")
    assert root["leg_first_step"] == S
    killed = _root(tmp_path / "l1.zarr")["store_uuid"]
    assert root["resumed_from"] == {"store_uuid": killed, "generation": meta["generation"],
                                    "step": meta["step"]}
    assert meta["generation"] in _gens(tmp_path / "l1.zarr")
    assert read_generation(str(tmp_path / "l1.zarr"), meta["generation"])["record"][
        "covered_steps"] == [0, meta["step"]]


def test_a_resumed_leg_keeps_the_restart_it_resumes_from(tmp_path, monkeypatch):
    """Only a fresh call removes an old standalone restart: a resumed leg
    killed in its first checkpoint leaves the restart it resumed from in
    place, still naming a complete generation of the first leg's store."""
    from kelp.writers import load_restart
    case = synth.case_2d(n_time=16)
    cfg = _config(case, _numerics(), tmp_path, n_steps=12)
    restart = tmp_path / "r.nc"
    _leg(case, cfg, _init(), store=tmp_path / "l1.zarr", restart=restart, n_steps=4)
    named = _named(restart)
    _kill_at(monkeypatch, "snapshot", 1)
    with pytest.raises(_Killed):
        _resume(case, cfg, restart, store=tmp_path / "l2.zarr", n_steps=8)
    monkeypatch.undo()
    assert restart.exists() and _named(restart) == named
    meta = load_restart(str(restart))["statistics"]["meta"]
    assert meta["store_uuid"] == _root(tmp_path / "l1.zarr")["store_uuid"]
    assert meta["generation"] in _gens(tmp_path / "l1.zarr")


def test_kill_in_the_first_chunk_after_its_first_checkpoint(tmp_path, monkeypatch):
    from kelp.writers import load_restart
    case = synth.case_2d(n_time=16)
    cfg = _config(case, _numerics(), tmp_path, n_steps=12)
    ref = synth.run(case, _init(), cfg.numerics, n_steps=12)["record"].to_arrays()
    restart, _ = _killed_leg(case, cfg, tmp_path, monkeypatch, "restart", writer=False)
    r = load_restart(str(restart))
    assert r["step_i"] == 3
    released = np.isfinite(ref["lon"][3])               # a dormant particle's record is NaN
    assert released.sum() == 4
    for k in ("lon", "lat"):
        assert_bitwise(getattr(r["state"], k)[released], ref[k][3][released], k)
    assert 1 in _gens(tmp_path / "l1.zarr")
    out = _resume(case, cfg, restart, store=tmp_path / "l2.zarr", n_steps=8)
    assert _root(tmp_path / "l2.zarr")["leg_first_step"] == 4
    rec = out["record"].to_arrays()
    for k in ("lon", "lat", "status"):
        assert_bitwise(rec[k], ref[k][4:12], k)


def test_final_checkpoint_on_a_checkpoint_step_reuses_the_generation(tmp_path, monkeypatch):
    case = synth.case_2d(n_time=12)
    cfg = _config(case, _numerics(), tmp_path, n_steps=8)
    seen = _kill_at(monkeypatch, None, 0)
    _leg(case, cfg, _init(), store=tmp_path / "a.zarr", restart=tmp_path / "r.nc", n_steps=8)
    assert seen["restart"] == 2
    assert _gens(tmp_path / "a.zarr") == [2]
    assert _named(tmp_path / "r.nc") == (2, 7)


def test_exhausted_forcing_commits_executed_steps_only(tmp_path):
    from kelp.statistics.store import read_record
    case = synth.case_2d(n_time=8)                     # records 0..7 h
    cfg = _config(case, _numerics(), tmp_path, n_steps=20)
    out = _leg(case, cfg, _init(), store=tmp_path / "a.zarr", restart=tmp_path / "r.nc",
               n_steps=20, checkpoint_freq=5)
    last = out["record"].to_arrays()["lon"].shape[0] - 1      # every step recorded
    assert 4 < last < 19
    gens = _gens(tmp_path / "a.zarr")
    assert read_record(str(tmp_path / "a.zarr"), gens[-1])["covered_steps"][1] == last
    assert _named(tmp_path / "r.nc")[1] == last


def test_restart_path_rules(tmp_path):
    from kelp.tracking import run_tracking
    from kelp.writers import load_restart
    case = synth.case_2d(n_time=12)
    cfg = _config(case, _numerics(), tmp_path, n_steps=8)
    s = _set(case, cfg, store=tmp_path / "a.zarr")
    with pytest.raises(ValueError, match="restart_path"):
        synth.run(case, _init(), cfg.numerics, n_steps=8, stats=s, checkpoint_freq=4)
    assert not (tmp_path / "a.zarr").exists() and s.ctx is None
    with pytest.raises(ValueError, match="restart_path"):
        synth.run(case, _init(), cfg.numerics, n_steps=8, checkpoint_freq=4,
                  restart_path=str(tmp_path / "x.nc"))
    assert not (tmp_path / "x.nc").exists()
    # writer-free: the restart holds every particle and the statistics
    _leg(case, cfg, _init(), store=tmp_path / "b.zarr", restart=tmp_path / "b_r.nc",
         n_steps=6, checkpoint_freq=4)
    r = load_restart(str(tmp_path / "b_r.nc"))
    assert r["state"].n_particles == 5 and r["step_i"] == 5
    assert r["statistics"]["meta"]["step"] == 5
    # run_tracking: an explicit store path, no trajectory file, checkpoints
    sub = tmp_path / "rt"
    rcfg = synth.case_2d_config(
        sub, n_steps=4, output_path="", checkpoint_freq=2,
        statistics={"output_path": str(sub / "st.zarr"), "grids": GRID,
                    "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]})
    run_tracking(rcfg)
    assert sorted(p for p in os.listdir(sub) if p.startswith("st")) == \
        ["st.zarr", "st_restart.nc"]
    rr = load_restart(str(sub / "st_restart.nc"))
    assert rr["step_i"] == 3 and rr["statistics"]["meta"]["step"] == 3
    assert _gens(sub / "st.zarr") == [2]


def test_state_crosses_the_restart(tmp_path):
    case = synth.case_2d(n_time=20)
    cfg = _config(case, _numerics(), tmp_path, n_steps=16)
    restart = tmp_path / "r.nc"
    _leg(case, cfg, _init(), store=tmp_path / "l1.zarr", restart=restart, n_steps=8)
    first = {k: _table(tmp_path / "l1.zarr", "x", k)[0, 0] for k in ("count", "first_g")}
    assert first == {"count": 1, "first_g": 3}
    _resume(case, cfg, restart, store=tmp_path / "l2.zarr", n_steps=8)
    count = _table(tmp_path / "l2.zarr", "x", "count")
    assert count[0, 0] == 2
    assert _table(tmp_path / "l2.zarr", "x", "first_g")[0, 0] == 3
    assert _table(tmp_path / "l2.zarr", "x", "last_g")[0, 0] >= 8
    c1 = _table(tmp_path / "l1.zarr", "_set", "cohort")
    assert np.unique(c1).size == 4                      # release steps 0, 1, 2, 5
    assert_bitwise(_table(tmp_path / "l2.zarr", "_set", "cohort"), c1, "cohort")
    assert_bitwise(_table(tmp_path / "l2.zarr", "_set", "release_step"),
                   _table(tmp_path / "l1.zarr", "_set", "release_step"), "release_step")


def test_restart_without_net_is_refused(tmp_path):
    """A restart state of a per-particle crossings item without the ``net``
    column is refused when the resumed leg begins (``Crossings.start``); the
    second store is not created."""
    from kelp.writers import load_restart
    case = synth.case_2d(n_time=20)
    cfg = _config(case, _numerics(), tmp_path, n_steps=16)
    restart = tmp_path / "r.nc"
    _leg(case, cfg, _init(), store=tmp_path / "l1.zarr", restart=restart, n_steps=8)
    r = load_restart(str(restart))
    assert r["step_i"] == 7
    R = r["statistics"]
    del R["arrays"]["x"]["net"]
    with pytest.raises(ValueError, match=r"restart state has no 'net'"):
        _leg(case, cfg, r["state"], store=tmp_path / "l2.zarr", restart=restart, n_steps=8,
             start_step_i=8, R=R, wet_streak=r["wet_streak"])
    assert not (tmp_path / "l2.zarr").exists()


def test_resume_with_other_weights_is_refused(tmp_path):
    """The ``weights`` section of the compatibility record holds the digest of
    the ``q_p`` bytes: a resume whose weights are a permutation of the
    interrupted run's (the same particles, quantum and sum) is refused in
    preflight, before any writer; the resume with the same weights runs, and a
    ``legs`` merge of the two legs keeps the record unchanged."""
    from kelp.statistics.merge import concat_statistics
    from kelp.writers import load_restart
    case = synth.case_2d(n_time=20)
    section = {"grids": GRID, "weights": {"quantum": 1.0},
               "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g",
                          "weighted": True}]}
    cfg = _config(case, _numerics(), tmp_path, section=section, n_steps=16)
    wa = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    wb = np.array([2.0, 1.0, 3.0, 4.0, 5.0])            # the same sum
    restart = tmp_path / "r.nc"
    _leg(case, cfg, _init(), store=tmp_path / "l1.zarr", restart=restart, n_steps=8,
         particle_weights=wa)
    r = load_restart(str(restart))
    assert r["step_i"] == 7
    seg = tmp_path / "seg.nc"
    with pytest.raises(ValueError, match=r"weights\.sha256 differs"):
        _leg(case, cfg, r["state"], store=tmp_path / "l2.zarr", restart=restart, n_steps=8,
             start_step_i=8, R=r["statistics"], wet_streak=r["wet_streak"], path=seg,
             particle_weights=wb)
    assert not seg.exists() and not (tmp_path / "l2.zarr").exists()
    _leg(case, cfg, r["state"], store=tmp_path / "l2.zarr", restart=restart, n_steps=8,
         start_step_i=8, R=r["statistics"], wet_streak=r["wet_streak"], particle_weights=wa)
    assert _root(tmp_path / "l2.zarr")["leg_first_step"] == 8
    w1 = _root(tmp_path / "l1.zarr")["compat"]["weights"]
    assert json.loads(w1["text"])["sum_q"] == 15
    merged = concat_statistics([str(tmp_path / "l1.zarr"), str(tmp_path / "l2.zarr")],
                               str(tmp_path / "m.zarr"), kind="legs")
    assert _root(merged)["compat"]["weights"] == w1
    assert _root(tmp_path / "l2.zarr")["compat"]["weights"] == w1


def test_resume_needs_only_the_restart_file(tmp_path):
    import shutil
    case = synth.case_2d(n_time=20)
    cfg = _config(case, _numerics(), tmp_path, n_steps=16)
    restart = tmp_path / "r.nc"
    _leg(case, cfg, _init(), store=tmp_path / "l1.zarr", restart=restart, n_steps=8)
    shutil.rmtree(tmp_path / "l1.zarr")
    _resume(case, cfg, restart, store=tmp_path / "l2.zarr", n_steps=8)
    assert _gens(tmp_path / "l2.zarr") == [2]
    assert _root(tmp_path / "l2.zarr")["leg_first_step"] == 8
