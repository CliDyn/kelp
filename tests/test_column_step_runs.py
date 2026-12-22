"""The vertical column step of physics modules inside a configured run.

A 3-D run whose modules write ``velocity.vertical`` or a boundary resource has
an active column step: after the step function and before the periodic fold,
it moves the depth of every ``ALIVE`` particle (the ``A_z`` kick, which the
step function then no longer applies, and the modules' vertical velocity
terms) and proposes the boundary outcomes to the status resolver.  These
tests run it through ``kelp run``, ``run_tracking`` and ``kelp info`` with the
test modules of ``tests/_module_column.py`` and ``tests/_module_probe.py``.

Only synthetic data written into ``tmp_path``; the generated drivers go into
the run's folder (``kelp_generated/``), never into the repository or the home
folder (``KELP_GENERATED_DIR`` is unset for every test here).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kelp.engine import registry
from tests import _column_runs as cr


@pytest.fixture
def sandbox(monkeypatch):
    """A registry without runtime modules, restored after the test; no
    ``KELP_GENERATED_DIR`` (the drivers go beside the run)."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    return monkeypatch


def _register(*classes):
    for cls in classes:
        registry.register_module(cls)


# ---------------------------------------------------------------------------
# 1. the hand-over of the A_z kick: bit for bit the run without modules
# ---------------------------------------------------------------------------

_KICK_CASES = [
    ("euler", True, "const"), ("rk2", True, "field"), ("rk4", True, "const"),
    ("euler", False, "field"), ("rk2", False, "const"), ("rk4", False, "field"),
]


def _diffusion(source):
    if source == "const":
        return {"enabled": True, "az_enabled": True, "az_const": 2.0e-3, "seed": 5}
    return {"enabled": True, "az_enabled": True, "var_az": "Av", "seed": 5}


@pytest.mark.parametrize("integrator, interp, source", _KICK_CASES,
                         ids=[f"{i}-{'interp' if t else 'discrete'}-{s}" for i, t, s in _KICK_CASES])
def test_hand_over_identity_runs(integrator, interp, source, sandbox, tmp_path):
    """A 3-D z-level run with the ``A_z`` kick (constant or the field ``Av``)
    and the module ``outcomes`` with ``bottom: to_settled`` (the column step
    is active and runs only for the kick: no term, so no outcome can fire)
    equals the same run without modules bit for bit: ``lon``, ``lat``, ``z``,
    ``status`` and ``failure_reason`` of the trajectory store and of the
    restart.  ``N_sub = 1``.

    Mutant: the step function still kicking (the hand-over without
    ``az_enabled=False``) -> red: two kicks per step, ``z`` differs."""
    from tests._module_probe import Outcomes
    _register(Outcomes)
    mesh, data = cr.zlevel_case(tmp_path / "data", with_av=(source == "field"))
    out = {}
    for name, modules in (("plain", None), ("module", {"outcomes": {"bottom": "to_settled"}})):
        cfg = cr.config(tmp_path / name, mesh, data, integrator=integrator, temporal_interp=interp,
                        diffusion=_diffusion(source), modules=modules,
                        mode={"track_failure_reason": True})
        out[name] = cr.run(cfg)
    from tests._gen_golden_stores import _assert_kicked, _traj
    _assert_kicked(_traj(out["plain"]["traj"]), "the A_z kick")
    attrs = _attrs(out["module"]["traj"])
    assert attrs["column_n_sub"] == 1 and "column_az_guard_f" in attrs, attrs
    cr.assert_same(cr.traj_arrays(out["module"]["traj"]), cr.traj_arrays(out["plain"]["traj"]),
                   "trajectory", names=cr.TRAJ_NAMES)
    cr.assert_same(cr.restart_arrays(out["module"]["restart"]),
                   cr.restart_arrays(out["plain"]["restart"]), "restart",
                   names=cr.RESTART_NAMES)


def _attrs(path):
    from tests.test_modules_run import _global_attrs
    return _global_attrs(path)


def _sigma_setup(tmp_path):
    """The FESOM-C sigma file of the golden case, its mesh, its config and the
    first records; particles at several sigma fractions."""
    from kelp.core.config import load_config
    from kelp.readers import _open_run_dataset, get_reader
    from tests._gen_golden_stores import _fesomc_file, _yaml3d
    data = _fesomc_file(tmp_path / "fesomc.nc")
    lon = np.repeat([4.6, 5.0, 5.4], 3)
    lat = np.tile([-0.4, 0.0, 0.4], 3)
    frac = np.tile([0.1, 0.4, 0.995], 3)   # the last one a kick from the bed
    h0 = 12.0 + 6.0 * (lat + 1.0) + 2.0 * (lon - 4.0)
    cfg = _yaml3d(tmp_path, mesh={"type": "fesomc", "meshpath": str(data)}, data=data,
                  seeds=list(zip(lon, lat, frac * h0)), mode={},
                  numerics={"dt": 450.0, "integrator": "rk2", "temporal_interp": True,
                            "w_interp": "leastsq",
                            "diffusion": {"enabled": True, "az_enabled": True,
                                          "az_const": 1.0e-3, "seed": 3}},
                  time_={"start_time_idx": 0, "n_steps": 4})
    config = load_config(str(cfg))
    reader = get_reader("fesomc")
    mesh = reader.load_mesh(config.mesh)
    ds = _open_run_dataset(reader, mesh, config)
    return config, reader, mesh, ds, lon, lat, frac * h0


_KICK_1E3 = {"enabled": True, "az_enabled": True, "az_const": 1.0e-3, "seed": 3}


def _sigma_plan(sandbox, tmp_path, dt, modules=None, diffusion=_KICK_1E3):
    """The preflighted modules (default: ``outcomes`` with ``bottom:
    to_settled``) of a 3-D z-level run (default: the constant kick): the
    plan's column driver serves any mesh (the mesh kind is a call-time
    flag)."""
    from kelp.core.config import load_config
    from kelp.engine import preflight
    from tests._module_probe import Outcomes
    if modules is None:
        _register(Outcomes)
        modules = {"outcomes": {"bottom": "to_settled"}}
    mesh_p, data_p = cr.zlevel_case(tmp_path / "z")
    cfg = load_config(str(cr.config(tmp_path / "z", mesh_p, data_p, integrator="rk2",
                                    diffusion=diffusion, modules=modules,
                                    numerics={"dt": dt})))
    resolved = registry.resolve_config(cfg)
    from tests._gen_golden_3d import _run_mesh
    from tests._gen_golden_stores import _deep
    ctx = preflight.build_context(cfg, _run_mesh(_deep), dt=dt, time_dir=1.0, integrator="rk2",
                                  time_units="seconds", calendar=None, t_first=0.0,
                                  t_last=dt, n_particles=0, particle_offset=0,
                                  release_step=None, seed_path=None, first_record=None)
    return preflight.preflight_modules(resolved, ctx, diffusion=cfg.numerics.diffusion)


@pytest.mark.parametrize("integrator", ["euler", "rk2"])
def test_hand_over_identity_sigma(integrator, sandbox, tmp_path):
    """On a sigma mesh (the FESOM-C case; the ``fesomc_sigma`` row refuses
    test modules in runs, so the column step is called directly): the
    post-step state of ``euler_step`` / ``rk2_step`` without the kick, moved
    by ``ColumnStep.step`` with the constant ``A_z``, equals the step
    function with the 1.3.1 kick bit for bit (``z``; ``lon``, ``lat`` and the
    status untouched).  The RK2 step gets a PCHIP bundle and no supplied end
    surface, so the column's end surface comes from ``recon``.

    Mutant: ``recon`` not passed to ``_sigma_kick_col`` for RK2 -> red (the
    end surface of the linear blend: another bed, another fold)."""
    from kelp import tracking
    from kelp.core.particles import ParticleStatus, make_state
    from kelp.engine.column import ColumnStep, hand_over_kick, make_steps
    from kelp.numerics.diffusion import DiffusionStepArgs
    from kelp.numerics.integrators import get_integrator

    config, reader, mesh, ds, lon, lat, z = _sigma_setup(tmp_path)
    dt = 450.0
    plan_modules = _sigma_plan(sandbox, tmp_path, dt)
    _init, column = make_steps(plan_modules, mesh, config.numerics, tmp_path / "gen",
                               file_times=None, seed_columns=None)
    assert isinstance(column, ColumnStep)
    times, _fdt = tracking.extract_time_info(ds)
    n_time = ds.sizes["time"]
    # a step from inside the third interval, whose PCHIP stencil has four
    # records (on the second, PCHIP is flat between two equal surfaces)
    sim_time = float(times[2]) + 300.0
    bracket = tracking._resolve_time_bracket(sim_time, times, n_time, "stop", direction=1,
                                             cycle=None)
    vel_cache = tracking._VelCache()
    vel, vel_next, dt_to_next, _idx = tracking._build_vel_payload(
        bracket, vel_cache, reader, ds, mesh, config.mode, diffusion=config.numerics.diffusion)
    recon = None
    if integrator == "rk2":
        idxs4, q_time = tracking._resolve_recon_stencil(bracket, n_time)
        snaps = [reader.read_velocities(ds, i, mesh, config.mode,
                                        diffusion=config.numerics.diffusion) for i in idxs4]
        recon = (snaps, [float(times[i]) for i in idxs4], q_time, 1)
        dt_to_next = float(times[bracket[1]]) - sim_time
        # the step ends between two records (450 s of the 600 s to the next):
        # the end surface is the PCHIP value there, not a record's
        step_len = dt
        assert step_len < dt_to_next
    else:
        step_len = dt
        dt_to_next = None
        vel_next = None
    state = make_state(lon, lat, z)
    state = state.replace(nearest_node=tracking.find_nearest_nodes(mesh, lon, lat))
    args = DiffusionStepArgs(scheme="uniform", kh_x=0.0, kh_y=0.0, seed=3, real_id=0,
                             step_i=7, composition="split", dres_m=0.0,
                             kh_eval_position="start", az_enabled=True, az_const=1.0e-3,
                             az_requires_field=False, pid_offset=0)
    step = get_integrator(integrator)
    kw = dict(layer=0, Dmin=config.numerics.Dmin, z0b_min=config.numerics.z0b_min,
              w_interp=config.numerics.w_interp, uv_interp=config.numerics.uv_interp,
              vel_next=vel_next, dt_to_next=dt_to_next, recon=recon)
    want = step(state, vel, mesh, step_len, 1.0, diffusion=args, **kw)
    post = step(state, vel, mesh, step_len, 1.0, diffusion=hand_over_kick(args), **kw)
    assert not np.array_equal(post.z, want.z), "the kick moved nothing"
    if recon is not None:
        # the end surface of PCHIP is not the linear blend's
        from kelp.numerics.integrators import _sigma_end_eta
        assert not np.array_equal(_sigma_end_eta(vel, vel_next, dt_to_next, step_len, recon, None),
                                  _sigma_end_eta(vel, vel_next, dt_to_next, step_len, None, None))
    got, proposal = column.step(state, post, vel=vel, vel_next=vel_next, dt_to_next=dt_to_next,
                                recon=recon, step_len=step_len, sigma_eta_start=None,
                                sigma_eta_end=None, diff_args=args, t_n=sim_time, g=7,
                                time_dir=1, real_id=0, particle_offset=0)
    from tests._bitwise import assert_bitwise
    assert_bitwise(got.z, want.z, "z")
    for name in ("lon", "lat", "status"):
        assert_bitwise(getattr(got, name), getattr(want, name), name)
    assert np.all(np.asarray(proposal.status) == 0)
    assert np.all(want.status == ParticleStatus.ALIVE)


# ---------------------------------------------------------------------------
# 15. the direct API: modules that need a preflight are refused
# ---------------------------------------------------------------------------

def _direct_inputs(tmp_path, cfg_kwargs):
    """``(config, mesh, ds, reader, init_state)`` of a configured 3-D z-level run."""
    from kelp.core.config import load_config
    from kelp.core.particles import make_state
    from kelp.readers import _open_run_dataset, get_reader
    from kelp.tracking import find_nearest_nodes
    mesh_p, data_p = cr.zlevel_case(tmp_path / "data")
    cfg = load_config(str(cr.config(tmp_path, mesh_p, data_p, **cfg_kwargs)))
    reader = get_reader("fesom2")
    mesh = reader.load_mesh(cfg.mesh)
    ds = _open_run_dataset(reader, mesh, cfg)
    lon, lat, z = (np.array([r[i] for r in cr.SEEDS]) for i in range(3))
    state = make_state(lon, lat, z)
    state = state.replace(nearest_node=find_nearest_nodes(mesh, lon, lat),
                          failure_reason=np.zeros(lon.size, dtype=np.int8))
    return cfg, mesh, ds, reader, state


def _direct_run(cfg, mesh, ds, reader, state, modules, writer=None):
    from kelp.tracking import extract_time_info, run_single_realization
    times, file_dt = extract_time_info(ds)
    return run_single_realization(
        mesh=mesh, ds=ds, reader=reader, init_state=state, mode=cfg.mode, numerics=cfg.numerics,
        start_time_idx=0, n_steps=3, n_time_total=ds.sizes["time"], temporal_interp=True,
        file_times=times, file_dt=file_dt, writer=writer, modules=modules)


def test_direct_call_unpreflighted_refused(sandbox, tmp_path):
    """``run_single_realization`` with the resolved ``sinker`` module that was
    not passed through ``preflight_modules`` is refused before any output
    (the writer stays empty: no record); with a kick-free 3-D ``outcomes``
    module (active, no work: no plan needed) it runs, and its trajectory is
    the run without modules bit for bit.

    Mutant: the ``check_preflighted`` call dropped -> red (the sinker call
    runs, or fails elsewhere without the message)."""
    from kelp.writers import TrajectoryWriter
    from tests._module_column import Sinker
    from tests._module_probe import Outcomes
    _register(Sinker, Outcomes)
    cfg, mesh, ds, reader, state = _direct_inputs(tmp_path / "s", {"modules": {"sinker": {}}})
    resolved = registry.resolve_config(cfg)
    assert resolved.plan is None
    out = tmp_path / "direct.nc"
    with TrajectoryWriter(str(out), state.n_particles) as writer:
        with pytest.raises(ValueError, match="modules that need a preflight: call "
                                             "kelp.engine.preflight.preflight_modules first"):
            _direct_run(cfg, mesh, ds, reader, state, resolved, writer=writer)
    from kelp.writers import load_trajectories
    assert np.asarray(load_trajectories(str(out))["lon"]).shape[1] == 0

    cfg2, mesh2, ds2, reader2, state2 = _direct_inputs(
        tmp_path / "o", {"modules": {"outcomes": {"bottom": "to_settled"}}})
    resolved2 = registry.resolve_config(cfg2)
    assert registry.column_active(resolved2) and resolved2.plan is None
    got = _direct_run(cfg2, mesh2, ds2, reader2, state2, resolved2)
    want = _direct_run(cfg2, mesh2, ds2, reader2, state2, None)
    from tests._bitwise import assert_bitwise
    assert len(got.zs) == 3
    for name in ("lons", "lats", "zs"):
        assert_bitwise(np.asarray(getattr(got, name)), np.asarray(getattr(want, name)), name)


# ---------------------------------------------------------------------------
# 2. the place of the column step in the step
# ---------------------------------------------------------------------------

#: the east edge of the periodic window of test 2 (the mesh spans 4..6 degrees)
_WINDOW = [4.5, 5.5]
#: P0 crosses the east edge in the first step (deep water); P1 sits by the 1 m strip at
#: lon 5.5 and reaches its bed (stranded and settled in one step); P2 reaches the 90 m bed
_POSITION_SEEDS = [(5.495, 4.2, 30.0), (5.45, 5.0, 0.5), (4.7, 4.7, 89.0)]


def test_column_step_position(sandbox, tmp_path):
    """A ``sinker`` (``w = 1e-3``, ``bottom: to_settled``) with ``echo_column``,
    a periodic window and stranding by depth: the column step sees the
    position before the periodic fold (a longitude beyond the window's east
    edge, which the fold then moves back), the stranding hook sees the depths
    the column step returned, and the resolver ends a particle both stranded
    and settled in one step as BEACHED (``RANK``: BEACHED above SETTLED) and
    one only settled as SETTLED.

    Mutant: the column step after the periodic fold -> red (no longitude
    beyond the window reaches the column step)."""
    from kelp import tracking
    from kelp.core.particles import ParticleStatus as S
    from kelp.engine import column
    from tests._gen_golden_stores import _strip_depth
    from tests._module_column import ColumnEcho, Sinker
    _register(Sinker, ColumnEcho)

    seen = {"lon": [], "z_out": [], "z_beach": []}
    step = column.ColumnStep.step

    def spy_step(self, state_pre, state, **kw):
        seen["lon"].append(np.array(state.lon))
        out, proposal = step(self, state_pre, state, **kw)
        seen["z_out"].append(np.array(out.z))
        return out, proposal

    hook = tracking._apply_beaching_hook

    def spy_hook(state, *args, **kw):
        seen["z_beach"].append(np.array(state.z))
        return hook(state, *args, **kw)

    sandbox.setattr(column.ColumnStep, "step", spy_step)
    sandbox.setattr(tracking, "_apply_beaching_hook", spy_hook)
    mesh, data = cr.zlevel_case(tmp_path / "data", depth=_strip_depth)
    cfg = cr.config(tmp_path, mesh, data, seeds=_POSITION_SEEDS, integrator="euler",
                    modules={"sinker": {"w": 1.0e-3, "bottom": "to_settled"},
                             "echo_column": {"seed_column": None}},
                    numerics={"periodic_lon": _WINDOW,
                              "beaching": {"enabled": True, "criteria": ["depth"],
                                           "depth_min": 2.0, "use_eta": False,
                                           "resuspension": "never"}},
                    n_steps=3)
    paths = cr.run(cfg)
    assert seen["lon"] and len(seen["lon"]) == len(seen["z_beach"]) == 3
    assert seen["lon"][0][0] > _WINDOW[1], seen["lon"][0]
    t = cr.traj_arrays(paths["traj"])
    assert _WINDOW[0] <= t["lon"][0, 0] <= _WINDOW[1], t["lon"][:, 0]
    for z_out, z_beach in zip(seen["z_out"], seen["z_beach"]):
        np.testing.assert_array_equal(z_beach, z_out)
    status = t["status"][:, -1]
    assert status[1] == S.BEACHED and status[2] == S.SETTLED, t["status"]
    assert t["z"][2, -1] == 90.0, t["z"]


# ---------------------------------------------------------------------------
# 3. the boundary outcomes in runs
# ---------------------------------------------------------------------------

_OUTCOME_CASES = [
    ("surface", "to_surfaced", 6, 3), ("surface", "to_retired", 8, 3),
    ("surface", "clamp_alive", 1, 0), ("bottom", "to_settled", 7, 4),
    ("bottom", "to_retired", 8, 4), ("bottom", "clamp_alive", 1, 0),
]


@pytest.mark.parametrize("side, outcome, status, reason", _OUTCOME_CASES,
                         ids=[f"{s}-{o}" for s, o, _st, _r in _OUTCOME_CASES])
def test_outcomes_in_runs(side, outcome, status, reason, sandbox, tmp_path):
    """A ``sinker`` rising (``w = -1e-2``, toward the surface) or sinking
    (``w = 1e-2``, toward the 90 m bed) with one outcome at that side, the
    default ``mode.track_failure_reason``: the absorbing outcomes give the
    status 6, 7 or 8 with the reason ``SURFACE_HIT`` (3) at the surface and
    ``BOTTOM_HIT`` (4) at the bed, at the boundary depth; ``clamp_alive``
    keeps the particle ALIVE at the boundary (and the run, with no outcome
    stated, tracks no reasons).

    Mutant: the outcome scalars of the two sides swapped -> red."""
    from tests._module_column import Sinker
    _register(Sinker)
    w = -1.0e-2 if side == "surface" else 1.0e-2
    seeds = [(4.7, 4.7, 5.0), (5.2, 5.2, 85.0)]
    mesh, data = cr.zlevel_case(tmp_path / "data")
    cfg = cr.config(tmp_path, mesh, data, seeds=seeds, integrator="euler",
                    modules={"sinker": {"w": w, side: outcome}}, n_steps=3)
    paths = cr.run(cfg)
    t = cr.traj_arrays(paths["traj"])
    i = 0 if side == "surface" else 1
    boundary = 0.0 if side == "surface" else 90.0
    assert t["status"][i, -1] == status, t["status"]
    if reason:
        assert t["failure_reason"][i, -1] == reason, t["failure_reason"]
    else:       # clamp_alive states no outcome: the run tracks no reasons
        assert "failure_reason" not in t
    assert t["z"][i, -1] == boundary, t["z"]


# ---------------------------------------------------------------------------
# 4. a SETTLED particle follows the moving bed of a sigma column
# ---------------------------------------------------------------------------

#: the surface elevation of the five records of test 4, over a 20 m bed
_ETA_SERIES = [1.5, 0.0, -1.0, -19.8, 2.0]


def test_settled_follows_the_sigma_bed(sandbox, tmp_path):
    """Over five records of a 20 m sigma column with the surface 1.5, 0, -1,
    -19.8 and 2 m and no flow, each step a ``euler_step`` and a direct
    ``ColumnStep.step`` with ``sinker`` (``w = 0``, ``bottom: to_settled``):
    the SETTLED particle lies on the bed of its column at every step end,
    ``max(max(H, Dmin) - z0b_min, 0)`` = 21.4, 19.9, 18.9, 0.4, 21.9 m; an
    ALIVE particle at ``s = 0.4`` follows the sigma step, 8.6, 8.0, 7.6, 0.2,
    8.8 m; a SURFACED one stays at 0; all to 1e-12 m.

    Mutant: the re-bed of SETTLED particles skipped -> red (the settled
    particle stays at its first depth)."""
    from kelp.core.config import load_config
    from kelp.core.particles import ParticleStatus as S, make_state
    from kelp.engine.column import make_steps
    from kelp.numerics.integrators import get_integrator
    from kelp.readers import _open_run_dataset, get_reader
    from kelp.tracking import find_nearest_nodes
    from tests._gen_golden_stores import _yaml3d
    from tests._module_column import Sinker
    from tests.test_fesomc_w_contract import SIG_S, _grid, _write
    _register(Sinker)
    lon_n, _lat_n, _tris, _nv = _grid()
    n_time = len(_ETA_SERIES)
    times = np.arange(n_time) * 600.0
    eta = np.repeat(np.asarray(_ETA_SERIES)[:, None], lon_n.size, axis=1)
    data = _write(tmp_path / "fesomc.nc", times, eta, np.zeros((n_time, SIG_S.size, lon_n.size)),
                  sig=SIG_S, depth=20.0)
    cfg_path = _yaml3d(tmp_path, mesh={"type": "fesomc", "meshpath": str(data)}, data=data,
                       seeds=[(5.0, 0.0, 1.0)], mode={},
                       numerics={"dt": 600.0, "integrator": "euler", "w_interp": "leastsq"},
                       time_={"start_time_idx": 0, "n_steps": 4})
    config = load_config(str(cfg_path))
    reader = get_reader("fesomc")
    mesh = reader.load_mesh(config.mesh)
    ds = _open_run_dataset(reader, mesh, config)
    plan = _sigma_plan(sandbox, tmp_path, 600.0,
                       modules={"sinker": {"w": 0.0, "bottom": "to_settled"}}, diffusion=None)
    _init, column = make_steps(plan, mesh, config.numerics, tmp_path / "gen", file_times=None,
                               seed_columns=None)
    lon = np.array([4.9, 5.1, 5.0])
    lat = np.array([0.1, -0.1, 0.0])
    state = make_state(lon, lat, np.array([21.4, 0.4 * 21.5, 0.0]))
    from kelp.core.properties import build_extras
    state = state.replace(status=np.array([S.SETTLED, S.ALIVE, S.SURFACED], dtype=np.int32),
                          nearest_node=find_nearest_nodes(mesh, lon, lat),
                          extras=build_extras(plan.properties, 3, given={}, resumed=False))
    step = get_integrator("euler")
    got = []
    eta_prev = None
    for r in range(n_time):
        vel = reader.read_velocities(ds, r, mesh, config.mode)
        eta_r = np.asarray(vel.eta, dtype=np.float64)
        start = eta_r if eta_prev is None else eta_prev
        post = step(state, vel, mesh, 600.0, 1.0, layer=0, Dmin=config.numerics.Dmin,
                    z0b_min=config.numerics.z0b_min, w_interp="leastsq",
                    sigma_eta_start=start, sigma_eta_end=eta_r)
        state, _proposal = column.step(state, post, vel=vel, vel_next=None, dt_to_next=None,
                                       recon=None, step_len=600.0, sigma_eta_start=start,
                                       sigma_eta_end=eta_r, diff_args=None, t_n=600.0 * r,
                                       g=r, time_dir=1, real_id=0, particle_offset=0)
        got.append(np.array(state.z))
        eta_prev = eta_r
    got = np.array(got)
    np.testing.assert_allclose(got[:, 0], [21.4, 19.9, 18.9, 0.4, 21.9], rtol=0, atol=1e-12)
    np.testing.assert_allclose(got[:, 1], [8.6, 8.0, 7.6, 0.2, 8.8], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(got[:, 2], 0.0)


# ---------------------------------------------------------------------------
# 6. the comment of the velocity variables in a run that declares SURFACED
# ---------------------------------------------------------------------------

def _comments(path) -> dict:
    """The ``comment`` attribute of ``vel_u``, ``vel_v`` and ``vel_w`` (the ones present)."""
    path = str(path)
    names = ("vel_u", "vel_v", "vel_w")
    if path.endswith(".zarr"):
        import zarr
        g = zarr.open_group(path, mode="r")
        return {n: g[n].attrs["comment"] for n in names if n in g}
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        return {n: ds.variables[n].getncattr("comment") for n in names if n in ds.variables}


def _vel_state(k=0, P=3):
    from kelp.core.particles import make_state
    st = make_state(np.linspace(5.0, 5.2, P) + 0.01 * k, np.full(P, 50.0))
    return st.replace(status=np.array([1, 6, 2][:P], dtype=np.int32),
                      u=np.full(P, 0.1), v=np.full(P, 0.2))


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
@pytest.mark.parametrize("order", ["velocity_first", "statuses_first", "no_surfaced",
                                   "surfaced_dormant"])
def test_vel_comment_writer(order, ext, tmp_path):
    """At writer level, both backends: ``declare_velocity`` then
    ``declare_statuses`` with SURFACED (the run's order), and
    ``declare_statuses`` first with ``vel_u`` / ``vel_v`` created later by the
    first record (no ``declare_velocity``), both give ``vel_u`` and ``vel_v``
    the ALIVE-or-SURFACED comment; ``vel_w`` keeps the ALIVE text;
    ``declare_statuses`` without SURFACED keeps the 1.3.1 text, and so does
    ``declare_statuses`` with SURFACED and ``surfaced_moves=False`` (the
    flags still list it).

    Mutants: ``surfaced_moves`` ignored -> red (``surfaced_dormant``); the
    comment rewritten by every ``declare_statuses`` -> red
    (``no_surfaced``); the flag not read by ``_ensure_uv_vars`` -> red
    (``statuses_first``); the rewrite without the existence check -> red
    (``statuses_first``: a ``KeyError``, or the variables created early)."""
    from kelp.writers import _VEL_COMMENT, TrajectoryWriter
    mobile = _VEL_COMMENT.replace("was ALIVE through the step",
                                  "was ALIVE or SURFACED through the step")
    assert mobile != _VEL_COMMENT
    path = tmp_path / f"out{ext}"
    codes = (1, 2, 3, 4) if order == "no_surfaced" else (1, 2, 3, 4, 6)
    w = TrajectoryWriter(str(path), 3, metadata={}).open()
    w.set_time_units("seconds since 2000-01-01 00:00:00", "standard")
    if order == "velocity_first":
        w.declare_velocity(w=True)
        w.declare_statuses(codes)
    elif order == "surfaced_dormant":
        w.declare_velocity(w=True)
        w.declare_statuses(codes, surfaced_moves=False)
    else:
        w.declare_statuses(codes)
        assert _comments_live(w) == {}
    for k in range(2):
        w.append(_vel_state(k), 3600.0 * (k + 1))
    w.close()
    got = _comments(path)
    if order == "no_surfaced":
        assert got == {"vel_u": _VEL_COMMENT, "vel_v": _VEL_COMMENT}, got
    elif order == "surfaced_dormant":
        assert got == {"vel_u": _VEL_COMMENT, "vel_v": _VEL_COMMENT, "vel_w": _VEL_COMMENT}, got
        from tests.test_status_flags import _status_attrs
        assert list(_status_attrs(path)["flag_values"]) == [1, 2, 3, 4, 6]
    elif order == "statuses_first":
        assert got == {"vel_u": mobile, "vel_v": mobile}, got
    else:
        assert got == {"vel_u": mobile, "vel_v": mobile, "vel_w": _VEL_COMMENT}, got


def _comments_live(writer) -> dict:
    """The velocity variables the open writer has created so far (none expected)."""
    backend = writer._backend
    store = getattr(backend, "_store", None)
    if store is not None:
        return {n: 1 for n in ("vel_u", "vel_v", "vel_w") if n in store}
    ds = getattr(backend, "_ds", None)
    return {} if ds is None else {n: 1 for n in ("vel_u", "vel_v", "vel_w") if n in ds.variables}


@pytest.mark.parametrize("surface, output", [("to_surfaced", "out.nc"), ("to_surfaced", "out.zarr"),
                                             ("clamp_alive", "out.nc")])
def test_vel_comment_runs(surface, output, sandbox, tmp_path):
    """A run with ``sinker`` and ``surface: to_surfaced`` writes the
    ALIVE-or-SURFACED comment on ``vel_u`` and ``vel_v`` and the ALIVE one
    on ``vel_w`` (NetCDF and Zarr); a run without SURFACED (``bottom:
    to_settled``) keeps the 1.3.1 text on all three."""
    from kelp.writers import _VEL_COMMENT
    from tests._module_column import Sinker
    _register(Sinker)
    mobile = _VEL_COMMENT.replace("was ALIVE through the step",
                                  "was ALIVE or SURFACED through the step")
    module = ({"w": -1.0e-2, "surface": surface} if surface != "clamp_alive"
              else {"w": 1.0e-2, "bottom": "to_settled"})
    mesh, data = cr.zlevel_case(tmp_path / "data")
    cfg = cr.config(tmp_path, mesh, data, seeds=[(4.7, 4.7, 5.0), (5.2, 5.2, 30.0)],
                    integrator="euler", modules={"sinker": module}, n_steps=3, output=output)
    paths = cr.run(cfg)
    got = _comments(paths["traj"])
    uv = mobile if surface == "to_surfaced" else _VEL_COMMENT
    assert got == {"vel_u": uv, "vel_v": uv, "vel_w": _VEL_COMMENT}, got
    if surface == "to_surfaced":
        assert 6 in cr.traj_arrays(paths["traj"])["status"][:, -1]


# ---------------------------------------------------------------------------
# 7. random_draws
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("draw, expected", [(True, 1), (False, 0)], ids=["draws", "constant"])
def test_random_draws_attribute(draw, expected, sandbox, tmp_path):
    """A run without diffusion whose ``sinker`` draws its speed (a random
    stream) writes ``random_draws = 1`` (the shard concat then checks the
    offsets); a constant ``sinker`` writes 0."""
    from tests._module_column import Sinker
    _register(Sinker)
    mesh, data = cr.zlevel_case(tmp_path / "data")
    cfg = cr.config(tmp_path, mesh, data, integrator="euler",
                    modules={"sinker": {"w": 1.0e-4, "draw": draw}}, n_steps=2)
    paths = cr.run(cfg)
    assert int(_attrs(paths["traj"])["random_draws"]) == expected


@pytest.mark.parametrize("case", ["surface", "stream"])
def test_dormant_declarations_keep_the_metadata(case, sandbox, tmp_path):
    """Declarations alone, in a forward 3-D run where nothing they declare
    can happen, leave the store's metadata as a run without them: the
    boundary-only ``outcomes`` with ``surface: to_surfaced`` (no kernel, no
    kick: the column step does not run, no particle can become SURFACED)
    keeps the ALIVE comment on ``vel_u`` / ``vel_v`` (the flags still list
    SURFACED), and a module that declares a random stream and has no kernel
    writes ``random_draws = 0``.  (``test_vel_comment_runs`` and
    ``test_random_draws_attribute`` pin the running cases: the
    ALIVE-or-SURFACED comment and ``random_draws = 1``.)

    Mutants: the comment written for a declared SURFACED whatever the column
    step (``surfaced_moves=True`` in the run) -> red (``surface``); the
    streams counted without a running kernel -> red (``stream``)."""
    from kelp.writers import _VEL_COMMENT
    from tests._module_probe import Outcomes, make_module
    _register(Outcomes, make_module("stream_declared", 73, streams={"unused": 0}))
    modules = ({"outcomes": {"surface": "to_surfaced"}} if case == "surface"
               else {"stream_declared": {}})
    mesh, data = cr.zlevel_case(tmp_path / "data", n_time=4)
    cfg = cr.config(tmp_path / case, mesh, data, modules=modules, n_steps=1)
    paths = cr.run(cfg)
    assert int(_attrs(paths["traj"])["random_draws"]) == 0
    assert _comments(paths["traj"]) == {"vel_u": _VEL_COMMENT, "vel_v": _VEL_COMMENT,
                                        "vel_w": _VEL_COMMENT}
    if case == "surface":
        from tests.test_status_flags import _status_attrs
        assert 6 in list(_status_attrs(paths["traj"])["flag_values"])


# ---------------------------------------------------------------------------
# 8. kelp info
# ---------------------------------------------------------------------------

def _info(cfg, capsys, old=False):
    """``(rc, stdout, stderr)`` of ``kelp info cfg``; ``old``: with the module
    block as it was before the preflight (the resolution's lines only)."""
    from kelp.cli import main as cli

    def old_lines(config, reader, mesh, ds, seeds=None):
        return registry.info_lines(registry.resolve_config(config))

    with pytest.MonkeyPatch.context() as mp:
        if old:
            mp.setattr(cli, "_module_lines", old_lines)
        capsys.readouterr()
        rc = cli.main(["info", str(cfg)])
        out = capsys.readouterr()
    return rc, out.out, out.err


def _untimed(text):
    """``text`` without the timings ``(0.1s)`` of ``kelp info``."""
    import re
    return re.sub(r"\(\d+\.\d+s\)", "(s)", text)


def test_kelp_info_lines(sandbox, tmp_path, capsys):
    """``kelp info`` of a ``sinker`` config prints the column step's line,
    the attributes and the driver folder beside the run (``kelp_generated``
    in the output folder), and creates no folder; a config without modules,
    a ``probe`` config and a kick-free 3-D ``outcomes`` config print exactly
    the text of the module block before the preflight (no driver-folder
    line); a ``sinker`` config whose step is unknown prints ``preflight:
    needs numerics.dt`` in place of the preflight lines; a ``sinker`` config
    without a seed file prints its lines.

    A module with run attributes and no kernel prints its attributes and
    no driver-folder line; a ``probe`` config whose step is unknown prints
    no ``preflight`` line.

    Mutants: the preflight lines for every module config (the gate
    ``_needs_preflight_lines`` dropped) -> red (the ``probe`` config without
    a step prints ``preflight: needs numerics.dt``); the folder line printed
    for every plan -> red (the attribute module); ``generated_dir`` in place
    of ``resolve_generated_dir`` -> red (the folder is created)."""
    from tests._module_column import Sinker
    from tests._module_probe import Outcomes, Probe
    _register(Sinker, Probe, Outcomes)
    mesh, data = cr.zlevel_case(tmp_path / "data")
    folder = tmp_path / "s" / "kelp_generated"
    cfg = cr.config(tmp_path / "s", mesh, data, modules={"sinker": {}})
    rc, out, err = _info(cfg, capsys)
    assert rc == 0, err
    assert "Column step:       N_sub 1, dt_sub 3600 s, 1 vertical velocity term" in out, out
    assert ("Attributes:        column_n_sub = 1, column_dt_sub_s = 3600, sinker_n_sub = 1, "
            "sinker_w = 0.001") in out, out
    assert f"Driver folder:     {folder}" in out, out
    assert not folder.exists()

    for name, modules in (("none", None), ("probe", {"probe": {}}),
                          ("outcomes", {"outcomes": {"bottom": "to_settled"}})):
        c = cr.config(tmp_path / name, mesh, data, modules=modules)
        rc, new, err = _info(c, capsys)
        assert rc == 0, err
        rc_old, old, _err = _info(c, capsys, old=True)
        assert rc_old == 0 and _untimed(new) == _untimed(old), (name, new, old)
        assert "Driver folder" not in new and "preflight" not in new
        assert not (tmp_path / name / "kelp_generated").exists()

    # the step unknown: one record, no numerics.dt
    mesh1, data1 = cr.zlevel_case(tmp_path / "one", n_time=1)
    c = cr.config(tmp_path / "one", mesh1, data1, modules={"sinker": {}}, n_steps=1,
                  numerics={"dt": None})
    rc, out, err = _info(c, capsys)
    assert rc == 0, err
    assert "  preflight: needs numerics.dt" in out and "Column step" not in out, out
    c = cr.config(tmp_path / "one_probe", mesh1, data1, modules={"probe": {}}, n_steps=1,
                  numerics={"dt": None})
    rc, out, err = _info(c, capsys)
    assert rc == 0, err
    assert "preflight" not in out, out

    # run attributes, no kernel: the attributes, no driver folder
    _register(_attribute_module("tagged", 48, {"tagged_x": 1.5}))
    c = cr.config(tmp_path / "tagged", mesh, data, modules={"tagged": {}})
    rc, out, err = _info(c, capsys)
    assert rc == 0, err
    assert "Attributes:        tagged_x = 1.5" in out, out
    assert "Driver folder" not in out, out

    # no seed file: n_particles = 0, the lines all the same
    import yaml
    c = cr.config(tmp_path / "noseeds", mesh, data, modules={"sinker": {}})
    doc = yaml.safe_load(c.read_text())
    doc["data"]["inicloud"] = ""
    c.write_text(yaml.safe_dump(doc))
    rc, out, err = _info(c, capsys)
    assert rc == 0, err
    assert "Column step:       N_sub 1" in out, out


def _clock_module():
    """A module without kernels whose attributes give the ``t_first`` and ``t_last`` of the
    preflight context (through its run constants)."""
    from kelp.api import Preflight
    cls = _attribute_module("clocked", 70, {})

    def preflight(self, context):
        return Preflight(constants={"t_first": context.t_first, "t_last": context.t_last})

    def attributes(self, preflight, run):
        return {"clocked_t_first": preflight.constants["t_first"],
                "clocked_t_last": preflight.constants["t_last"]}

    cls.preflight = preflight
    cls.attributes = attributes
    return cls


_CLOCK_CASES = {
    "start_date": dict(time_={"n_steps": 1}, start_date=2),
    "backward_end": dict(time_={"end_time_idx": 2, "n_steps": None}, mode={"time_dir": -1.0}),
    "mean": dict(time_={"n_steps": 1}, averaging="mean"),
}


@pytest.mark.parametrize("case", sorted(_CLOCK_CASES))
def test_kelp_info_clock_is_the_run_clock(case, sandbox, tmp_path, capsys):
    """``kelp info`` forms the preflight context on the run's clock: the
    first record, ``t_first`` and ``t_last`` of ``run_tracking`` for
    ``time.start_date`` on record 2, a backward run with
    ``time.end_time_idx: 2`` (it starts on record 2) and
    ``data.time_averaging: mean`` (the records at the midpoints, ``t_first``
    = -1800 s).  ``Av`` is linear in depth at records 0 and 1 and curved at
    records 2 and 3, so the curvature line names the first record; the
    module ``clocked`` writes ``t_first`` and ``t_last`` as attributes.  The
    curvature line and the attributes line of ``kelp info`` equal the run's.

    Mutant: ``kelp info`` back on ``time.start_time_idx`` and the raw time
    axis -> red (start_date and backward: the bound of record 0; mean: the
    unshifted ``t_first``)."""
    import warnings

    import yaml

    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    from tests._module_column import Sinker
    _register(Sinker, _clock_module())
    spec = _CLOCK_CASES[case]
    mesh, data = _monitor_case(tmp_path / "data", n_time=4, curved=None)
    import xarray as xr
    from tests._gen_golden_3d import RUN_LEVELS
    ds = xr.load_dataset(data)
    av = ds["Av"].values.copy()
    z = np.asarray(RUN_LEVELS, dtype=np.float64)
    av[2:] = (1.0e-4 + 5.0e-6 * (z - 25.0) ** 2)[:, None]
    ds["Av"] = (ds["Av"].dims, av)
    times = ds["time"].values
    data.unlink()
    ds.to_netcdf(data)
    time_ = dict(spec["time_"])
    if "start_date" in spec:
        time_["start_date"] = str(np.datetime_as_string(times[spec["start_date"]], unit="s"))
    cfg = cr.config(tmp_path / "run", mesh, data, modules={"sinker": {}, "clocked": {}},
                    diffusion={"enabled": True, "az_enabled": True, "var_az": "Av", "seed": 2},
                    mode=spec.get("mode"), time_=time_)
    if "averaging" in spec:
        doc = yaml.safe_load(cfg.read_text())
        doc["data"]["time_averaging"] = spec["averaging"]
        cfg.write_text(yaml.safe_dump(doc))

    def lines(text):
        return [x for x in text.splitlines() if "A_z curvature:" in x or "Attributes:" in x]

    capsys.readouterr()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(load_config(str(cfg)))
    run_lines = lines(capsys.readouterr().out)
    assert len(run_lines) == 2, run_lines
    want_t0 = {"start_date": "7200", "backward_end": "7200", "mean": "-1800"}[case]
    assert f"clocked_t_first = {want_t0}," in run_lines[1], run_lines
    if case != "mean":
        assert "min 1/|A_z''| 100000 s" in run_lines[0], run_lines
    rc, out, err = _info(cfg, capsys)
    assert rc == 0, err
    assert lines(out) == run_lines, (lines(out), run_lines)


def test_kelp_info_az_keys_without_the_kick(sandbox, tmp_path, capsys):
    """A boundary-only module (``outcomes`` with ``bottom: to_settled``: the
    column step is active and does not run) with the ``A_z`` kick off and
    ``numerics.diffusion.az_dt_sub_max`` set: ``kelp info`` refuses
    ``-5.0`` as the run does (``error: modules:``, exit 1) and prints the
    run's "no effect" warning for ``200.0``; without the key the module
    block is exactly the text before the preflight.

    Mutant: the two keys dropped from the gate ``_needs_preflight_lines``
    -> red (``kelp info`` passes ``-5.0`` and prints no warning)."""
    import warnings

    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    from tests._module_probe import Outcomes
    _register(Outcomes)
    mesh, data = cr.zlevel_case(tmp_path / "data")
    modules = {"outcomes": {"bottom": "to_settled"}}
    message = "numerics.diffusion.az_dt_sub_max: -5.0; valid: a finite number > 0 (s), or null"
    cfg = cr.config(tmp_path / "bad", mesh, data, modules=modules,
                    diffusion={"enabled": False, "az_dt_sub_max": -5.0})
    with pytest.raises(ValueError, match=r"az_dt_sub_max: -5\.0; valid"):
        run_tracking(load_config(str(cfg)))
    rc, out, err = _info(cfg, capsys)
    assert rc == 1, (out, err)
    assert err.startswith("error: modules") and message in err, err

    no_effect = "numerics.diffusion.az_dt_sub_max / az_guard_f: no effect in this run"
    cfg = cr.config(tmp_path / "ok", mesh, data, modules=modules,
                    diffusion={"enabled": False, "az_dt_sub_max": 200.0})
    capsys.readouterr()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_tracking(load_config(str(cfg)))
    run_out = capsys.readouterr().out
    assert any(no_effect in str(w.message) for w in caught) or no_effect in run_out
    rc, out, err = _info(cfg, capsys)
    assert rc == 0, err
    assert no_effect in out, out

    cfg = cr.config(tmp_path / "none", mesh, data, modules=modules,
                    diffusion={"enabled": False})
    rc, new, err = _info(cfg, capsys)
    assert rc == 0, err
    rc_old, old, _err = _info(cfg, capsys, old=True)
    assert rc_old == 0 and _untimed(new) == _untimed(old), (new, old)



# ---------------------------------------------------------------------------
# 9 and 13. the A_z record monitor
# ---------------------------------------------------------------------------

def _monitor_case(workdir, n_time=3, curved=2):
    """The z-level case with an ``Av`` field linear in depth at every record
    but ``curved``, where ``A_z = 1e-4 + 5e-6 (z - 25)^2`` (``A_z'' = 1e-5
    1/s``: with ``dt_sub`` 1200 s and ``f = 0.01`` the bound 1000 s is
    violated at every wet interior interface)."""
    import xarray as xr
    from tests._gen_golden_3d import RUN_LEVELS
    mesh, data = cr.zlevel_case(workdir, n_time=n_time, with_av=True)
    ds = xr.load_dataset(data)
    av = ds["Av"].values.copy()
    z = np.asarray(RUN_LEVELS, dtype=np.float64)
    if curved is not None:
        av[curved] = (1.0e-4 + 5.0e-6 * (z - 25.0) ** 2)[:, None]
    ds["Av"] = (ds["Av"].dims, av)
    data.unlink()
    ds.to_netcdf(data)
    return mesh, data


def _monitor_run(workdir, mesh, data, *, n_steps, on_exhausted="stop", dt=1200.0):
    from tests._module_column import Sinker  # noqa: F401  (registered by the caller)
    return cr.config(workdir, mesh, data, integrator="euler",
                     diffusion={"enabled": True, "az_enabled": True, "var_az": "Av", "seed": 2},
                     modules={"sinker": {"w": 0.0}}, n_steps=n_steps,
                     numerics={"dt": dt}, time_={"on_exhausted": on_exhausted})


@pytest.mark.parametrize("on_exhausted, n_steps", [("stop", 5), ("cycle", 12)])
def test_az_record_monitor(on_exhausted, n_steps, sandbox, tmp_path, capsys):
    """Three hourly records of ``Av``, the last one curved (its bound
    violated), ``dt`` 1200 s (steps on a record and between two): one
    ``RuntimeWarning`` naming that record's date (02:00), the bound and the
    share; the end line with the run's minimum bound and largest share; each
    record checked once, also when ``on_exhausted: cycle`` brings the
    records back (three evaluations in twelve steps).  The first record is
    linear: the preflight warns of nothing.

    Mutants: the blended ``vel.az`` checked under the bracket's lower record
    -> red (the curved record, read only as the upper record of a blend, is
    never checked: no warning); every pair checked (no once-per-record) ->
    red (the count)."""
    import warnings
    from kelp.numerics import az_substeps
    from tests._module_column import Sinker
    _register(Sinker)
    calls = []
    bound = az_substeps.az_curvature_bound

    def counted(az, *args, **kw):
        calls.append(np.array(az))
        return bound(az, *args, **kw)

    sandbox.setattr(az_substeps, "az_curvature_bound", counted)
    mesh, data = _monitor_case(tmp_path / "data")
    cfg = _monitor_run(tmp_path / "run", mesh, data, n_steps=n_steps, on_exhausted=on_exhausted)
    capsys.readouterr()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cr.run(cfg)
    out = capsys.readouterr().out
    mine = [w for w in caught if "the A_z kick" in str(w.message)]
    assert len(mine) == 1, [str(w.message) for w in caught]
    assert issubclass(mine[0].category, RuntimeWarning)
    text = str(mine[0].message)
    assert "the record of 2001-01-31 02:00" in text and "1/|A_z''|, 1000 s," in text and "100.000%" in text, text
    assert len(calls) == 3, len(calls)
    line = [x for x in out.splitlines() if "A_z records:" in x]
    assert line == ["  A_z records:       3 checked, min bound 1000 s at the record of 2001-01-31 "
                    "02:00 (f 0.01), largest share above it 100.000% (dt_sub 1200 s); "
                    "numerics.diffusion.az_dt_sub_max: 1000 keeps it"], out


def test_az_monitor_snapped_record(sandbox, tmp_path):
    """The monitor is handed each record with that record's own field.

    Directly: a step that starts ``1e-9`` s before the record at 3600 s
    (``alpha`` within ``1e-12`` of 1 in the bracket ``(0, 1)``) reads the
    upper record itself (``_build_vel_payload`` gives ``vel_b``), and
    ``_az_records`` names it record 1, not the bracket's lower record 0.
    In a run (``dt = 3600/11`` s, twelve steps): every pair the monitor sees
    holds the field of the record it names.

    Mutant: the snapped branch of ``_az_records`` dropped (the pair
    ``(file_idx, vel)``) -> red (record 0 with record 1's field)."""
    from kelp import tracking
    from kelp.core.config import load_config
    from kelp.numerics.az_substeps import AzRecordMonitor
    from kelp.readers import _open_run_dataset, get_reader
    from tests._module_column import Sinker
    _register(Sinker)
    mesh_p, data = _monitor_case(tmp_path / "data", n_time=3, curved=1)
    import xarray as xr
    av = xr.load_dataset(data)["Av"].values
    cfg = _monitor_run(tmp_path / "run", mesh_p, data, n_steps=12, dt=3600.0 / 11)

    config = load_config(str(cfg))
    reader = get_reader("fesom2")
    mesh = reader.load_mesh(config.mesh)
    ds = _open_run_dataset(reader, mesh, config)
    times, _fdt = tracking.extract_time_info(ds)
    bracket = tracking._resolve_time_bracket(float(times[1]) - 1.0e-9, times, ds.sizes["time"],
                                             "stop", direction=1, cycle=None)
    assert bracket[:2] == (0, 1)
    vel, _vel_next, _dt_next, file_idx = tracking._build_vel_payload(
        bracket, tracking._VelCache(), reader, ds, mesh, config.mode,
        diffusion=config.numerics.diffusion)
    assert file_idx == 0
    records = tracking._az_records(vel, bracket, file_idx)
    assert [i for i, _p in records] == [1]
    np.testing.assert_array_equal(np.asarray(records[0][1].az), av[1])

    pairs = []
    visit = AzRecordMonitor.visit

    def spy(self, records):
        pairs.append([(int(i), np.array(p.az)) for i, p in records])
        return visit(self, records)

    sandbox.setattr(AzRecordMonitor, "visit", spy)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cr.run(cfg)
    assert len(pairs) == 12
    for step in pairs:
        for i, a in step:
            np.testing.assert_array_equal(a, av[i])


# ---------------------------------------------------------------------------
# 10. the background read-ahead and the threads change no bit
# ---------------------------------------------------------------------------

def test_prefetch_and_threads(sandbox, tmp_path):
    """A ``sinker`` run with the constant kick and ``echo_column``: with
    ``numerics.prefetch_background: 1`` the trajectory and the restart equal
    the run with 0 bit for bit, and with one Numba thread the run with
    four."""
    import numba
    from tests._module_column import ColumnEcho, Sinker
    _register(Sinker, ColumnEcho)
    mesh, data = cr.zlevel_case(tmp_path / "data")
    kick = {"enabled": True, "az_enabled": True, "az_const": 1.0e-3, "seed": 9}
    mods = {"sinker": {"w": 2.0e-4}, "echo_column": {"seed_column": None}}
    out = {}
    for name, prefetch, threads in (("p0", 0, 4), ("p1", 1, 4), ("t1", 0, 1)):
        cfg = cr.config(tmp_path / name, mesh, data, diffusion=kick, modules=mods,
                        numerics={"prefetch_background": prefetch})
        before = numba.get_num_threads()
        numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
        try:
            out[name] = cr.run(cfg)
        finally:
            numba.set_num_threads(before)
    want_t = cr.traj_arrays(out["p0"]["traj"])
    want_r = cr.restart_arrays(out["p0"]["restart"])
    for name in ("p1", "t1"):
        cr.assert_same(cr.traj_arrays(out[name]["traj"]), want_t, name)
        cr.assert_same(cr.restart_arrays(out[name]["restart"]), want_r, name)


# ---------------------------------------------------------------------------
# 12. the preflight refusals from the configured entries
# ---------------------------------------------------------------------------

def _no_const_class():
    """``sinker`` under another name whose preflight gives no run constant (its
    init kernel reads ``const.w``)."""
    from kelp.api import Preflight
    from tests._module_column import Sinker

    class NoConst(Sinker):
        name = "noconst"
        module_id = 47

        def preflight(self, context):
            return Preflight()

    return NoConst


_REFUSALS = [
    ("az_dt_sub_max_0", {"diffusion": {"az_dt_sub_max": 0.0}}, "az_dt_sub_max"),
    ("az_dt_sub_max_inf", {"diffusion": {"az_dt_sub_max": float("inf")}}, "az_dt_sub_max"),
    ("az_guard_f_1.5", {"diffusion": {"az_guard_f": 1.5}}, "az_guard_f"),
    ("az_guard_f_nan", {"diffusion": {"az_guard_f": float("nan")}}, "az_guard_f"),
    ("missing_const", {"modules": {"noconst": {}}}, "const.w is not a run constant"),
    ("seed_column", {"modules": {"sinker": {"seed_column": 7}}}, "no column 7"),
]


@pytest.mark.parametrize("name, change, message", _REFUSALS, ids=[r[0] for r in _REFUSALS])
def test_preflight_refusals_from_the_configured_entry(name, change, message, sandbox, tmp_path,
                                                      capsys):
    """Each preflight refusal of a run whose column step is active (the two
    sub-step keys out of range, ``.inf`` and ``nan`` included; a
    ``const.<name>`` the module does not give; a seed column the seed file
    lacks) is a ``ValueError`` of ``run_tracking`` before any output (no
    trajectory store, no ``kelp_generated/``) and, through ``kelp info``,
    one line ``error: <message>`` with one ``modules`` prefix, exit code 1 and no
    traceback.  (An ``A_z`` field on a sigma mesh cannot reach a configured
    run with a test module: the ``fesomc_sigma`` capability row refuses the
    module first.)

    Mutant: the ``try`` around the module block of ``kelp info`` dropped ->
    red (a traceback, no exit code 1)."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    from tests._module_column import Sinker
    _register(Sinker, _no_const_class())
    mesh, data = cr.zlevel_case(tmp_path / "data")
    modules = change.get("modules", {"sinker": {}})
    diffusion = change.get("diffusion")
    cfg = cr.config(tmp_path / "run", mesh, data, modules=modules, diffusion=diffusion)
    with pytest.raises(ValueError, match=message.replace(".", r"\.")):
        run_tracking(load_config(str(cfg)))
    run = tmp_path / "run"
    assert sorted(p.name for p in run.iterdir()) == ["config.yaml", "seeds.dat"], list(run.iterdir())
    rc, out, err = _info(cfg, capsys)
    assert rc == 1, (out, err)
    assert err.startswith("error: modules") and message in err, err
    assert "Traceback" not in err
    assert not (run / "kelp_generated").exists()


# ---------------------------------------------------------------------------
# 14. no driver is written before the run starts
# ---------------------------------------------------------------------------

def _folder_state(folder: Path):
    return {p.name: p.stat().st_mtime_ns for p in sorted(folder.iterdir())} if folder.exists() \
        else None


def test_no_driver_written_before_the_run_starts(sandbox, tmp_path):
    """A ``sinker`` run refused after its preflight by
    ``_refuse_beaching_inputs`` (``beaching.use_eta`` on a store without a
    sea-surface height) creates no ``kelp_generated/``; the normal run
    writes its two drivers there; a completed run launched again with
    ``--resume`` that reaches ``_resume_prepare`` (its ``"done"`` return)
    leaves every file of the folder untouched (names and times).

    Mutants: the build inside ``preflight_modules`` -> red (the refused run
    creates the folder); the build before ``_resume_prepare`` -> red (the
    ``.used`` stamps move)."""
    import os
    import xarray as xr
    from kelp import resume as kresume
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    from tests._module_column import Sinker
    _register(Sinker)
    mesh, data = cr.zlevel_case(tmp_path / "data")
    dry = tmp_path / "data" / "no_ssh.nc"
    xr.load_dataset(data).drop_vars("ssh").to_netcdf(dry)
    refused = cr.config(tmp_path / "refused", mesh, dry, modules={"sinker": {}},
                        mode={"var_eta": None},
                        numerics={"beaching": {"enabled": True, "criteria": ["depth"],
                                               "depth_min": 0.3, "use_eta": True}})
    with pytest.raises(ValueError, match="beaching.use_eta=true requires"):
        run_tracking(load_config(str(refused)))
    assert not (tmp_path / "refused" / "kelp_generated").exists()

    cfg = cr.config(tmp_path / "run", mesh, data, modules={"sinker": {}}, n_steps=3)
    cr.run(cfg)
    folder = tmp_path / "run" / "kelp_generated"
    drivers = sorted(p.name for p in folder.glob("kelp_gen_drv_*.py"))
    assert len(drivers) == 2, sorted(p.name for p in folder.iterdir())
    for p in folder.iterdir():
        if p.is_file():
            os.utime(p, ns=(10**18, 10**18))
    before = _folder_state(folder)
    # the early complete-run check misses (its record made different), so the
    # launch reaches _resume_prepare, which finds the run complete
    record = kresume.run_record

    def other_quick(config, mesh, *args, **kw):
        text = record(config, mesh, *args, **kw)
        return text if mesh is not None else text.replace('"run"', '"run_"', 1)

    sandbox.setattr(kresume, "run_record", other_quick)
    from kelp.cli.main import main
    assert main(["run", str(cfg), "--resume"]) == 0
    assert _folder_state(folder) == before


# ---------------------------------------------------------------------------
# the module attributes never take a name the core writes
# ---------------------------------------------------------------------------

def _attribute_module(name, module_id, attrs):
    """A module without kernels or properties whose ``attributes`` returns ``attrs``."""
    from kelp.api import BackwardPolicy, Resources

    class Attr:
        version = "1.0"

        @classmethod
        def parse_config(cls, raw):
            return cls()

        def canonical_config(self):
            return {}

        def properties(self):
            return ()

        def required_fields(self):
            return ()

        def resources(self):
            return Resources()

        def backward_policy(self):
            return BackwardPolicy.ALLOW

        def rng_streams(self):
            return {}

        def kernels(self):
            return ()

        def attributes(self, preflight, run):
            return dict(attrs)

    Attr.name = name
    Attr.module_id = module_id
    Attr.__name__ = f"Attr_{name}"
    return Attr


@pytest.mark.parametrize("case", ["core", "other_module", "restart"])
def test_module_attribute_never_overwrites(case, sandbox, tmp_path, capsys):
    """A module attribute named like a global attribute the core writes (a
    module ``time`` writing ``time_dir``; a module ``restart`` writing a
    ``restart_*`` name), or like one another module writes (``aa`` and
    ``aa_bb`` both writing ``aa_bb_x``), is refused before any output by
    ``run_tracking`` and by ``kelp info``, naming the attribute and the
    module.

    Mutant: the check dropped -> red: the run goes on, and with ``time``
    the store's core ``time_dir`` reads the module's 9.0."""
    from kelp.core.config import load_config
    from kelp.engine.preflight import CORE_ATTRIBUTES
    from kelp.tracking import run_tracking
    if case == "core":
        _register(_attribute_module("time", 48, {"time_dir": 9.0}))
        modules, attr, who = {"time": {}}, "time_dir", "modules.time"
        assert "time_dir" in CORE_ATTRIBUTES
    elif case == "restart":
        _register(_attribute_module("restart", 48, {"restart_valid": 1}))
        modules, attr, who = {"restart": {}}, "restart_valid", "modules.restart"
    else:
        _register(_attribute_module("aa", 48, {"aa_bb_x": 1.0}),
                  _attribute_module("aa_bb", 49, {"aa_bb_x": 2.0}))
        modules, attr, who = {"aa": {}, "aa_bb": {}}, "aa_bb_x", "modules.aa_bb"
    mesh, data = cr.zlevel_case(tmp_path / "data")
    cfg = cr.config(tmp_path / "run", mesh, data, modules=modules, n_steps=2)
    with pytest.raises(ValueError, match=rf"{who}: attribute '{attr}'"):
        run_tracking(load_config(str(cfg)))
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["config.yaml", "seeds.dat"]
    rc, _out, err = _info(cfg, capsys)
    assert rc == 1 and f"{who}: attribute '{attr}'" in err, err


def test_core_attributes_complete():
    """:data:`CORE_ATTRIBUTES` holds every global attribute name the run and the
    writer set as a literal: the keys of ``meta`` in ``run_tracking``, the names
    of ``set_global_attr`` in ``tracking.py``, and the names the two writer backends set on
    the store (``restart_*`` and ``aux_stream_*`` names are refused by their prefix,
    ``engine.preflight.RESERVED_ATTRIBUTE_PREFIXES``)."""
    import ast
    import kelp
    from kelp.engine.preflight import CORE_ATTRIBUTES, RESERVED_ATTRIBUTE_PREFIXES
    src = Path(kelp.__file__).resolve().parent
    found = set()
    tree = ast.parse((src / "tracking.py").read_text())
    run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_run_tracking")
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "set_global_attr" and node.args
                and isinstance(node.args[0], ast.Constant)):
            found.add(node.args[0].value)
    for node in ast.walk(run):
        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                and node.value.id == "meta" and isinstance(node.slice, ast.Constant)
                and isinstance(node.ctx, ast.Store)):
            found.add(node.slice.value)
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "meta"
                and isinstance(node.value, ast.Dict)):
            found.update(k.value for k in node.value.keys if isinstance(k, ast.Constant))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("update",) and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "meta" and node.args
                and isinstance(node.args[0], ast.Dict)):
            found.update(k.value for k in node.args[0].keys if isinstance(k, ast.Constant))
    wtree = ast.parse((src / "writers.py").read_text())
    for node in ast.walk(wtree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "setncattr" and node.args
                and isinstance(node.args[0], ast.Constant)):
            found.add(node.args[0].value)
        if (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store)
                and isinstance(node.value, ast.Attribute) and node.value.attr == "attrs"
                and isinstance(node.slice, ast.Constant)):
            found.add(node.slice.value)
    found.update(("statistics_trajectories", "n_particles_run", "time_stamp", "time_window",
                  "time_offset", "time_averaging"))
    assert {"velocity_add_modules", "backward_frozen_modules"} <= found
    missing = sorted(n for n in found if n not in CORE_ATTRIBUTES
                     and not n.startswith(RESERVED_ATTRIBUTE_PREFIXES) and n not in ("comment",))
    assert not missing, missing
    assert len(found) > 40


# ---------------------------------------------------------------------------
# a step shorter than dt: the column step takes the step's own length
# ---------------------------------------------------------------------------

#: rk2 with time interpolation, 11 steps a record: the 11th step ends 7.2e-4 s
#: short of dt on the record at 3600 s (inside the snapshot band 3.3e-3 s)
_SHORT_DT = 3600.0 / 11 * (1.0 + 2.0e-7)


def test_short_step_hand_over_and_settling(sandbox, tmp_path):
    """A run whose step on the record is shorter than ``dt`` (rk2, time
    interpolation, ``dt = 3600/11 · (1 + 2e-7)`` s, twelve steps: the
    eleventh ends on the record at 3600 s, ``7.2e-4`` s short).  The
    hand-over of the constant ``A_z`` kick (``outcomes``) equals the run
    without modules bit for bit; with ``sinker`` (``w`` 1e-3 m/s, no kick)
    every column step moves each particle by exactly ``w · step_len``, the
    short step included.

    Mutant: the column step's ``dt_sub`` from ``dt`` in place of the step's
    length -> red (the kick and the settling of the short step)."""
    from kelp.engine import column
    from tests._module_column import Sinker
    from tests._module_probe import Outcomes
    _register(Outcomes, Sinker)
    mesh, data = cr.zlevel_case(tmp_path / "data")
    kick = {"enabled": True, "az_enabled": True, "az_const": 2.0e-3, "seed": 5}
    out = {}
    for name, modules in (("plain", None), ("module", {"outcomes": {"bottom": "to_settled"}})):
        cfg = cr.config(tmp_path / name, mesh, data, integrator="rk2", diffusion=kick,
                        modules=modules, n_steps=12, numerics={"dt": _SHORT_DT},
                        mode={"track_failure_reason": True})
        out[name] = cr.run(cfg)
    cr.assert_same(cr.traj_arrays(out["module"]["traj"]), cr.traj_arrays(out["plain"]["traj"]),
                   "trajectory", names=cr.TRAJ_NAMES)
    cr.assert_same(cr.restart_arrays(out["module"]["restart"]),
                   cr.restart_arrays(out["plain"]["restart"]), "restart",
                   names=cr.RESTART_NAMES)

    calls = []
    step = column.ColumnStep.step

    def spy(self, state_pre, state, **kw):
        new, proposal = step(self, state_pre, state, **kw)
        calls.append((kw["step_len"], np.array(state.z), np.array(new.z),
                      np.array(state.status)))
        return new, proposal

    sandbox.setattr(column.ColumnStep, "step", spy)
    w = 1.0e-3
    cfg = cr.config(tmp_path / "sinker", mesh, data, integrator="rk2",
                    modules={"sinker": {"w": w}}, n_steps=12, numerics={"dt": _SHORT_DT})
    cr.run(cfg)
    assert len(calls) == 12
    lengths = [c[0] for c in calls]
    assert sum(abs(x - _SHORT_DT) > 1.0e-4 for x in lengths) == 1, lengths
    for step_len, z_in, z_out, status in calls:
        alive = status == 1
        assert alive.sum() == len(cr.SEEDS)
        assert z_out[alive].tobytes() == (z_in[alive] + (w * 1.0) * (step_len / 1)).tobytes()


# ---------------------------------------------------------------------------
# a zero A_z source: the kick is off
# ---------------------------------------------------------------------------

def test_zero_az_const_is_no_kick(sandbox, tmp_path):
    """A run with ``sinker`` (a vertical velocity term) and
    ``diffusion: {az_enabled: true, az_const: 0.0}`` without ``var_az``
    equals the same run with ``az_enabled: false`` bit for bit: the kick is
    off, so no depth goes through the fold.  Inside the column the fold of a
    zero kick changes no bit, and the advection keeps every depth within the
    column; what it changes is the sign of a zero: seeds on the sea surface
    at ``-0.0`` stay there for several steps (the ``w`` of the data is zero
    at the surface), and the term of ``w = -0.0`` keeps them at ``-0.0``.

    Mutant: the zero source not short-circuited in ``ColumnStep._kick`` (the
    kick runs with ``A_z = 0``) -> red (the fold gives those particles
    ``+0.0``)."""
    from tests._module_column import Sinker
    _register(Sinker)
    mesh, data = cr.zlevel_case(tmp_path / "data")
    seeds = list(cr.SEEDS) + [(lon, lat, -0.0) for lon in (4.55, 4.85, 5.15)
                              for lat in (4.6, 5.0, 5.4)]
    out = {}
    for name, az_enabled in (("zero", True), ("off", False)):
        diffusion = {"enabled": True, "az_enabled": az_enabled, "az_const": 0.0, "seed": 5}
        cfg = cr.config(tmp_path / name, mesh, data, seeds=seeds, integrator="euler",
                        diffusion=diffusion, modules={"sinker": {"w": -0.0}}, n_steps=6,
                        mode={"track_failure_reason": True})
        out[name] = cr.run(cfg)
    z = cr.traj_arrays(out["off"]["traj"])["z"]
    assert np.count_nonzero(np.signbit(z[:, 1:]) & (z[:, 1:] == 0.0)) > 0
    cr.assert_same(cr.traj_arrays(out["zero"]["traj"]), cr.traj_arrays(out["off"]["traj"]),
                   "trajectory", names=cr.TRAJ_NAMES)
    cr.assert_same(cr.restart_arrays(out["zero"]["restart"]),
                   cr.restart_arrays(out["off"]["restart"]), "restart",
                   names=cr.RESTART_NAMES)


# ---------------------------------------------------------------------------
# 13. each realization's preflight at its own start; a cycle start
# ---------------------------------------------------------------------------

def _clock_sinker():
    """``sinker`` whose speed comes from the preflight context: ``w = 1e-3 (1 +
    t_first / 3600 s)``, written as the attribute ``clock_sinker_w``."""
    from kelp.api import Preflight
    from tests._module_column import Sinker

    def preflight(self, context):
        return Preflight(constants={"w": 0.001 + 0.001 * (context.t_first / 3600)})

    def attributes(self, preflight, run):
        return {"clock_sinker_w": preflight.constants["w"]}

    return type("ClockSinker", (Sinker,), {"name": "clock_sinker", "module_id": 72,
                                           "preflight": preflight, "attributes": attributes})


def _module_block(text):
    """The preflight lines of a run log or of ``kelp info`` (no driver folder)."""
    keys = ("Column step:", "Attributes:", "A_z curvature:", "Realization ", "warning: ")
    return [x for x in text.splitlines() if x.startswith("  ") and any(k in x for k in keys)]


def _spy_realizations(sandbox):
    """The ``modules`` each ``run_single_realization`` call of ``run_tracking`` gets."""
    import kelp.tracking as tr
    got = []
    real = tr.run_single_realization

    def spy(*args, **kwargs):
        got.append(kwargs.get("modules"))
        return real(*args, **kwargs)

    sandbox.setattr(tr, "run_single_realization", spy)
    return got


def test_realizations_preflighted_at_their_own_start(sandbox, tmp_path, capsys):
    """``time.num_runs: 2`` with ``run_interval: 1`` and a module whose speed
    comes from ``context.t_first``: realization 1 starts on record 1, so it
    equals a single run started there bit for bit (``lon``, ``lat``, ``z``,
    ``status``) and carries that run's attribute ``clock_sinker_w = 0.002``;
    realization 0 keeps ``0.001``.  Each ``run_single_realization`` call gets
    its own plan, both plans with one pair of driver names (one driver file
    is written).  The run log prints realization 0's lines and then
    realization 1's, prefixed ``Realization 1:``; ``kelp info`` prints the
    same lines.

    Mutant: realization 0's plan reused for every realization (``modules``
    and the attributes of ``module_plans[0]``) -> red (``z`` of realization 1
    differs from the single run, its attribute is 0.001)."""
    import warnings

    from kelp.cli.main import main
    _register(_clock_sinker())
    mesh, data = cr.zlevel_case(tmp_path / "data", n_time=4)
    base = dict(seeds=cr.SEEDS[:3], n_steps=2, modules={"clock_sinker": {}})
    multi = cr.config(tmp_path / "multi", mesh, data, **base,
                      time_={"num_runs": 2, "run_interval": 1})
    single = cr.config(tmp_path / "single", mesh, data, **base, start=1)
    plans = _spy_realizations(sandbox)
    capsys.readouterr()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(["run", str(multi)]) == 0
        run_lines = _module_block(capsys.readouterr().out)
        assert main(["run", str(single)]) == 0
    single_lines = _module_block(capsys.readouterr().out)
    names = ("lon", "lat", "z", "status")
    r0 = cr.traj_arrays(tmp_path / "multi" / "out_r0.nc")
    r1 = cr.traj_arrays(tmp_path / "multi" / "out_r1.nc")
    one = cr.traj_arrays(tmp_path / "single" / "out.nc")
    cr.assert_same(r1, one, "realization 1", names=names)
    assert not np.array_equal(r0["z"], r1["z"])
    assert _attrs(tmp_path / "multi" / "out_r0.nc")["clock_sinker_w"] == 0.001
    assert _attrs(tmp_path / "multi" / "out_r1.nc")["clock_sinker_w"] == 0.002
    assert _attrs(tmp_path / "single" / "out.nc")["clock_sinker_w"] == 0.002
    # one plan per realization, the drivers of both the same, one file written
    assert len(plans) == 3 and plans[0] is not plans[1], plans
    assert [p.plan.constants["clock_sinker"]["w"] for p in plans] == [0.001, 0.002, 0.002]
    assert ({(p.plan.init[1], p.plan.column[1]) for p in plans[:2]}
            == {(plans[0].plan.init[1], plans[0].plan.column[1])})
    assert len(list((tmp_path / "multi" / "kelp_generated").glob("kelp_gen_drv_*.py"))) == 2
    # the lines: realization 0's, then realization 1's prefixed
    want0 = [x for x in single_lines if "Attributes:" not in x]
    assert run_lines[:len(want0)] == want0, run_lines
    assert "clock_sinker_w = 0.001" in run_lines[len(want0)], run_lines
    assert run_lines[len(want0) + 1:] == [
        "  Realization 1: " + x.lstrip() for x in single_lines], run_lines
    rc, out, err = _info(multi, capsys)
    assert rc == 0, err
    assert _module_block(out) == run_lines, (_module_block(out), run_lines)


def test_later_realization_refusal_writes_nothing(sandbox, tmp_path, capsys):
    """``time.num_runs: 2`` with ``run_interval: 1`` and a module whose
    preflight refuses a start after the first record: realization 0 passes,
    realization 1 is refused before any output (no store, no driver folder),
    and ``kelp info`` refuses the same configuration with the run's message.

    Mutant: only realization 0 preflighted (realization 0's plan reused) ->
    red (the run writes ``out_r0.nc`` and ``out_r1.nc``; ``kelp info``
    exits 0)."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    base = _clock_sinker()

    def preflight(self, context):
        if context.t_first > 0:
            raise ValueError(f"a start at t_first {context.t_first:g} s; valid: the first record")
        return base.preflight(self, context)

    _register(type("FirstOnly", (base,), {"preflight": preflight}))
    mesh, data = cr.zlevel_case(tmp_path / "data", n_time=4)
    cfg = cr.config(tmp_path / "multi", mesh, data, seeds=cr.SEEDS[:3], n_steps=2,
                    modules={"clock_sinker": {}}, time_={"num_runs": 2, "run_interval": 1})
    message = "modules.clock_sinker: a start at t_first 3600 s; valid: the first record"
    with pytest.raises(ValueError, match="a start at t_first 3600 s"):
        run_tracking(load_config(str(cfg)))
    assert sorted(p.name for p in (tmp_path / "multi").iterdir()) == ["config.yaml", "seeds.dat"], \
        list((tmp_path / "multi").iterdir())
    rc, out, err = _info(cfg, capsys)
    assert rc == 1, (out, err)
    assert err.startswith("error: modules") and message in err, err


def test_realizations_with_one_start(sandbox, tmp_path, capsys):
    """``time.num_runs: 2`` with ``run_interval: 0`` (one start): one
    preflight, the run log's module lines and ``kelp info``'s equal those of
    the single run (no ``Realization`` line), and both stores equal the
    single run's store: every array bit for bit and every global attribute
    but the realization-dependent ones (none here: no diffusion, no
    beaching).

    Mutant: the preflight of a shared start not reused (one preflight per
    realization) -> red (two ``preflight_modules`` calls; with a warning, it
    would be issued twice)."""
    import warnings

    from kelp.cli.main import main
    from kelp.engine import preflight as pf
    _register(_clock_sinker())
    mesh, data = cr.zlevel_case(tmp_path / "data", n_time=4)
    base = dict(seeds=cr.SEEDS[:3], n_steps=2, modules={"clock_sinker": {}}, start=1)
    multi = cr.config(tmp_path / "multi", mesh, data, **base, time_={"num_runs": 2})
    single = cr.config(tmp_path / "single", mesh, data, **base)
    calls = []
    real = pf.preflight_modules

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    sandbox.setattr(pf, "preflight_modules", counting)
    capsys.readouterr()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(["run", str(multi)]) == 0
        multi_lines = _module_block(capsys.readouterr().out)
        assert len(calls) == 1, calls
        assert main(["run", str(single)]) == 0
    single_lines = _module_block(capsys.readouterr().out)
    assert multi_lines == single_lines and single_lines, (multi_lines, single_lines)
    one = cr.traj_arrays(tmp_path / "single" / "out.nc")
    one_attrs = _attrs(tmp_path / "single" / "out.nc")
    for r in ("out_r0.nc", "out_r1.nc"):
        cr.assert_same(cr.traj_arrays(tmp_path / "multi" / r), one, r)
        got = _attrs(tmp_path / "multi" / r)
        assert {k: v for k, v in got.items() if k != "history"} == {
            k: v for k, v in one_attrs.items() if k != "history"}, r
    rc, out, err = _info(multi, capsys)
    assert rc == 0, err
    assert _module_block(out) == single_lines


def _cycle_case(tmp_path):
    """Four hourly records; ``Av`` 0.01 m^2/s everywhere but level 1 of
    record 0 (0.05): only record 0 is curved."""
    import netCDF4 as nc
    mesh, data = cr.zlevel_case(tmp_path / "data", with_av=True, n_time=4)
    with nc.Dataset(data, "r+") as ds:
        ds.variables["Av"][:] = 0.01
        ds.variables["Av"][0, 1, :] = 0.05
    return mesh, data


def test_cycle_start_preflights_the_wrapped_record(sandbox, tmp_path, capsys):
    """A discrete Euler run with ``on_exhausted: cycle`` on four records,
    ``var_az: Av`` (curved at record 0 only) and ``sinker``: started at
    index 4 it reads record 0 first, so its curvature line and the attribute
    ``column_az_curvature_timescale_s`` equal those of the run started at
    index 0, in the run and in ``kelp info`` (whose lines hold the warnings the run
    issues); ``t_first`` (the module
    ``clocked``) is the unwrapped run time: 0 s at index 0, 14400 s (one
    period of four hours) at index 4.

    Mutant: the start index clipped into the axis in ``preflight_clock``
    (the clamp restored) -> red (index 4 checks record 3: no curvature line,
    no attribute)."""
    import warnings

    from kelp.cli.main import main
    from tests._module_column import Sinker
    _register(Sinker, _clock_module())
    mesh, data = _cycle_case(tmp_path)
    out = {}
    for i in (0, 4):
        cfg = cr.config(tmp_path / f"cycle{i}", mesh, data, start=i, n_steps=1,
                        integrator="euler", temporal_interp=False,
                        time_={"on_exhausted": "cycle"},
                        modules={"sinker": {}, "clocked": {}}, numerics={"dt": 3600.0},
                        diffusion={"enabled": True, "az_enabled": True, "var_az": "Av"})
        rc, info_out, err = _info(cfg, capsys)
        assert rc == 0, err
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert main(["run", str(cfg)]) == 0
        run_lines = _module_block(capsys.readouterr().out)
        info_lines = [x for x in _module_block(info_out) if not x.startswith("  warning: ")]
        assert info_lines == run_lines, (info_lines, run_lines)
        attrs = _attrs(cfg.parent / "out.nc")
        out[i] = (run_lines, attrs.get("column_az_curvature_timescale_s"),
                  attrs["clocked_t_first"])
    curvature = [x for x in out[0][0] if "A_z curvature:" in x]
    assert curvature and [x for x in out[4][0] if "A_z curvature:" in x] == curvature, out
    assert out[0][1] is not None and out[4][1] == out[0][1], out
    assert (out[0][2], out[4][2]) == (0.0, 14400.0), out
