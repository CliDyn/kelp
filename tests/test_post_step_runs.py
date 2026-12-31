"""The ``post_step`` hook of physics modules inside a configured run.

After the step function, the vertical column step, the periodic fold and the
beaching hook, and before the status resolver, a run whose modules have a
``post_step`` kernel calls the generated ``post_step`` driver once per step
for every particle the resolver does not ignore (its status after the
beaching hook is not ``OUTSIDE``, ``EXPIRED``, ``RETIRED`` or
``NOT_RELEASED``).  Each kernel returns a status proposal ``(status, reason,
z)`` that joins the column step's proposal in the resolver.  The kernel sees
the step-start status and reason (after release and expiry), the post-hook
ones, and the bounds of the end-of-step column at the folded position.

These tests use the test modules of ``tests/_module_post.py`` on synthetic
z-level cases with uniform node velocities (a 5 x 5 node grid around (5, 5),
interfaces 0, 5, 10, 20, 40 m, beds per node) and the FESOM-C sigma file of
``tests/test_buoyancy_runs.py``.  ``reenter`` rises 6 m in one step of 600 s
(``rise = -1e-2`` m/s), becomes ``SURFACED`` with the reason ``SURFACE_HIT``
at the sea surface, and returns ``ALIVE`` in the next step at its re-entry
depth.

Only synthetic data written into ``tmp_path``; the generated drivers go into
each run's folder (``KELP_GENERATED_DIR`` is unset).  Each test names in its
docstring the mutant of the source that turns it red.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from kelp.core.particles import ParticleStatus as S
from kelp.engine import registry
from tests import _column_mesh as cm
from tests import _column_runs as cr

ALIVE, SURFACED, BEACHED, EXPIRED = int(S.ALIVE), int(S.SURFACED), int(S.BEACHED), int(S.EXPIRED)
#: the interfaces of the cases, m
LEVELS = (0.0, 5.0, 10.0, 20.0, 40.0)
DT = 600.0
#: the re-entry depth of ``reenter``, m
DEPTH = 2.5


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with the two test modules only, restored after the test; no
    ``KELP_GENERATED_DIR`` (the drivers go beside the run)."""
    from tests._module_post import PostOnly, Reenter
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    registry.register_module(Reenter)
    registry.register_module(PostOnly)
    return monkeypatch


def _case(workdir: Path, *, depth=None, u: float = 0.0, n_time: int = 4):
    """``(mesh path, data path)`` of a z-level case in ``workdir``: the grid of
    ``tests/_column_mesh.column_mesh`` with :data:`LEVELS`, the bed ``depth(lon, lat)`` per
    node (default 40 m), ``unod = u`` everywhere, ``vnod = w = ssh = 0``."""
    from types import SimpleNamespace

    import xarray as xr

    from kelp.readers import get_reader
    from tests._fesom2_synth import write_meshdiag
    from tests._gen_golden_stores import _cf_time
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    levels = np.asarray(LEVELS, dtype=np.float64)
    mesh = cm.column_mesh(levels)
    if depth is not None:
        mesh.depth[:] = depth(np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat))
    mesh_path = write_meshdiag(
        workdir / "fesom.mesh.diag.nc", "ugrid",
        geometry=(np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat),
                  np.asarray(mesh.elem_nodes) + 1),
        zbar=-levels, zbar_n_bottom=-np.asarray(mesh.depth, dtype=np.float64))
    k, n = levels.size, mesh.n_nodes
    ds = xr.Dataset({
        "unod": (("time", "nz1", "nod2"), np.full((n_time, k - 1, n), float(u))),
        "vnod": (("time", "nz1", "nod2"), np.zeros((n_time, k - 1, n))),
        "w": (("time", "nz", "nod2"), np.zeros((n_time, k, n))),
        "ssh": (("time", "nod2"), np.zeros((n_time, n))),
    }).assign_coords(time=_cf_time(n_time))
    data_path = workdir / "data.nc"
    ds.to_netcdf(data_path)
    loaded = get_reader("fesom2").load_mesh(SimpleNamespace(type="fesom2", meshpath=str(mesh_path)))
    np.testing.assert_array_equal(loaded.depth, mesh.depth)
    return mesh_path, data_path


def _config(workdir: Path, mesh, data, seeds, *, n_steps: int, modules, numerics=None,
            time_=None, output: str = "out.nc") -> Path:
    return cm.column_config(workdir, mesh, data, seeds, dt=DT, n_steps=n_steps, modules=modules,
                            numerics=numerics, time_=time_, output=output)


def _reenter(**settings) -> dict:
    return {"reenter": {"depth": DEPTH, "owner_reason": 3, "rise": -1.0e-2, **settings}}


def _run(cfg: Path) -> None:
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(load_config(str(cfg)))


def _records(path: Path) -> dict:
    """The records ``(particle, record)`` of a trajectory store: record ``n`` is the state at
    the end of step ``n``."""
    import xarray as xr
    with xr.open_dataset(str(path), decode_times=False) as ds:
        out = {k: np.asarray(ds[k].values) for k in ("lon", "z", "status") if k in ds}
        for k in ("failure_reason", "vel_u", "vel_v", "vel_w"):
            out[k] = np.asarray(ds[k].values) if k in ds else None
        out["attrs"] = dict(ds.attrs)
    return out


def _plan(sandbox, tmp_path, modules, *, diffusion=None):
    """The preflighted modules of a 3-D z-level run (the plan's drivers serve any mesh)."""
    from tests.test_column_step_runs import _sigma_plan
    return _sigma_plan(sandbox, tmp_path, DT, modules=modules, diffusion=diffusion)


# ---------------------------------------------------------------------------
# 1-2. the cycle: surfaced in one step, ALIVE again in the next
# ---------------------------------------------------------------------------

def test_surface_and_reenter_cycle(sandbox, tmp_path):
    """Three particles at 1, 2 and 30 m, ``depth = 2.5``, ``owner_reason = 3``,
    8 steps: the two shallow ones are ``SURFACED`` at z 0 with the reason
    ``SURFACE_HIT`` at the end of every even step and ``ALIVE`` at 2.5 m with
    the reason 0 at the end of every odd step (a particle stays ``SURFACED``
    for at least the rest of the step it surfaced in: the hook reads the
    step-start status); the deep one rises 6 m per step, surfaces, and then
    follows the same cycle.  ``vel_u`` and ``vel_v`` are finite in both kinds
    of switch record, ``vel_w`` is NaN in both.

    Mutants: the hook's step-start status taken from the resolved state
    (the hook after the resolver) -> red (the surfacing step re-enters at
    once: record 0 ALIVE); the proposal's ``z_override`` dropped -> red (z 0
    in the ALIVE record)."""
    mesh, data = _case(tmp_path / "data")
    cfg = _config(tmp_path / "run", mesh, data, cm.seed_rows([1.0, 2.0, 30.0]), n_steps=8,
                  modules=_reenter())
    _run(cfg)
    t = _records(tmp_path / "run" / "out.nc")
    st, z, reason = t["status"], t["z"], t["failure_reason"]
    assert reason is not None
    for i in (0, 1):
        for n in range(8):
            if n % 2 == 0:
                assert (st[i, n], z[i, n], reason[i, n]) == (SURFACED, 0.0, 3), (i, n, st[i], z[i])
            else:
                assert (st[i, n], z[i, n], reason[i, n]) == (ALIVE, DEPTH, 0), (i, n, st[i], z[i])
    surfaced = np.flatnonzero(st[2] == SURFACED)
    assert surfaced.size >= 1 and surfaced[0] >= 3, st[2]
    first = surfaced[0]
    assert np.all(st[2, :first] == ALIVE) and np.all(np.diff(z[2, :first + 1]) <= 0), z[2]
    assert (st[2, first + 1], z[2, first + 1], reason[2, first + 1]) == (ALIVE, DEPTH, 0), st[2]
    # the switch records: ALIVE -> SURFACED (n even) and SURFACED -> ALIVE (n odd)
    for n in (2, 3):
        assert np.isfinite(t["vel_u"][0, n]) and np.isfinite(t["vel_v"][0, n]), n
        assert np.isnan(t["vel_w"][0, n]), n


def test_owner_reason_is_read_from_the_step_start(sandbox, tmp_path):
    """``owner_reason = 0``: a ``SURFACED`` particle carries the reason
    ``SURFACE_HIT`` (3), so no particle is re-entered; each stays ``SURFACED``
    with the reason 3 at z 0 from the step it surfaced in to the end.

    Mutant: the hook's step-start reason a zero array (the reason at the step
    start not captured) -> red (re-entered)."""
    mesh, data = _case(tmp_path / "data")
    cfg = _config(tmp_path / "run", mesh, data, cm.seed_rows([1.0, 2.0, 10.0]), n_steps=6,
                  modules=_reenter(owner_reason=0))
    _run(cfg)
    t = _records(tmp_path / "run" / "out.nc")
    for i in range(3):
        first = int(np.flatnonzero(t["status"][i] == SURFACED)[0])
        assert np.all(t["status"][i, first:] == SURFACED), t["status"][i]
        assert np.all(t["z"][i, first:] == 0.0) and np.all(t["failure_reason"][i, first:] == 3)
    assert t["status"][2, 0] == ALIVE


# ---------------------------------------------------------------------------
# 3-4. the bounds of the end-of-step column
# ---------------------------------------------------------------------------

def _west_shallow(lon, lat):
    """2 m under the nodes at lon <= 4.5, 40 m elsewhere."""
    return np.where(lon <= 4.5, 2.0, 40.0)


def test_bounds_at_the_end_of_step_column(sandbox, tmp_path):
    """No flow; a particle at 1 m next to a node with a 2 m bed and one next
    to a 40 m node, ``depth = 2.5``: both surface in step 0; the first
    re-enters at 2.0 m (the depth clipped to its column's bed), the second at
    2.5 m.

    Mutant: ``z_bot`` from the last interface (``mesh.z_levels[-1]``) in
    place of the bed of the particle's element -> red (2.5 beside the
    shallow node)."""
    mesh, data = _case(tmp_path / "data", depth=_west_shallow)
    seeds = [(4.52, 4.98, 1.0), (5.48, 4.98, 1.0)]
    cfg = _config(tmp_path / "run", mesh, data, seeds, n_steps=2, modules=_reenter())
    _run(cfg)
    t = _records(tmp_path / "run" / "out.nc")
    assert list(t["status"][:, 0]) == [SURFACED, SURFACED], t["status"]
    assert list(t["status"][:, 1]) == [ALIVE, ALIVE], t["status"]
    assert list(t["z"][:, 1]) == [np.nextafter(2.0, 0.0), DEPTH], t["z"]


#: the periodic window of test 4 (the mesh spans 4..6 degrees)
_WINDOW = [4.5, 5.5]


def test_periodic_fold_uses_the_fresh_anchor(sandbox, tmp_path):
    """A uniform eastward flow of 0.1 m/s and the periodic window
    ``[4.5, 5.5]``: a particle released at 1 m just west of the east edge
    (40 m bed) surfaces in step 0 and, ``SURFACED``, crosses the edge in
    step 1; the fold puts it by the west edge, over the 2 m bed, and it
    re-enters there at 2.0 m (the folded side's clip), not at 2.5 m.

    Mutant: the hook given the state before the fold (its position and
    nearest node) -> red (2.5 m)."""
    mesh, data = _case(tmp_path / "data", depth=_west_shallow, u=0.1)
    cfg = _config(tmp_path / "run", mesh, data, [(5.4992, 4.98, 1.0)], n_steps=2,
                  modules=_reenter(), numerics={"periodic_lon": _WINDOW})
    _run(cfg)
    t = _records(tmp_path / "run" / "out.nc")
    assert t["status"][0, 0] == SURFACED and 5.49 < t["lon"][0, 0] < _WINDOW[1], t["lon"]
    assert t["status"][0, 1] == ALIVE and _WINDOW[0] <= t["lon"][0, 1] < 4.51, t["lon"]
    assert t["z"][0, 1] == np.nextafter(2.0, 0.0), t["z"]


def test_sigma_bounds(sandbox, tmp_path):
    """A direct call of ``PostStep.step`` (the ``sigma_other`` capability row
    refuses the test modules in a run on a sigma mesh): over a 20 m FESOM-C
    column whose surface goes from 1.5 m to -1.0 m in the step, a
    ``SURFACED`` particle with ``depth = 30`` re-enters at the bed of the
    end-of-step column, ``max(max(H, Dmin) - z0b_min, 0)`` with ``H = 20 +
    eta_end``, the depth ``ColumnStep`` gives an ALIVE particle sinking onto
    its bed in the same step.

    Mutant: the start surface in place of the end surface -> red (the bed of
    the 21.5 m column)."""
    from kelp.core.config import load_config
    from kelp.core.particles import make_state
    from kelp.engine.column import PostStep, make_post_step, make_steps
    from kelp.readers import _open_run_dataset, get_reader
    from kelp.tracking import find_nearest_nodes
    from tests.test_buoyancy_runs import _sigma_config, _sigma_file
    from tests._module_column import Sinker
    registry.register_module(Sinker)
    data = _sigma_file(tmp_path / "fesomc.nc", [1.5, -1.0, -1.0])
    cfg = load_config(str(_sigma_config(tmp_path / "sig", data, [(5.0, 0.0, 1.0)], dt=DT,
                                        n_steps=1, modules=None)))
    reader = get_reader("fesomc")
    mesh = reader.load_mesh(cfg.mesh)
    ds = _open_run_dataset(reader, mesh, cfg)
    vel = reader.read_velocities(ds, 0, mesh, cfg.mode)
    vel_next = reader.read_velocities(ds, 1, mesh, cfg.mode)
    lon, lat = np.array([4.9, 5.1]), np.array([0.1, -0.1])
    nn = find_nearest_nodes(mesh, lon, lat)

    plan = _plan(sandbox, tmp_path / "p", _reenter(depth=30.0))
    post = make_post_step(plan, mesh, cfg.numerics, tmp_path / "gen")
    assert isinstance(post, PostStep)
    state = make_state(lon, lat, np.zeros(2)).replace(
        status=np.full(2, SURFACED, dtype=np.int32), failure_reason=np.full(2, 3, dtype=np.int8),
        nearest_node=nn)
    kw = dict(vel=vel, vel_next=vel_next, dt_to_next=DT, recon=None, step_len=DT,
              sigma_eta_start=None, sigma_eta_end=None)
    (proposal,), writes = post.step(state, state.status, state.failure_reason, t_n=0.0, g=0,
                                    time_dir=1.0, real_id=0, particle_offset=0, **kw)
    assert writes == {}
    bed = max(max(20.0 - 1.0, float(cfg.numerics.Dmin)) - float(cfg.numerics.z0b_min), 0.0)
    np.testing.assert_array_equal(proposal.status, [ALIVE, ALIVE])
    np.testing.assert_allclose(proposal.z_override, [bed, bed], rtol=0, atol=1e-12)

    sink = _plan(sandbox, tmp_path / "s", {"sinker": {"w": 1.0}})
    _init, column = make_steps(sink, mesh, cfg.numerics, tmp_path / "gen",
                               seed_columns=None)
    from kelp.core.properties import build_extras
    alive = make_state(lon, lat, np.full(2, 5.0)).replace(
        nearest_node=nn, extras=build_extras(sink.properties, 2, given={}, resumed=False))
    alive = alive.with_extras(w_col=np.full(2, 1.0))
    moved, _p = column.step(alive, alive, diff_args=None, t_n=0.0, g=0, time_dir=1.0, real_id=0,
                            particle_offset=0, **kw)
    np.testing.assert_array_equal(proposal.z_override, moved.z)


# ---------------------------------------------------------------------------
# 6. the resolver's ranking
# ---------------------------------------------------------------------------

def test_resolver_ranking_expired(sandbox, tmp_path):
    """``time.max_age_days`` of one step: a particle that surfaced in step 0
    expires at the start of step 1, the step its re-entrainment would fire
    in; its record of step 1 is ``EXPIRED`` at z 0, never ALIVE."""
    mesh, data = _case(tmp_path / "data")
    cfg = _config(tmp_path / "run", mesh, data, cm.seed_rows([1.0]), n_steps=3,
                  modules=_reenter(), time_={"max_age_days": DT / 86400.0})
    _run(cfg)
    t = _records(tmp_path / "run" / "out.nc")
    assert t["status"][0, 0] == SURFACED and t["status"][0, 1] == EXPIRED, t["status"]
    assert t["z"][0, 1] == 0.0, t["z"]
    assert not np.any(t["status"][0] == ALIVE)


def _east_strip(lon, lat):
    """1 m under the nodes at lon 6 (the east edge), 40 m elsewhere."""
    return np.where(lon >= 6.0, 1.0, 40.0)


def test_resolver_ranking_beached(sandbox, tmp_path):
    """Stranding by depth (``depth_min`` 2 m) and a uniform eastward flow of
    0.1 m/s: a particle released at 1 m over the 40 m bed surfaces in step 0
    and, ``SURFACED``, drifts in step 1 to the node with a 1 m bed, where the
    beaching hook strands it (``BEACHED``, reason 0).  The hook proposes
    ``ALIVE`` (the particle was ``SURFACED`` with ``SURFACE_HIT`` at the step
    start), and the resolver keeps ``BEACHED``: the particle entered it in
    this step, so the lower-ranked proposal is dropped.

    Mutant: the resolver given the post-hook status as the step-start status
    -> red (the ALIVE proposal wins: ALIVE at 1.0 m)."""
    mesh, data = _case(tmp_path / "data", depth=_east_strip, u=0.1)
    beach = {"enabled": True, "criteria": ["depth"], "depth_min": 2.0, "use_eta": False,
             "resuspension": "never"}
    cfg = _config(tmp_path / "run", mesh, data, [(5.7492, 4.98, 1.0)], n_steps=3,
                  modules=_reenter(), numerics={"beaching": beach})
    _run(cfg)
    t = _records(tmp_path / "run" / "out.nc")
    assert t["status"][0, 0] == SURFACED, t["status"]
    assert list(t["status"][0, 1:]) == [BEACHED, BEACHED], t["status"]
    assert t["failure_reason"][0, 1] == 0 and t["z"][0, 1] == 0.0, (t["failure_reason"], t["z"])


def test_resolver_ranking_direct(sandbox, tmp_path):
    """A direct call of ``PostStep.step`` and ``resolve_state`` on a post-hook
    state of three particles, all ``SURFACED`` with ``SURFACE_HIT`` at the
    step start: still ``SURFACED`` (re-entered: ALIVE at 2.5 m), ``OUTSIDE``
    (the proposal has the status 0: the mask is the post-hook status) and
    ``BEACHED`` in this step (the proposal fires, the resolver keeps
    ``BEACHED`` and its reason).

    Mutant: the mask formed from the step-start status -> red (a proposal
    for the ``OUTSIDE`` particle)."""
    from kelp.core.particles import make_state
    from kelp.engine.column import make_post_step
    from kelp.engine.status import resolve_state
    from kelp.tracking import find_nearest_nodes
    mesh = cm.column_mesh(LEVELS)
    plan = _plan(sandbox, tmp_path / "p", _reenter())
    post = make_post_step(plan, mesh, plan_numerics(tmp_path), tmp_path / "gen")
    lon, lat = np.array([4.9, 5.1, 5.2]), np.array([4.9, 5.1, 4.8])
    status0 = np.full(3, SURFACED, dtype=np.int32)
    reason0 = np.full(3, 3, dtype=np.int8)
    state = make_state(lon, lat, np.zeros(3)).replace(
        status=np.array([SURFACED, int(S.OUTSIDE), BEACHED], dtype=np.int32),
        failure_reason=np.array([3, 2, 0], dtype=np.int8),
        nearest_node=find_nearest_nodes(mesh, lon, lat))
    (proposal,), writes = post.step(state, status0, reason0, vel=None, vel_next=None,
                                    dt_to_next=None, recon=None, step_len=DT,
                                    sigma_eta_start=None, sigma_eta_end=None, t_n=0.0, g=1,
                                    time_dir=1.0, real_id=0, particle_offset=0)
    assert writes == {}
    np.testing.assert_array_equal(proposal.status, [ALIVE, 0, ALIVE])
    assert proposal.z_override[0] == DEPTH and np.isnan(proposal.z_override[1])
    got = resolve_state(state, status0, (proposal,))
    np.testing.assert_array_equal(got.status, [ALIVE, int(S.OUTSIDE), BEACHED])
    np.testing.assert_array_equal(got.failure_reason, [0, 2, 0])
    np.testing.assert_array_equal(got.z, [DEPTH, 0.0, 0.0])


def plan_numerics(tmp_path):
    """The ``numerics`` of a 3-D z-level config of the case (dt 600 s)."""
    from kelp.core.config import load_config
    mesh, data = _case(tmp_path / "numerics_case")
    return load_config(str(_config(tmp_path / "numerics_case", mesh, data, cm.seed_rows([1.0]),
                                   n_steps=1, modules=None))).numerics


# ---------------------------------------------------------------------------
# 7. the hook attaches only with a post_step kernel
# ---------------------------------------------------------------------------

def _driver_files(folder: Path):
    return sorted(p.name for p in folder.glob("*.py")) if folder.exists() else []


def test_conditional_attachment(sandbox, tmp_path, capsys):
    """Without a ``post_step`` kernel (``sinker``, buoyancy without
    ``reentrain``): the plan has no ``post`` driver, ``make_post_step`` gives
    None, ``kelp_generated/`` holds exactly the init and column drivers of
    the plan, and ``kelp info`` prints one driver-folder line.  With
    ``reenter`` (no init kernel): the column and the post-step driver files
    and the folder line.

    Mutant: ``preflight_modules`` rendering the ``post`` driver for every run
    -> red (``plan.post`` not None for ``sinker``)."""
    from kelp.core.config import load_config
    from kelp.engine.column import make_post_step
    from kelp.engine.preflight import ColumnPlan
    from tests._module_column import Sinker
    from tests.test_column_step_runs import _info
    registry.register_module(Sinker)
    assert ColumnPlan.__dataclass_fields__["post"].default is None
    mesh, data = _case(tmp_path / "data")
    cases = {
        "sinker": ({"sinker": {"w": 1.0e-4}}, 2),
        "buoyancy": ({"buoyancy": {"w_sink": {"source": "constant", "value": 1.0e-4},
                                   "surface_outcome": "to_surfaced",
                                   "bed_outcome": "to_settled"}}, 2),
        "reenter": (_reenter(), 2),
    }
    for name, (modules, n_files) in cases.items():
        cfg = _config(tmp_path / name, mesh, data, cm.seed_rows([5.0, 10.0]), n_steps=2,
                      modules=modules)
        plan = _plan(sandbox, tmp_path / f"plan_{name}", modules)
        names = [d[1] for d in (plan.plan.init, plan.plan.column, plan.plan.post)
                 if d is not None]
        if name == "reenter":
            assert plan.plan.post is not None
            assert make_post_step(plan, cm.column_mesh(LEVELS), load_config(str(cfg)).numerics,
                                  tmp_path / "gen") is not None
        else:
            assert plan.plan.post is None, name
            assert make_post_step(plan, cm.column_mesh(LEVELS), load_config(str(cfg)).numerics,
                                  tmp_path / "gen") is None
        rc, out, err = _info(cfg, capsys)
        assert rc == 0, err
        folder = tmp_path / name / "kelp_generated"
        assert out.count(f"Driver folder:     {folder}") == 1, out
        _run(cfg)
        files = _driver_files(folder)
        assert len(files) == n_files == len(names), (name, files)
        assert files == sorted(f"kelp_gen_drv_{fp}.py" for fp in names), (name, files)


# ---------------------------------------------------------------------------
# 8. a run cut by --stop-every equals the uncut run
# ---------------------------------------------------------------------------

def test_stop_every_equals_the_uncut_run(sandbox, tmp_path):
    """``reenter`` with the kernel whose re-entry depth adds ``1e-3·g`` m, 10
    particles at 1-10 m, 12 steps: the run cut by ``kelp run --resume
    --stop-every 5`` equals the uncut run byte for byte (trajectory store and
    restart); a particle is ``SURFACED`` at the end of step 5, the cut, and
    re-entered in step 6.  A completed run started again with ``--resume``
    writes no driver file.

    Mutant: the hook's ``g`` from the per-call step counter in place of the
    global step -> red (the second leg's re-entry depths differ)."""
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    from tests import _resume_helpers as rh
    mesh, data = _case(tmp_path / "data")
    seeds = cm.seed_rows([float(d) for d in range(1, 11)])
    modules = _reenter(kernel="reenter_g")
    whole = cr.run(_config(tmp_path / "whole", mesh, data, seeds, n_steps=12, modules=modules))
    cfg = _config(tmp_path / "legs", mesh, data, seeds, n_steps=12, modules=modules)
    rcs = []
    for _ in range(5):
        rcs.append(main(["run", str(cfg), "--resume", "--stop-every", "5"]))
        if rcs[-1] != EXIT_BUDGET:
            break
    assert rcs == [EXIT_BUDGET, EXIT_BUDGET, 0], rcs
    t = cr.traj_arrays(whole["traj"])
    cut = (t["status"][:, 5] == SURFACED) & (t["status"][:, 6] == ALIVE)
    assert cut.any(), t["status"]
    np.testing.assert_array_equal(t["z"][cut, 6], DEPTH + 1.0e-3 * 6)
    legs = rh._discover_outputs(tmp_path / "legs")
    rh.assert_stores_bitwise(legs[0], whole["traj"], skip_attrs=("kelp_run_record",),
                             label="stop-every.trajectory")
    cr.assert_same(cr.restart_arrays(legs[2]), cr.restart_arrays(whole["restart"]),
                   "stop-every.restart")
    # a completed run: --resume does no work and writes no driver
    import shutil
    shutil.rmtree(tmp_path / "legs" / "kelp_generated")
    assert main(["run", str(cfg), "--resume", "--stop-every", "5"]) == 0
    assert not (tmp_path / "legs" / "kelp_generated").exists()


# ---------------------------------------------------------------------------
# 9-10. refusals
# ---------------------------------------------------------------------------

def test_unpreflighted_modules_refused(sandbox, tmp_path):
    """``run_single_realization`` with the resolved ``post_only`` module (a
    ``post_step`` kernel, no column resource) that was not passed through
    ``preflight_modules`` is refused before any record.

    Mutant: ``post_step`` not counted by ``check_preflighted`` -> red (the
    run goes on without the hook)."""
    from tests.test_column_step_runs import _direct_inputs, _direct_run
    cfg, mesh, ds, reader, state = _direct_inputs(tmp_path / "s", {"modules": {"post_only": {}}})
    resolved = registry.resolve_config(cfg)
    assert resolved.plan is None and not registry.column_active(resolved)
    with pytest.raises(ValueError, match="modules that need a preflight: call "
                                         "kelp.engine.preflight.preflight_modules first"):
        _direct_run(cfg, mesh, ds, reader, state, resolved)


def test_proposal_outside_declared_refused(sandbox, tmp_path):
    """A kernel that proposes ``SETTLED`` / ``BOTTOM_HIT`` (7, 4), which its
    module's ``proposals()`` does not list, refuses the configured run in its
    first step; the trajectory store exists and holds no record.

    Mutant: the check of the proposed pairs dropped -> red (the run
    completes, SETTLED particles written)."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    from kelp.writers import load_trajectories
    mesh, data = _case(tmp_path / "data")
    cfg = _config(tmp_path / "run", mesh, data, cm.seed_rows([5.0, 10.0]), n_steps=2,
                  modules=_reenter(kernel="undeclared"))
    want = ("modules.reenter: kernel post_undeclared proposed (7, 4), which is not among the "
            "module's proposals(); valid: (1, 0)")
    with pytest.raises(ValueError) as info:
        run_tracking(load_config(str(cfg)))
    assert str(info.value) == want
    store = tmp_path / "run" / "out.nc"
    assert store.exists()
    assert np.asarray(load_trajectories(str(store))["lon"]).shape[1] == 0


# ---------------------------------------------------------------------------
# 11-12. a post_step-only module: kelp info and random_draws
# ---------------------------------------------------------------------------

def test_kelp_info_post_step_only(sandbox, tmp_path, capsys):
    """``kelp info`` on a 3-D config with ``post_only`` (no column resource, no
    ``preflight`` or ``attributes`` method): with the kernel of literal
    numbers it prints the driver-folder line and creates no folder; with the
    kernel that reads ``const.depth``, which no ``Preflight.constants``
    gives, it refuses with the message ``run_tracking`` gives on the same
    config.

    Mutant: ``_needs_preflight_lines`` without the ``post_step`` clause ->
    red in both (no folder line; ``kelp info`` passes where the run refuses)."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    from tests.test_column_step_runs import _info
    mesh, data = _case(tmp_path / "data")
    cfg = _config(tmp_path / "fixed", mesh, data, cm.seed_rows([5.0]), n_steps=2,
                  modules={"post_only": {"kernel": "fixed"}})
    rc, out, err = _info(cfg, capsys)
    assert rc == 0, err
    folder = tmp_path / "fixed" / "kelp_generated"
    assert f"Driver folder:     {folder}" in out, out
    assert not folder.exists()

    cfg = _config(tmp_path / "const", mesh, data, cm.seed_rows([5.0]), n_steps=2,
                  modules={"post_only": {"kernel": "const"}})
    with pytest.raises(ValueError) as info:
        run_tracking(load_config(str(cfg)))
    message = str(info.value)
    assert message.startswith("modules.post_only: kernel post_reenter: const.depth is not a run "
                              "constant of the module"), message
    rc, out, err = _info(cfg, capsys)
    assert rc != 0, out
    assert message in err + out, (err, out)


@pytest.mark.parametrize("kernel, expected", [("draw", 1), ("fixed", 0)], ids=["draws", "fixed"])
def test_random_draws_post_step_only(kernel, expected, sandbox, tmp_path):
    """``post_only`` on the case without flow, diffusion off, stranding off:
    with the drawing kernel (the stream ``entrain``) the store's
    ``random_draws`` is 1 (the shard concat then checks the offsets); with
    the kernel of literal numbers and no stream it is 0.  The drawing kernel
    moves particles to its depths (the hook runs without a column step); the
    one driver file is written beside the run.

    Mutants: ``_draws_random_numbers`` without the ``post_step`` clause -> red
    (0 with the drawing kernel); the hook built only for a run with an init
    driver or a running column step -> red (no depth moves); ``build_drivers``
    without the post-step driver -> red (the run has no driver folder, and the
    driver goes to the fallback folder)."""
    mesh, data = _case(tmp_path / "data")
    cfg = _config(tmp_path / "run", mesh, data, cm.seed_rows([5.0, 10.0]), n_steps=2,
                  modules={"post_only": {"kernel": kernel}})
    _run(cfg)
    t = _records(tmp_path / "run" / "out.nc")
    assert int(t["attrs"]["random_draws"]) == expected
    # the hook runs in a run whose only module has no column resource: the drawing kernel
    # moves particles to its depths, the kernel of literal numbers never fires
    moved = t["z"] != np.array([[5.0], [10.0]])
    assert moved.any() if kernel == "draw" else not moved.any(), t["z"]
    # the post-step driver is the run's only driver, written beside the run
    assert len(_driver_files(tmp_path / "run" / "kelp_generated")) == 1


# ---------------------------------------------------------------------------
# 13. a post_step kernel that proposes SURFACED: the velocity comments
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("output", ["out.nc", "out.zarr"])
def test_post_step_surfaced_velocity_comments(output, sandbox, tmp_path):
    """``post_only`` with the kernel that proposes ``SURFACED`` (no column
    resource, so no column step runs) in a uniform eastward flow of 0.1 m/s:
    the particles are ``SURFACED`` from step 0 on and drift with the flow, so
    ``vel_u`` and ``vel_v`` are finite in their records and their comment
    names ALIVE or SURFACED; ``vel_w`` is NaN and keeps the ALIVE text.

    Mutant: the comments chosen by the column step alone -> red (the ALIVE
    text on ``vel_u`` and ``vel_v``)."""
    import xarray as xr

    from kelp.writers import _VEL_COMMENT, _VEL_COMMENT_MOBILE
    mesh, data = _case(tmp_path / "data", u=0.1)
    cfg = _config(tmp_path / "run", mesh, data, cm.seed_rows([5.0, 10.0]), n_steps=3,
                  modules={"post_only": {"kernel": "surface"}}, output=output)
    _run(cfg)
    with xr.open_dataset(str(tmp_path / "run" / output), decode_times=False) as ds:
        status = np.asarray(ds["status"].values)
        vel_u, vel_w = np.asarray(ds["vel_u"].values), np.asarray(ds["vel_w"].values)
        comments = {k: ds[k].attrs["comment"] for k in ("vel_u", "vel_v", "vel_w")}
    assert np.all(status == SURFACED), status
    assert np.all(np.isfinite(vel_u)) and np.all(np.isnan(vel_w)), (vel_u, vel_w)
    assert comments == {"vel_u": _VEL_COMMENT_MOBILE, "vel_v": _VEL_COMMENT_MOBILE,
                        "vel_w": _VEL_COMMENT}, comments


# ---------------------------------------------------------------------------
# 14. the refused pair is named with its signed codes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kernel, pair", [("negative_reason", "(1, -1)"),
                                          ("negative_both", "(-1, -128)")])
def test_refused_negative_pair_named(kernel, pair, sandbox, tmp_path):
    """A kernel that proposes a pair with a negative code, which its module's
    ``proposals()`` does not list, refuses the configured run with that pair
    in the message, as the kernel returned it.

    Mutant: the pair packed as ``status * 256 + reason`` and unpacked with
    ``divmod`` -> red (``(0, 255)`` and ``(-2, 128)``)."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    mesh, data = _case(tmp_path / "data")
    cfg = _config(tmp_path / "run", mesh, data, cm.seed_rows([5.0, 10.0]), n_steps=2,
                  modules={"post_only": {"kernel": kernel}})
    with pytest.raises(ValueError) as info:
        run_tracking(load_config(str(cfg)))
    assert str(info.value) == (f"modules.post_only: kernel post_{kernel} proposed {pair}, which "
                               "is not among the module's proposals(); valid: (1, 0)")


# ---------------------------------------------------------------------------
# 15. the step-start reason outranks a stranding in the same step
# ---------------------------------------------------------------------------

def test_step_start_reason_retires_a_stranded_particle(sandbox, tmp_path):
    """``buoyancy`` rising to the surface (``to_surfaced``), stranding by
    depth (``depth_min`` 2 m), a uniform eastward flow of 0.1 m/s and
    ``post_only`` with the kernel that proposes ``RETIRED`` with
    ``SURFACE_HIT`` for a particle ``SURFACED`` with ``SURFACE_HIT`` at the
    step start: the particle released at 1 m over the 40 m bed surfaces in
    step 0 and, ``SURFACED``, drifts in step 1 to the node with a 1 m bed,
    where the beaching hook strands it and clears its reason.  The kernel
    reads the step-start reason ``SURFACE_HIT``, and ``RETIRED`` outranks
    ``BEACHED``: ``RETIRED`` with ``SURFACE_HIT`` from step 1 on.

    Mutant: the hook given the post-hook reason as ``reason0`` -> red
    (``BEACHED`` with the reason 0: the kernel sees the cleared reason)."""
    mesh, data = _case(tmp_path / "data", depth=_east_strip, u=0.1)
    beach = {"enabled": True, "criteria": ["depth"], "depth_min": 2.0, "use_eta": False,
             "resuspension": "never"}
    modules = {"buoyancy": {"w_sink": {"source": "constant", "value": -1.0e-2},
                            "surface_outcome": "to_surfaced", "bed_outcome": "to_settled"},
               "post_only": {"kernel": "retire"}}
    cfg = _config(tmp_path / "run", mesh, data, [(5.7492, 4.98, 1.0)], n_steps=3,
                  modules=modules, numerics={"beaching": beach})
    _run(cfg)
    t = _records(tmp_path / "run" / "out.nc")
    assert t["failure_reason"] is not None
    assert list(t["status"][0]) == [SURFACED, int(S.RETIRED), int(S.RETIRED)], t["status"]
    assert list(t["failure_reason"][0]) == [3, 3, 3], t["failure_reason"]


# ---------------------------------------------------------------------------
# 16. a SURFACED or SETTLED proposal lies at its column bound
# ---------------------------------------------------------------------------

def _bare_message(kernel: str, status: str) -> str:
    return (f"modules.post_only: kernel post_{kernel}: a post_step kernel of a module that "
            f"proposes {status} has the outputs (status, reason, z), got ('status', 'reason'); "
            "valid: the depth output z, z_top for surfaced and grounded, z_bot for other settled")


@pytest.mark.parametrize("kernel, status", [("surface_bare", "surfaced"),
                                            ("settle_bare", "settled")],
                         ids=["surfaced", "settled"])
def test_surfaced_or_settled_without_a_depth_refused(kernel, status, sandbox, tmp_path):
    """A module that proposes ``SURFACED`` (or ``SETTLED``) whose ``post_step``
    kernel has only the outputs ``(status, reason)`` is refused before any
    output, by ``run_tracking`` and by ``kelp info`` with the same message:
    without a depth the particle would stay where the step left it, below
    the surface (or above the bed), and drift there with the flow of that
    depth.

    Mutant: the check of the depth output dropped -> red (``kelp info``
    passes; the run is refused only in its first step, by the check of the
    proposed depth, after the store is opened)."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    mesh, data = _case(tmp_path / "data")
    cfg = _config(tmp_path / "run", mesh, data, cm.seed_rows([7.0]), n_steps=2,
                  modules={"post_only": {"kernel": kernel}})
    with pytest.raises(ValueError) as info:
        run_tracking(load_config(str(cfg)))
    assert str(info.value) == _bare_message(kernel, status)
    from tests._info_refusal import info_error
    assert info_error(cfg) == _bare_message(kernel, status)
    assert not (tmp_path / "run" / "out.nc").exists()


#: a particle on the bed of 40 m lies at the last number above it
ON_40 = float(np.nextafter(40.0, 0.0))


@pytest.mark.parametrize("kernel, want", [
    ("surface_deep", "proposed surfaced at the depth 1.0 m, not at the sea surface z_top = "
                     "0.0 m; valid: a surfaced proposal returns the input z_top as its depth"),
    ("settle_high", f"proposed settled at the depth {ON_40 - 1.0} m, not at the bed z_bot = {ON_40} m of the "
                    "particle; valid: a settled proposal returns the input z_bot as its depth"),
], ids=["surfaced", "settled"])
def test_surfaced_or_settled_off_its_bound_refused(kernel, want, sandbox, tmp_path):
    """A kernel that proposes ``SURFACED`` 1 m below ``z_top`` (or ``SETTLED``
    1 m above ``z_bot``, the 40 m bed) refuses the configured run in its first
    step; the trajectory store exists and holds no record.

    Mutant: the check of the depth of a fired ``SURFACED`` or ``SETTLED``
    proposal dropped -> red (the run completes with the particles at 1 m or
    39 m)."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    from kelp.writers import load_trajectories
    mesh, data = _case(tmp_path / "data")
    cfg = _config(tmp_path / "run", mesh, data, cm.seed_rows([7.0, 20.0]), n_steps=2,
                  modules={"post_only": {"kernel": kernel}})
    with pytest.raises(ValueError) as info:
        run_tracking(load_config(str(cfg)))
    assert str(info.value) == f"modules.post_only: kernel post_{kernel} {want}"
    store = tmp_path / "run" / "out.nc"
    assert store.exists()
    assert np.asarray(load_trajectories(str(store))["lon"]).shape[1] == 0


def test_surfaced_at_z_top_drifts_with_the_surface_current(sandbox, tmp_path):
    """No current in the top layer (0-5 m) and 0.25 m/s eastward below it; a
    particle released at 7 m, the kernel that proposes ``SURFACED`` at
    ``z_top`` for a particle ``ALIVE`` at the step start.  Step 0 moves the
    particle at 7 m (``vel_u`` 0.25) and ends ``SURFACED`` at z 0; in the
    steps after, it stays at z 0 and moves with the surface current: no move,
    ``vel_u`` 0.  The kernel that proposes ``SETTLED`` at ``z_bot`` leaves its
    particles on the 40 m bed.

    Mutant: the resolver drops the depth of a winning proposal -> red (the
    surfaced particle stays at 7 m and moves 0.25 m/s further east)."""
    import xarray as xr
    mesh, data = _case(tmp_path / "data")
    with xr.open_dataset(data) as f:
        shear = f.load()
    shear["unod"].values[:, 1:, :] = 0.25
    sheared = tmp_path / "data" / "shear.nc"
    shear.to_netcdf(sheared)
    cfg = _config(tmp_path / "run", mesh, sheared, cm.seed_rows([7.0]), n_steps=3,
                  modules={"post_only": {"kernel": "surface"}})
    _run(cfg)
    t = _records(tmp_path / "run" / "out.nc")
    assert list(t["status"][0]) == [SURFACED] * 3, t["status"]
    assert list(t["z"][0]) == [0.0, 0.0, 0.0], t["z"]
    assert list(t["vel_u"][0]) == [0.25, 0.0, 0.0], t["vel_u"]
    assert t["lon"][0, 0] > cm.SEED_LON
    assert t["lon"][0, 1] == t["lon"][0, 0] == t["lon"][0, 2], t["lon"]

    cfg = _config(tmp_path / "settle", mesh, sheared, cm.seed_rows([7.0, 20.0]), n_steps=2,
                  modules={"post_only": {"kernel": "settle"}})
    _run(cfg)
    t = _records(tmp_path / "settle" / "out.nc")
    assert (t["status"] == int(S.SETTLED)).all(), t["status"]
    assert (t["z"] == np.nextafter(40.0, 0.0)).all(), t["z"]
