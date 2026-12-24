"""The core rules two-state sea ice needs outside its own module: a ``SURFACED`` proposal in a
2-D run, the coastal set of the beaching criteria without frozen-in particles, ownership of
buoyancy's re-entrainment, the capability rows of ``sea_ice/two_state``, the pair rule
``masked_primary_lock``, the refusal of the horizontal-velocity statistics in a run with a
velocity lock, the ``failures`` transition ``beached_to_surfaced`` and the scope of a
``velocity_lock`` writer.

Each test names in its docstring the change of the source (or the mutant) that turns it red.
"""
from __future__ import annotations

import dataclasses
import io
import math
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from kelp.api import KernelSpec
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason as R
from kelp.engine import capabilities, registry, resources
from kelp.engine.capabilities import RunFacts, check_capabilities, verdict
from tests import _gen_golden_stores as gs
from tests import _physics_two_state as phys
from tests import _surface_drift_synth as sd
from tests._module_masked import Masked
from tests._module_post2d import make_post2d
from tests._module_probe import make_module

#: the module ids of this file's test modules (no other test module uses them)
FREEZER_ID, LOCKER_ID, ICE_MOD_ID, MASK_LOCK_ID = 110, 111, 112, 113


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with no runtime module; restored after the test."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    return monkeypatch


@pytest.fixture
def no_last_refusal(sandbox):
    """Resolution without its last check, the refusal of the stream evaluator forms (it stays
    until the core evaluates them); every earlier check runs."""
    sandbox.setattr(registry, "_refuse_stream_evaluators", lambda *a, **k: None, raising=False)
    return sandbox


def _facts(vertical="2d", mesh="fesom2", integrator="rk4", diffusion="off", **kw):
    return RunFacts(backend="numba", mesh=mesh, vertical=vertical, integrator=integrator,
                    diffusion=diffusion, composition=None, time_dir=1.0, **kw)


#: the facts a masked primary field accepts (pure-ice mode)
_PURE = dict(uv_interp="barycentric", elem_search="local", pchip=False, sigma_layer=None,
             healpix_geometry="dual", on_exhausted="stop", var_uv_set=True,
             clock_declared=True, wet_mask_vars_set=False)


def _ice_masked():
    from tests.test_update_state_contract import _ICE_MASKED
    return dataclasses.replace(_ICE_MASKED, stream="ice")


def _locker(name="locker", module_id=LOCKER_ID, fields=None):
    """A module whose one kernel is a ``velocity_lock`` kernel of kind ``state`` (output
    ``alpha``) beside a ``masked_uv`` requirement on the stream ``ice``."""
    return make_module(name, module_id, writes=("velocity.lock",),
                       fields=(_ice_masked(),) if fields is None else fields,
                       kernels=(KernelSpec("velocity_lock", phys.lock_none, ("time_dir",),
                                           ("alpha",), vel_lock_kind="state"),))


ICE_STREAM = ("ice", "fesom2", ("u", "v", "a_ice"))


# ---------------------------------------------------------------------------
# 1. a SURFACED proposal in a 2-D run
# ---------------------------------------------------------------------------

_DEPTH_TEXT = ("modules.freezer: kernel post_freeze: a post_step kernel of a module that proposes "
               "surfaced has the outputs (status, reason, z), got ('status', 'reason'); valid: "
               "the depth output z, z_top for surfaced and grounded, z_bot for other settled")


def _freezer():
    return make_post2d(name="freezer", module_id=FREEZER_ID, inputs=("status0",),
                       outputs=("status", "reason"),
                       proposals=((int(S.SURFACED), int(R.FROZEN_IN)),),
                       function=phys.post_freeze)


def test_2d_surfaced_proposal(sandbox, tmp_path):
    """A 2-D module proposing ``(SURFACED, FROZEN_IN)`` without a depth output resolves and
    runs: the particle is ``SURFACED`` with the reason 11 from the end of its first step on,
    drifts with the flow at z 0, and the post-hook check refuses nothing; the same module in a
    3-D run is still refused for the missing depth output.

    Red on the old source: the 2-D resolution refused with the depth-output message.
    Mutant: the 2-D depth bound kept in ``PostStep._check`` -> red (the run refuses the
    proposal in its first step: "proposed surfaced without a depth")."""
    registry.register_module(_freezer())
    got = registry.resolve_modules({"freezer": {}}, _facts("2d"))
    assert got.modules[0].name == "freezer"
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"freezer": {}}, _facts("z_level"))
    assert str(exc.value) == _DEPTH_TEXT

    mesh = sd.fesom2_mesh(tmp_path, lon0=-2.0, lat0=-2.0, nx=9, ny=9, step=0.5)
    flow = sd.fesom2_flow(tmp_path / "flow.nc", mesh, sd.hourly(6), 0.1, 0.0)
    cfg = sd.config(tmp_path / "run", mesh, flow, modules={"freezer": {}}, streams=None,
                    integrator="rk4", dt=3600.0, n_steps=4, seeds=[(0.0, 0.0), (0.5, 0.5)])
    t = sd.traj(sd.run(cfg)["traj"])
    status, reason = t["status"], t["failure_reason"]
    assert status.shape == (2, 4), status.shape            # record n: the end of step n
    assert (status == int(S.SURFACED)).all(), status
    assert (reason == int(R.FROZEN_IN)).all(), reason
    if "z" in t:
        assert np.all(t["z"] == 0.0), t["z"]
    assert np.all(np.diff(t["lon"], axis=1) > 0.0), t["lon"]     # drifts with u = 0.1 m/s


# ---------------------------------------------------------------------------
# 2. the coastal set of the beaching criteria
# ---------------------------------------------------------------------------

def test_coastal_beaching_skips_frozen_in():
    """At one place (a dry node in a rim element) the ``depth``, ``coastal_element`` and
    ``stochastic`` (p = 1) criteria each beach a ``SURFACED/SURFACE_HIT`` particle and an
    ``ALIVE`` one, not a ``SURFACED/FROZEN_IN`` one, which keeps its status and reason; at
    p = 1/2 every other particle's decision is that of the same particle with no frozen-in
    neighbour (the draw is keyed by the particle's index).  The ``on_failure`` remap still
    strands a frozen-in particle that fails its step (``SURFACED`` before, ``OUTSIDE`` after)
    as ``BEACHED`` with the reason 0, and ``evaluate_beaching`` itself leaves it out of
    ``to_beach``.

    Red on the old source: the frozen-in particle is beached by every criterion.
    Mutant: the exclusion dropped from ``evaluate_beaching`` -> red."""
    from tests.test_live_statuses import DT, _hook, _state, _statuses, _vel
    mesh = gs._mesh(depth=0.1)
    kinds = [S.SURFACED, S.SURFACED, S.ALIVE]
    reasons = [R.SURFACE_HIT, R.FROZEN_IN, 0]
    st = _state(mesh, [0.2] * 3, [0.2] * 3, kinds, reasons=reasons)
    for crit, kw in ((["depth"], {}), (["coastal_element"], {}),
                     (["stochastic"], {"t_beach": 1.0})):
        out = _hook(st, st.status, mesh, _vel(mesh), crit, **kw)
        assert _statuses(out) == [S.BEACHED, S.SURFACED, S.BEACHED], crit
        assert out.failure_reason.tolist() == [0, int(R.FROZEN_IN), 0], crit
    from kelp.numerics.beaching import coastal_set
    np.testing.assert_array_equal(coastal_set(st.status, st.failure_reason), [True, False, True])
    np.testing.assert_array_equal(coastal_set(st.status, None), [True, True, True])

    n = 64
    lon, lat = np.full(n, 2.0), np.full(n, 2.1)
    zone = gs._mesh(depth=0.5)                                     # inside the 0.6 m zone
    half = DT / math.log(2.0)
    kw = dict(t_beach=half, step_i=3, pid_offset=5)
    plain = _state(zone, lon, lat, [S.SURFACED] * n, reasons=[R.SURFACE_HIT] * n)
    ref = _hook(plain, plain.status, zone, _vel(zone), ["stochastic"], **kw).status == S.BEACHED
    assert 0 < int(ref.sum()) < n
    mixed_r = [R.FROZEN_IN if i % 3 == 0 else R.SURFACE_HIT for i in range(n)]
    mixed = _state(zone, lon, lat, [S.SURFACED] * n, reasons=mixed_r)
    got = _hook(mixed, mixed.status, zone, _vel(zone), ["stochastic"], **kw).status == S.BEACHED
    frozen = np.arange(n) % 3 == 0
    assert not got[frozen].any()
    np.testing.assert_array_equal(got[~frozen], ref[~frozen])

    failed = _state(mesh, [2.0, 2.0], [2.1, 2.1], [S.OUTSIDE, S.OUTSIDE],
                    reasons=[R.OUT_OF_BOUNDS] * 2)
    prev = np.array([S.SURFACED, S.ALIVE], dtype=np.int32)
    out = _hook(failed, prev, mesh, _vel(mesh), ["on_failure"])
    assert _statuses(out) == [S.BEACHED, S.BEACHED]
    assert out.failure_reason.tolist() == [0, 0]


# ---------------------------------------------------------------------------
# 3. buoyancy's re-entrainment owns SURFACE_HIT only
# ---------------------------------------------------------------------------

def test_reentrainment_owns_surface_hit():
    """With a draw that always fires (``tau`` far below ``dt``), buoyancy's re-entrainment
    kernel proposes ``ALIVE`` for a particle ``SURFACED`` with ``SURFACE_HIT`` at the step
    start and for no ``SURFACED`` particle with another reason (``FROZEN_IN``, ``LANDFAST``,
    none) nor for an ``ALIVE`` one.

    Mutant: re-entrainment by exclusion (every ``SURFACED`` particle but ``FROZEN_IN``) ->
    red (``LANDFAST`` and reason 0 re-enter)."""
    from kelp.modules.buoyancy import reentrain
    rows = [(6, int(R.SURFACE_HIT), 1), (6, int(R.FROZEN_IN), 0), (6, int(R.LANDFAST), 0),
            (6, 0, 0), (1, int(R.SURFACE_HIT), 0), (1, 0, 0)]
    for status0, reason0, want in rows:
        status, reason, z = reentrain(status0, reason0, 0.0, 40.0, 3600.0, 1.0e-3, 2.0, 3.0,
                                      7, 0, 5, 2, 32)
        assert (int(status), int(reason)) == (want, 0), (status0, reason0)
        assert 2.0 <= float(z) <= 3.0


# ---------------------------------------------------------------------------
# 4. the capability rows
# ---------------------------------------------------------------------------

_OTHER = ("two-state ice runs on fesom2, on healpix or on meshes with velocities on the cell sides "
          "(z-levels in 3-D) in this version")


def test_rows():
    """``sea_ice/two_state`` is allowed on fesom2 and healpix for 2-D and z-level runs with
    Euler, RK2 and RK4 and every diffusion scheme, and so with velocities on the cell sides
    (another row in 3-D); fesomc, the NEMO T-points and fesom14 are refused by
    ``sea_ice_two_state_other`` (rk45 and a sigma run by their earlier rows);
    ``sea_ice/pure`` gets the pure-ice rows exactly as before, and the module
    name ``sea_ice`` itself no sea-ice row.  The rows sit before the pure-ice rows, after
    ``rk45``; ``check_capabilities`` matches the capability name.

    Red on the old source: no two-state row (``default`` answers)."""
    for mesh in ("fesom2", "healpix"):
        for vertical in ("2d", "z_level"):
            for integ in ("euler", "rk2", "rk4"):
                for diff in ("off", "uniform", "em", "m1"):
                    row = verdict(_facts(vertical, mesh, integ, diff), "sea_ice/two_state")
                    assert (row.row_id, row.allowed) == (f"sea_ice_two_state_{mesh}", True)
                    pure = verdict(_facts(vertical, mesh, integ, diff), "sea_ice/pure")
                    if vertical == "2d" and diff == "off":
                        assert (pure.row_id, pure.allowed) == (f"sea_ice_{mesh}", True)
                    else:
                        assert (pure.row_id, pure.allowed) == ("sea_ice_other", False)
                    assert verdict(_facts(vertical, mesh, integ, diff), "sea_ice").row_id \
                        == "default"
    for mesh, vertical in (("fesomc", "2d"), ("nemo", "2d"), ("fesom14", "2d"),
                           ("fesom14", "z_level"), ("nemo", "z_level")):
        row = verdict(_facts(vertical, mesh), "sea_ice/two_state")
        assert (row.row_id, row.allowed, row.reason) == ("sea_ice_two_state_other", False,
                                                        _OTHER), (mesh, vertical)
    for facts, row_id in ((_facts(integrator="rk45"), "rk45"),
                          (_facts("sigma", "fesomc"), "fesomc_sigma")):
        assert verdict(facts, "sea_ice/two_state").row_id == row_id
    for vertical, row_id in (("2d", "sea_ice_two_state_side"), ("z_level", "side_3d_sea_ice")):
        row = verdict(_facts(vertical, "side"), "sea_ice/two_state")
        assert (row.row_id, row.allowed) == (row_id, True)
    ids = [r.row_id for r in capabilities.ROWS]
    assert ids.index("rk45") < ids.index("sea_ice_two_state_fesom2") \
        < ids.index("sea_ice_two_state_healpix") < ids.index("sea_ice_two_state_other") \
        < ids.index("sea_ice_fesom2")
    with pytest.raises(ValueError) as exc:
        check_capabilities(_facts(mesh="fesom14"), ["sea_ice"],
                           capability_names={"sea_ice": "sea_ice/two_state"})
    assert str(exc.value) == (f"modules: module 'sea_ice' is not supported with "
                              f"{_facts(mesh='fesom14').describe()}: row "
                              f"'sea_ice_two_state_other': {_OTHER}")


def test_sea_ice_module_matches_pure_rows():
    """The built-in ``sea_ice`` module (pure-ice mode) is matched as ``sea_ice/pure``: a 3-D
    run and a run with diffusion are still refused by ``sea_ice_other``, a 2-D one allowed by
    ``sea_ice_fesom2``.

    Mutant: ``SeaIce.capability_name`` dropped -> red (``default`` answers)."""
    raw = {"sea_ice": {"conc_var": "a_ice"}}
    for facts in (_facts("z_level", **_PURE), _facts(diffusion="uniform", **_PURE)):
        with pytest.raises(ValueError) as exc:
            registry.resolve_modules(raw, facts)
        assert "row 'sea_ice_other'" in str(exc.value), str(exc.value)
    got = registry.resolve_modules(raw, _facts(**_PURE))
    assert got.modules[0].capability.row_id == "sea_ice_fesom2"


# ---------------------------------------------------------------------------
# 5. the pair rule masked_primary_lock
# ---------------------------------------------------------------------------

_LOCK_RULE = ("modules: rule 'masked_primary_lock': the module holding the masked primary field "
              "(masked) and module 'locker' writes velocity.lock: a velocity lock would replace a "
              "masked ice velocity, a combination this version does not define")
_ADD_RULE = ("modules: rule 'masked_primary_add': the module holding the masked primary field "
             "(masked) and module 'windage' writes velocity.add: velocity terms would be added "
             "to a masked ice velocity, a combination this version does not define")
_ATMOS = ("atmos", "cf_latlon", ("u10", "v10"))


def test_masked_primary_lock(sandbox):
    """A lock module next to pure ice (a ``masked_uv`` requirement on the primary in another
    module) is refused by ``masked_primary_lock``; one module holding the masked primary and
    a lock kernel is refused with the lock's sentence (not the velocity-term one); pure ice
    plus windage stays refused by ``masked_primary_add`` with the velocity-term text.

    Red on the old source: the lock module next to pure ice resolves, and the one-module case
    gets the velocity-term reason.  Mutant: ``masked_primary_add`` dropped -> red (pure ice plus windage)."""
    registry.register_module(Masked)
    registry.register_module(_locker(fields=()))
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"masked": {}, "locker": {}}, _facts(**_PURE))
    assert str(exc.value) == _LOCK_RULE
    assert [r.rule_id for r in resources.PAIR_RULES][-1] == "masked_primary_lock"

    lock = KernelSpec("velocity_lock", phys.lock_none, ("time_dir",), ("alpha",),
                      vel_lock_kind="state")
    both = type("MaskLock", (Masked,), {
        "name": "mask_lock", "module_id": MASK_LOCK_ID,
        "resources": lambda self: resources_writes("status.proposal", "velocity.lock"),
        "kernels": lambda self: Masked.kernels(self) + (lock,)})
    registry.register_module(both)
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"mask_lock": {}}, _facts(**_PURE))
    assert str(exc.value) == ("modules.mask_lock: a velocity lock would replace a masked ice "
                              "velocity, a combination this version does not define")

    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"masked": {}, "windage": {"stream": "atmos",
                                                           "wind_factor": 0.03}},
                                 _facts(aux_streams=(_ATMOS,), **_PURE))
    assert str(exc.value) == _ADD_RULE


def resources_writes(*names):
    from kelp.api import Resources
    return Resources(writes=tuple(names))


def test_stream_ice_with_windage_resolves(no_last_refusal):
    """A ``masked_uv`` requirement on a stream (two-state ice) next to windage resolves: the
    pair rules match a masked PRIMARY field only.

    Mutant: the pair rules given the module of any ``masked_uv`` requirement as the masked
    one (keyed on the evaluator) -> red (``masked_primary_add`` refuses)."""
    registry.register_module(make_module("ice_mod", ICE_MOD_ID, fields=(_ice_masked(),)))
    got = registry.resolve_modules(
        {"ice_mod": {}, "windage": {"stream": "atmos", "wind_factor": 0.03}},
        _facts(aux_streams=(_ATMOS, ICE_STREAM)))
    assert got.primary_mask is None and got.ice_source.kind == "stream"
    assert got.velocity_writers == ("windage",)


# ---------------------------------------------------------------------------
# 6. the horizontal-velocity statistics with a lock
# ---------------------------------------------------------------------------

_GRID = {"g": {"lonlat": {"lon": [-3, 3, 0.5], "lat": [-2, 2, 0.5]}}}
_SECTION = {"grids": _GRID,
            "items": [{"name": "s", "type": "sums", "by": ["cell"], "grid": "g",
                       "quantities": ["age", "u"]}],
            "references": {"r": {"grid": "g", "file": "ref.nc", "u": "u", "v": "v"}}}
_LOCK_TEXT = ("statistics.items[0].quantities: the run locks particles to the ice velocity, so u "
              "would report another velocity than the run's (modules: locker); remove u and v "
              "here; 1 more use: statistics.references.r")
_ADD_TEXT = ("statistics.items[0].quantities: u is the primary velocity sample, not the "
             "particle's velocity, in a run with velocity terms (modules: stage_probe); remove u "
             "and v here; 1 more use: statistics.references.r")
_SAMPLER_TEXT = ("FlowSampler: the run locks particles to the ice velocity, so u and v would "
                 "report another velocity than the run's (modules: locker); not available with "
                 "a velocity lock in this version")


def _ref(folder):
    xr.Dataset({"u": (("lat", "lon"), np.zeros((8, 12))),
                "v": (("lat", "lon"), np.zeros((8, 12)))},
               coords={"lat": np.arange(8) * 0.5 - 1.75,
                       "lon": np.arange(12) * 0.5 - 2.75}).to_netcdf(Path(folder) / "ref.nc")


def _lock_case(folder, modules):
    """A 2-D FESOM2 run (the equator patch of ``tests/test_velocity_add``) with an ice stream
    of zeros when ``modules`` has the lock module, and the reference field of
    :data:`_SECTION` beside it."""
    from tests.test_velocity_add import H, ORIGIN, _case, _mesh
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ice = folder / "ice.nc"
    xr.Dataset({k: (("time", "nod2"), np.zeros((2, _mesh().n_nodes))) for k in ("u", "v", "a_ice")},
               coords={"time": ("time", np.array([0.0, H]),
                                {"units": ORIGIN, "calendar": "standard"})}).to_netcdf(ice)
    _ref(folder)
    streams = {"ice": {"reader": "fesom2", "path": str(ice), "time_averaging": "instant",
                       "variables": {"u": "u", "v": "v", "a_ice": "a_ice"}}}
    return _case(folder, modules=modules, streams=streams if "locker" in modules else None)


def _with_stats(cfg):
    from tests.test_velocity_add import _edit
    return _edit(cfg, lambda d: d.update(statistics=_SECTION))


def _plain(cfg) -> Path:
    """``plain.yaml`` beside ``cfg``: the same run without the statistics section."""
    import yaml
    doc = yaml.safe_load(Path(cfg).read_text())
    doc.pop("statistics", None)
    out = Path(cfg).parent / "plain.yaml"
    out.write_text(yaml.safe_dump(doc, sort_keys=False))
    return out


def _built(cfg):
    """The config of ``cfg`` loaded without its statistics, the section put in afterwards
    (``load_config`` checks nothing of it)."""
    from kelp.core.config import load_config
    from kelp.statistics.config import parse_statistics
    return dataclasses.replace(load_config(str(_plain(cfg))),
                               statistics=parse_statistics(_SECTION, Path(cfg).parent))


def test_velocity_statistics_refused_with_lock(no_last_refusal, tmp_path):
    """With a ``velocity_lock`` writer, ``sums`` of ``u`` and a reference are refused with the
    lock's sentence naming the writer, through every caller: ``load_config`` and ``kelp info``
    (exit 1), ``run_tracking`` of a config built in Python (before any output),
    ``build_statistics_set`` and a direct ``run_single_realization`` call; ``FlowSampler``
    and ``sample_velocity`` refuse the config with the same sentence.  A ``velocity_add``-only
    run keeps the velocity-term text byte for byte.

    Red on the old source: the velocity-term text ("is the primary velocity sample ... velocity terms").
    Mutant: a caller that drops ``lock_writer`` -> red (the velocity-term text at that caller)."""
    from kelp.core.config import load_config
    from kelp.statistics import FlowSampler, sample_velocity
    from kelp.statistics.collection import build_statistics_set
    from kelp.tracking import run_tracking
    from tests._stage_probe import StageProbe
    from tests.test_velocity_add import _info
    registry.register_module(_locker())
    registry.register_module(StageProbe)

    cfg = _with_stats(_lock_case(tmp_path / "lock", {"locker": {}}))
    with pytest.raises(ValueError) as exc:
        load_config(str(cfg))
    assert str(exc.value) == _LOCK_TEXT
    rc, _out, err = _info(cfg)
    assert rc == 1 and _LOCK_TEXT in err, err

    config = _built(cfg)
    with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError) as exc:
            run_tracking(config)
    assert str(exc.value) == _LOCK_TEXT
    assert not (tmp_path / "lock" / "out.nc").exists()
    with pytest.raises(ValueError) as exc:
        build_statistics_set(config, None, None, n_particles=1, particle_offset=0,
                             planned_steps=1)
    assert str(exc.value) == _LOCK_TEXT

    plain = _plain(cfg)
    for call in (lambda: FlowSampler(str(plain)),
                 lambda: sample_velocity(str(plain), [0.0], [0.0])):
        with pytest.raises(ValueError) as exc:
            call()
        assert str(exc.value) == _SAMPLER_TEXT

    add = _with_stats(_lock_case(tmp_path / "add", {"stage_probe": {"const_u": 0.1}}))
    with pytest.raises(ValueError) as exc:
        load_config(str(add))
    assert str(exc.value) == _ADD_TEXT
    with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError) as exc:
            run_tracking(_built(add))
    assert str(exc.value) == _ADD_TEXT


def test_direct_call_passes_the_lock_writer(sandbox, tmp_path):
    """A direct ``run_single_realization`` call whose modules carry a lock writer refuses a
    statistics set that reads ``u`` with the lock's sentence before the set is used; the same
    modules without the lock writer give the velocity-term text.

    Red on the old source: the velocity-term text.  Mutant: ``run_single_realization`` drops
    ``lock_writer`` -> red."""
    from kelp.core.config import NumericsConfig
    from kelp.core.particles import make_state
    from tests import _stats_synth as synth
    from tests._module_probe import outcomes_resolved
    from tests.test_statistics_statuses import _direct
    case = synth.case_2d(n_time=6)
    numerics = NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True)
    init = make_state(np.array([4.2, 4.6]), np.array([4.4, 4.4]))
    init = init.replace(status=np.full(2, int(S.ALIVE), dtype=np.int32),
                        failure_reason=np.zeros(2, dtype=np.int8))
    section = {"grids": {"g": {"lonlat": {"lon": [3, 6, 0.5], "lat": [3, 6, 0.5]}}},
               "items": [{"name": "s", "type": "sums", "by": ["cell"], "grid": "g",
                          "quantities": ["u"]}]}
    base = outcomes_resolved()
    texts = {}
    for label, lock in (("lock", "locker"), ("add", None)):
        mods = dataclasses.replace(base, velocity_writers=("locker",), lock_writer=lock)
        stats = synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=3,
                                numerics=numerics,
                                output_path=str(tmp_path / f"{label}.zarr"))
        with pytest.raises(ValueError) as exc:
            _direct(case, numerics, init, stats, mods)
        texts[label] = str(exc.value)
        assert not (tmp_path / f"{label}.zarr").exists()
    assert texts["lock"] == ("statistics.items[0].quantities: the run locks particles to the "
                             "ice velocity, so u would report another velocity than the run's "
                             "(modules: locker); remove u and v here")
    assert texts["add"] == ("statistics.items[0].quantities: u is the primary velocity sample, "
                            "not the particle's velocity, in a run with velocity terms "
                            "(modules: locker); remove u and v here")


# ---------------------------------------------------------------------------
# 7. the failures transition beached_to_surfaced
# ---------------------------------------------------------------------------

def test_beached_to_surfaced_only_with_both_reasons():
    """``beached_to_surfaced`` (BEACHED -> SURFACED, a landfast particle breaking out into
    the drifting ice) is the last transition when SURFACED is declared and both ``LANDFAST``
    (9) and ``FROZEN_IN`` (11) are among the reasons, after ``beached_to_retired``; any other
    combination keeps the list of earlier versions.

    Red on the old source: the transition is missing."""
    from kelp.statistics.items import failure_transitions
    names = lambda *a, **k: [n for n, _a, _b in failure_transitions(*a, **k)]
    got = failure_transitions(False, (6,), (9, 11))
    assert got[-1] == ("beached_to_surfaced", int(S.BEACHED), int(S.SURFACED))
    assert names(True, (6, 8), (5, 9, 11))[-2:] == ["beached_to_retired", "beached_to_surfaced"]
    for declared, reasons in (((6,), (9,)), ((6,), (11,)), ((6,), ()), ((8,), (5, 9, 11)),
                              ((7,), (9, 11)), ((), (9, 11))):
        assert "beached_to_surfaced" not in names(False, declared, reasons), (declared, reasons)
    assert names(False, (6,), (9, 11))[:-1] == names(False, (6,), (9,))


# ---------------------------------------------------------------------------
# 8. the scope of a velocity_lock writer
# ---------------------------------------------------------------------------

_SCOPE = {
    "rk45": (dict(integrator="rk45"),
             "row 'rk45': the adaptive RK45 step has no module hooks"),
    "pchip": (dict(pchip=True),
              "modules.locker: the PCHIP reconstruction is not supported with velocity terms "
              "in this version; valid: numerics.temporal_reconstruction: linear"),
    "uv_linear": (dict(vertical="z_level", uv_vertical="linear"),
                  "modules.locker: depth-linear u/v is not supported with velocity terms in "
                  "this version; valid: mode.uv_vertical: layer"),
    "pixel": (dict(mesh="healpix", healpix_geometry="pixel"),
              "modules.locker: velocity terms on a HEALPix mesh need the dual geometry "
              "(mesh.healpix_geometry pixel); valid: mesh.healpix_geometry: dual"),
}


@pytest.mark.parametrize("case", sorted(_SCOPE))
def test_velocity_lock_scope(sandbox, case):
    """A lock writer on an rk45, PCHIP, depth-linear u/v or HEALPix pixel-geometry run is
    refused with the velocity-term messages, naming the writer.

    Mutant: the scope applied to ``velocity_add`` writers only -> red (the lock resolves to
    the last check, the stream-evaluator refusal)."""
    registry.register_module(_locker())
    changes, want = _SCOPE[case]
    kw = dict(changes)
    reader = "healpix" if kw.get("mesh") == "healpix" else "fesom2"
    facts = _facts(aux_streams=((ICE_STREAM[0], reader, ICE_STREAM[2]),), **kw)
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"locker": {}}, facts)
    assert want in str(exc.value), str(exc.value)
