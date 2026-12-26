"""The inputs a run hands to a module: the step inputs of ``post_step`` (``u_start``, ``v_start``,
``eta_nn``, ``held``), the ice thickness of a velocity lock of kind ``field`` (``lock_thick``,
``lock_thick_ok``), and the facts of the mesh and the beaching a ``preflight`` reads
(``mesh_share()``, ``mesh_cut``, ``z_levels_full``, ``bed_stepped``, ``beaching_enabled``).

The new kernel inputs are arrays of the driver's layout: a driver whose kernels read none of them
keeps its text (``TEXT_SHA256``).
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kelp import api
from kelp.api import FieldRequirement, KernelSpec, PropertySpec, RunShape, ops
from kelp.core.mesh import Mesh, build_node_to_elems
from kelp.core.particles import ParticleStatus
from kelp.engine import registry
from kelp.engine import preflight as pre
from kelp.engine.capabilities import RunFacts
from kelp.engine.status import NO_CHANGE
from kelp.readers import _apply_max_levels
from kelp.readers.fesom2 import Fesom2Reader
from tests._fesom2_synth import write_meshdiag, write_meshdiag_zarr
from tests._module_probe import make_module
from tests.test_module_preflight import Z10, _config, _context, _mesh as _level_mesh
from tests.test_post_step_2d_runs import _post_step, _state2d, _step
from tests.test_velocity_add import H, _mesh
from tests.test_velocity_lock import _same_bits
from tests.test_velocity_lock_field import _field_lock, _records, _terms

ALIVE, SURFACED = int(ParticleStatus.ALIVE), int(ParticleStatus.SURFACED)
STEP_INPUTS = ("u_start", "v_start", "eta_nn", "held", "slid")
THICK = ("lock_thick", "lock_thick_ok")


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


# ---------------------------------------------------------------------------
# 1. the vocabulary, and the drivers that read none of the new inputs
# ---------------------------------------------------------------------------

def test_input_names():
    """The seven inputs end the tuples of their hooks (before the validity of a map of the bed,
    which came later), and each is an array of the driver's layout,
    not an argument of its signature.  Red before the feature: the names are missing."""
    from kelp.backends.numba import hook_drivers as hd
    from kelp.engine import column
    assert api.HOOK_INPUTS["post_step"][-6:-1] == STEP_INPUTS == column._STEP
    assert api.HOOK_INPUTS["post_step"][-1] == "depth_map_ok" == hd._ARRAY_INPUTS["post_step"][-1]
    assert api.HOOK_INPUTS["velocity_lock"][-2:] == THICK
    assert hd._ARRAY_INPUTS["post_step"][-6:-1] == STEP_INPUTS
    assert hd._ARRAY_INPUTS["velocity_lock"] == THICK
    assert registry._FIELD_LOCK_INPUTS[-2:] == THICK
    assert not set(THICK) & set(hd._FIELD_LOCK_SIGNATURE)


#: sha256 of the rendered text of the drivers of the built-in modules in KELP 1.4.0, by module and
#: hook: the output of :func:`_texts` run with the package of the tag v1.4.0
TEXT_SHA256 = {
    "oil init_particles":
        "960bb664dbec947b019b8753f9342216e394d24f2113b34f67e167f7136ef26d",
    "oil update_state":
        "26d7c7e0df24e28442e1ef7f1733c6d1b3c5e96a42e3f40f21ce6a4bc724790f",
    "oil velocity_add":
        "084f6e98a8e36373349f87533e8f66d1df5551aec7365cc3c1618e6320b2659b",
    "oil velocity_lock":
        "74ca3d38c25355245a83fd63896847ada13d8946b3b4da5c96920e34c654b88f",
    "oil vertical_velocity":
        "1b2bf8597a63a59a686340498f0a5d96685a2eb6e14951002e50c682fdf4f3fb",
    "oil post_step":
        "117a4b82e8ae8a5972891a43a7c38d8e650ef67aa93b2726a4b82709551b84bc",
    "oil post_resolve":
        "3c6d582b33b776ab891f766f6a50fba10ce649fc6b2edcaaa9753adecb41f141",
    "sea_ice velocity_lock":
        "4ed34c2946640f6f7ee8f110e2bdc211544ed3051c6435f57fd3419034031607",
    "sea_ice post_step":
        "9a6d75cc6d4fd5a71fd91853a7a9d29eca321817851f8cb6c5f756f077931d6d",
    "sea_ice post_resolve":
        "c7b221115da9456c7ea488ce695d5a0f408106015bb932783688ae3f4115fd85",
    "pure ice post_step":
        "f4229e753fcf963687fee2ab8fd3e86410dc23291eccf8b46feab532d9a7facc",
    "pure ice post_resolve":
        "64f56f5c647c35b71b8ce715596c2faa599e5c3f4a949400b4bb10dbdc2a5673",
    "buoyancy init_particles":
        "d69bfdd7c1decc35a5b9b07ee1559edd2f7b04b4cc4f9a771559c61b7ff75f81",
    "buoyancy vertical_velocity":
        "70114f8bc08370b4cd0ee327f7d228106a12589255cf09948d81b5bddc1bfd30",
    "buoyancy post_step":
        "9eede48e6206a8434d43e2e8648fa4eed8e246e6af36b2b26ed72902b6716e71",
}
_KIND = {"init_particles": "init", "update_state": "update", "velocity_add": "add",
         "vertical_velocity": "column", "post_step": "post", "post_resolve": "resolve"}


def _texts():
    """``{"<module> <hook>": sha256 of the driver's text}`` of oil (a lock of kind ``field``),
    two-state sea ice (a lock of kind ``state``), pure ice and re-entrained buoyant particles."""
    from kelp.backends.numba.driver_gen import bind_kernel
    from kelp.modules.buoyancy import Buoyancy
    from kelp.modules.oil import Oil
    from kelp.modules.sea_ice import SeaIce
    oil = Oil.parse_config({
        "rho_kgm3": 880.0, "mu_pas": 0.05, "sigma_ow": 0.022, "temp_var": "temp",
        "salt_var": "salt", "evaporation": "none", "atmos_stream": "atmos",
        "waves_stream": "waves", "pct_d": 15.0, "f_max": 0.6, "windage": 0.03, "ice_ramp": True,
        "ice_stream": "ice"}).for_run(RunShape("z_level"))
    ice = SeaIce.parse_config({
        "mode": "two_state", "stream": "ice", "thickness_source": "thickness",
        "diagnostics": True, "counts": True}).for_run(RunShape("z_level"))
    pure = SeaIce.parse_config({"conc_var": "a_ice"}).for_run(RunShape("2d"))
    buoyancy = Buoyancy.parse_config({
        "w_sink": {"source": "lognormal", "median": 1e-3, "sigma_ln": 0.5},
        "surface_outcome": "to_surfaced", "bed_outcome": "to_settled",
        "reentrain": {"tau": 3600.0, "depth": [2.0, 3.2]}})
    out = {}
    for name, module in (("oil", oil), ("sea_ice", ice), ("pure ice", pure),
                         ("buoyancy", buoyancy)):
        for hook in registry.DRIVEN_HOOKS:
            kernels = tuple(bind_kernel(k, module.module_id) for k in module.kernels()
                            if k.hook == hook)
            if kernels:
                kind = _KIND.get(hook) or ("field_lock" if kernels[0].spec.vel_lock_kind == "field"
                                           else "lock")
                text = pre._render(kernels, hook, kind, tuple(module.properties()))[0]
                out[f"{name} {hook}"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return out


def test_driver_texts_unchanged():
    """The drivers of the built-in modules have the text of KELP 1.4.0 (the column drivers with
    the present kick in an ``A_z`` field).  Mutant: ``lock_thick`` as
    an argument of the lock drivers' signature -> red."""
    assert _texts() == TEXT_SHA256


# ---------------------------------------------------------------------------
# 2. the step inputs of post_step
# ---------------------------------------------------------------------------

def post_echo(held, u_start, v_start, eta_nn, slid):
    """No status change; the five step inputs as they come."""
    return (0, 0, u_start, v_start, eta_nn, held, slid)


def test_step_inputs_reach_the_kernel(tmp_path):
    """A kernel that writes each step input into a property gets the arrays of ``step_inputs``
    by name (the kernel reads them in another order than the mapping gives them), for the ALIVE
    and the BEACHED particle and not for the OUTSIDE one; without the mapping, or without one of
    its names, the step is refused naming ``step_inputs``.

    Mutant: the values of two names exchanged -> red."""
    spec = KernelSpec("post_step", post_echo, ("held", "u_start", "v_start", "eta_nn", "slid"),
                      ("status", "reason", *"abcde"))
    props = tuple(PropertySpec(n, "float64", initial=-1.0, to_write=False) for n in "abcde")
    post, mesh = _post_step(tmp_path, spec, props)
    assert post.step_names == ("held", "u_start", "v_start", "eta_nn", "slid")
    assert post.ice_names == ()
    state = _state2d(mesh, props)
    given = {"u_start": np.array([0.1, 0.2, 0.3]), "v_start": np.array([-1.1, -1.2, -1.3]),
             "eta_nn": np.array([2.1, 2.2, 2.3], dtype=np.float32),
             "held": np.array([1, 0, 1], dtype=np.uint8),
             "slid": np.array([0, 1, 0], dtype=np.uint8)}
    (proposal,), writes = _step(post, state, step_inputs=given)
    assert (proposal.status == NO_CHANGE).all()
    for prop, name in zip("abcde", STEP_INPUTS, strict=True):
        want = given[name].astype(np.float64)
        want[2] = -1.0
        _same_bits(writes[prop], want, name)
    read = "the post_step kernels read held, u_start, v_start, eta_nn, slid"
    with pytest.raises(ValueError) as exc:
        _step(post, state)
    assert str(exc.value) == f"step_inputs: {read}; valid: the mapping of these inputs of the step"
    with pytest.raises(ValueError) as exc:
        _step(post, state, step_inputs={k: v for k, v in given.items() if k != "eta_nn"})
    assert str(exc.value) == f"step_inputs: the array 'eta_nn' is missing; {read}"


def test_step_names_empty(tmp_path):
    """A kernel that reads no step input: ``step_names`` is empty and ``step`` needs no mapping."""
    spec = KernelSpec("post_step", post_plain, ("status0",), ("status", "reason"))
    post, mesh = _post_step(tmp_path, spec, ())
    assert post.step_names == ()
    (proposal,), writes = _step(post, _state2d(mesh, ()))
    assert (proposal.status == NO_CHANGE).all() and writes == {}


def post_plain(status0):
    """No status change."""
    return (0, 0)


# ---------------------------------------------------------------------------
# 3. the ice thickness of a field lock
# ---------------------------------------------------------------------------

def lock_echo(gain, lock_thick_ok, lock_thick):
    """The thickness times the property ``gain`` where it is valid, else 0.25."""
    return ops.select(lock_thick_ok != 0, lock_thick * gain, 0.25)


ECHO = KernelSpec("velocity_lock", lock_echo, ("gain", "lock_thick_ok", "lock_thick"), ("alpha",),
                  vel_lock_kind="field", statuses=("SURFACED",))


@pytest.mark.parametrize("volume", [True, False])
def test_lock_thickness_at_a_stage(tmp_path, monkeypatch, volume):
    """Four particles, each in a cell of its own, with the concentration 0.8, 0.8, NaN (land)
    and 0.8 and the ice variable 0.4, NaN (missing), NaN and 0.4 m: a volume per area gives the
    thickness 0.4/0.8 = 0.5 m, a thickness is taken as it is (0.4 m), and where the variable is
    missing the thickness is 0 with the validity 0.  The kernel gets both, beside its property;
    the fourth particle is not of the lock's statuses.

    Mutant: ``has_thick`` False in ``stage_field_lock`` -> red (validity 0 everywhere)."""
    from kelp.engine.velocity_terms import stage_field_lock
    from kelp.numerics import ice_drift
    mesh = _mesh()
    n = 4
    west, south = np.array([-3.0, -2.0, -1.0, 0.0]), np.full(n, -1.0)
    conc, var = np.full(mesh.n_nodes, 0.8), np.full(mesh.n_nodes, 0.4)
    for i, (a, h) in enumerate(((0.8, 0.4), (0.8, np.nan), (np.nan, np.nan), (0.8, 0.4))):
        cell = ((np.abs(mesh.nodes_lon - west[i] - 0.25) < 0.3)
                & (np.abs(mesh.nodes_lat - south[i] - 0.25) < 0.3))
        assert cell.sum() == 4
        conc[cell], var[cell] = a, h
    records = dataclasses.replace(_records(mesh, 0.2, conc), thick=np.tile(var, (2, 1)),
                                  thick_is_volume=volume)
    seen = []
    real = ice_drift._stream_masked_stage
    monkeypatch.setattr(ice_drift, "_stream_masked_stage",
                        lambda *args: seen.append(real(*args)) or seen[-1])
    status = np.array([SURFACED, SURFACED, SURFACED, ALIVE])
    lock = _field_lock(tmp_path / "gen", ECHO)
    assert lock.driver.particle == ("gain", "lock_thick_ok", "lock_thick")
    gain = np.array([0.5, 0.5, 0.5, 0.5])
    terms = _terms(lock, mesh, records, SimpleNamespace(n_particles=n), status,
                   properties=(gain,)).lock.field
    alpha, _U, _V, _ok = stage_field_lock(terms, 0, west + 0.2, south + 0.1, np.zeros(n),
                                          np.ones(n, dtype=bool), H, 1.0)
    thick, thick_ok = seen[0][7:]
    h = 0.4 / 0.8 if volume else 0.4
    np.testing.assert_allclose(thick, [h, 0.0, 0.0, 0.0], rtol=1e-14, atol=0)
    _same_bits(thick_ok, [1.0, 0.0, 0.0, 0.0], "lock_thick_ok")
    # row 3 has no ice velocity: the core's alpha is 0 there, whatever the kernel returns
    np.testing.assert_allclose(alpha, [0.5 * h, 0.25, 0.0, 0.0], rtol=1e-14, atol=0)


def test_other_outputs_of_the_stage_keep_their_bits():
    """On random records with missing values the first seven outputs of the stage are the same
    bits without a thickness, with one and with a volume; without one the thickness and its
    validity are 0.  Mutant: the validity of the concentration taken from the thickness -> red."""
    from kelp.numerics import ice_drift as ice
    mesh = _mesh()
    rng = np.random.default_rng(3)
    n = 500

    def field():
        a = rng.random((2, mesh.n_nodes))
        a[rng.random(a.shape) < 0.2] = np.nan
        return a

    u, v, conc, thick = field() - 0.5, field() - 0.5, field(), field()
    lon = rng.uniform(mesh.nodes_lon.min() - 0.2, mesh.nodes_lon.max() + 0.2, n)
    lat = rng.uniform(mesh.nodes_lat.min() - 0.2, mesh.nodes_lat.max() + 0.2, n)

    def stage(h, has, volume):
        return ice._stream_masked_stage(
            np.ones(n, dtype=bool), np.ones(n, dtype=np.uint8), lon, lat, 1234.5, 1.0,
            *ice._mesh_gh_args(mesh), mesh.node_to_elems_count, mesh.node_to_elems,
            mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat, ice._require_node_xyz(mesh),
            ice._anchor_exact(mesh), np.array([0.0, 3600.0]), u, v, conc, h, has, volume, 1.0,
            0.01, 1e-6, float(mesh.r_earth))

    none = stage(conc, False, False)
    _same_bits(none[7], np.zeros(n), "thickness without one")
    _same_bits(none[8], np.zeros(n), "validity without one")
    for volume in (False, True):
        out = stage(thick, True, volume)
        assert 0 < out[8].sum() < n
        assert (out[7][out[8] == 0.0] == 0.0).all()
        for k in range(7):
            _same_bits(out[k], none[k], f"output {k}")


def test_lock_terms_leave_the_thickness_out(tmp_path):
    """``FieldLock.terms`` collects the properties of the kernel only; ``FieldLock.stage`` adds
    the two thickness arrays by name and refuses a stage without them.  Mutant: the thickness
    left among the properties -> red (the state has no such property)."""
    lock = _field_lock(tmp_path / "gen", ECHO)
    gain = np.array([0.5, 0.25])
    state = SimpleNamespace(n_particles=2, extras={"gain": gain}, release_step=None)
    terms = lock.terms(state, np.array([SURFACED, SURFACED]), None, mesh=None, records=None,
                       t_start=0.0, c=(0.0,), g=0, real_id=0, particle_offset=0)
    assert len(terms.properties) == 1
    _same_bits(terms.properties[0], gain, "gain")
    zeros = np.zeros(2)
    kw = dict(dt=H, time_dir=1.0, g=0, status=zeros, reason=zeros, lon=zeros, lat=zeros, z=zeros,
              lock_conc=zeros, lock_conc_ok=np.ones(2), lock_uv_ok=np.ones(2), pid_offset=0,
              release_g=np.zeros(2, dtype=np.uint64), real_id=0, properties=terms.properties)
    alpha = lock.stage(np.ones(2, dtype=bool), 0, 0.0, 0.0, lock_thick=np.array([0.4, 0.8]),
                       lock_thick_ok=np.array([1.0, 1.0]), **kw)
    _same_bits(alpha, [0.2, 0.2], "alpha")
    with pytest.raises(ValueError) as exc:
        lock.stage(np.ones(2, dtype=bool), 0, 0.0, 0.0, lock_thick=np.array([0.4, 0.8]), **kw)
    assert str(exc.value) == (
        "modules.field_lock_probe: kernel lock_echo reads lock_thick_ok, which this stage does "
        "not give; valid: the ice thickness of the run's conc_at field requirement")


def kern(*args):
    """A stand-in kernel: the registry never calls a kernel."""
    return 0.0


_MASKED = FieldRequirement("ice", "conc", "active_stage", evaluator="masked_uv",
                           params={"floor": 0.01})
_THICKNESS = FieldRequirement("ice", "thickness", "passive_step", evaluator="conc_at",
                              params={"volume": 0.0})


@pytest.mark.parametrize("inputs, kind, fields, message", [
    (THICK, "field", (_MASKED,),
     "modules.lk: kernel kern: lock_thick needs a conc_at field requirement (the ice thickness "
     "or volume) beside masked_uv"),
    (("lock_thick",), "field", (_MASKED, _THICKNESS),
     "modules.lk: kernel kern: reads lock_thick without lock_thick_ok; valid: both (the kernel "
     "decides what a missing thickness means)"),
    (THICK, "state", (_MASKED, _THICKNESS),
     "modules.lk: kernel kern: input lock_thick is read only by a velocity lock of kind field; "
     "valid: t, g, dt, time_dir, status, reason, pid, release_g, real_id, module_id, the "
     "module's properties and constants"),
    (THICK, "field", (_MASKED, _THICKNESS), None),
], ids=["no_conc_at", "no_validity", "state", "accepted"])
def test_lock_thickness_rules(monkeypatch, inputs, kind, fields, message):
    """Reading ``lock_thick`` needs its validity, a lock of kind ``field`` and a ``conc_at``
    requirement beside the ``masked_uv`` one.  Mutant: the rule about ``conc_at`` dropped ->
    red (accepted)."""
    module = make_module("lk", 90, writes=("velocity.lock",), fields=fields, kernels=(
        KernelSpec("velocity_lock", kern, inputs, ("alpha",), vel_lock_kind=kind),))
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(module)
    facts = RunFacts(backend="numba", mesh="fesom2", vertical="2d", integrator="rk4",
                     diffusion="off", composition=None, time_dir=1.0, uv_interp="barycentric",
                     clock_declared=True, var_uv_set=True,
                     aux_streams=(("ice", "fesom2", tuple(
                         ["u", "v", "conc"] + (["thickness"] if len(fields) > 1 else []))),))
    if message is None:
        assert registry.resolve_modules({"lk": {}}, facts) is not None
        return
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"lk": {}}, facts)
    assert str(exc.value) == message


def test_a_registered_module_is_matched_by_the_name_it_gives(monkeypatch):
    """Not refused under its own name before it is asked.  Mutant: the early check on all modules."""
    module = make_module("local_probe", 91)
    module.capability_name = lambda self: "dvm"
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(module)
    facts = RunFacts(backend="numba", mesh="side", vertical="z_level", integrator="rk4", diffusion="off",
                     composition=None, time_dir=1.0, uv_interp="side", clock_declared=True, var_uv_set=True)
    assert registry.resolve_modules({"local_probe": {}}, facts) is not None


# ---------------------------------------------------------------------------
# 4. the facts of the preflight
# ---------------------------------------------------------------------------

def _octahedron():
    """The whole sphere in eight triangles."""
    lon = np.array([0.0, 90.0, 180.0, -90.0, 0.0, 0.0])
    lat = np.array([0.0, 0.0, 0.0, 0.0, 90.0, -90.0])
    elems = np.array([[i, (i + 1) % 4, pole] for pole in (4, 5) for i in range(4)],
                     dtype=np.int32)
    n2e, count = build_node_to_elems(6, elems)
    return Mesh(name="octahedron", nodes_lon=lon, nodes_lat=lat, depth=np.full(6, 10.0),
                elem_nodes=elems, elem_center_lon=lon[elems].mean(axis=1),
                elem_center_lat=lat[elems].mean(axis=1), node_to_elems=n2e,
                node_to_elems_count=count, sigma=np.asarray(Z10, dtype=np.float64),
                vertical_coord="zlevel")


def test_mesh_share(tmp_path, monkeypatch):
    """The share of the sphere is 1 for an octahedron and 1/2 for its northern half; the element
    areas are formed on the first call only, and never by a context nobody asks.

    Mutants: the areas formed with the context -> red (one call before the first question); the
    radius squared left out -> red."""
    from kelp.core import mesh as core_mesh
    calls = []
    real = core_mesh.build_elem_areas
    monkeypatch.setattr(core_mesh, "build_elem_areas", lambda m: calls.append(m) or real(m))
    whole, half = _octahedron(), _octahedron()
    half.elem_nodes = half.elem_nodes[:4]
    cfg = _config(tmp_path)
    context, north = _context(cfg, whole), _context(cfg, half)
    assert calls == []
    assert context.mesh_share() == pytest.approx(1.0, abs=1e-9)
    assert context.mesh_share() == pytest.approx(1.0, abs=1e-9)
    assert len(calls) == 1 and calls[0] is whole
    assert north.mesh_share() == pytest.approx(0.5, abs=1e-9)
    bare = dataclasses.replace(context, _mesh_share=api.PreflightContext._mesh_share)
    with pytest.raises(ValueError, match="mesh_share: the context was built without a mesh"):
        bare.mesh_share()


def test_context_facts_of_the_mesh(tmp_path):
    """``mesh_cut`` and ``bed_stepped`` are what the reader left in ``mesh.metadata``, None and
    False without; ``beaching_enabled`` is ``numerics.beaching.enabled``.  Mutant: ``bed_stepped``
    not passed on -> red."""
    cfg = _config(tmp_path)
    mesh = _level_mesh()
    ctx = _context(cfg, mesh)
    assert (ctx.mesh_cut, ctx.bed_stepped, ctx.beaching_enabled) == (None, False, False)
    mesh.metadata = {"mesh_cut": "mesh.crop_bbox", "bed_stepped": True}
    cfg = dataclasses.replace(cfg, numerics=dataclasses.replace(
        cfg.numerics, beaching=dataclasses.replace(cfg.numerics.beaching, enabled=True)))
    ctx = _context(cfg, mesh)
    assert (ctx.mesh_cut, ctx.bed_stepped, ctx.beaching_enabled) == ("mesh.crop_bbox", True, True)


def test_z_levels_full(tmp_path):
    """Under ``mode.max_levels: 3`` the context gives the three interfaces of the run and the
    whole table beside them (read-only); without a cut both are the same table, on a sigma mesh
    both are None.  Mutant: ``z_levels_full`` from the cut table -> red."""
    cfg = _config(tmp_path)
    mesh = _level_mesh()
    ctx = _context(cfg, mesh)
    np.testing.assert_array_equal(ctx.z_levels_full, Z10)
    _apply_max_levels(mesh, SimpleNamespace(max_levels=3, Fdrift3D=True))
    ctx = _context(cfg, mesh)
    np.testing.assert_array_equal(ctx.z_levels, Z10[:3])
    np.testing.assert_array_equal(ctx.z_levels_full, Z10)
    assert not ctx.z_levels_full.flags.writeable
    ctx = _context(cfg, _level_mesh(sigma=[0.0, 0.5, 1.0]))
    assert ctx.z_levels is None and ctx.z_levels_full is None


# ---------------------------------------------------------------------------
# 5. what the readers say about the mesh
# ---------------------------------------------------------------------------

def _tool(name):
    """A script of ``utils/`` as a module."""
    path = Path(__file__).resolve().parents[1] / "utils" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("fmt", ["netcdf", "zarr"])
def test_mesh_cut_fesom2(tmp_path, monkeypatch, fmt):
    """A mesh file the extraction tool wrote says so, a mesh diagnostic of the model does not.
    Mutant: the attribute read in one of the two loaders only -> red for the other."""
    monkeypatch.setitem(sys.modules, "extract_fesom_region",
                        sys.modules.get("extract_fesom_region"))
    tool = _tool("extract_fesom_region")
    whole = (write_meshdiag(tmp_path / "mesh.nc", "comp") if fmt == "netcdf"
             else write_meshdiag_zarr(tmp_path / "mesh.zarr"))
    out = tmp_path / ("cut.nc" if fmt == "netcdf" else "cut.zarr")
    source = tool.load_mesh_source(str(whole))
    selection = tool.build_subset_selection(source, np.array([True, False]))
    cfg = SimpleNamespace(
        region=tool.RegionSpec(mode="bbox", bbox=(0.0, 1.0, 0.0, 1.0)),
        time=SimpleNamespace(start=None, stop=None, step=1),
        metadata=SimpleNamespace(created_by=None, subset_name="cut", description=None, notes=None),
        source=SimpleNamespace(input=None, u_path=None, v_path=None, w_path=None, ssh_path=None),
        output=SimpleNamespace(format=fmt, layout="separate", embed_config_text=False))
    attrs = tool.build_provenance_attrs(cfg, None, "", "", source, selection, None)
    tool._write_dataset(tool.build_subset_mesh_dataset(source, selection, attrs, True), out, fmt)

    def cut(path):
        return Fesom2Reader.load_mesh(SimpleNamespace(meshpath=str(path))).metadata.get("mesh_cut")
    assert cut(out) == "a regional extract (subset_tool)"
    assert cut(whole) is None


def test_mesh_cut_and_bed_healpix(tmp_path, monkeypatch):
    """The whole globe has no ``mesh_cut``; ``mesh.crop_bbox`` and a regional extract name
    themselves, the extract also when it is cropped once more.  ``bed_stepped`` is there exactly
    where the bed comes from the deepest level with data: with a level table and no depth
    variable, not with a depth variable, not without a table.

    Mutants: ``bed_stepped`` set with a depth variable too -> red; ``crop_bbox`` named for a
    cropped extract -> red."""
    pytest.importorskip("healpy")
    from kelp.readers.healpix import HealpixReader
    from tests.test_healpix_reader import LEVELS_M, _make_uv_store, _mesh_cfg
    monkeypatch.setitem(sys.modules, "extract_healpix_region",
                        sys.modules.get("extract_healpix_region"))
    bbox = [-40.0, 40.0, -40.0, 40.0]
    plain = _make_uv_store(tmp_path / "3D_plain_ocean.nc", with_eta=True)
    deep = _make_uv_store(tmp_path / "3D_deep_ocean.nc", with_eta=True, with_deptho=True)
    out = tmp_path / "sector.zarr"
    _tool("extract_healpix_region").extract_region({
        "source": {"path": str(plain)}, "region": {"bbox": bbox, "halo_layers": 1},
        "output": {"path": str(out)}, "metadata": {"subset_name": "t", "description": "test"}})

    def facts(path, **kw):
        md = HealpixReader.load_mesh(_mesh_cfg(path, **kw)).metadata
        return md.get("mesh_cut"), md.get("bed_stepped")
    extract = "a regional extract (healpix_index)"
    assert facts(plain) == (None, None)
    assert facts(plain, levels=LEVELS_M) == (None, True)
    assert facts(deep, levels=LEVELS_M) == (None, None)
    assert facts(plain, crop_bbox=bbox) == ("mesh.crop_bbox", None)
    assert facts(out, levels=LEVELS_M) == (extract, True)
    assert facts(out, crop_bbox=[-20.0, 20.0, -20.0, 20.0]) == (extract, None)
