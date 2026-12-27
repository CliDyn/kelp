"""The driven hooks (``init_particles``, ``vertical_velocity``, ``post_step``): their
input vocabulary and output rules at resolve time, the backward rules of absorbing
outcomes and of status proposals, whether the vertical column step is active, the
preflight types of ``kelp.api`` and the reserved module name ``column``.

Every refusal is checked through ``resolve_modules`` and through
``load_config`` on a YAML configuration, the entry ``kelp run`` and ``kelp
info`` both call first.  Each test names the mutant of the source that turns
it red.
"""
from __future__ import annotations

import dataclasses
import types

import numpy as np
import pytest
import yaml

import kelp.api as api
from kelp.api import KNOWN_HOOKS, KernelSpec, PropertySpec
from kelp.core.config import load_config
from kelp.engine import registry
from kelp.engine.capabilities import RunFacts
from tests._info_refusal import refusal
from tests import _module_probe
from tests._module_probe import Outcomes, Probe, make_module

INIT_FIXED = ("t", "age", "dt", "time_dir", "z", "lon", "lat", "pid", "release_g", "g", "seed",
              "real_id", "module_id")
VERTICAL_FIXED = ("t", "age", "dt", "time_dir", "lon", "lat", "z_refl", "dt_sub", "sub_step",
                  "z_top", "z_bot", "lon_geo", "lat_geo", "n_j2000", "under_ice")
POST_FIXED = ("t", "age", "dt", "time_dir", "z", "lon", "lat", "pid", "release_g", "g", "seed",
              "real_id", "module_id", "z_top", "z_bot", "bed_layer_dz", "bed_layer_share", "status0", "reason0",
              "status", "reason",
              "ice_conc", "ice_conc_ok", "ice_conc0", "ice_conc0_ok", "ice_speed",
              "ice_all_masked", "ice_outside", "coastal", "depth_nn", "lon_geo", "lat_geo",
              "cal_md0", "cal_md", "cal_dyear", "ice_end_all_masked", "ice_thick",
              "ice_thick_ok", "ice_thick0", "ice_thick0_ok", "u_start", "v_start", "eta_nn",
              "held", "slid", "depth_map_ok")
#: the post_step inputs a run without a masked primary field, without needs_geo_pos, without a
#: map of the bed, without velocities on the cell sides and without sigma layers may read
POST_PLAIN = tuple(x for x in POST_FIXED
                   if not x.startswith("ice_") and x not in ("coastal", "lon_geo", "lat_geo",
                                                             "depth_map_ok", "bed_layer_dz",
                                                             "bed_layer_share"))
FIXED = {"init_particles": INIT_FIXED, "vertical_velocity": VERTICAL_FIXED,
         "post_step": POST_FIXED}


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with no runtime module; restored after the test."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    return monkeypatch


def _facts(vertical="z_level", time_dir=1.0):
    return RunFacts(backend="numba", mesh="fesom2", vertical=vertical, integrator="euler",
                    diffusion="off", composition=None, time_dir=time_dir)


def _yaml(tmp_path, modules, *, three_d=True, time_dir=1.0):
    """A configuration file with only what ``load_config`` needs to resolve ``modules``."""
    doc = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d, "time_dir": time_dir},
           "mesh": {"type": "fesom2"}, "numerics": {"integrator": "euler"}, "data": {}, "time": {},
           "modules": modules}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(doc))
    return str(path)


def _refusals(tmp_path, raw, *, three_d=True, time_dir=1.0):
    """The messages of the refusal of ``raw`` through ``resolve_modules`` and through ``load_config``."""
    facts = _facts("z_level" if three_d else "2d", time_dir)
    with pytest.raises(ValueError) as direct:
        registry.resolve_modules(raw, facts)
    with pytest.raises(ValueError) as configured:
        load_config(_yaml(tmp_path, raw, three_d=three_d, time_dir=time_dir))
    return str(direct.value), str(configured.value)


def _accepted(tmp_path, raw, *, three_d=True, time_dir=1.0):
    got = registry.resolve_modules(raw, _facts("z_level" if three_d else "2d", time_dir))
    cfg = load_config(_yaml(tmp_path, raw, three_d=three_d, time_dir=time_dir))
    assert cfg.modules == raw
    return got


def kern(*args):
    """A stand-in kernel: resolve_modules never calls a kernel."""
    return 0.0


def _init_module(inputs, *, outputs=("k_a",), props=("k_a",), name="k", module_id=50):
    return make_module(name, module_id, props=props,
                       kernels=(KernelSpec("init_particles", kern, tuple(inputs), tuple(outputs)),))


def _vertical_module(inputs, *, outputs=("dw",), props=("k_a",), writes=("velocity.vertical",),
                     name="k", module_id=50, needs_geo_pos=False):
    return make_module(name, module_id, props=props, writes=writes,
                       kernels=(KernelSpec("vertical_velocity", kern, tuple(inputs), tuple(outputs),
                                           needs_geo_pos=needs_geo_pos),))


def _input_message(name, x, hook):
    fixed = FIXED[hook]
    seed = ", seed_column_<k> with k >= 7" if hook == "init_particles" else ""
    return (f"modules.{name}: kernel kern: input {x!r} is not an input of the hook {hook}; "
            f"valid: {', '.join(fixed)}, a property of the run, const.<name>{seed}")


# --- the input vocabulary --------------------------------------------------------------------

def test_hook_inputs_table():
    """The fixed names of each driven hook, in order; the table is read-only and re-exported.

    Mutant: a name dropped from a tuple, or the table a plain dict -> red."""
    assert dict(api.HOOK_INPUTS) == {"init_particles": INIT_FIXED,
                                     "vertical_velocity": VERTICAL_FIXED,
                                     "post_step": POST_FIXED,
                                     "update_state": api.HOOK_INPUTS["update_state"],
                                     "velocity_add": api.HOOK_INPUTS["velocity_add"],
                                     "velocity_lock": api.HOOK_INPUTS["velocity_lock"],
                                     "post_resolve": api.HOOK_INPUTS["post_resolve"]}
    with pytest.raises(TypeError):
        api.HOOK_INPUTS["post_resolve"] = ()


def test_hook_inputs_accepted(sandbox, tmp_path):
    """Every fixed name, a float64 property of the run, ``const.<identifier>`` and (init only)
    ``seed_column_<k>`` with ``k >= 7`` are accepted.

    Mutant: the seed-column pattern ``>= 8`` -> red."""
    registry.register_module(_init_module(INIT_FIXED + ("k_a", "const.x", "const.match",
                                                        "seed_column_7", "seed_column_12")))
    got = _accepted(tmp_path, {"k": {}})
    assert [k.hook for k in got.modules[0].kernels] == ["init_particles"]
    registry.register_module(_vertical_module(VERTICAL_FIXED + ("q_a", "const.x"), props=("q_a",),
                                              name="q", module_id=51, needs_geo_pos=True))
    got = _accepted(tmp_path, {"q": {}})
    assert got.modules[0].kernels[0].inputs == VERTICAL_FIXED + ("q_a", "const.x")


@pytest.mark.parametrize("hook,x", [
    ("init_particles", "seed_column_6"), ("init_particles", "seed_column_07x"),
    ("init_particles", "seed_column_07"), ("init_particles", "seed_column_"),
    ("init_particles", "const.1x"), ("init_particles", "const.class"), ("init_particles", "const."),
    ("init_particles", "wet_streak"), ("init_particles", "status0"), ("init_particles", "lon_geo"),
    ("init_particles", "z_refl"), ("init_particles", "no_such_input"),
    ("vertical_velocity", "seed_column_9"), ("vertical_velocity", "z"), ("vertical_velocity", "pid"),
    ("vertical_velocity", "seed"), ("vertical_velocity", "const.for"),
])
def test_hook_inputs_refused(sandbox, tmp_path, hook, x):
    """Any other name is refused naming the module, the kernel, the input, the hook and the valid
    forms, through ``resolve_modules`` and ``load_config``.

    Mutants: ``str.isidentifier`` without the keyword check (``const.class`` accepted) -> red; the
    seed-column pattern applied to ``vertical_velocity`` (``seed_column_9`` accepted) -> red."""
    if hook == "init_particles":
        registry.register_module(_init_module(("t", x)))
    else:
        registry.register_module(_vertical_module(("t", x)))
    direct, configured = _refusals(tmp_path, {"k": {}})
    assert direct == configured == _input_message("k", x, hook)


def test_kernel_reads_a_property_of_a_later_module(sandbox, tmp_path):
    """A kernel of module ``a`` may read the float64 property ``b_scale`` of module ``b`` (later by
    name), and ``b``'s int64 property too (exact in the float64 the driver passes, within 2**53).

    Mutant: the input checks run per module in step 3, before the later module's properties are
    known -> red (``b_scale`` refused); int64 left out of the kernel dtypes -> red."""
    registry.register_module(_vertical_module(("b_scale", "z_refl"), props=(), name="a",
                                              module_id=50))
    registry.register_module(make_module("b", 51, props=(
        "b_scale", PropertySpec("b_count", "int64", initial=0, to_write=False))))
    got = _accepted(tmp_path, {"a": {}, "b": {}})
    assert {m.name for m in got.modules} == {"a", "b"}
    registry.register_module(_vertical_module(("b_count",), props=(), name="c", module_id=52))
    got = _accepted(tmp_path, {"b": {}, "c": {}})
    assert {m.name for m in got.modules} == {"b", "c"}


# --- the outputs -----------------------------------------------------------------------------

def test_hook_outputs_refused(sandbox, tmp_path):
    """Each output rule refused naming the rule, through ``resolve_modules`` and ``load_config``.

    Mutants: the output count of an init kernel unchecked; outputs checked against the run's
    properties instead of the module's own; the duplicate check dropped; the forward rule dropped
    -> red."""
    cases = []
    registry.register_module(_init_module(("t",), outputs=("k_a", "k_b"), props=("k_a", "k_b")))
    cases.append(({"k": {}}, "modules.k: kernel kern: an init_particles kernel has exactly one "
                              "output, got 2; valid: one float64 or int64 property of the module k"))
    registry.register_module(make_module("j", 51, props=("j_a",)))
    registry.register_module(_init_module(("t",), outputs=("j_a",), props=("m_a",), name="m",
                                          module_id=52))
    cases.append(({"j": {}, "m": {}}, "modules.m: kernel kern: output 'j_a' is not a float64 or int64 "
                                      "property of the module m; valid: m_a"))
    registry.register_module(_init_module(("t",), outputs=("n_i",), name="n", module_id=53,
                                          props=(PropertySpec("n_i", "int32", initial=0, to_write=False),)))
    cases.append(({"n": {}}, "modules.n: kernel kern: output 'n_i' is not a float64 or int64 property of "
                             "the module n; valid: none"))

    def second(*args):
        return 0.0
    registry.register_module(make_module("p", 54, props=("p_a",), kernels=(
        KernelSpec("init_particles", kern, ("t",), ("p_a",)),
        KernelSpec("init_particles", second, ("age",), ("p_a",)))))
    cases.append(({"p": {}}, "modules.p: kernel second: output 'p_a' is also written by the "
                             "init_particles kernel kern of the module p; valid: one "
                             "init_particles kernel per property"))
    for outputs, name, mid in (((), "r", 55), (("dw", "dz"), "s", 56)):
        registry.register_module(_vertical_module(("t",), outputs=outputs, name=name,
                                                  module_id=mid))
        cases.append(({name: {}}, f"modules.{name}: kernel kern: a vertical_velocity kernel has "
                                  f"exactly one output, got {len(outputs)}; valid: one output, "
                                  "the term in m/s (any name)"))
    registry.register_module(_vertical_module(("t",), writes=(), name="u", module_id=57))
    cases.append(({"u": {}}, "modules.u: kernel kern: a vertical_velocity kernel needs the "
                             "resource velocity.vertical in resources().writes"))
    for i, (raw, message) in enumerate(cases):
        folder = tmp_path / f"case{i}"
        folder.mkdir()
        direct, configured = _refusals(folder, raw)
        assert direct == configured == message


def test_vertical_writer_without_a_kernel_accepted(sandbox, tmp_path):
    """A module that writes ``velocity.vertical`` without a ``vertical_velocity`` kernel is
    accepted: the rule goes one way only.

    Mutant: the reverse rule added -> red."""
    registry.register_module(make_module("w", 50, writes=("velocity.vertical",)))
    got = _accepted(tmp_path, {"w": {}})
    assert got.modules[0].kernels == ()
    assert registry.column_active(got)


def test_kernels_stored_in_declaration_order(sandbox):
    """``ResolvedModule.kernels`` keeps the module's kernels as declared; ``preflight`` and
    ``plan`` start as None. Mutant: the kernels not stored (the default ``()``) -> red."""
    from tests._module_column import Sinker
    registry.register_module(Sinker)
    got = registry.resolve_modules({"sinker": {}}, _facts())
    (m,) = got.modules
    assert [k.hook for k in m.kernels] == ["init_particles", "vertical_velocity"]
    assert m.kernels == tuple(Sinker.parse_config({}).kernels())
    assert m.preflight is None and got.plan is None


def test_test_modules_resolve(sandbox, tmp_path):
    """The two test modules of the column step resolve in every configuration form they offer.

    Mutant: ``sub_step`` dropped from the fixed names of ``vertical_velocity`` -> red (the term
    of ``echo_column`` reads it)."""
    from tests._module_column import ColumnEcho, Sinker
    registry.register_module(Sinker)
    registry.register_module(ColumnEcho)
    for raw in ({"sinker": {}}, {"sinker": {"seed_column": 8}}, {"sinker": {"draw": True}},
                {"sinker": {"surface": "to_surfaced", "bottom": "to_settled", "n_sub": 3,
                            "guard_set": 60.0, "guard_warn": 30.0}},
                {"echo_column": {}}, {"echo_column": {"seed_column": None}},
                {"echo_column": {}, "sinker": {"draw": True}}):
        got = registry.resolve_modules(raw, _facts())
        assert sorted(m.name for m in got.modules) == sorted(raw)
    with pytest.raises(ValueError, match="exclude each other"):
        registry.resolve_modules({"sinker": {"seed_column": 7, "draw": True}}, _facts())


# --- the driven hooks ------------------------------------------------------------------------

def test_driven_hooks(sandbox, tmp_path):
    """``init_particles``, ``vertical_velocity``, ``post_step``, ``update_state``,
    ``velocity_add``, ``velocity_lock`` and ``post_resolve`` are driven and resolve; every other
    known hook stays refused (``tests/test_module_registry.py::test_hooks``; the two later
    hooks: ``tests/test_update_state_contract.py``, ``tests/test_module_lock_contract.py``).

    Mutant: ``DRIVEN_HOOKS`` left empty -> red."""
    assert registry.DRIVEN_HOOKS == frozenset({"init_particles", "vertical_velocity", "post_step",
                                               "update_state", "velocity_add", "velocity_lock",
                                               "post_resolve"})
    assert registry.DRIVEN_HOOKS == frozenset(api.HOOK_INPUTS)
    assert registry.DRIVEN_HOOKS < frozenset(KNOWN_HOOKS)
    registry.register_module(make_module("k", 50, props=("k_a",), writes=("velocity.vertical",),
                                         kernels=(KernelSpec("init_particles", kern, ("z",), ("k_a",)),
                                                  KernelSpec("vertical_velocity", kern, ("k_a",),
                                                             ("dw",)))))
    got = _accepted(tmp_path, {"k": {}})
    assert [k.hook for k in got.modules[0].kernels] == ["init_particles", "vertical_velocity"]


# --- the post_step hook ----------------------------------------------------------------------

def _post_module(inputs, *, outputs=("status", "reason", "z"), props=("k_a",),
                 writes=("status.proposal",), proposals=((1, 0),), name="k", module_id=50,
                 backward="allow", kernel=kern):
    """A module with one ``post_step`` kernel; ``proposals()`` returns ``proposals`` (none: the
    method left out)."""
    base = make_module(name, module_id, props=props, writes=writes, backward=backward,
                       kernels=(KernelSpec("post_step", kernel, tuple(inputs), tuple(outputs)),))
    if not proposals:
        return base
    return type(base.__name__, (base,), {"proposals": lambda self: tuple(proposals)})


def _post_output_message(name, outputs):
    return (f"modules.{name}: kernel kern: a post_step kernel has the outputs (status, reason[, "
            f"z], <writes>...), got {tuple(outputs)!r}; valid: status, reason and optionally z, "
            f"in that order, then properties of the module {name} and mask.<name> outputs")


def test_post_step_inputs_accepted(sandbox, tmp_path):
    """A ``post_step`` kernel reading every fixed name of the hook a run without a masked
    primary field and without ``needs_geo_pos`` gives (the others: ``tests/
    test_module_post_contract.py``), a float64 property and ``const.x`` resolves in a 3-D run,
    with ``status.proposal`` and one proposal; a name of another hook (``seed_column_7``,
    ``z_refl``, ``sub_step``) is refused with the message that lists the valid names.

    Mutants: a name dropped from the ``post_step`` row -> red (refused input);
    ``seed_column_<k>`` accepted for ``post_step`` -> red (the second part)."""
    registry.register_module(_post_module(POST_PLAIN + ("k_a", "const.x")))
    got = _accepted(tmp_path, {"k": {}})
    (kernel,) = got.modules[0].kernels
    assert kernel.hook == "post_step"
    assert kernel.inputs == POST_PLAIN + ("k_a", "const.x")
    assert got.modules[0].optional["proposals"] == ((1, 0),)
    for i, x in enumerate(("seed_column_7", "z_refl", "sub_step", "dt_sub")):
        registry.register_module(_post_module(("status0", x), name=f"r{i}", module_id=51 + i))
        folder = tmp_path / f"refused{i}"
        folder.mkdir()
        direct, configured = _refusals(folder, {f"r{i}": {}})
        assert direct == configured == _input_message(f"r{i}", x, "post_step")


@pytest.mark.parametrize("outputs,accepted", [
    (("status", "reason", "z"), True), (("status", "reason"), True),
    ((), False), (("z",), False), (("status",), False), (("reason", "status", "z"), False),
    (("w_sink",), False), (("status", "reason", "x", "z"), False),
])
def test_post_step_outputs(sandbox, tmp_path, outputs, accepted):
    """A ``post_step`` kernel has the outputs ``(status, reason, z)`` or ``(status, reason)``,
    in that order, then its writes (``tests/test_module_post_contract.py``); any other head, or
    ``z`` after the writes, is refused naming the rule, through ``resolve_modules`` and
    ``load_config``.

    Mutant: the branch falls through to the ``vertical_velocity`` rule -> red (a one-output tuple
    accepted, a three-output tuple refused with the vertical message)."""
    registry.register_module(_post_module(("status0",), outputs=outputs))
    if accepted:
        got = _accepted(tmp_path, {"k": {}})
        assert got.modules[0].kernels[0].outputs == outputs
    else:
        direct, configured = _refusals(tmp_path, {"k": {}})
        assert direct == configured == _post_output_message("k", outputs)


def test_post_step_needs_status_proposal(sandbox, tmp_path):
    """A ``post_step`` kernel in a module that does not write ``status.proposal`` (and proposes
    nothing) is refused naming the resource.

    Mutant: the check dropped -> red (the module accepted)."""
    registry.register_module(_post_module(("status0",), writes=(), proposals=()))
    direct, configured = _refusals(tmp_path, {"k": {}})
    assert direct == configured == ("modules.k: kernel kern: a post_step kernel needs the "
                                    "resource status.proposal in resources().writes")


def test_post_step_refused_in_2d(sandbox, tmp_path):
    """A ``post_step`` kernel that reads the column bounds is refused in a 2-D run (the bounds do
    not exist there), through ``resolve_modules`` and through ``load_config`` on a 2-D YAML
    configuration; nothing is written beside the configuration.  The same module resolves in
    3-D.  (A 2-D kernel without them: ``tests/test_module_post_contract.py``.)

    Mutant: the 2-D check dropped -> red (the 2-D run accepted)."""
    registry.register_module(_post_module(("status0", "z_top", "z_bot")))
    path = _module_probe.with_modules(_yaml(tmp_path, None, three_d=False), {"k": {}})
    message = ("modules.k: kernel kern: a post_step kernel in a 2-D run cannot read z_top or "
               "z_bot or write z; valid: mode.Fdrift3D: true, or a kernel without them")
    with pytest.raises(ValueError) as configured:
        load_config(str(path))
    with pytest.raises(ValueError) as direct:
        registry.resolve_modules({"k": {}}, _facts("2d"))
    assert str(direct.value) == str(configured.value) == message
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.yaml"]
    folder = tmp_path / "three_d"
    folder.mkdir()
    _accepted(folder, {"k": {}})


# --- the backward rule -----------------------------------------------------------------------

@pytest.mark.parametrize("settings,side,outcome", [
    ({"bottom": "to_settled"}, "bottom", "to_settled"),
    ({"surface": "to_surfaced"}, "surface", "to_surfaced"),
    ({"surface": "to_retired", "bottom": "to_retired"}, "surface", "to_retired"),
])
def test_backward_with_an_absorbing_outcome_refused(sandbox, tmp_path, settings, side, outcome):
    """A backward 3-D run with an outcome other than ``clamp_alive`` is refused at resolve time,
    through ``resolve_modules`` and ``load_config``; the same module is accepted in a 2-D backward
    run and in a 3-D forward run, and both outcomes ``clamp_alive`` in a 3-D backward run.

    Mutant: the rule applied in 2-D -> red (2-D accepted no more)."""
    registry.register_module(Outcomes)
    raw = {"outcomes": settings}
    direct, configured = _refusals(tmp_path, raw, time_dir=-1.0)
    assert direct == configured == (
        f"modules.outcomes: the {side} outcome {outcome} cannot run backward (an absorbing "
        "outcome is not time-reversible); valid: clamp_alive at both boundaries in a backward run")
    _accepted(tmp_path, raw, three_d=False, time_dir=-1.0)
    _accepted(tmp_path, raw, time_dir=1.0)
    _accepted(tmp_path, {"outcomes": {}}, time_dir=-1.0)


def test_backward_rule_with_a_sinker(sandbox, tmp_path):
    """The same rule for a module with kernels; without an absorbing outcome it runs backward.

    Mutant: the rule only for modules without kernels -> red."""
    from tests._module_column import Sinker
    registry.register_module(Sinker)
    direct, configured = _refusals(tmp_path, {"sinker": {"bottom": "to_retired"}}, time_dir=-1.0)
    assert direct == configured
    assert "the bottom outcome to_retired cannot run backward" in direct
    _accepted(tmp_path, {"sinker": {}}, time_dir=-1.0)


def _backward_proposals_message(name, pairs):
    return (f"modules.{name}: the status proposals {pairs} cannot run backward (a proposed status "
            "change is not time-reversible); valid: a forward run")


def test_backward_refuses_proposals(sandbox, tmp_path):
    """A module with a ``post_step`` kernel and status proposals is refused in a backward run
    through ``resolve_modules`` and ``load_config``, the pairs printed as ``status/reason``
    names; the same module runs forward.  A module that only declares proposals (no
    ``post_step`` kernel, so nothing drives them) is accepted backward, 2-D and 3-D.  Order,
    each through ``resolve_modules``: (i) an absorbing outcome and proposals in a backward 3-D
    run give the outcome message; (ii) an invalid proposal (status 5) of a module with the
    backward policy ``allow`` and no outcome gives the proposals message; (iii) valid proposals
    and the backward policy ``refuse`` give this rule's message.

    Mutants: the rule before the outcome rule -> red in (i); the rule before the check of the
    proposals -> red in (ii) (it prints the unchecked pair); the ``refuse`` policy before the rule
    -> red in (iii); the rule for every module that declares proposals -> red (the
    declaration-only module refused); the pairs printed as integers -> red."""
    # a post_step kernel in a backward 3-D run
    registry.register_module(_post_module(("status0",), proposals=((1, 0), (6, 3))))
    direct, configured = _refusals(tmp_path, {"k": {}}, time_dir=-1.0)
    assert direct == configured == _backward_proposals_message("k", "alive/none, "
                                                               "surfaced/surface_hit")
    _accepted(tmp_path, {"k": {}}, time_dir=1.0)
    # proposals only (no post_step kernel) in a backward 2-D and 3-D run: accepted
    registry.register_module(Outcomes)
    raw = {"outcomes": {"proposals": [["alive", "none"]]}}
    folder = tmp_path / "two_d"
    folder.mkdir()
    got = _accepted(folder, raw, three_d=False, time_dir=-1.0)
    assert got.modules[0].optional["proposals"] == ((1, 0),)
    _accepted(folder, raw, three_d=False, time_dir=1.0)
    _accepted(folder, {"outcomes": {}}, three_d=False, time_dir=-1.0)
    folder = tmp_path / "three_d"
    folder.mkdir()
    _accepted(folder, {"outcomes": {"proposals": [["surfaced", "surface_hit"]]}},
              time_dir=-1.0)
    # (i) an absorbing outcome and proposals: the outcome message
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"outcomes": {"surface": "to_surfaced",
                                               "proposals": [["alive", "none"]]}},
                                 _facts(time_dir=-1.0))
    assert str(exc.value) == (
        "modules.outcomes: the surface outcome to_surfaced cannot run backward (an absorbing "
        "outcome is not time-reversible); valid: clamp_alive at both boundaries in a backward run")
    # (ii) an invalid proposal: the proposals message
    registry.register_module(_post_module(("status0",), proposals=((5, 0),), name="bad",
                                          module_id=51))
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"bad": {}}, _facts(time_dir=-1.0))
    assert str(exc.value).startswith(
        "modules.bad: proposals[0]: status 5 cannot be proposed by a module; valid: ")
    # (iii) valid proposals and the backward policy refuse: this rule's message
    registry.register_module(_post_module(("status0",), name="refusing", module_id=52,
                                          backward="refuse"))
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"refusing": {}}, _facts(time_dir=-1.0))
    assert str(exc.value) == _backward_proposals_message("refusing", "alive/none")


def test_backward_run_with_declared_proposals_only(sandbox, tmp_path, capsys):
    """A backward 3-D FESOM2 run whose module only declares the proposal ``surfaced`` /
    ``surface_hit`` (``Outcomes``: no kernel, no absorbing outcome) runs to its end and
    ``kelp info`` prints the module block, as before the ``post_step`` hook existed; the same
    run with a module whose ``post_step`` kernel proposes is refused by ``kelp run`` and
    ``kelp info`` before any output.

    Mutant: the backward rule for every module that declares proposals -> red (the
    declaration-only run refused)."""
    from kelp.cli.main import main
    from kelp.writers import load_trajectories
    from tests._column_mesh import column_config, column_files, seed_rows
    from tests._module_post import PostOnly
    registry.register_module(Outcomes)
    registry.register_module(PostOnly)
    sandbox.delenv("KELP_GENERATED_DIR", raising=False)
    mesh, data = column_files(tmp_path / "data", (0.0, 10.0, 25.0, 50.0), n_time=2)
    common = dict(dt=600.0, n_steps=2, mode={"time_dir": -1.0},
                  time_={"on_exhausted": "cycle"})
    cfg = column_config(tmp_path / "declared", mesh, data, seed_rows([1.0]),
                        modules={"outcomes": {"proposals": [["surfaced", "surface_hit"]]}},
                        **common)
    capsys.readouterr()
    assert main(["info", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "proposals:     surfaced/surface_hit" in out, out
    assert main(["run", str(cfg)]) == 0
    capsys.readouterr()
    t = load_trajectories(str(tmp_path / "declared" / "out.nc"))
    assert np.asarray(t["lon"]).shape == (1, 2)

    cfg = column_config(tmp_path / "driven", mesh, data, seed_rows([1.0]),
                        modules={"post_only": {"kernel": "surface"}}, **common)
    want = _backward_proposals_message("post_only", "surfaced/surface_hit")
    from tests._info_refusal import info_error
    assert info_error(cfg) == want
    with refusal(ValueError) as exc:
        main(["run", str(cfg)])
    assert str(exc.value) == want
    assert not (tmp_path / "driven" / "out.nc").exists()


# --- whether the column step is active -------------------------------------------------------

def test_column_active(sandbox, tmp_path, monkeypatch):
    """Active in 3-D with a writer of ``velocity.vertical``, ``boundary.surface`` or
    ``boundary.bottom``; not in 2-D, not without modules, not with ``Probe``.
    ``column_active_config`` gives the same answer from the configuration and returns False for
    an empty section without calling ``resolve_config``.

    Mutant: the 3-D condition dropped -> red."""
    registry.register_module(make_module("v", 50, writes=("velocity.vertical",)))
    registry.register_module(Outcomes)
    registry.register_module(Probe)
    active = [{"v": {}}, {"outcomes": {"surface": "to_surfaced"}},
              {"outcomes": {"bottom": "to_settled"}}, {"v": {}, "probe": {}}]
    for raw in active:
        assert registry.column_active(registry.resolve_modules(raw, _facts())) is True, raw
        assert registry.column_active(registry.resolve_modules(raw, _facts("2d"))) is False, raw
        folder = tmp_path / f"c{len(list(tmp_path.iterdir()))}"
        folder.mkdir()
        assert registry.column_active_config(load_config(_yaml(folder, raw))) is True, raw
        assert registry.column_active_config(load_config(_yaml(folder, raw, three_d=False))) is False
    assert registry.column_active(registry.resolve_modules({"probe": {}}, _facts())) is False
    assert registry.column_active(registry.resolve_modules({"outcomes": {}}, _facts())) is False
    assert registry.column_active(None) is False

    def boom(config):
        raise AssertionError("resolve_config called")
    monkeypatch.setattr(registry, "resolve_config", boom)
    for modules in ({}, None):
        assert registry.column_active_config(types.SimpleNamespace(modules=modules)) is False
    assert registry.column_active_config(types.SimpleNamespace()) is False


# --- the preflight types ---------------------------------------------------------------------

def _context(**kw):
    calls = []
    fields = dict(mesh_type="fesom2", backend="numba", vertical="z_level",
                  z_levels=np.array([0.0, 10.0, 30.0]), depth=np.array([30.0, 25.0]), Dmin=1.0,
                  z0b_min=0.001, dt=600.0, time_dir=1.0, integrator="euler", time_units="seconds",
                  calendar=None, t_first=0.0, t_last=86400.0, az_enabled=False, az_const=0.0,
                  var_az=None, n_particles=2, particle_offset=0,
                  release_step=np.array([0, 3], dtype=np.int64),
                  modules={"sinker": {"w": 0.001}}, diffusion_seed=12345,
                  _seed_column=lambda k: calls.append(("seed_column", k)) or np.full(2, float(k)),
                  _first_record=lambda: calls.append(("first_record",)) or "payload",
                  _dz_min=lambda lo, hi: calls.append(("dz_min", lo, hi)) or 10.0)
    fields.update(kw)
    return api.PreflightContext(**fields), calls


def test_preflight_types():
    """The five types are frozen; ``Preflight.constants`` is read-only and a copy; the action of a
    ``SubstepGuard`` is ``set`` or ``warn``; ``n_sub`` is an integer >= 1 (NumPy's included,
    ``bool`` refused); the context's three methods call what the engine supplied; its arrays and
    mapping are read-only.

    Mutants: ``frozen=True`` dropped from one type; the constants stored as given; the action
    unchecked; ``bool`` accepted as an integer -> red."""
    constants = {"w": 0.001}
    pf = api.Preflight(n_sub=np.int64(3), substep_guards=[api.SubstepGuard("g", 60.0, "set")],
                       outer_guards=(api.OuterGuard("o", 3600.0),), constants=constants)
    assert pf.n_sub == 3 and type(pf.n_sub) is int
    assert pf.substep_guards == (api.SubstepGuard("g", 60.0, "set", ""),)
    assert pf.outer_guards[0].detail == ""
    constants["w"] = 9.0
    assert pf.constants["w"] == 0.001
    with pytest.raises(TypeError):
        pf.constants["w"] = 1.0
    default = api.Preflight()
    assert (default.n_sub, default.substep_guards, default.outer_guards) == (1, (), ())
    assert dict(default.constants) == {}
    context, calls = _context()
    for obj, attr in ((pf, "n_sub"), (api.SubstepGuard("g", 1.0, "warn"), "action"),
                      (api.OuterGuard("o", 1.0), "dt_max"), (api.RunSubsteps(2, 300.0), "n_sub"),
                      (context, "dt")):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(obj, attr, 1)
    with pytest.raises(ValueError, match="action 'always'; valid: set, warn"):
        api.SubstepGuard("g", 60.0, "always")
    for bad in (True, np.bool_(True), 2.0, "2", None):
        with pytest.raises(TypeError, match="n_sub"):
            api.Preflight(n_sub=bad)
    for bad in (0, -1, np.int32(0)):
        with pytest.raises(ValueError, match="n_sub"):
            api.Preflight(n_sub=bad)
    with pytest.raises(TypeError, match="substep_guards"):
        api.Preflight(substep_guards=(api.OuterGuard("o", 1.0),))
    with pytest.raises(TypeError, match="outer_guards"):
        api.Preflight(outer_guards=(api.SubstepGuard("g", 1.0, "set"),))
    with pytest.raises(TypeError, match="constants"):
        api.Preflight(constants=[("w", 1.0)])
    assert context.diffusion_seed == 12345
    assert np.array_equal(context.seed_column(8), [8.0, 8.0])
    assert context.first_record() == "payload"
    assert context.dz_min(0.0, 30.0) == 10.0
    assert calls == [("seed_column", 8), ("first_record",), ("dz_min", 0.0, 30.0)]
    for array in (context.z_levels, context.depth, context.release_step):
        with pytest.raises(ValueError):
            array[0] = 1
    with pytest.raises(TypeError):
        context.modules["x"] = {}
    sigma, _ = _context(z_levels=None, vertical="sigma")
    assert sigma.z_levels is None


# --- the reserved name -----------------------------------------------------------------------

@pytest.mark.parametrize("name", ["column", "column_az"])
def test_reserved_column_name(sandbox, name):
    """``column`` and every name starting with ``column_`` are refused through ``register_module``
    and through the load of a built-in module; ``columnist`` is accepted.

    Mutants: the check only in ``register_module`` (the built-in case red); ``startswith("column")``
    (``columnist`` refused) -> red."""
    message = (f"modules: module class Module_{name}: the name {name!r} is reserved for the vertical "
               "column step's attributes (column_*); valid: a name that is not column and does not "
               "start with column_")
    with pytest.raises(ValueError) as exc:
        registry.register_module(make_module(name, 60))
    assert str(exc.value) == message
    sandbox.setattr(_module_probe, "Reserved", make_module(name, 61), raising=False)
    sandbox.setattr(registry, "BUILTIN_MODULES", {name: "tests._module_probe:Reserved"})
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({name: {}}, _facts())
    assert str(exc.value) == message
    registry.register_module(make_module("columnist", 62))
    assert "columnist" in registry.known_modules()


# --- property names that are hook inputs -------------------------------------------------------

def _reserved_property(name, prop):
    return (f"modules.{name}: property {prop!r}: the name is reserved (an input of a hook, or "
            "seed_column_<k>)")


@pytest.mark.parametrize("prop", ["dt", "z_top", "pid", "seed_column_7", "seed_column_foo"])
def test_property_named_as_a_hook_input_refused(sandbox, tmp_path, prop):
    """A property named as a fixed input of a hook (of any hook) or starting with ``seed_column_``
    is refused when the modules are resolved, through ``resolve_modules`` and ``load_config`` (so
    before any output and in ``kelp info``): a kernel input of that name reads the hook's own value
    or the seed file, never the property.

    Mutant: the check dropped -> red (the property accepted)."""
    registry.register_module(make_module("k", 50, props=(prop,)))
    direct, configured = _refusals(tmp_path, {"k": {}})
    assert direct == configured == _reserved_property("k", prop)


@pytest.mark.parametrize("prop", ["dt", "z_top", "seed_column_7", "seed_column_foo"])
def test_property_named_as_a_hook_input_read_by_a_kernel_refused(sandbox, tmp_path, prop):
    """The same refusal when a kernel reads the property: ``dt`` and ``seed_column_7`` by an init
    kernel (else the scalar step or the seed file's column 7 reaches the kernel), ``z_top`` by a
    vertical velocity term (else the scalar top of the column), ``seed_column_foo`` by an init
    kernel (else the preflight's seed-file error, not this message).

    Mutant: the check dropped -> red (the module accepted)."""
    if prop == "z_top":
        registry.register_module(_vertical_module(("t", prop), props=(prop,)))
    else:
        registry.register_module(_init_module(("t", prop), props=("k_a", prop)))
    direct, configured = _refusals(tmp_path, {"k": {}})
    assert direct == configured == _reserved_property("k", prop)


@pytest.mark.parametrize("prop", ["dt_scale", "z_top_m", "pid_a", "seed_column", "seed_columns"])
def test_property_not_a_hook_input_accepted(sandbox, tmp_path, prop):
    """Names that only begin like a hook input, and ``seed_column`` without the underscore, are
    accepted.

    Mutant: a prefix rule for the fixed names (``dt_scale`` refused) -> red."""
    registry.register_module(make_module("k", 50, props=(prop,)))
    got = _accepted(tmp_path, {"k": {}})
    assert [p.name for p in got.properties] == [prop]
