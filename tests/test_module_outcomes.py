"""The boundary outcomes and status proposals of physics modules in the registry
(``kelp.engine.registry``): their checks against the resources, the declared
status and reason codes of a run, whether the run needs failure reasons, and
the ``kelp info`` lines.

Each test names the mutant of the source that turns it red.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from kelp.api import Boundaries, KernelSpec, Outcome, ParticleStatus, PropertySpec
from kelp.core.config import AppConfig, MeshConfig, ModeConfig, NumericsConfig, TimeConfig
from kelp.engine import registry
from kelp.engine.capabilities import RunFacts, run_facts
from kelp.engine.status import declared_codes
from tests._module_probe import Outcomes, Probe, make_module, outcomes_resolved
from tests.test_module_registry import PROBE_BLOCK


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with no runtime module; restored after the test."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    return monkeypatch


def _facts(max_age=False):
    return RunFacts(backend="numba", mesh="fesom2", vertical="2d", integrator="rk2",
                    diffusion="off", composition=None, time_dir=1.0, max_age=max_age)


_UNSET = object()


def _raw(name, module_id, *, boundaries=_UNSET, proposals=_UNSET, writes=()):
    """A registered module (subclass of :class:`Outcomes`) whose ``boundaries()`` and
    ``proposals()`` return the given objects as they are, ``None`` included (not given:
    the Outcomes default)."""
    members = {"name": name, "module_id": module_id}
    if boundaries is not _UNSET:
        members["boundaries"] = lambda self: boundaries
    if proposals is not _UNSET:
        members["proposals"] = lambda self: proposals
    cls = type(f"Raw_{name}", (Outcomes,), members)
    registry.register_module(cls)
    return {name: {"writes": list(writes)}}


# --- defaults --------------------------------------------------------------------------------

def test_default_boundaries_and_proposals(sandbox):
    """A module without either method gets the defaults, declares the base codes and
    needs no reasons. Mutant: the default of ``proposals`` is ``None``."""
    registry.register_module(Probe)
    got = registry.resolve_modules({"probe": {}}, _facts())
    opt = got.modules[0].optional
    assert opt["boundaries"] == Boundaries()
    assert opt["proposals"] == ()
    assert type(opt["proposals"]) is tuple
    assert got.declared == declared_codes(False)
    assert got.needs_reasons is False


def test_optional_table_without_the_two_keys(sandbox):
    """With an optional table that holds neither key, an Outcomes module that states
    nothing resolves with the base codes, and ``optional`` holds only the table's key.
    Mutant: ``optional["boundaries"]`` read without the default (``KeyError``)."""
    sandbox.setattr(registry, "OPTIONAL_METHODS", {"later_method": lambda m: "default"})
    got = outcomes_resolved()
    assert got.declared == declared_codes(False)
    assert got.needs_reasons is False
    assert dict(got.modules[0].optional) == {"later_method": "default"}


# --- outcomes ----------------------------------------------------------------------------------

@pytest.mark.parametrize("settings,max_age,statuses", [
    (dict(surface="to_surfaced"), False, (1, 2, 3, 4, 6)),
    (dict(bottom="to_settled"), False, (1, 2, 3, 4, 7)),
    (dict(surface="to_retired"), False, (1, 2, 3, 4, 8)),
    (dict(bottom="to_retired"), False, (1, 2, 3, 4, 8)),
    (dict(surface="to_surfaced", bottom="to_settled"), False, (1, 2, 3, 4, 6, 7)),
    (dict(surface="to_retired", bottom="to_settled"), False, (1, 2, 3, 4, 7, 8)),
    (dict(surface="to_surfaced"), True, (1, 2, 3, 4, 5, 6)),
    (dict(), True, (1, 2, 3, 4, 5)),
])
def test_outcomes_declare_statuses(sandbox, settings, max_age, statuses):
    """Each non-default outcome declares its status; ``max_age`` adds EXPIRED; the
    reasons stay the base ones. Mutant: ``_OUTCOME_STATUS`` maps ``TO_RETIRED`` to 5."""
    got = outcomes_resolved(max_age=max_age, **settings)
    assert got.declared.statuses == statuses
    assert got.declared.reasons == (0, 1, 2, 3, 4)
    b = got.modules[0].optional["boundaries"]
    assert b == Boundaries(surface=Outcome[settings.get("surface", "clamp_alive").upper()],
                           bottom=Outcome[settings.get("bottom", "clamp_alive").upper()])


@pytest.mark.parametrize("settings,message", [
    (dict(surface="to_settled", writes=["boundary.surface"]),
     "modules.outcomes: the surface outcome to_settled is not accepted; valid at the surface: "
     "clamp_alive, to_surfaced, to_retired"),
    (dict(bottom="to_surfaced", writes=["boundary.bottom"]),
     "modules.outcomes: the bottom outcome to_surfaced is not accepted; valid at the bottom: "
     "clamp_alive, to_settled, to_retired"),
])
def test_outcome_side_rules(sandbox, settings, message):
    """An outcome of the other side is refused, naming the valid ones. Mutant: one
    accepted set for both sides."""
    with pytest.raises(ValueError) as exc:
        outcomes_resolved(**settings)
    assert str(exc.value) == message


@pytest.mark.parametrize("settings,message", [
    (dict(surface="to_surfaced", writes=[]),
     "modules.outcomes: the surface outcome to_surfaced needs the resource boundary.surface "
     "in resources().writes"),
    (dict(writes=["boundary.surface"]),
     "modules.outcomes: writes boundary.surface but states the surface outcome clamp_alive; "
     "valid: to_surfaced or to_retired with that resource, or neither"),
    (dict(bottom="to_settled", writes=[]),
     "modules.outcomes: the bottom outcome to_settled needs the resource boundary.bottom "
     "in resources().writes"),
    (dict(writes=["boundary.bottom"]),
     "modules.outcomes: writes boundary.bottom but states the bottom outcome clamp_alive; "
     "valid: to_settled or to_retired with that resource, or neither"),
])
def test_outcome_resource_coupling(sandbox, settings, message):
    """A non-default outcome needs its resource and the resource needs a non-default
    outcome, on both sides. Mutant: either direction removed (two cases red each)."""
    with pytest.raises(ValueError) as exc:
        outcomes_resolved(**settings)
    assert str(exc.value) == message


@pytest.mark.parametrize("value,message", [
    ({"surface": Outcome.CLAMP_ALIVE}, "modules.raw: boundaries must return a Boundaries, got dict"),
    (Boundaries(surface=1), "modules.raw: boundaries.surface must be an Outcome, got int"),
    (Boundaries(bottom=0), "modules.raw: boundaries.bottom must be an Outcome, got int"),
    (Boundaries(surface=True), "modules.raw: boundaries.surface must be an Outcome, got bool"),
    (None, "modules.raw: boundaries must return a Boundaries, got NoneType"),
    (Boundaries(surface=ParticleStatus.ALIVE),
     "modules.raw: boundaries.surface must be an Outcome, got kelp.core.particles.ParticleStatus"),
    (Boundaries(bottom=np.int64(2)),
     "modules.raw: boundaries.bottom must be an Outcome, got numpy.int64"),
    # both fields wrong: the type of every field is checked before the side rules
    (Boundaries(surface=Outcome.TO_SETTLED, bottom=1),
     "modules.raw: boundaries.bottom must be an Outcome, got int"),
])
def test_boundaries_types(sandbox, value, message):
    """A dict, ``None``, a plain integer, another ``IntEnum`` and a NumPy integer are
    refused with ``TypeError``; a wrong type wins over a wrong side. Mutants:
    ``isinstance(v, int)`` in place of ``isinstance(v, Outcome)``; the side rule of a
    field checked before the type of the other field."""
    raw = _raw("raw", 43, boundaries=value)
    with pytest.raises(TypeError) as exc:
        registry.resolve_modules(raw, _facts())
    assert str(exc.value) == message


# --- proposals ---------------------------------------------------------------------------------

_VALID_STATUSES = ("valid: alive (1), beached (2), outside (3), surfaced (6), settled (7), "
                   "retired (8)")


@pytest.mark.parametrize("value,stored", [
    (((1, 0),), ((1, 0),)),
    ([(6, 3), (1, 0), (6, 3)], ((1, 0), (6, 3))),
    (((np.int64(2), np.int8(4)), (8, 2), (3, 1)), ((2, 4), (3, 1), (8, 2))),
])
def test_proposals_accepted_and_canonical(sandbox, value, stored):
    """Accepted proposals are stored as the sorted tuple of unique ``(int, int)`` pairs
    (a list and NumPy integers accepted). Mutant: the duplicates kept."""
    raw = _raw("raw", 43, proposals=value, writes=["status.proposal"])
    got = registry.resolve_modules(raw, _facts())
    opt = got.modules[0].optional["proposals"]
    assert opt == stored
    assert type(opt) is tuple
    for pair in opt:
        assert type(pair) is tuple and all(type(c) is int for c in pair)


def test_proposals_enum_members_stored_as_int(sandbox):
    """``IntEnum`` members (the Outcomes module returns them) are stored as ``int``.
    Mutant: the members stored as they are."""
    got = outcomes_resolved(proposals=[("surfaced", "out_of_bounds"), ("alive", "none")])
    opt = got.modules[0].optional["proposals"]
    assert opt == ((1, 0), (6, 2))
    assert all(type(c) is int for pair in opt for c in pair)


@pytest.mark.parametrize("value,exc_type,message", [
    (((5, 0),), ValueError,
     f"modules.raw: proposals[0]: status 5 cannot be proposed by a module; {_VALID_STATUSES}"),
    (((4, 0),), ValueError,
     f"modules.raw: proposals[0]: status 4 cannot be proposed by a module; {_VALID_STATUSES}"),
    (((1, 0), (0, 0)), ValueError,
     f"modules.raw: proposals[1]: status 0 cannot be proposed by a module; {_VALID_STATUSES}"),
    (((1, 13),), ValueError,
     "modules.raw: proposals[0]: reason 13 is not written by this version of KELP; valid: 0-12"),
    (((1, -1),), ValueError,
     "modules.raw: proposals[0]: reason -1 is not written by this version of KELP; valid: 0-12"),
    (((True, 0),), TypeError,
     "modules.raw: proposals[0] must be a (status, reason) pair of integers, got (True, 0)"),
    (((1, np.bool_(False)),), TypeError,
     "modules.raw: proposals[0] must be a (status, reason) pair of integers, got "
     f"{(1, np.bool_(False))!r}"),
    (((1,),), TypeError,
     "modules.raw: proposals[0] must be a (status, reason) pair of integers, got (1,)"),
    (([1, 0],), TypeError,
     "modules.raw: proposals[0] must be a (status, reason) pair of integers, got [1, 0]"),
    (((1.0, 0),), TypeError,
     "modules.raw: proposals[0] must be a (status, reason) pair of integers, got (1.0, 0)"),
    ({(1, 0)}, TypeError,
     "modules.raw: proposals must return a tuple of (status, reason) pairs, got set"),
    (None, TypeError,
     "modules.raw: proposals must return a tuple of (status, reason) pairs, got NoneType"),
])
def test_proposals_checked(sandbox, value, exc_type, message):
    """Out-of-range codes are refused with ``ValueError``, the wrong shape or type with
    ``TypeError``. Mutants: ``EXPIRED`` in ``PROPOSABLE`` (the 5 case); the ``bool``
    test removed (the ``True`` case is accepted as status 1)."""
    raw = _raw("raw", 43, proposals=value, writes=["status.proposal"])
    with pytest.raises(exc_type) as exc:
        registry.resolve_modules(raw, _facts())
    assert str(exc.value) == message


@pytest.mark.parametrize("value", [(), []])
def test_proposals_empty_canonical(sandbox, value):
    """An empty tuple or list without ``status.proposal`` is accepted and stored as ``()``;
    the Outcomes default is the same. Mutant: the list stored as it is."""
    raw = _raw("raw", 43, proposals=value)
    opt = registry.resolve_modules(raw, _facts()).modules[0].optional["proposals"]
    assert opt == () and type(opt) is tuple
    opt = outcomes_resolved().modules[0].optional["proposals"]
    assert opt == () and type(opt) is tuple


@pytest.mark.parametrize("value,writes,message", [
    (((1, 0),), [],
     "modules.raw: proposals need the resource status.proposal in resources().writes"),
    ((), ["status.proposal"], "modules.raw: writes status.proposal but proposes nothing"),
    ([], ["status.proposal"], "modules.raw: writes status.proposal but proposes nothing"),
])
def test_proposal_resource_coupling(sandbox, value, writes, message):
    """Proposals need ``status.proposal`` and ``status.proposal`` needs proposals.
    Mutant: the second direction removed."""
    raw = _raw("raw", 43, proposals=value, writes=writes)
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules(raw, _facts())
    assert str(exc.value) == message


@pytest.mark.parametrize("proposals,statuses,reasons", [
    ([("surfaced", "surface_hit")], (1, 2, 3, 4, 6), (0, 1, 2, 3, 4)),
    ([("alive", "none")], (1, 2, 3, 4), (0, 1, 2, 3, 4)),
    ([("retired", "bottom_hit"), ("settled", "none")], (1, 2, 3, 4, 7, 8), (0, 1, 2, 3, 4)),
])
def test_proposal_statuses_declared(sandbox, proposals, statuses, reasons):
    """The status of each proposal is declared; ``(alive, none)`` declares nothing new.
    Mutant: proposal statuses not added to ``declared``."""
    got = outcomes_resolved(proposals=proposals)
    assert got.declared.statuses == statuses
    assert got.declared.reasons == reasons


@pytest.mark.parametrize("max_age,statuses", [
    (False, (1, 2, 3, 4, 6, 7, 8)),
    (True, (1, 2, 3, 4, 5, 6, 7, 8)),
])
def test_outcomes_and_proposals_together(sandbox, max_age, statuses):
    """Outcomes on both sides and proposals with a module status declare all of them
    (with EXPIRED under ``max_age``). Mutant: the proposal statuses taken only when no
    outcome is stated (``if not statuses: statuses = [s for s, _ in props]``)."""
    got = outcomes_resolved(surface="to_surfaced", bottom="to_settled",
                            proposals=[("retired", "bottom_hit"), ("alive", "none")],
                            max_age=max_age)
    assert got.declared.statuses == statuses
    assert got.declared.reasons == (0, 1, 2, 3, 4)
    assert got.needs_reasons is True
    assert got.modules[0].optional["proposals"] == ((1, 0), (8, 4))


# --- several modules ------------------------------------------------------------------------

class _Proposer(Outcomes):
    """A second module that only proposes (``status.proposal`` has many writers)."""
    name = "zprop"
    module_id = 44


def _two(sandbox, second, settings=None, max_age=False):
    registry.register_module(Outcomes)
    registry.register_module(second)
    raw = {"outcomes": {"surface": "to_surfaced", "bottom": "to_settled"},
           second.name: settings or {}}
    return registry.resolve_modules(raw, _facts(max_age=max_age))


def test_two_modules_union_and_any(sandbox):
    """The Outcomes module with a module that writes ``velocity.vertical`` only (named so
    that it comes first): the declared codes are the union, the reasons are needed because
    one module needs them, and the outcomes line stands only under the stating module.
    Mutants: ``all`` in place of ``any`` over the modules; the statuses of the first module
    by name only."""
    climber = make_module("climber", 51, writes=("velocity.vertical",))
    got = _two(sandbox, climber)
    assert got.declared.statuses == (1, 2, 3, 4, 6, 7)
    assert got.declared.reasons == (0, 1, 2, 3, 4)
    assert got.needs_reasons is True
    lines = registry.info_lines(got)
    order = [m.name for m in got.modules]
    assert sorted(order) == ["climber", "outcomes"]
    blocks = {
        "climber": [
            "    climber 1.0 (id 51)",
            "      properties:    none",
            "      writes:        velocity.vertical",
            "      reads:         none",
            "      backward:      allow",
            "      capability:    allowed (row default)",
        ],
        "outcomes": [
            "    outcomes 1.0 (id 142)",
            "      properties:    none",
            "      writes:        boundary.bottom, boundary.surface",
            "      reads:         none",
            "      backward:      allow",
            "      capability:    allowed (row default)",
            "      outcomes:      surface to_surfaced, bottom to_settled",
        ],
    }
    assert lines == ([f"  Modules:           {', '.join(order)}"]
                     + [ln for n in order for ln in blocks[n]]
                     + ["    statuses:        alive beached outside not_released surfaced settled",
                        "    failure reasons: tracked (the modules need them)"])


def test_two_modules_without_statements_need_no_reasons(sandbox):
    """Two modules that state nothing need no reasons and declare the base codes; the
    block has neither trailing line. Mutant: ``needs_reasons`` true for any module run."""
    registry.register_module(Probe)
    registry.register_module(make_module("climber", 51, writes=("velocity.vertical",)))
    got = registry.resolve_modules({"climber": {}, "probe": {}}, _facts())
    assert got.needs_reasons is False
    assert got.declared == declared_codes(False)
    assert not any(ln.startswith(("    statuses:", "    failure reasons:"))
                   for ln in registry.info_lines(got))


@pytest.mark.parametrize("max_age,statuses", [
    (False, (1, 2, 3, 4, 6, 7, 8)),
    (True, (1, 2, 3, 4, 5, 6, 7, 8)),
])
def test_two_stating_modules_union(sandbox, max_age, statuses):
    """The Outcomes module (outcomes, sorted first) and a second module that only proposes
    ``retired`` with a reason: both statuses and the union of the reasons are declared, and
    the proposals line stands only under the proposing module. Mutant: the statuses of the
    first module by name only (``retired`` lost)."""
    got = _two(sandbox, _Proposer, {"proposals": [["retired", "bottom_hit"]]}, max_age=max_age)
    assert got.declared.statuses == statuses
    assert got.declared.reasons == (0, 1, 2, 3, 4)
    assert got.needs_reasons is True
    order = [m.name for m in got.modules]
    assert sorted(order) == ["outcomes", "zprop"]
    blocks = {
        "outcomes": [
            "    outcomes 1.0 (id 142)",
            "      properties:    none",
            "      writes:        boundary.bottom, boundary.surface",
            "      reads:         none",
            "      backward:      allow",
            "      capability:    allowed (row default)",
            "      outcomes:      surface to_surfaced, bottom to_settled",
        ],
        "zprop": [
            "    zprop 1.0 (id 44)",
            "      properties:    none",
            "      writes:        status.proposal",
            "      reads:         none",
            "      backward:      allow",
            "      capability:    allowed (row default)",
            "      proposals:     retired/bottom_hit",
        ],
    }
    names = ["alive", "beached", "outside", "not_released"] + (["expired"] if max_age else [])
    assert registry.info_lines(got) == (
        [f"  Modules:           {', '.join(order)}"]
        + [ln for n in order for ln in blocks[n]]
        + ["    statuses:        " + " ".join(names + ["surfaced", "settled", "retired"]),
           "    failure reasons: tracked (the modules need them)"])


# --- reasons -----------------------------------------------------------------------------------

@pytest.mark.parametrize("settings,expected", [
    (dict(surface="to_surfaced"), True),
    (dict(surface="to_retired"), True),
    (dict(bottom="to_settled"), True),
    (dict(bottom="to_retired"), True),
    (dict(proposals=[("alive", "none")]), True),
    (dict(), False),
])
def test_needs_reasons_both_ways(sandbox, settings, expected):
    """True for each non-default outcome and for non-empty proposals; false for
    default boundaries with empty proposals. Mutant: ``needs_reasons`` from outcomes
    only (the proposals case red)."""
    assert outcomes_resolved(**settings).needs_reasons is expected


def test_needs_reasons_false_for_probe(sandbox):
    """Mutant: ``needs_reasons`` always true."""
    registry.register_module(Probe)
    assert registry.resolve_modules({"probe": {}}, _facts()).needs_reasons is False


@pytest.mark.parametrize("inputs,expected", [
    (("reason0",), True), (("z", "reason"), True), (("z",), False), ((), False),
])
def test_needs_reasons_kernel_inputs(sandbox, inputs, expected):
    """A kernel whose inputs name ``reason0`` or ``reason`` needs reasons (with an undriven
    hook patched as driven, so the module needs no proposal). Mutant: the kernel clause
    removed."""
    sandbox.setattr(registry, "DRIVEN_HOOKS", frozenset({"base_velocity"}))
    registry.register_module(make_module("k", 50, kernels=(KernelSpec("base_velocity", print,
                                                                          inputs=inputs),)))
    got = registry.resolve_modules({"k": {}}, _facts())
    assert got.needs_reasons is expected
    assert got.declared == declared_codes(False)


def test_reason_of_update_state_tracks_nothing(sandbox):
    """An ``update_state`` kernel may read ``reason`` in a run that tracks no reasons: no module
    gives one there, so the run stays without the ``failure_reason`` output.

    Mutant: the exception of the hook removed -> red."""
    book = KernelSpec("update_state", print, inputs=("reason", "n"), outputs=("n",))
    registry.register_module(make_module("k", 50, kernels=(book,),
                                         props=(PropertySpec("n", "int32"),)))
    assert registry.resolve_modules({"k": {}}, _facts()).needs_reasons is False


# --- run facts ---------------------------------------------------------------------------------

def test_run_facts_max_age(sandbox):
    """``max_age`` follows ``time.max_age_days``; a config without ``time`` gives False;
    ``describe()`` does not mention it; the declared codes of a resolved config carry
    EXPIRED. Mutant: ``max_age`` always False."""
    base = dict(mode=ModeConfig(), mesh=MeshConfig(type="fesom2"),
                numerics=NumericsConfig(integrator="rk2"))
    without = run_facts(AppConfig(**base))
    with_age = run_facts(AppConfig(time=TimeConfig(max_age_days=2.0), **base))
    assert without.max_age is False
    assert with_age.max_age is True
    bare = SimpleNamespace(**base)
    assert run_facts(bare).max_age is False
    assert with_age.describe() == without.describe() == (
        "backend numba, mesh fesom2, vertical 2d, integrator rk2, diffusion off")
    registry.register_module(Outcomes)
    cfg = AppConfig(time=TimeConfig(max_age_days=2.0), **base)
    cfg.modules = {"outcomes": {"surface": "to_surfaced"}}
    assert registry.resolve_config(cfg).declared.statuses == (1, 2, 3, 4, 5, 6)


def test_run_facts_max_age_default():
    """The new field defaults to False, so a construction without it stays valid.
    Mutant: the field without a default (``TypeError``)."""
    facts = RunFacts(backend="numba", mesh="fesom2", vertical="2d", integrator="rk2",
                     diffusion="off", composition=None, time_dir=1.0)
    assert facts.max_age is False


# --- kelp info lines ---------------------------------------------------------------------------

def test_info_lines_unchanged_without_statements(sandbox):
    """The block of a module that states nothing is the earlier block, for the Probe
    module and for an Outcomes module with its defaults (with ``max_age`` too).
    Mutants: the outcomes line always printed; the statuses line printed from
    ``declared`` without the module-status condition."""
    registry.register_module(Probe)
    got = registry.resolve_modules({"probe": {}}, _facts(max_age=True))
    assert registry.info_lines(got) == PROBE_BLOCK
    got = outcomes_resolved(max_age=True)
    assert registry.info_lines(got) == [
        "  Modules:           outcomes",
        "    outcomes 1.0 (id 142)",
        "      properties:    none",
        "      writes:        none",
        "      reads:         none",
        "      backward:      allow",
        "      capability:    allowed (row default)",
    ]


def test_info_lines_with_statements(sandbox):
    """Outcomes and proposals after the module's capability line; the declared
    statuses and the reasons at the end of the block. Mutant: the proposals line
    dropped; the reasons line printed without ``needs_reasons``."""
    got = outcomes_resolved(surface="to_surfaced", proposals=[("alive", "none")], max_age=True)
    assert registry.info_lines(got) == [
        "  Modules:           outcomes",
        "    outcomes 1.0 (id 142)",
        "      properties:    none",
        "      writes:        boundary.surface, status.proposal",
        "      reads:         none",
        "      backward:      allow",
        "      capability:    allowed (row default)",
        "      outcomes:      surface to_surfaced, bottom clamp_alive",
        "      proposals:     alive/none",
        "    statuses:        alive beached outside not_released expired surfaced",
        "    failure reasons: tracked (the modules need them)",
    ]


def test_info_lines_proposals_only(sandbox):
    """Proposals that declare no module status print the proposals and the reasons
    line, no outcomes line and no statuses line. Mutant: the statuses line printed
    whenever a module states something."""
    got = outcomes_resolved(proposals=[("alive", "none"), ("beached", "out_of_bounds")])
    lines = registry.info_lines(got)
    assert lines[7:] == [
        "      proposals:     alive/none, beached/out_of_bounds",
        "    failure reasons: tracked (the modules need them)",
    ]
