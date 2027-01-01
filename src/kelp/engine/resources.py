"""The resources physics modules write and read, the run order they give,
and the rules for pairs of modules.

A module declares the resources it writes and reads
(``kelp.api.Resources``).  A single-writer resource takes one writer per
run; a multi-writer resource takes any number (the core combines what they
write).  Every property ``p`` a module declares is the single-writer
resource ``extras.<p>``, written by that module alone; a module may read
``extras.<p>`` when an active module declares ``p`` or ``p`` is a core
property (:data:`CORE_PROPERTIES`).

The run order puts the writer of a single-writer resource before every
other module that reads it; ties are broken by name.  A cycle of reads
and writes is refused, naming its members.

A pair rule (:data:`PAIR_RULES`) refuses two modules together, or a module
with a fact of the run.  The table is read at call time.

This module imports only the standard library.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass
from types import MappingProxyType
from typing import (Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set,
                    Tuple, Union)

__all__ = ["CORE_PROPERTIES", "MULTI_WRITER", "PAIR_RULES", "PROPERTY_PREFIX", "RESOURCE_DOCS",
           "SINGLE_WRITER", "FactSel", "MASKED_PRIMARY_ADD_REASON", "MASKED_PRIMARY_LOCK_REASON",
           "ModuleSel", "PairRule",
           "PrimaryMaskSel", "WriterSel",
           "check_pair_rules", "check_writers_and_reads", "matching_pair_rules", "module_writes",
           "order_modules"]

#: the prefix of the resource of a property: ``extras.<property name>``
PROPERTY_PREFIX = "extras."
#: resources with at most one writer per run
SINGLE_WRITER = frozenset({"velocity.base", "velocity.lock", "boundary.surface",
                           "boundary.bottom", "status.initial", "diffusion.kh_scale"})
#: resources any number of modules may write (the core combines them)
MULTI_WRITER = frozenset({"velocity.add", "velocity.vertical", "status.proposal"})
#: one line per resource (docs and kelp info read it); its keys are exactly SINGLE_WRITER | MULTI_WRITER
RESOURCE_DOCS: Mapping[str, str] = MappingProxyType({
    "velocity.base": "the base horizontal velocity, in place of the velocity read from the input",
    "velocity.lock": "a velocity a particle is locked to, in place of the flow",
    "boundary.surface": "the rule at the sea surface",
    "boundary.bottom": "the rule at the sea floor",
    "status.initial": "the initial status and reason of a particle",
    "diffusion.kh_scale": "a factor on the horizontal diffusivity",
    "velocity.add": "a velocity added to the flow",
    "velocity.vertical": "a vertical velocity added to the flow",
    "status.proposal": "a proposed change of the status of a particle",
})
#: core properties: readable as ``extras.<name>``, never writable by a module
CORE_PROPERTIES = frozenset({"wet_streak"})


@dataclass(frozen=True)
class ModuleSel:
    """Selects the module ``name`` when it is active."""
    name: str


@dataclass(frozen=True)
class WriterSel:
    """Selects an active module that writes ``resource``, without those named in ``but``."""
    resource: str
    but: Tuple[str, ...] = ()


@dataclass(frozen=True)
class PrimaryMaskSel:
    """Selects the module that holds the run's masked primary field (the first entry of
    ``ResolvedModules.primary_mask``; nothing without one)."""


@dataclass(frozen=True)
class FactSel:
    """Selects the run when its fact ``fact`` (a field of
    ``kelp.engine.capabilities.RunFacts``) takes one of ``values``."""
    fact: str
    values: Tuple[Any, ...]


@dataclass(frozen=True)
class PairRule:
    """Two selectors that may not match together; the verdict is refusal.

    Module-or-writer with module-or-writer: two different modules, one per
    selector.  Module-or-writer with a fact: one module and the run.
    """
    rule_id: str
    first: Union[ModuleSel, WriterSel, PrimaryMaskSel, FactSel]
    second: Union[ModuleSel, WriterSel, PrimaryMaskSel, FactSel]
    reason: str


#: the reason of the rule ``masked_primary_add`` (also the refusal of one module that holds
#: the masked primary field and writes ``velocity.add``)
MASKED_PRIMARY_ADD_REASON = ("velocity terms would be added to a masked ice velocity, a "
                             "combination this version does not define")

#: the reason of the rule ``masked_primary_lock`` (also the refusal of one module that holds
#: the masked primary field and writes ``velocity.lock``)
MASKED_PRIMARY_LOCK_REASON = ("a velocity lock would replace a masked ice velocity, a "
                              "combination this version does not define")

#: why a run with icebergs takes no other physics module, by module
_WITH_ICEBERG: Mapping[str, str] = MappingProxyType({
    "windage": "the wind drift of a berg already contains the wind drag; valid: no windage section",
    "stokes": "the wind drift of a berg has no term for the Stokes drift; valid: no stokes section",
    **{name: "every particle of a run with icebergs is a berg; a run carries one particle type"
       for name in ("oil", "sea_ice", "buoyancy", "dvm", "biofouling", "regulated_sinking",
                    "bgc_traits")},
})

#: a module that moves particles up and down through the water; ``tides`` moves the water with them
_MOVES_ITSELF = WriterSel("velocity.vertical", but=("tides",))

PAIR_RULES: Tuple[PairRule, ...] = (
    PairRule("lock_combined", WriterSel("velocity.lock"), FactSel("composition", ("combined",)),
             "the combined composition adds the diffusion kick inside the Euler step, where a "
             "velocity lock cannot scale it"),
    PairRule("oil_buoyancy", ModuleSel("oil"), ModuleSel("buoyancy"),
             "oil and buoyancy move the same particles vertically by different rules; a run "
             "carries one particle type"),
    PairRule("oil_dvm", ModuleSel("oil"), ModuleSel("dvm"),
             "oil and dvm move the same particles vertically by different rules; a run carries "
             "one particle type"),
    PairRule("oil_windage", ModuleSel("oil"), ModuleSel("windage"),
             "the oil module carries its own wind drag on the slick; use oil.windage instead of "
             "the windage module"),
    PairRule("oil_sea_ice", ModuleSel("oil"), ModuleSel("sea_ice"),
             "sea ice as particles and oil in ice are different particle types; oil in ice uses "
             "oil.ice_ramp with an ice stream"),
    PairRule("oil_combined", ModuleSel("oil"), FactSel("composition", ("combined",)),
             "the combined composition adds the diffusion kick inside the Euler step, where the "
             "slick's wind and ice terms cannot act"),
    PairRule("oil_biofouling", ModuleSel("biofouling"), ModuleSel("oil"),
             "an oil particle starts at the surface as a slick and is not a plastic sphere; "
             "biofouling acts only on particles in the water column"),
    PairRule("oil_regulated", ModuleSel("regulated_sinking"), ModuleSel("oil"),
             "an oil particle starts at the surface as a slick and is not a cell; "
             "regulated_sinking acts only on particles in the water column"),
    *(PairRule(f"iceberg_{name}", ModuleSel("iceberg"), ModuleSel(name), reason)
      for name, reason in _WITH_ICEBERG.items()),
    PairRule("vertical_biofouling", ModuleSel("biofouling"), _MOVES_ITSELF,
             "biofouling sets the whole vertical velocity of its particles from their biofilm; "
             "a second vertical velocity would move them without changing the biofilm"),
    PairRule("vertical_regulated", ModuleSel("regulated_sinking"), _MOVES_ITSELF,
             "regulated_sinking sets the whole vertical velocity of its particles from their "
             "nitrate history; a second vertical velocity cannot be added to it"),
    PairRule("masked_primary_add", PrimaryMaskSel(), WriterSel("velocity.add"),
             MASKED_PRIMARY_ADD_REASON),
    PairRule("masked_primary_lock", PrimaryMaskSel(), WriterSel("velocity.lock"),
             MASKED_PRIMARY_LOCK_REASON),
)


def _vocabulary_text() -> str:
    return (f"single writer: {', '.join(sorted(SINGLE_WRITER))}; "
            f"multiple writers: {', '.join(sorted(MULTI_WRITER))}; "
            f"and {PROPERTY_PREFIX}<property> for a declared property")


def _property_name(resource: str) -> Optional[str]:
    if resource.startswith(PROPERTY_PREFIX):
        return resource[len(PROPERTY_PREFIX):]
    return None


def _is_single(resource: str) -> bool:
    return resource in SINGLE_WRITER or _property_name(resource) is not None


def module_writes(name: str, resources, property_names: Iterable[str]) -> FrozenSet[str]:
    """The declared writes plus extras.<p> for each own property; refuses (ValueError, naming the module):
    an unknown resource name (listing SINGLE_WRITER, MULTI_WRITER and the extras.<property> form), a write of
    extras.<core property>, a write of extras.<name> the module does not declare."""
    own = frozenset(property_names)
    for res in sorted(resources.writes):
        prop = _property_name(res)
        if prop is None:
            if res not in SINGLE_WRITER and res not in MULTI_WRITER:
                raise ValueError(f"modules.{name}: unknown resource {res!r} in writes; known "
                                 f"resources: {_vocabulary_text()}")
        elif prop in CORE_PROPERTIES:
            raise ValueError(f"modules.{name}: writes {res!r}, a core property; a module may "
                             "read it, never write it")
        elif prop not in own:
            raise ValueError(f"modules.{name}: writes {res!r}, a property the module does not "
                             "declare; a module writes only its own properties")
    return frozenset(resources.writes) | frozenset(PROPERTY_PREFIX + p for p in own)


def _writers(writes: Mapping[str, FrozenSet[str]]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for mod in sorted(writes):
        for res in writes[mod]:
            out.setdefault(res, []).append(mod)
    return out


def _quoted(names: Sequence[str]) -> str:
    q = [repr(n) for n in names]
    if len(q) <= 2:
        return " and ".join(q)
    return ", ".join(q[:-1]) + " and " + q[-1]


def check_writers_and_reads(writes: Mapping[str, FrozenSet[str]],
                            reads: Mapping[str, FrozenSet[str]]) -> None:
    """Refuses (ValueError): a second writer of a single-writer resource, naming the resource and the writers
    sorted by name, so the message does not depend on the mapping order
    ("resource 'velocity.lock' takes one writer; modules 'a' and 'b' both write it"; for a property:
    "property 'p' is declared by modules 'a' and 'b'"); an unknown name in reads; a read of extras.<p> that no
    active module declares and that is not a core property."""
    writers = _writers(writes)
    for res in sorted(writers):
        mods = writers[res]
        if len(mods) > 1 and _is_single(res):
            prop = _property_name(res)
            if prop is not None:
                raise ValueError(f"modules: property {prop!r} is declared by modules "
                                 f"{_quoted(mods)}")
            raise ValueError(f"modules: resource {res!r} takes one writer; modules "
                             f"{_quoted(mods)} both write it")
    for mod in sorted(reads):
        for res in sorted(reads[mod]):
            prop = _property_name(res)
            if prop is None:
                if res not in SINGLE_WRITER and res not in MULTI_WRITER:
                    raise ValueError(f"modules.{mod}: unknown resource {res!r} in reads; known "
                                     f"resources: {_vocabulary_text()}")
            elif prop not in CORE_PROPERTIES and res not in writers:
                raise ValueError(f"modules.{mod}: reads {res!r}, but no active module declares "
                                 f"the property {prop!r}")


def _cycles(nodes: Iterable[str], edges: Set[Tuple[str, str]]) -> List[List[str]]:
    """The strongly connected components with more than one member, each sorted,
    sorted among themselves (Tarjan's algorithm, iterative)."""
    succ: Dict[str, List[str]] = {}
    for a, b in edges:
        succ.setdefault(a, []).append(b)
    index: Dict[str, int] = {}
    low: Dict[str, int] = {}
    on_stack: Set[str] = set()
    stack: List[str] = []
    out: List[List[str]] = []
    counter = 0
    for root in sorted(nodes):
        if root in index:
            continue
        work = [(root, iter(sorted(succ.get(root, ()))))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            node, it = work[-1]
            advanced = False
            for nxt in it:
                if nxt not in index:
                    index[nxt] = low[nxt] = counter
                    counter += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    work.append((nxt, iter(sorted(succ.get(nxt, ())))))
                    advanced = True
                    break
                if nxt in on_stack:
                    low[node] = min(low[node], index[nxt])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                comp = []
                while True:
                    m = stack.pop()
                    on_stack.discard(m)
                    comp.append(m)
                    if m == node:
                        break
                if len(comp) > 1:
                    out.append(sorted(comp))
    return sorted(out)


def order_modules(writes: Mapping[str, FrozenSet[str]],
                  reads: Mapping[str, FrozenSet[str]]) -> Tuple[str, ...]:
    """Writers before readers over the single-writer resources (properties included); multi-writer
    resources add no edge; a module reading its own write adds no edge; the (writer, reader) pairs are
    collected in a set BEFORE the in-degrees are counted, so a module reading several resources of one
    writer adds one edge; ties by name (min-heap);
    a cycle refused (ValueError) naming the members of every cycle, sorted
    ("modules: a cycle of reads and writes between modules 'a', 'b'")."""
    names = set(writes) | set(reads)
    writer_of: Dict[str, str] = {}
    for mod in sorted(writes):
        for res in writes[mod]:
            if _is_single(res):
                writer_of.setdefault(res, mod)
    edges: Set[Tuple[str, str]] = set()
    for mod in reads:
        for res in reads[mod]:
            w = writer_of.get(res)
            if w is not None and w != mod:
                edges.add((w, mod))
    indegree = {n: 0 for n in names}
    succ: Dict[str, List[str]] = {n: [] for n in names}
    for a, b in edges:
        indegree[b] += 1
        succ[a].append(b)
    heap = [n for n in names if indegree[n] == 0]
    heapq.heapify(heap)
    order: List[str] = []
    while heap:
        n = heapq.heappop(heap)
        order.append(n)
        for m in succ[n]:
            indegree[m] -= 1
            if indegree[m] == 0:
                heapq.heappush(heap, m)
    if len(order) < len(names):
        cycles = _cycles(names, edges)
        text = "; ".join(", ".join(repr(m) for m in c) for c in cycles)
        raise ValueError(f"modules: a cycle of reads and writes between modules {text}")
    return tuple(order)


def _candidates(sel, writes: Mapping[str, FrozenSet[str]], primary_mask=None) -> List[str]:
    if isinstance(sel, ModuleSel):
        return [sel.name] if sel.name in writes else []
    if isinstance(sel, WriterSel):
        return sorted(m for m in writes if sel.resource in writes[m] and m not in sel.but)
    if isinstance(sel, PrimaryMaskSel):
        return [primary_mask[0]] if primary_mask is not None and primary_mask[0] in writes else []
    raise TypeError(f"modules: a pair-rule selector must be ModuleSel, WriterSel, "
                    f"PrimaryMaskSel or FactSel, got {type(sel).__name__}")


def _fact_matches(sel: FactSel, facts) -> bool:
    return getattr(facts, sel.fact) in sel.values


def matching_pair_rules(writes: Mapping[str, FrozenSet[str]], facts, rules=None, *,
                        primary_mask=None) -> List[Tuple[PairRule, Tuple[str, ...]]]:
    """Every rule (default: PAIR_RULES, read at call time) that matches, with the modules it matched.
    Module-or-writer with module-or-writer: two different modules, one per selector, in either order.
    Module-or-writer with a fact: one module and the run.  ``primary_mask``
    (``ResolvedModules.primary_mask``, None without a masked primary field) is what
    ``PrimaryMaskSel`` matches."""
    if rules is None:
        rules = PAIR_RULES
    out: List[Tuple[PairRule, Tuple[str, ...]]] = []
    for rule in rules:
        first_fact = isinstance(rule.first, FactSel)
        second_fact = isinstance(rule.second, FactSel)
        if first_fact and second_fact:
            raise ValueError(f"modules: pair rule {rule.rule_id!r} has two run facts; that is a "
                             "capability row")
        if first_fact or second_fact:
            fact, sel = (rule.first, rule.second) if first_fact else (rule.second, rule.first)
            if not _fact_matches(fact, facts):
                continue
            mods = _candidates(sel, writes, primary_mask)
            if mods:
                out.append((rule, (mods[0],)))
            continue
        firsts = _candidates(rule.first, writes, primary_mask)
        seconds = _candidates(rule.second, writes, primary_mask)
        pair = next(((a, b) for a in firsts for b in seconds if a != b), None)
        if pair is not None:
            out.append((rule, pair))
    return out


def _describe(sel, module: Optional[str], facts) -> str:
    if isinstance(sel, ModuleSel):
        return f"module {module!r}"
    if isinstance(sel, WriterSel):
        return f"module {module!r} writes {sel.resource}"
    if isinstance(sel, PrimaryMaskSel):
        return f"the module holding the masked primary field ({module})"
    return f"the run has {sel.fact} {getattr(facts, sel.fact)!r}"


def check_pair_rules(writes: Mapping[str, FrozenSet[str]], facts, rules=None, *,
                     primary_mask=None) -> None:
    """Refuses (ValueError) the first matching rule in table order:
    "modules: rule 'lock_combined': module 'a' writes velocity.lock and the run has composition
    'combined': <reason>" (``primary_mask`` passed on to :func:`matching_pair_rules`)."""
    matches = matching_pair_rules(writes, facts, rules, primary_mask=primary_mask)
    if not matches:
        return
    rule, mods = matches[0]
    parts = []
    it = iter(mods)
    for sel in (rule.first, rule.second):
        parts.append(_describe(sel, None if isinstance(sel, FactSel) else next(it), facts))
    raise ValueError(f"modules: rule {rule.rule_id!r}: {' and '.join(parts)}: {rule.reason}")
