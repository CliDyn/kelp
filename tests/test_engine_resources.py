"""The resource vocabulary of physics modules, the writer and reader checks,
the run order and the pair rules (``kelp.engine.resources``).

Each test names the mutant of the source that turns it red.
"""
from __future__ import annotations

import dataclasses

import pytest

from kelp.api import Resources
from kelp.engine import resources
from kelp.engine.capabilities import RunFacts
from kelp.engine.resources import (FactSel, ModuleSel, PairRule, PrimaryMaskSel, WriterSel,
                                   check_pair_rules, check_writers_and_reads, matching_pair_rules,
                                   module_writes, order_modules)


def _facts(composition=None, diffusion="off", **kw):
    base = dict(backend="numba", mesh="fesom2", vertical="2d", integrator="euler",
                diffusion=diffusion, composition=composition, time_dir=1.0)
    base.update(kw)
    return RunFacts(**base)


def _fs(*names):
    return frozenset(names)


def test_vocabulary():
    """The single- and multi-writer resources, exactly. Mutant: ``diffusion.kh_scale``
    moved to the multi-writer set."""
    assert resources.SINGLE_WRITER == frozenset({
        "velocity.base", "velocity.lock", "boundary.surface", "boundary.bottom",
        "status.initial", "diffusion.kh_scale"})
    assert resources.MULTI_WRITER == frozenset({"velocity.add", "velocity.vertical",
                                                "status.proposal"})
    assert not resources.SINGLE_WRITER & resources.MULTI_WRITER
    assert set(resources.RESOURCE_DOCS) == resources.SINGLE_WRITER | resources.MULTI_WRITER
    assert all(isinstance(v, str) and v for v in resources.RESOURCE_DOCS.values())
    assert "diffusion.kh_scale" in resources.SINGLE_WRITER
    assert "velocity.vertical" in resources.MULTI_WRITER
    assert resources.PROPERTY_PREFIX == "extras."
    assert resources.CORE_PROPERTIES == frozenset({"wet_streak"})


@pytest.mark.parametrize("bad,rule", [("velocity.adds", "unknown resource"),
                                      ("extras.wet_streak", "a core property"),
                                      ("extras.other", "does not declare")])
def test_module_writes_refusals(bad, rule):
    """An unknown name, a core property and an undeclared property are refused,
    naming the module, the resource and the rule. Mutant: the core-property
    check dropped (the write is then refused as undeclared, another rule)."""
    with pytest.raises(ValueError) as exc:
        module_writes("probe", Resources(writes=[bad]), ["own"])
    msg = str(exc.value)
    assert msg.startswith("modules.probe: ") and bad in msg and rule in msg


def test_module_writes_unknown_lists_the_vocabulary():
    with pytest.raises(ValueError) as exc:
        module_writes("probe", Resources(writes=["velocity.adds"]), [])
    msg = str(exc.value)
    for name in sorted(resources.SINGLE_WRITER | resources.MULTI_WRITER):
        assert name in msg
    assert "extras.<property>" in msg


def test_module_writes_own_properties():
    """Own properties are written implicitly; an explicit write of one is accepted."""
    assert module_writes("probe", Resources(), ["a", "b"]) == _fs("extras.a", "extras.b")
    assert module_writes("probe", Resources(writes=["extras.a", "velocity.add"]), ["a"]) == \
        _fs("extras.a", "velocity.add")


SINGLE_CASES = sorted(resources.SINGLE_WRITER) + ["extras.p"]


@pytest.mark.parametrize("res", SINGLE_CASES)
def test_second_writer_refused(res):
    """Refused naming the resource and both modules in name order, whatever the
    mapping order. Mutants: a multi-writer name in the single-writer check (see
    the next test); the writers named in mapping order (the ``{b, a}`` message
    differs)."""
    msgs = []
    for order in (("a", "b"), ("b", "a")):
        writes = {m: _fs(res) for m in order}
        reads = {m: _fs() for m in order}
        with pytest.raises(ValueError) as exc:
            check_writers_and_reads(writes, reads)
        msgs.append(str(exc.value))
    assert msgs[0] == msgs[1]
    if res.startswith("extras."):
        assert "property 'p' is declared by modules 'a' and 'b'" in msgs[0]
    else:
        assert f"resource {res!r} takes one writer; modules 'a' and 'b' both write it" in msgs[0]


@pytest.mark.parametrize("res", sorted(resources.MULTI_WRITER))
def test_multi_writers_accepted(res):
    """Mutant: ``velocity.vertical`` in the single-writer check."""
    check_writers_and_reads({"a": _fs(res), "b": _fs(res)}, {"a": _fs(), "b": _fs()})


def test_reads():
    """Accepted: a property another active module declares, the core property,
    any vocabulary name without a writer. Refused: an undeclared property, an
    unknown name."""
    writes = {"a": _fs("extras.p"), "b": _fs()}
    ok_reads = ["extras.p", "extras.wet_streak"] + sorted(resources.SINGLE_WRITER |
                                                           resources.MULTI_WRITER)
    for r in ok_reads:
        check_writers_and_reads(writes, {"a": _fs(), "b": _fs(r)})
    for bad in ("extras.nobody", "velocity.adds"):
        with pytest.raises(ValueError) as exc:
            check_writers_and_reads(writes, {"a": _fs(), "b": _fs(bad)})
        assert str(exc.value).startswith("modules.b: ") and bad in str(exc.value)


def test_order_writers_before_readers():
    """Mutant: the mapping order in place of the graph."""
    w = {"a": _fs("extras.pa"), "b": _fs("velocity.lock"), "c": _fs()}
    r = {"a": _fs(), "b": _fs("extras.pa"), "c": _fs("velocity.lock")}
    for keys in (("c", "b", "a"), ("a", "c", "b")):
        assert order_modules({k: w[k] for k in keys}, {k: r[k] for k in keys}) == ("a", "b", "c")


def test_order_reader_first_by_name():
    """The writer goes first even when its name sorts later. Mutant: ties by name
    alone (no edges)."""
    w = {"z": _fs("velocity.base"), "a": _fs()}
    r = {"z": _fs(), "a": _fs("velocity.base")}
    assert order_modules(w, r) == ("z", "a")


def test_order_several_resources_of_one_writer():
    """One edge per (writer, reader) pair. Mutant: one edge per resource with an
    unguarded in-degree count (a false cycle)."""
    w = {"a": _fs("extras.p1", "extras.p2", "velocity.base"), "b": _fs()}
    r = {"a": _fs(), "b": _fs("extras.p1", "extras.p2", "velocity.base")}
    assert order_modules(w, r) == ("a", "b")


def test_order_own_write_adds_no_edge():
    w = {"a": _fs("extras.p")}
    r = {"a": _fs("extras.p")}
    assert order_modules(w, r) == ("a",)


def test_order_ties_by_name():
    """Mutants: ties in mapping order; edges from multi-writer resources."""
    empty = {"z": _fs(), "m": _fs(), "a": _fs()}
    assert order_modules(empty, dict(empty)) == ("a", "m", "z")
    w = {"y": _fs("velocity.add"), "b": _fs()}
    r = {"y": _fs(), "b": _fs("velocity.add")}
    assert order_modules(w, r) == ("b", "y")


def test_order_ties_by_name_after_a_placement():
    """A module that becomes ready after the first one is placed still goes by
    name among the modules ready then. Mutant: a first-in-first-out queue in
    place of the min-heap (gives ``("a", "c", "b")``)."""
    w = {"a": _fs("extras.pa"), "b": _fs(), "c": _fs()}
    r = {"a": _fs(), "b": _fs("extras.pa"), "c": _fs()}
    assert order_modules(w, r) == ("a", "b", "c")


def test_order_read_without_a_writer():
    """A read of a single-writer resource no module writes, and of the core
    property, adds no edge and no error. Mutant: the writer looked up strictly
    (``KeyError``)."""
    w = {"a": _fs(), "b": _fs()}
    r = {"a": _fs("velocity.base", "extras.wet_streak"), "b": _fs()}
    assert order_modules(w, r) == ("a", "b")
    assert order_modules({"z": _fs(), "a": _fs("velocity.lock")},
                         {"z": _fs("velocity.base", "extras.wet_streak"), "a": _fs()}) == ("a", "z")


def test_cycle_names_its_members():
    """Only the members of each cycle are named. Mutant: every module left after
    the topological loop named (``c`` appears)."""
    w = {"a": _fs("extras.pa"), "b": _fs("extras.pb"), "c": _fs()}
    r = {"a": _fs("extras.pb"), "b": _fs("extras.pa"), "c": _fs("extras.pa")}
    with pytest.raises(ValueError) as exc:
        order_modules(w, r)
    msg = str(exc.value)
    assert "a cycle of reads and writes between modules 'a', 'b'" in msg
    assert "'c'" not in msg
    w = {"p": _fs("extras.xp"), "q": _fs("extras.xq"), "r": _fs("extras.xr")}
    r = {"q": _fs("extras.xp"), "r": _fs("extras.xq"), "p": _fs("extras.xr")}
    with pytest.raises(ValueError) as exc:
        order_modules(w, r)
    assert "between modules 'p', 'q', 'r'" in str(exc.value)


def test_two_cycles_named_separately():
    w = {"a": _fs("extras.pa"), "b": _fs("extras.pb"), "x": _fs("extras.px"),
         "y": _fs("extras.py")}
    r = {"a": _fs("extras.pb"), "b": _fs("extras.pa"), "x": _fs("extras.py"),
         "y": _fs("extras.px")}
    with pytest.raises(ValueError) as exc:
        order_modules(w, r)
    msg = str(exc.value)
    assert "'a', 'b'" in msg and "'x', 'y'" in msg


@pytest.mark.parametrize("composition,refused", [
    ("combined", True), ("split", False), ("split_rk", False), (None, False)])
def test_pair_rule_lock_combined(composition, refused):
    """A velocity lock with the combined composition is refused."""
    facts = _facts(composition=composition, diffusion="off" if composition is None else "em")
    writes = {"a": _fs("velocity.lock")}
    if refused:
        with pytest.raises(ValueError) as exc:
            check_pair_rules(writes, facts)
        msg = str(exc.value)
        assert msg.startswith("modules: rule 'lock_combined': module 'a' writes velocity.lock "
                              "and the run has composition 'combined': ")
    else:
        check_pair_rules(writes, facts)
    check_pair_rules({"a": _fs("velocity.add")}, facts)


def test_pair_rule_kinds():
    """Module-module rows match two different modules, in either order.
    Mutant: the "two different modules" condition dropped."""
    rule = PairRule("t", ModuleSel("a"), ModuleSel("b"), "r")
    facts = _facts()
    for keys in (("a", "b"), ("b", "a")):
        got = matching_pair_rules({k: _fs() for k in keys}, facts, rules=(rule,))
        assert [(m[0].rule_id, m[1]) for m in got] == [("t", ("a", "b"))]
    assert matching_pair_rules({"a": _fs()}, facts, rules=(rule,)) == []
    rule = PairRule("t", WriterSel("velocity.lock"), WriterSel("velocity.base"), "r")
    two = {"a": _fs("velocity.lock"), "b": _fs("velocity.base")}
    assert [m[1] for m in matching_pair_rules(two, facts, rules=(rule,))] == [("a", "b")]
    one = {"a": _fs("velocity.lock", "velocity.base")}
    assert matching_pair_rules(one, facts, rules=(rule,)) == []
    rule = PairRule("t", ModuleSel("a"), FactSel("integrator", ("rk2",)), "r")
    assert matching_pair_rules({"a": _fs()}, facts, rules=(rule,)) == []
    got = matching_pair_rules({"a": _fs()}, _facts(integrator="rk2"), rules=(rule,))
    assert [m[1] for m in got] == [("a",)]
    rule = PairRule("t", FactSel("integrator", ("rk2",)), ModuleSel("a"), "r")
    got = matching_pair_rules({"a": _fs()}, _facts(integrator="rk2"), rules=(rule,))
    assert [m[1] for m in got] == [("a",)]


def test_pair_rule_module_matching_both_selectors():
    """A module that matches both selectors does not hide a second module that
    matches one of them. Mutant: only the first candidate of each selector
    compared (no match: ``'a'`` is first on both sides)."""
    rule = PairRule("t", WriterSel("velocity.add"), WriterSel("velocity.vertical"), "r")
    facts = _facts()
    both = _fs("velocity.add", "velocity.vertical")
    got = matching_pair_rules({"a": both, "b": _fs("velocity.vertical")}, facts, rules=(rule,))
    assert [(m[0].rule_id, m[1]) for m in got] == [("t", ("a", "b"))]
    got = matching_pair_rules({"a": both, "b": _fs("velocity.add")}, facts, rules=(rule,))
    assert [(m[0].rule_id, m[1]) for m in got] == [("t", ("b", "a"))]


def test_pair_rule_message_fact_first():
    """A rule with the run fact as its first selector names the fact first and
    the module second. Mutant: the message built as if the fact were always the
    second selector (``module None``)."""
    rule = PairRule("t", FactSel("integrator", ("rk2",)), WriterSel("velocity.lock"), "no reason")
    with pytest.raises(ValueError) as exc:
        check_pair_rules({"a": _fs("velocity.lock")}, _facts(integrator="rk2"), rules=(rule,))
    assert str(exc.value) == ("modules: rule 't': the run has integrator 'rk2' and module 'a' "
                              "writes velocity.lock: no reason")


def test_pair_rule_message_module_module():
    rule = PairRule("t", ModuleSel("a"), ModuleSel("b"), "no reason")
    with pytest.raises(ValueError) as exc:
        check_pair_rules({"b": _fs(), "a": _fs()}, _facts(), rules=(rule,))
    assert str(exc.value) == "modules: rule 't': module 'a' and module 'b': no reason"


def test_pair_rules_read_at_call_time(monkeypatch):
    """Mutant: the default bound at definition time (``rules=PAIR_RULES``)."""
    rule = PairRule("only_a", ModuleSel("a"), FactSel("backend", ("numba",)), "r")
    check_pair_rules({"a": _fs()}, _facts())
    monkeypatch.setattr(resources, "PAIR_RULES", (rule,))
    with pytest.raises(ValueError, match="only_a"):
        check_pair_rules({"a": _fs()}, _facts())


def test_pair_rule_table_is_valid():
    ids = [r.rule_id for r in resources.PAIR_RULES]
    assert len(ids) == len(set(ids))
    fields = {f.name for f in dataclasses.fields(RunFacts)}
    vocab = resources.SINGLE_WRITER | resources.MULTI_WRITER
    for r in resources.PAIR_RULES:
        sels = (r.first, r.second)
        assert not all(isinstance(s, FactSel) for s in sels)
        for s in sels:
            assert isinstance(s, (ModuleSel, WriterSel, PrimaryMaskSel, FactSel))
            if isinstance(s, FactSel):
                assert s.fact in fields
                # a bare string (a forgotten trailing comma) would match by substring
                assert isinstance(s.values, tuple), (r.rule_id, s)
            if isinstance(s, WriterSel):
                assert s.resource in vocab
        assert r.reason
    assert ids == ["lock_combined", "oil_buoyancy", "oil_dvm", "oil_windage", "oil_sea_ice",
                   "oil_combined", "oil_biofouling", "oil_regulated", "iceberg_windage",
                   "iceberg_stokes", "iceberg_oil", "iceberg_sea_ice", "iceberg_buoyancy",
                   "iceberg_dvm", "iceberg_biofouling", "iceberg_regulated_sinking",
                   "iceberg_bgc_traits", "iceberg_tides", "vertical_biofouling",
                   "vertical_regulated", "masked_primary_add", "masked_primary_lock"]
