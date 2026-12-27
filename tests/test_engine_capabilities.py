"""The capability matrix of physics modules (``kelp.engine.capabilities``) and
the one place of the diffusion composition rule (``kelp.core.config``).

Each test names the mutant of the source that turns it red.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from kelp import tracking
from kelp.core import config as core_config
from kelp.core.config import AppConfig, DiffusionConfig, MeshConfig, ModeConfig, NumericsConfig
from kelp.engine import capabilities
from kelp.engine.capabilities import RunFacts, check_capabilities, render_markdown, run_facts, verdict


def _config(mesh="fesom2", d3=False, integrator="euler", diffusion=None, nemo_grid="tpoint",
            time_dir=1.0):
    return AppConfig(mode=ModeConfig(Fdrift3D=d3, time_dir=time_dir),
                     mesh=MeshConfig(type=mesh, options={"nemo_grid": nemo_grid}),
                     numerics=NumericsConfig(integrator=integrator,
                                             diffusion=diffusion or DiffusionConfig()))


def _facts(mesh="fesom2", vertical="2d", integrator="rk2", diffusion="off", composition=None,
           time_dir=1.0):
    return RunFacts(backend="numba", mesh=mesh, vertical=vertical, integrator=integrator,
                    diffusion=diffusion, composition=composition, time_dir=time_dir)


@pytest.mark.parametrize("kw,expected", [
    (dict(), dict(mesh="fesom2", vertical="2d", diffusion="off", composition=None)),
    (dict(mesh="fesomc", d3=True), dict(mesh="fesomc", vertical="sigma")),
    (dict(mesh="fesomc"), dict(mesh="fesomc", vertical="2d")),
    (dict(mesh="healpix", d3=True), dict(mesh="healpix", vertical="z_level")),
    (dict(mesh="fesom14", d3=True), dict(mesh="fesom14", vertical="z_level")),
    (dict(mesh="nemo", nemo_grid="cgrid", d3=True), dict(mesh="side", vertical="z_level")),
    (dict(mesh="nemo", nemo_grid="cgrid"), dict(mesh="side", vertical="2d")),
    (dict(mesh="nemo"), dict(mesh="nemo", vertical="2d")),
    (dict(diffusion=DiffusionConfig(enabled=True, scheme="em")),
     dict(diffusion="em", composition="combined")),
    (dict(integrator="rk4", diffusion=DiffusionConfig(enabled=True, scheme="uniform")),
     dict(diffusion="uniform", composition="split", integrator="rk4")),
    (dict(integrator="rk4", diffusion=DiffusionConfig(enabled=True, scheme="m1",
                                                      composition="split_rk")),
     dict(diffusion="m1", composition="split_rk")),
    # combinations the run itself refuses: no composition, no exception here
    (dict(integrator="rk45", diffusion=DiffusionConfig(enabled=True, scheme="em")),
     dict(diffusion="em", composition=None, integrator="rk45")),
    (dict(integrator="rk2", diffusion=DiffusionConfig(enabled=True, scheme="m1",
                                                      composition="split")),
     dict(diffusion="m1", composition=None)),
    (dict(time_dir=-1.0), dict(time_dir=-1.0)),
])
def test_run_facts(kw, expected):
    """Mutants: ``"sigma"`` for every FESOM-C run (the 2-D case); the
    ``NotImplementedError`` of the composition rule not caught (the em + RK45
    case raises)."""
    facts = run_facts(_config(**kw))
    assert facts.backend == "numba"
    for key, value in expected.items():
        assert getattr(facts, key) == value, (key, facts)
    assert type(facts.time_dir) is float


def test_run_facts_describe():
    facts = run_facts(_config(integrator="rk2"))
    assert facts.describe() == "backend numba, mesh fesom2, vertical 2d, integrator rk2, diffusion off"


@pytest.mark.parametrize("facts,row", [
    (_facts(mesh="healpix", integrator="rk45"), "rk45"),
    (_facts(mesh="side", vertical="z_level", integrator="rk2"), "side_3d"),
    (_facts(mesh="side", vertical="2d", integrator="rk2"), "default"),
    (_facts(mesh="fesomc", vertical="sigma"), "sigma_other"),
    (_facts(mesh="fesomc", vertical="2d"), "default"),
    (_facts(mesh="fesom2", vertical="z_level", integrator="rk4", diffusion="em",
            composition="split_rk"), "default"),
])
def test_first_matching_row(facts, row):
    assert verdict(facts, "probe").row_id == row


def test_first_match_wins():
    """The first matching row decides, not the last or the most specific.
    Mutant: the last matching row returned."""
    rows = (capabilities.CapabilityRow("first", "*", "*", "*", "*", "*", "*", True, "r1"),
            capabilities.CapabilityRow("second", "*", "*", "*", "*", "*", "*", False, "r2"))
    assert verdict(_facts(), "probe", rows=rows).row_id == "first"


@pytest.mark.parametrize("column,value,other", [
    ("backend", "numba", "other"),
    ("mesh", "fesom2", "healpix"),
    ("vertical", "2d", "z_level"),
    ("integrator", "rk2", "euler"),
    ("diffusion", "em", "off"),
    ("module", "buoyancy", "probe"),
])
def test_every_column_is_matched(column, value, other):
    """A row that names a value of one column matches that value only; any other
    value falls through to the next row. Mutant: ``CapabilityRow.matches``
    without the backend, diffusion and module columns (the other value hits the
    specific row)."""
    cols = dict(backend="*", mesh="*", vertical="*", integrator="*", diffusion="*", module="*")
    rows = (capabilities.CapabilityRow("specific", **{**cols, column: value}, allowed=False,
                                       reason="r1"),
            capabilities.CapabilityRow("default", **cols, allowed=True, reason="r2"))

    def facts_and_name(v):
        base = dict(backend="numba", mesh="fesom2", vertical="2d", integrator="rk2",
                    diffusion="em", composition="combined", time_dir=1.0)
        if column == "module":
            return RunFacts(**base), v
        base[column] = v
        return RunFacts(**base), "buoyancy"

    facts, name = facts_and_name(value)
    hit = verdict(facts, name, rows=rows)
    assert (hit.row_id, hit.allowed) == ("specific", False)
    facts, name = facts_and_name(other)
    miss = verdict(facts, name, rows=rows)
    assert (miss.row_id, miss.allowed) == ("default", True)


def test_healpix_and_fesom2_rows_for_sea_ice_and_buoyancy():
    """No row refuses HEALPix or FESOM2 by mesh; buoyancy only in 2-D (its own row, any
    mesh); sea_ice only 2-D with diffusion off (its own rows, ``sea_ice_other`` refuses
    the rest). Mutant: a refusing row for HEALPix 3-D."""
    for mesh in ("healpix", "fesom2"):
        for vertical, integ, diff in itertools.product(("2d", "z_level"), ("euler", "rk2", "rk4"),
                                                       ("off", "uniform", "em", "m1")):
            facts = _facts(mesh=mesh, vertical=vertical, integrator=integ, diffusion=diff)
            for name in ("sea_ice/pure", "buoyancy"):
                row = verdict(facts, name)
                if name == "buoyancy" and vertical == "2d":
                    assert (row.row_id, row.allowed) == ("buoyancy_2d", False), (facts, name)
                elif name == "sea_ice/pure":
                    if vertical == "2d" and diff == "off":
                        assert (row.row_id, row.allowed) == (f"sea_ice_{mesh}", True), (facts,)
                    else:
                        assert (row.row_id, row.allowed) == ("sea_ice_other", False), (facts,)
                else:
                    assert row.allowed, (facts, name)
        assert not any(r.mesh == mesh and not r.allowed for r in capabilities.ROWS)


SIDE_3D = ("buoyancy", "buoyancy/v3", "dvm", "biofouling", "regulated_sinking", "bgc_traits",
           "windage", "stokes", "oil", "iceberg")


@pytest.mark.parametrize("name", ["probe", "sea_ice"])
def test_side_3d_and_rk45_refuse_every_other_module(name):
    """The reason of ``side_3d`` names the modules that run.  Mutant: the ``side_3d`` row dropped."""
    for facts, row in ((_facts(mesh="side", vertical="z_level"), "side_3d"),
                       (_facts(integrator="rk45"), "rk45")):
        with pytest.raises(ValueError) as exc:
            check_capabilities(facts, [name])
        assert f"row {row!r}" in str(exc.value) and f"module {name!r}" in str(exc.value)
        if row == "side_3d":
            assert all(m.split("/")[0] in str(exc.value) for m in SIDE_3D)


@pytest.mark.parametrize("name", SIDE_3D)
def test_side_3d_modules(name):
    """These modules run in 3-D with velocities on the cell sides, not with RK45; in 2-D
    they are taken or refused as on a node mesh.  Mutant: the row of a module dropped."""
    row = capabilities.verdict(_facts(mesh="side", vertical="z_level"), name)
    own = "iceberg_side" if name == "iceberg" else "side_3d_" + name.replace("/", "_")
    assert (row.row_id, row.allowed) == (own, True)
    row = capabilities.verdict(_facts(mesh="side", vertical="z_level", integrator="rk45"), name)
    assert (row.row_id, row.allowed) == ("rk45", False)
    assert (capabilities.verdict(_facts(mesh="side", vertical="2d"), name).allowed
            is capabilities.verdict(_facts(mesh="fesom2", vertical="2d"), name).allowed)


@pytest.mark.parametrize("name", ["sea_ice", "probe"])
def test_sigma_refused_in_this_version(name):
    """FESOM-C in 3-D refuses every module but buoyancy in this version; buoyancy
    has its own row for sigma coordinates, placed before this one."""
    with pytest.raises(ValueError, match="row 'sigma_other'"):
        check_capabilities(_facts(mesh="fesomc", vertical="sigma"), [name])
    got = check_capabilities(_facts(mesh="fesomc", vertical="sigma"), ["buoyancy"])
    assert (got["buoyancy"].row_id, got["buoyancy"].allowed) == ("buoyancy_sigma", True)


def test_a_reader_says_that_its_layers_are_sigma(monkeypatch):
    """The core asks the declaration, not the name of the model.  Mutant: ``run_facts`` compares
    the mesh type with a name -> red."""
    from kelp import readers
    from kelp.readers._declare import ReaderDeclaration
    monkeypatch.setitem(readers._DECLARATIONS, "probe_sigma",
                        ReaderDeclaration(vertical=lambda options: "sigma"))
    monkeypatch.setitem(readers._READERS, "probe_sigma", object)
    facts = run_facts(_config(mesh="probe_sigma", d3=True, integrator="rk2"))
    assert (facts.mesh, facts.vertical) == ("probe_sigma", "sigma")
    assert run_facts(_config(mesh="probe_sigma")).vertical == "2d"
    rows = {name: capabilities.verdict(facts, name).row_id for name in
            ("buoyancy", "buoyancy/v3", "buoyancy/resuspend", "dvm", "windage")}
    assert rows == {"buoyancy": "buoyancy_sigma", "buoyancy/v3": "buoyancy_v3_sigma",
                    "buoyancy/resuspend": "buoyancy_resuspend_sigma", "dvm": "dvm_sigma",
                    "windage": "sigma_other"}


def test_check_capabilities_message():
    facts = _facts(integrator="rk45")
    with pytest.raises(ValueError) as exc:
        check_capabilities(facts, ["zeta", "alpha"])
    assert str(exc.value) == (
        f"modules: module 'alpha' is not supported with {facts.describe()}: row 'rk45': "
        "the adaptive RK45 step has no module hooks")
    got = check_capabilities(_facts(), ["b", "a"])
    assert list(got) == ["a", "b"] and all(r.row_id == "default" for r in got.values())


def test_docs_table_is_rendered():
    """The table of docs/capabilities.md is the rendered one. Mutant: a row's
    reason edited in ``ROWS``."""
    text = (Path(__file__).parents[1] / "docs" / "capabilities.md").read_text()
    begin = ("<!-- capability-matrix: generated by kelp.engine.capabilities.render_markdown; do "
             "not edit by hand -->")
    end = "<!-- end of capability-matrix -->"
    assert text.count(begin) == 1 and text.count(end) == 1
    block = text.split(begin, 1)[1].split(end, 1)[0]
    assert block.strip() == render_markdown().strip()


def test_render_markdown_shape():
    out = render_markdown().strip().splitlines()
    assert out[0] == ("| Row | Backend | Mesh | Vertical | Integrator | Diffusion | Module | "
                      "Allowed | Reason |")
    assert out[-1] == "The first matching row decides."
    rows = [line for line in out[2:] if line.startswith("| ")]
    assert [line.split("|")[1].strip() for line in rows] == [r.row_id for r in capabilities.ROWS]
    assert rows[-1].startswith("| default | any | any | any | any | any | any | yes |")
    assert rows[0].startswith("| rk45 | numba | any | any | rk45 | any | any | no |")


_COMBOS = list(itertools.product((False, True), ("uniform", "em", "m1"),
                                 ("split", "combined", "split_rk"),
                                 ("euler", "rk2", "rk4", "rk45")))


@pytest.mark.parametrize("enabled,scheme,composition,integrator", _COMBOS)
def test_resolve_composition_moved_verbatim(enabled, scheme, composition, integrator):
    """The delegate in the run module and the rule in the config module give
    the same value or the same refusal. Mutant: the delegate returns
    ``diff_cfg.composition``."""
    d = DiffusionConfig(enabled=enabled, scheme=scheme, composition=composition)

    def outcome(fn):
        try:
            return ("value", fn(d, integrator))
        except Exception as exc:  # noqa: BLE001 - compared by type and message
            return (type(exc), str(exc))

    assert outcome(tracking._resolve_composition) == outcome(core_config.resolve_composition)
