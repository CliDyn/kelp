"""The pair rules and capability rows of ``biofouling`` and ``regulated_sinking``.

Both modules set the whole vertical velocity of their particles, so each refuses a second
writer of ``velocity.vertical``, and each refuses ``oil`` whatever that module writes.  The
rules name the modules: a rule that names a module this version does not have matches nothing.
The ``oil`` section is that of an invented oil.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from kelp.api import seawater
from kelp.engine import capabilities, registry
from tests import _column_mesh as cm
from tests._info_refusal import info_error
from tests._oil_case import edit
from tests.test_dvm_invariance import FIXED
from tests.test_engine_capabilities import _facts
from tests.test_oil_config import BASE as OIL, STREAMS

BUOYANCY = {"w_sink": {"source": "constant", "value": 1e-3},
            "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}
CLAMP = {"surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}
SECTIONS = {"buoyancy": BUOYANCY, "dvm": FIXED, "bgc_traits": {"m0": 1e-6},
            "biofouling": {"r_pl": 1e-4, "rho_pl": 920.0, "algae_vars": ["DiaC"],
                           "npp_vars": ["NPPd3D"], **CLAMP},
            "regulated_sinking": CLAMP}


def _config(tmp_path, modules) -> Path:
    mesh, data = cm.column_files(tmp_path, [0.0, 10.0, 25.0, 50.0, 100.0], n_time=4)
    return cm.column_config(tmp_path, mesh, data, cm.seed_rows([5.0, 20.0]), dt=3600.0,
                            n_steps=2, modules=modules)


def _oil_config(tmp_path, module, entrainment) -> Path:
    """A 3-D run of ``module`` beside ``oil``, with the streams ``oil`` reads (the waves only with
    entrainment); their files are never opened."""
    oil = {**OIL, "entrainment": entrainment}
    if not entrainment:
        del oil["waves_stream"]
    names = ("atmos", "waves") if entrainment else ("atmos",)
    cfg = _config(tmp_path, {module: SECTIONS[module], "oil": oil})
    return edit(cfg, lambda doc: doc["data"].update(aux_streams={
        s: {"reader": STREAMS[s][0], "path": str(tmp_path / f"{s}.nc"),
            "variables": {r: r for r in STREAMS[s][1]}, "time_averaging": "instant"}
        for s in names}))


def _resolve(cfg):
    from kelp.core.config import load_config
    return registry.resolve_config(load_config(str(cfg)))


def _refusal(cfg) -> str:
    """The one message of the resolution and of ``kelp info``."""
    with pytest.raises(ValueError) as exc:
        _resolve(cfg)
    assert info_error(cfg) == str(exc.value)
    return str(exc.value)


@pytest.mark.parametrize("module,partner,rule", [
    ("biofouling", "buoyancy", "vertical_biofouling"),
    ("biofouling", "dvm", "vertical_biofouling"),
    ("biofouling", "regulated_sinking", "vertical_biofouling"),
    ("regulated_sinking", "buoyancy", "vertical_regulated"),
    ("regulated_sinking", "dvm", "vertical_regulated"),
])
def test_vertical_writer_pairs_refused(tmp_path, module, partner, rule):
    """A second module that writes ``velocity.vertical`` is refused, with the rule and both
    modules named.  Mutants: either vertical rule removed -> red."""
    reason = {"vertical_biofouling":
              "biofouling sets the whole vertical velocity of its particles from their biofilm; "
              "a second vertical velocity would move them without changing the biofilm",
              "vertical_regulated":
              "regulated_sinking sets the whole vertical velocity of its particles from their "
              "nitrate history; a second vertical velocity cannot be added to it"}[rule]
    text = _refusal(_config(tmp_path, {name: SECTIONS[name] for name in (module, partner)}))
    assert text == (f"modules: rule {rule!r}: module {module!r} and module {partner!r} writes "
                    f"velocity.vertical: {reason}"), text


OIL_RULES = [
    ("biofouling", "oil_biofouling",
     "an oil particle starts at the surface as a slick and is not a plastic sphere; biofouling "
     "acts only on particles in the water column"),
    ("regulated_sinking", "oil_regulated",
     "an oil particle starts at the surface as a slick and is not a cell; regulated_sinking "
     "acts only on particles in the water column"),
]


@pytest.mark.parametrize("entrainment", [True, False])
@pytest.mark.parametrize("module,rule,reason", OIL_RULES)
def test_oil_pairs_refused(tmp_path, module, rule, reason, entrainment):
    """``oil`` is refused by its own rule, whether it writes a vertical velocity (with
    entrainment) or not.  Mutants: the oil rule removed -> red; the oil rules after the
    vertical ones -> red with entrainment."""
    text = _refusal(_oil_config(tmp_path, module, entrainment))
    assert text == (f"modules: rule {rule!r}: module {module!r} and module 'oil': {reason}"), text


@pytest.mark.parametrize("module,rule,reason", OIL_RULES)
def test_oil_pairs_refused_before_output(tmp_path, module, rule, reason):
    """A configured run of a refused pair writes no trajectory file.  Mutant: the oil rule
    removed -> red."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    cfg = _oil_config(tmp_path, module, True)
    with pytest.raises(ValueError, match=f"rule {rule!r}"):
        run_tracking(load_config(str(cfg)))
    assert not (tmp_path / "out.nc").exists()


def test_accepted_pairs(tmp_path):
    """``dvm`` with ``buoyancy`` resolves as before, and either module resolves beside
    ``bgc_traits``, which writes no velocity.  Mutant: the vertical rules without their module selector (any
    two writers) -> red."""
    got = _resolve(_config(tmp_path / "a", {"dvm": FIXED, "buoyancy": BUOYANCY}))
    assert sorted(m.name for m in got.modules) == ["buoyancy", "dvm"]
    for k, module in enumerate(("biofouling", "regulated_sinking")):
        got = _resolve(_config(tmp_path / f"b{k}", {n: SECTIONS[n]
                                                        for n in (module, "bgc_traits")}))
        assert {m.name for m in got.modules} == {module, "bgc_traits"}


@pytest.mark.parametrize("module", ["biofouling", "regulated_sinking"])
def test_capability_rows(module):
    """A 2-D run is refused by the module's own row, a sigma run and a z-level
    run accepted.  Mutant: the rows after ``sigma_nodes`` with another vertical -> red."""
    def facts(vertical, mesh="fesom2"):
        return _facts(mesh=mesh, vertical=vertical, integrator="euler")

    row = capabilities.verdict(facts("2d"), module)
    assert (row.row_id, row.allowed) == (f"{module}_2d", False)
    assert row.reason == ("the module moves particles in the vertical and needs a 3-D run; "
                          "valid: mode.Fdrift3D true")
    assert capabilities.verdict(facts("z_level"), module).allowed
    assert capabilities.verdict(facts("sigma", "fesomc"), module).row_id == "sigma_nodes"
    order = [r.row_id for r in capabilities.ROWS]
    at = order.index("biofouling_2d")
    assert order[at:at + 5] == ["biofouling_2d", "regulated_sinking_2d", "sigma_nodes", "sigma_sea_ice",
                                "sigma_other"]
    text = (Path(__file__).parents[1] / "docs" / "capabilities.md").read_text()
    assert capabilities.render_markdown().strip() in text


def test_seawater_laws_present():
    """The drag laws, the seawater state and the validity helpers the two modules call are
    names of ``kelp.api.seawater``; the laws are kernel names."""
    for name in ("w_stokes", "w_cheng2009", "w_dietrich1982", "state", "ts_valid", "temp_offset",
                 "T_SAFE", "S_SAFE"):
        assert hasattr(seawater, name), name
    assert {"w_stokes", "w_cheng2009", "w_dietrich1982"} <= set(seawater.KERNEL_NAMES)
