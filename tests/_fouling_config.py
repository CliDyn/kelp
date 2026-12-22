"""The configurations of the ``biofouling`` and ``regulated_sinking`` tests (not collected).

Two forms of a run: :func:`load` writes a YAML without data, for what ``load_config`` and the
resolution refuse; :func:`column_run` is a configured 3-D column run (``tests/_column_mesh``;
interfaces at 0, 10, 25 and 50 m) whose output holds every scalar the two modules read.
:func:`planned` gives a module's preflight of a run stated by hand.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import pytest
import yaml

from kelp.api.preflight import StreamFieldInfo
from kelp.core.config import load_config
from kelp.engine import preflight as pre
from kelp.engine import registry
from tests import _column_mesh as cm
from tests._info_refusal import info_error

DAY, HOUR = 86400.0, 3600.0
LEVELS = (0.0, 10.0, 25.0, 50.0)
ENDS = {"surface_outcome": "clamp_alive", "bed_outcome": "to_settled"}
#: a sphere of 0.1 mm whose algae and production come from the run's own output
BF = {"r_pl": 1e-4, "rho_pl": 920.0, "algae_vars": ["DiaC"], "npp_vars": ["NPPd3D"],
      "npp_units": "mmol_m3_d", **ENDS}
#: the same with every biogeochemical field from the stream ``bgc``
BF_STREAM = {**{k: v for k, v in BF.items() if not k.endswith("_vars")}, "bgc_stream": "bgc"}
RS = dict(ENDS)
RS_STREAM = {**RS, "bgc_stream": "bgc"}
SECTIONS = {"biofouling": BF, "regulated_sinking": RS}
#: variable -> (value, units attribute)
SCALARS = {"temp": (10.0, "degC"), "salt": (35.0, "psu"), "DiaC": (1.0, "mmol/m3"),
           "PhyC": (0.5, "mmol/m3"), "NPPd3D": (0.8, "mmol m-3 d-1"),
           "NPPn3D": (0.2, "mmol m-3 d-1"), "DIN": (5.0, "mmol/m3")}
WHERE = "data.ncinput or data.ncinput_scalars"


def without(section, *keys) -> dict:
    return {k: v for k, v in section.items() if k not in keys}


# ---------------------------------------------------------------------------
# the configuration alone
# ---------------------------------------------------------------------------

def yaml_file(tmp, module, section, *, three_d=True, mesh=None, numerics=None, data=None,
              time_dir=1.0, streams=()) -> Path:
    """A YAML without data; ``streams`` names the roles of a stream ``bgc``."""
    data = dict(data or {})
    if streams:
        data["aux_streams"] = {"bgc": {"reader": "fesom2", "path": "bgc.nc",
                                       "time_averaging": "instant",
                                       "variables": {role: role for role in streams}}}
    doc = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d, "time_dir": time_dir},
           "mesh": {"type": "fesom2", **(mesh or {})},
           "numerics": {"integrator": "euler", **(numerics or {})},
           "data": data, "time": {}, "modules": {module: section}}
    path = Path(tmp) / "config.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return path


def load(tmp, module, section, **kw):
    return load_config(str(yaml_file(tmp, module, section, **kw)))


def load_refusal(tmp, module, section, *, head=None, **kw) -> str:
    """The message of ``load_config`` (``kelp run`` starts with it), which is that of
    ``kelp info``, after its ``head`` (default ``modules.<module>: ``)."""
    path = yaml_file(tmp, module, section, **kw)
    with pytest.raises(ValueError) as exc:
        load_config(str(path))
    text, head = str(exc.value), head or f"modules.{module}: "
    assert info_error(path) == text
    assert head in text, text
    return text[text.index(head) + len(head):]


# ---------------------------------------------------------------------------
# the preflight of a run stated by hand
# ---------------------------------------------------------------------------

def planned(tmp, module, section, *, dt=HOUR, units=None, flat=(), convention=None, streams=None,
            az=False, levels=LEVELS):
    """``(module, Preflight, plan, warnings)`` of a 3-D z-level run with the interfaces
    ``levels``: ``units`` replaces units attributes of :data:`SCALARS`, ``flat`` names the
    variables without a vertical dimension, ``streams`` maps the roles of the stream ``bgc``
    to their units."""
    numerics = {"dt": dt}
    if az:
        numerics["diffusion"] = {"enabled": True, "az_enabled": True, "az_const": 1e-4}
    cfg = load(tmp, module, section, numerics=numerics, streams=tuple(streams or ()),
               data=None if convention is None else {"ts_convention": convention})
    names = {name: unit for name, (_value, unit) in SCALARS.items()}
    names.update(units or {})
    context = pre.build_context(
        cfg, cm.column_mesh(levels), dt=dt, time_dir=1.0, integrator="euler",
        time_units="seconds since 2000-01-01", calendar="standard", t_first=0.0, t_last=10 * dt,
        n_particles=0, particle_offset=0, release_step=None, seed_path=None, first_record=None,
        primary_units=names, primary_depths={name: name not in flat for name in names},
        stream_fields={("bgc", role): StreamFieldInfo("bgc", role, (role,), unit, True)
                       for role, unit in (streams or {}).items()})
    seen = []
    cls = type(registry.resolve_config(cfg).modules[0].module)
    real = cls.preflight
    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        patch.setattr(cls, "preflight", lambda self, ctx: seen.append(real(self, ctx)) or seen[-1])
        got = pre.preflight_modules(registry.resolve_config(cfg), context,
                                    diffusion=cfg.numerics.diffusion)
    return (got.modules[0].module, seen[0], got.plan,
            [str(w.message) for w in caught if w.category is UserWarning])


def attributes(plan, module) -> dict:
    """The module's global attributes in their order, without the prefix."""
    head = f"{module}_"
    return {k[len(head):]: v for k, v in plan.attributes.items() if k.startswith(head)}


def preflight_refusal(*args, **kw) -> str:
    with pytest.raises(ValueError) as exc:
        planned(*args, **kw)
    return str(exc.value)


# ---------------------------------------------------------------------------
# a configured run
# ---------------------------------------------------------------------------

def column_run(tmp, module, section, *, units=None, drop=(), flat=(), record_dt=None, dt=HOUR,
               stream=None, data=None) -> Path:
    """The YAML of a column run of two steps.  ``units`` replaces units attributes, ``drop``
    leaves scalars out, ``flat`` writes them without a vertical dimension.  ``stream`` is the
    ``variables`` mapping of a stream ``bgc`` that reads the same file."""
    n_time = 6
    scalars = {}
    for name, (value, unit) in SCALARS.items():
        if name not in drop:
            scalars[name] = ([value] * n_time, (units or {}).get(name, unit))
    mesh, path = cm.column_files(
        tmp, LEVELS, n_time=n_time, record_dt=record_dt,
        scalars={k: v for k, v in scalars.items() if k not in flat},
        scalars_2d={k: v for k, v in scalars.items() if k in flat})
    cfg = cm.column_config(tmp, mesh, path, cm.seed_rows([5.0, 20.0]), dt=dt, n_steps=2,
                           modules={module: section})
    extra = dict(data or {})
    if stream is not None:
        extra["aux_streams"] = {"bgc": {"reader": "fesom2", "path": str(path),
                                        "time_averaging": "instant", "variables": stream}}
    if extra:
        doc = yaml.safe_load(cfg.read_text(encoding="utf-8"))
        doc["data"].update(extra)
        cfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return cfg


def run_refusal(cfg) -> str:
    """The refusal of the run, before any output, and the same text from ``kelp info`` (asked
    first: it steps no particle when a refusal is missing)."""
    from tests.test_primary_passive import _run
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shown = info_error(cfg)
        with pytest.raises(ValueError) as exc:
            _run(Path(cfg))
    text = str(exc.value)
    assert shown.endswith(text)
    assert not list(Path(cfg).parent.glob("out*"))
    return text
