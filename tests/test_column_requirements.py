"""Requirements on the run's own output over a depth, and who reads them.

``FieldRequirement(stream="primary", ...)`` takes the evaluators ``column_anomaly``,
``column_mean`` and ``column_top`` and the fields ``depth_from`` (a property of the module, the
depth in metres), ``offset_const`` (a constant of the module's preflight) and ``cadence_key`` (the
key of the module's configuration that a refused record interval names).  Under test are the forms
the registry accepts, every refusal before any output, and the consumers: the variables a run
reads, units and depth of a role, the record interval, the run record and the shared-field tag.
Nothing here evaluates an average.

The configured cases are ``tests/_column_mesh`` boxes: 5 x 5 nodes, interfaces at 0, 10, 25, 50 m.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from kelp.api import (BackwardPolicy, FieldRequirement, KernelSpec, Preflight, PropertySpec,
                      Resources)
from kelp.core.config import load_config
from kelp.engine import registry
from kelp.engine.capabilities import RunFacts, run_facts
from tests import _column_mesh as cm
from tests._info_refusal import info_error
from tests.test_primary_passive import _edit, _info, _run

HOUR, DAY = 3600.0, 86400.0
#: ``(role, units, has depth)`` of every ``ask`` of :class:`MeanProbe`
SEEN: list = []


def add_uv(u, u_ok, v, v_ok):
    return (u * u_ok, v * v_ok)


def copy_1(a, a_ok):
    return a * a_ok


def copy_2(a, a_ok, b, b_ok):
    return a * a_ok + b * b_ok


def copy_3(a, a_ok, b, b_ok, c, c_ok):
    return a * a_ok + b * b_ok + c * c_ok


COPIES = {1: copy_1, 2: copy_2, 3: copy_3}


class MeanProbe:
    """Requests ``fields`` (keyword arguments of ``FieldRequirement``; stream ``primary`` by
    default) and reads every role that has no ``unread`` entry: the ``active_stage`` ones in a
    ``velocity_add`` kernel, the others in an ``update_state`` kernel.  Its depth is the property
    ``probe_depth``; its preflight gives the constant ``t_offset`` unless ``constant`` is
    False."""
    name = "mean_probe"
    version = "1.0"
    module_id = 120

    def __init__(self, raw):
        self.raw = raw

    @classmethod
    def parse_config(cls, raw):
        return cls(dict(raw))

    def canonical_config(self):
        return dict(self.raw)

    def properties(self):
        return (PropertySpec("probe_depth", "float64", initial=30.0),
                PropertySpec("probe_count", "int32", initial=0),
                PropertySpec("probe_once", "float64", initial=0.0, scope="trajectory"),
                PropertySpec("probe_out", "float64", initial=0.0))

    def required_fields(self):
        return tuple(FieldRequirement(**{"stream": "primary", **f}) for f in self.raw["fields"])

    def _roles(self, kind):
        return [r for f in self.required_fields() if f.role == kind for r in (f.var, f.north)
                if r is not None and r not in self.raw.get("unread", ())]

    def resources(self):
        return Resources(writes=("velocity.add",) if self._roles("active_stage") else ())

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def preflight(self, context):
        for role in self.raw.get("ask", ()):
            SEEN.append((role, context.field_units("primary", role),
                         context.field_has_depth("primary", role)))
        return Preflight(constants={"t_offset": 0.0} if self.raw.get("constant", True) else {})

    def kernels(self):
        def inputs(roles):
            return tuple(f"{p}.{r}" for r in roles for p in ("field", "field_ok"))
        out = []
        active, passive = self._roles("active_stage"), self._roles("passive_step")
        if active:
            out.append(KernelSpec("velocity_add", add_uv, inputs(active), ("du", "dv")))
        if passive:
            # more than three roles: a case that is resolved only, its kernel never compiled
            out.append(KernelSpec("update_state", COPIES.get(len(passive), copy_3),
                                  inputs(passive), ("probe_out",)))
        return tuple(out)


@pytest.fixture(autouse=True)
def _probe(monkeypatch):
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    monkeypatch.delenv("KELP_SHARED_FIELDS_GENERATION", raising=False)
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(MeanProbe)
    SEEN.clear()


def _facts(**kw):
    return RunFacts(**{**dict(backend="numba", mesh="fesom2", vertical="z_level",
                              integrator="rk2", diffusion="off", composition=None, time_dir=1.0,
                              uv_interp="barycentric", sample_interp="barycentric"), **kw})


def _resolve(*fields, facts=None, **settings):
    return registry.resolve_modules({"mean_probe": {"fields": list(fields), **settings}},
                                    facts or _facts())


def _refused(*fields, facts=None, **settings) -> str:
    with pytest.raises(ValueError) as exc:
        _resolve(*fields, facts=facts, **settings)
    return str(exc.value)


ANOMALY = dict(var="u_anom", north="v_anom", role="active_stage", evaluator="column_anomaly",
               depth_from="probe_depth")
MEAN_UV = dict(var="u_ref", north="v_ref", role="passive_step", evaluator="column_mean",
               depth_from="probe_depth")
TOP = dict(var="u_top", north="v_top", role="passive_step", evaluator="column_top")
AT_UV = {**MEAN_UV, "evaluator": "column_at"}
BOTTOM = {**TOP, "evaluator": "column_bottom"}
MEAN_T = dict(var="t_mean", role="passive_step", evaluator="column_mean", source_var="temp",
              depth_from="probe_depth")
KEEL_T = dict(var="t_keel", role="passive_step", source_var="temp", depth_from="probe_depth")
SALT = dict(var="salt", role="passive_step", source_var="salt")
C12 = {"c1": 0.00762, "c2": 0.00129}


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------

def test_construction():
    """The three fields come last, are None or a non-empty str, and the first two stand on the
    primary stream only; ``cadence_key`` may stand on every stream.
    Mutant: the stream not looked at -> red."""
    req = FieldRequirement(stream="primary", **MEAN_T, offset_const="t_offset", cadence_key="k")
    assert (req.depth_from, req.offset_const, req.cadence_key) == ("probe_depth", "t_offset", "k")
    plain = FieldRequirement("atmos", "u10", "active_stage")
    assert (plain.depth_from, plain.offset_const, plain.cadence_key) == (None, None, None)
    assert FieldRequirement("atmos", "u10", "active_stage", cadence_key="k").cadence_key == "k"
    whats = {"depth_from": "the name of a property of the module",
             "offset_const": "the name of a constant of the module's preflight",
             "cadence_key": "a key of the module's configuration"}
    for name, what in whats.items():
        for value, error in ((3, TypeError), ("", ValueError)):
            with pytest.raises(error) as exc:
                FieldRequirement("primary", "t", "passive_step", **{name: value})
            assert str(exc.value) == f"FieldRequirement.{name}: {value!r}; valid: {what}"
    for name in ("depth_from", "offset_const"):
        with pytest.raises(ValueError) as exc:
            FieldRequirement("ocean", "t", "passive_step", **{name: "x"})
        assert str(exc.value) == f"FieldRequirement.{name}: valid only with stream='primary'"


# ---------------------------------------------------------------------------
# the forms
# ---------------------------------------------------------------------------

def _column(kind, evaluator, role, north=None, source_var=None, depth_from="probe_depth",
            params=None, offset_const=None, units=None):
    return registry.ColumnField("mean_probe", 120, kind, evaluator, role, north, source_var,
                                depth_from, params, offset_const, units)


_ACCEPTED = {
    "anomaly": (ANOMALY, _column("active_stage", "column_anomaly", "u_anom", "v_anom")),
    "mean_velocity": (MEAN_UV, _column("passive_step", "column_mean", "u_ref", "v_ref")),
    "velocity_at": (AT_UV, _column("passive_step", "column_at", "u_ref", "v_ref")),
    "top": (TOP, _column("passive_step", "column_top", "u_top", "v_top", depth_from=None)),
    "bottom": (BOTTOM, _column("passive_step", "column_bottom", "u_top", "v_top",
                               depth_from=None)),
    "mean_scalar": ({**MEAN_T, "units": "m"},
                    _column("passive_step", "column_mean", "t_mean", source_var="temp",
                            units="m")),
    "mean_quadratic": ({**MEAN_T, "params": {"c2": 0.00129, "c1": 0.00762},
                        "offset_const": "t_offset"},
                       _column("passive_step", "column_mean", "t_mean", source_var="temp",
                               params=(0.00762, 0.00129), offset_const="t_offset")),
}


@pytest.mark.parametrize("case", sorted(_ACCEPTED))
def test_accepted_forms(case):
    """Each form gives one ``ColumnField`` and nothing among the plain scalars or the stream
    fields.  Mutant: ``c1`` and ``c2`` exchanged -> red on the quadratic."""
    field, want = _ACCEPTED[case]
    got = _resolve(field)
    assert got.column_fields == (want,)
    assert got.primary_fields == () and got.stream_fields == () and got.primary_mask is None
    assert got.primary_cadence == () and got.primary_cadence_keys == ()
    assert got.velocity_writers == (("mean_probe",) if case == "anomaly" else ())


def test_accepted_scalar_at_depth():
    """A plain scalar with ``depth_from`` stays a ``PrimaryField``; without it the field is as
    before.  Mutant: ``depth_from`` not handed on -> red."""
    got = _resolve(KEEL_T, SALT)
    assert got.primary_fields == (
        registry.PrimaryField("mean_probe", 120, "t_keel", "temp", None, "probe_depth"),
        registry.PrimaryField("mean_probe", 120, "salt", "salt"))
    assert got.column_fields == () and got.primary_scalars == ("temp", "salt")


def test_the_lowest_layer_on_sigma():
    """``column_bottom`` is the one evaluator a sigma mesh has; a depth in metres is refused there.
    Mutant: the mesh not looked at -> red (the depth taken for a share of the column)."""
    fields = (registry._check_column("m", 120, FieldRequirement("primary", **f))
              for f in (BOTTOM, AT_UV, MEAN_UV))
    facts = _facts(mesh="fesomc", vertical="sigma", uv_interp="leastsq")
    registry._check_column_facts((), (next(fields),), facts)
    for field in fields:
        with pytest.raises(ValueError, match="averages over a depth and samples at a property's"):
            registry._check_column_facts((), (field,), facts)


def test_accepted_top_in_2d():
    """The top layer is the one evaluator a 2-D run has."""
    assert len(_resolve(TOP, facts=_facts(vertical="2d")).column_fields) == 1


_LATER = {
    "anomaly_passive": {**ANOMALY, "role": "passive_step"},
    "anomaly_scalar": {**ANOMALY, "north": None, "source_var": "temp"},
    "anomaly_no_depth": {**ANOMALY, "depth_from": None},
    "anomaly_units": {**ANOMALY, "units": "m s-1"},
    "mean_active": {**MEAN_UV, "role": "active_stage"},
    "mean_neither": {**MEAN_UV, "north": None},
    "mean_both": {**MEAN_UV, "source_var": "temp"},
    "mean_no_depth": {**MEAN_T, "depth_from": None},
    "mean_velocity_params": {**MEAN_UV, "params": C12},
    "mean_velocity_offset": {**MEAN_UV, "offset_const": "t_offset"},
    "mean_one_param": {**MEAN_T, "params": {"c1": 1.0}},
    "mean_level": {**MEAN_T, "level": "top"},
    "at_active": {**AT_UV, "role": "active_stage"},
    "at_no_depth": {**AT_UV, "depth_from": None},
    "at_scalar": {**MEAN_T, "evaluator": "column_at"},
    "at_params": {**AT_UV, "params": C12},
    "bottom_active": {**BOTTOM, "role": "active_stage"},
    "bottom_depth": {**BOTTOM, "depth_from": "probe_depth"},
    "bottom_scalar": {**BOTTOM, "north": None, "source_var": "temp"},
    "top_depth": {**TOP, "depth_from": "probe_depth"},
    "top_scalar": {**TOP, "north": None, "source_var": "temp"},
    "plain_offset": {**KEEL_T, "offset_const": "t_offset"},
    "unknown": {**MEAN_T, "evaluator": "column_max"},
    "ice_depth": dict(var="a", role="active_stage", evaluator="masked_uv", params={"floor": 0.01},
                      depth_from="probe_depth"),
    "thick_key": dict(var="h", role="passive_step", evaluator="conc_at", params={"volume": 0},
                      cadence_key="k"),
}


@pytest.mark.parametrize("case", sorted(_LATER))
def test_other_forms_arrive_later(case):
    """Every other combination keeps the text the primary stream has for it.
    Mutant: a condition of the form dropped -> red on its row."""
    req = FieldRequirement(stream="primary", **_LATER[case])
    assert _refused(_LATER[case]) == (f"modules.mean_probe: field requirement {req!r} arrives "
                                      "in a later version of KELP")


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------

_MEAN = "modules.mean_probe: the mean of "
_UV = "the current over a depth is taken with numerics.uv_interp barycentric or leastsq (got "
_MESH = ("modules.mean_probe: averages over a depth and samples at a property's depth run on "
         "FESOM2 and HEALPix dual meshes and with velocities on the cell sides in this version "
         "(mesh {}); valid: mesh.type fesom2, or healpix with mesh.healpix_geometry: dual, or one with "
         "velocities on the cell sides")
_3D = "modules.mean_probe: {} averages over layers and needs a 3-D run; valid: mode.Fdrift3D: true"
_REFUSED = {
    "mean_2d": (MEAN_T, dict(vertical="2d"), _3D.format("column_mean")),
    "at_2d": (AT_UV, dict(vertical="2d"), "modules.mean_probe: column_at reads the layer at a "
              "depth and needs a 3-D run; valid: mode.Fdrift3D: true"),
    "bottom_2d": (BOTTOM, dict(vertical="2d"), "modules.mean_probe: column_bottom reads the "
                  "lowest layer and needs a 3-D run; valid: mode.Fdrift3D: true"),
    "uv_interp_bottom": (BOTTOM, dict(uv_interp="edge_leastsq"),
                         "modules.mean_probe: the current of the lowest layer is taken with "
                         "numerics.uv_interp barycentric or leastsq (got edge_leastsq)"),
    "uv_interp_at": (AT_UV, dict(uv_interp="edge_leastsq"),
                     "modules.mean_probe: the current at a depth is taken with numerics.uv_interp "
                     "barycentric or leastsq (got edge_leastsq)"),
    "anomaly_2d": (ANOMALY, dict(vertical="2d"), _3D.format("column_anomaly")),
    "depth_2d": (KEEL_T, dict(vertical="2d"),
                 "modules.mean_probe: a sample of 'temp' at the depth probe_depth needs a 3-D "
                 "run; valid: mode.Fdrift3D: true"),
    "mesh": (MEAN_T, dict(mesh="fesom14"), _MESH.format("fesom14")),
    "mesh_depth": (KEEL_T, dict(mesh="fesom14"), _MESH.format("fesom14")),
    "pixel": (MEAN_T, dict(mesh="healpix", healpix_geometry="pixel"),
              _MESH.format("healpix pixel")),
    "uv_interp": (MEAN_UV, dict(uv_interp="edge_leastsq"), _MEAN + _UV + "edge_leastsq)"),
    "uv_interp_anomaly": (ANOMALY, dict(uv_interp="edge_leastsq"), _MEAN + _UV + "edge_leastsq)"),
    "uv_interp_top": (TOP, dict(uv_interp="edge_leastsq"),
                      "modules.mean_probe: the current of the top layer is taken with "
                      "numerics.uv_interp barycentric or leastsq (got edge_leastsq)"),
    "sample_leastsq": (MEAN_T, dict(sample_interp="leastsq"), _MEAN + "'temp' over a depth is "
                       "taken with numerics.sample_interp barycentric or nearest (got leastsq)"),
    "sample_idw": (MEAN_T, dict(sample_interp="idw"), _MEAN + "'temp' over a depth is "
                   "taken with numerics.sample_interp barycentric or nearest (got idw)"),
    "pchip": (MEAN_T, dict(pchip=True),
              "modules.mean_probe: a once-per-step sample of 'temp' from the run's own output is "
              "not defined with temporal_reconstruction: pchip in this version; valid: linear"),
    "pchip_velocity": (MEAN_UV, dict(pchip=True),
                       "modules.mean_probe: a once-per-step sample of the velocity from the "
                       "run's own output is not defined with temporal_reconstruction: pchip in "
                       "this version; valid: linear"),
    "pchip_anomaly": (ANOMALY, dict(pchip=True),
                      "modules.mean_probe: the PCHIP reconstruction is not supported with "
                      "velocity terms in this version; valid: numerics.temporal_reconstruction: "
                      "linear"),
}


@pytest.mark.parametrize("case", sorted(_REFUSED))
def test_refused(case):
    """The run facts each form needs.  Mutant: a check dropped -> red on its rows."""
    field, facts, text = _REFUSED[case]
    assert _refused(field, facts=_facts(**facts)) == text


def test_scalar_rules_leave_the_others():
    """``sample_interp: leastsq`` is refused for the mean of a scalar only, ``edge_leastsq`` for
    a velocity only.  Mutant: either check on every column field -> red."""
    assert _resolve(MEAN_UV, KEEL_T, facts=_facts(sample_interp="leastsq")).column_fields
    assert _resolve(MEAN_T, KEEL_T, facts=_facts(uv_interp="edge_leastsq")).column_fields


@pytest.mark.parametrize("name", ["nothing", "probe_count", "probe_once"])
def test_depth_property(name):
    """The depth is a float64 record property of the module: no unknown name, no other dtype and
    no property written once per trajectory.  Mutant: the names alone compared -> red."""
    for field in (MEAN_T, KEEL_T):
        field = {**field, "depth_from": name}
        req = FieldRequirement(stream="primary", **field)
        # before every fact of the run
        assert _refused(field, facts=_facts(vertical="2d")) == (
            f"modules.mean_probe: field requirement {req!r}: depth_from '{name}' is no float64 "
            "property of the module with scope record and restart=True; valid: probe_depth, "
            "probe_out")


def test_depth_property_restarted():
    """A ``restart=False`` property is no depth: the step after a restart would read its initial
    value.  Mutant: ``restart`` not looked at -> red."""
    req = FieldRequirement(stream="primary", **MEAN_T)
    held = PropertySpec("probe_depth", "float64", initial=0.0, restart=False)
    registry._check_depth_property("m", [req], [PropertySpec("probe_depth", "float64")])
    with pytest.raises(ValueError, match="valid: none$"):
        registry._check_depth_property("m", [req], [held])


def test_refusal_order():
    """A run that breaks several rules is told them in one order: 3-D run, mesh, velocity
    interpolation, scalar interpolation, reconstruction in time."""
    broken = dict(vertical="2d", mesh="fesom14", uv_interp="edge_leastsq", sample_interp="idw",
                  pchip=True)
    mended = [("vertical", "z_level", "needs a 3-D run"), ("mesh", "fesom2", "(mesh fesom14)"),
              ("uv_interp", "leastsq", "numerics.uv_interp"),
              ("sample_interp", "nearest", "numerics.sample_interp"),
              ("pchip", False, "pchip")]
    for key, good, words in mended:
        assert words in _refused(MEAN_T, MEAN_UV, facts=_facts(**broken)), key
        broken[key] = good
    _resolve(MEAN_T, MEAN_UV, facts=_facts(**broken))


def test_reader_rule():
    """A role of an average that no kernel reads is refused, as one of a plain scalar is.
    Mutant: requirements with an evaluator left out of the check -> red."""
    req = FieldRequirement(stream="primary", **MEAN_T)
    assert _refused(MEAN_T, SALT, unread=["t_mean"]) == (
        f"modules.mean_probe: field requirement {req!r} is read by no kernel of the module; "
        "valid: a kernel input field.<role> or field_ok.<role> (of a velocity_add kernel for an "
        "active_stage field)")


def test_one_sample_per_role():
    """Two averages, or an average and a plain scalar, do not share a role.
    Mutant: requirements with an evaluator left out of the check -> red."""
    first = "modules.mean_probe: two passive_step requirements of the module give the role "
    assert _refused(MEAN_T, {**MEAN_T, "source_var": "salt"}) == (
        first + "'t_mean' (the run's dataset (variable 'temp', column_mean) and the run's dataset "
        "(variable 'salt', column_mean)), so field.t_mean would name two samples; valid: one")
    assert _refused(MEAN_UV, {**TOP, "var": "u_ref"}) == (
        first + "'u_ref' (the run's dataset (the velocity, column_mean) and the run's dataset "
        "(the velocity, column_top)), so field.u_ref would name two samples; valid: one")
    assert _refused({**SALT, "var": "t_mean"}, MEAN_T).startswith(
        first + "'t_mean' (the run's dataset (variable 'salt') and ")


# ---------------------------------------------------------------------------
# configured runs
# ---------------------------------------------------------------------------

def _case(tmp, *fields, record_dt=HOUR, n_steps=2, numerics=None, mode=None, streams=None,
          **settings) -> Path:
    """A 3-D run with node velocities ``unod``, ``vnod`` and the layer fields ``temp`` (degC)
    and ``salt`` (psu)."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    mesh, data = cm.column_files(
        tmp, [0.0, 10.0, 25.0, 50.0], n_time=6, t0="2001-01-01 00:00:00", record_dt=record_dt,
        scalars={"temp": (lambda z: 7.0 - 0.1 * z, "degC"), "salt": (lambda z: 35.0 + 0.0 * z,
                                                                     "psu")})
    cfg = cm.column_config(tmp, mesh, data, cm.seed_rows([5.0, 20.0]), dt=HOUR, n_steps=n_steps,
                           mode=mode, numerics={"sample_interp": "barycentric",
                                                **(numerics or {})},
                           modules={"mean_probe": {"fields": list(fields), **settings}})
    return cfg if streams is None else _edit(cfg, data={"aux_streams": streams})


def _refusal(cfg) -> str:
    """The refusal of the run, the same as that of ``kelp info``, with no output written."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError) as exc:
            _run(cfg)
        assert info_error(cfg) == str(exc.value)
    assert not list(cfg.parent.glob("out*"))
    return str(exc.value)


_CONFIGURED = {
    "2d": (MEAN_T, dict(mode={"Fdrift3D": False, "Fdrift2D": True}), "mode.Fdrift3D: true"),
    "uv_interp": (TOP, dict(numerics={"uv_interp": "edge_leastsq"}), "(got edge_leastsq)"),
    "default_sample_interp": (MEAN_T, dict(numerics={"sample_interp": "leastsq"}),
                              "(got leastsq)"),
}


@pytest.mark.parametrize("case", sorted(_CONFIGURED))
def test_refused_from_the_configuration(tmp_path, case):
    """``kelp run`` and ``kelp info`` refuse with the same text, before any output.
    Mutant: ``sample_interp`` not taken from the configuration -> red."""
    field, sections, tail = _CONFIGURED[case]
    assert _refusal(_case(tmp_path, field, **sections)).endswith(tail)


def test_fact_of_the_configuration(tmp_path):
    """``RunFacts.sample_interp`` is ``numerics.sample_interp``, no part of ``describe``."""
    facts = run_facts(load_config(str(_case(tmp_path, SALT))))
    assert facts.sample_interp == "barycentric" and "barycentric" not in facts.describe()


def test_offset_constant(tmp_path):
    """The constant subtracted from a scalar is one of the module's preflight.
    Mutant: the check dropped -> red (accepted)."""
    field = {**MEAN_T, "offset_const": "t_offset"}
    _info(_case(tmp_path / "a", field))
    assert _refusal(_case(tmp_path / "b", field, constant=False)) == (
        "modules.mean_probe: column_mean of 'temp' (t_mean): offset_const 't_offset' is not a "
        "run constant of the module; valid: the names of its Preflight.constants (none)")


# ---------------------------------------------------------------------------
# the variables a run reads
# ---------------------------------------------------------------------------

def test_scalars_union():
    """The variables of the plain scalars, then those of the averages, each once; the run's own
    velocity is none of them.  Mutant: the averages left out -> red."""
    assert _resolve({**MEAN_T}, SALT, MEAN_UV).primary_scalars == ("salt", "temp")
    assert _resolve({**MEAN_T, "source_var": "salt"}, SALT).primary_scalars == ("salt",)
    assert _resolve(MEAN_UV).primary_scalars == ()


def test_units_and_depth(tmp_path):
    """A module whose only requirement of ``salt`` is an average gets its units and its depth
    in the preflight.  Mutant: the comparison with the plain form kept in either binder -> red
    ("requests no such field")."""
    _info(_case(tmp_path, {**MEAN_T, "source_var": "salt"}, ask=["t_mean"]))
    assert SEEN == [("t_mean", "psu", True)]


def test_velocity_has_no_units(tmp_path):
    """The run's own velocity is no scalar: its role has no units to ask for."""
    assert _refusal(_case(tmp_path, MEAN_UV, ask=["u_ref"])).startswith(
        "modules.mean_probe: field_units('primary', 'u_ref'): the module requests no such field")


def test_variable_checked(tmp_path):
    """The variable of an average is looked for, and its units class compared, before the
    module's preflight.  Mutants: the averages left out of either -> red."""
    assert _refusal(_case(tmp_path / "a", {**MEAN_T, "source_var": "thetao"})) == (
        "modules.mean_probe: the variable 'thetao' is not in the run's dataset (needed once per "
        "step for t_mean); valid: a variable of data.ncinput or data.ncinput_scalars "
        "(there: salt, ssh, temp, unod, vnod, w)")
    assert _refusal(_case(tmp_path / "b", {**MEAN_T, "units": "m s-1"})).startswith(
        "modules.mean_probe: the variable 'temp' of the run's dataset has the units 'degC'; "
        "t_mean needs m s-1, ")


def test_record_and_tag(tmp_path):
    """The run record of the statistics and the tag of the shared fields name a variable that
    only an average reads.  Mutant: the averages left out of ``primary_scalars`` -> red."""
    from kelp import tracking
    from kelp.statistics.config import primary_scalars_of
    cfg = _case(tmp_path, MEAN_T, numerics={"shared_fields_generation": "g"})
    config = load_config(str(cfg))
    assert primary_scalars_of(config) == ("temp",)
    names = registry.resolve_config(config).primary_scalars
    assert (tracking._shared_fields_tag(config, primary_scalars=names)
            != tracking._shared_fields_tag(config))


def test_info_needs_the_preflight():
    """A module that reads averages and nothing else has preflight lines.
    Mutant: ``column_fields`` not looked at -> red."""
    from types import SimpleNamespace

    from kelp.cli.main import _needs_preflight_lines
    bare = dict(modules=(), stream_fields=(), primary_fields=(), facts=_facts())
    diffusion = SimpleNamespace(enabled=False)
    assert not _needs_preflight_lines(SimpleNamespace(**bare, column_fields=()), diffusion)
    assert _needs_preflight_lines(SimpleNamespace(**bare, column_fields=(1,)), diffusion)


# ---------------------------------------------------------------------------
# the record interval
# ---------------------------------------------------------------------------

def test_resolved_cadence():
    """The velocity stands once per module and limit, without a variable; the keys go beside
    the entries, whose form is as before.  Mutant: one entry per velocity requirement -> red."""
    limit = dict(max_interval_s=DAY, cadence_key="ocean_d")
    got = _resolve({**ANOMALY, **limit}, {**MEAN_UV, **limit}, {**TOP, **limit},
                   {**MEAN_T, "warn_interval_s": HOUR})
    assert got.primary_cadence == (("mean_probe", "u_anom", None, DAY, None),
                                   ("mean_probe", "t_mean", "temp", None, HOUR))
    assert got.primary_cadence_keys == ("ocean_d", None)
    assert len(_resolve({**ANOMALY, **limit}, {**TOP, "max_interval_s": HOUR}).primary_cadence) == 2


_INTERVAL = ("modules.mean_probe: data.ncinput: role {}: the interval between records 0 and 1 "
             "(2001-01-01T00:00:00 .. 2001-01-31T00:00:00) is 30 days (2592000 s), longer than the "
             "limit of {} s of modules.mean_probe; give the records at the module's cadence, or "
             "raise modules.mean_probe.{}")


@pytest.mark.parametrize("field", [MEAN_UV, ANOMALY, TOP], ids=["mean", "anomaly", "top"])
def test_velocity_cadence(tmp_path, field):
    """A daily limit on the velocity and 30-day records: refused naming the variable of u and
    the module's key.  Mutant: only requirements with ``source_var`` checked -> red."""
    cfg = _case(tmp_path, {**field, "max_interval_s": DAY, "cadence_key": "ocean_d"},
                record_dt=30 * DAY)
    assert _refusal(cfg) == _INTERVAL.format("unod", 86400, "ocean_d")


def test_velocity_cadence_healpix(tmp_path):
    """On HEALPix the velocity is found by the reader's names."""
    pytest.importorskip("healpy")
    from tests.test_primary_passive import _healpix
    cfg = _healpix(tmp_path, modules={"mean_probe": {"fields": [
        {**TOP, "max_interval_s": HOUR, "cadence_key": "ocean_d"}]}})
    cfg = _edit(cfg, mode={"var_u": None, "var_v": None})
    text = _refusal(cfg)
    assert text.startswith("modules.mean_probe: data.ncinput: role uo: "), text
    assert text.endswith("or raise modules.mean_probe.ocean_d")


def _bgc(tmp):
    return {"bgc": {"reader": "fesom2", "path": str(Path(tmp) / "data.nc"),
                    "time_averaging": "instant", "variables": {"algae": "salt"}}}


def test_three_keys(tmp_path):
    """Three requirements of one module with three keys, one of them on an auxiliary stream:
    each refusal names its own, although the module also has the key that names the others.
    Mutants: the lookup per module, on the run's own output or on a stream -> red."""
    rows = [(TOP, "ocean_d", "data.ncinput: role unod"),
            (MEAN_T, "temp_d", "data.ncinput: role t_mean"),
            (dict(stream="bgc", var="algae", role="passive_step"), "bgc_d",
             "data.aux_streams.bgc: role algae")]
    for k, (_f, key, where) in enumerate(rows):
        fields = [{**f, "max_interval_s": DAY if j == k else 60 * DAY, "cadence_key": name}
                  for j, (f, name, _w) in enumerate(rows)]
        cfg = _case(tmp_path / str(k), *fields, record_dt=30 * DAY, unread=["v_top"],
                    streams=_bgc(tmp_path / str(k)), max_forcing_interval_h=1.0)
        text = _refusal(cfg)
        assert text.split(": the interval")[0].endswith(where), text
        assert text.endswith(f"or raise modules.mean_probe.{key}"), text


def test_old_key_lookup(tmp_path):
    """Without ``cadence_key`` a refusal names the module's one key for its forcing interval,
    on the run's own output and on a stream, as ``windage`` relies on.
    Mutant: ``cadence_key`` alone -> red."""
    for k, field in enumerate((MEAN_T, dict(stream="bgc", var="algae", role="passive_step"))):
        tmp = tmp_path / str(k)
        cfg = _case(tmp, {**field, "max_interval_s": DAY}, record_dt=30 * DAY,
                    max_forcing_interval_h=24.0, streams=_bgc(tmp) if k else None)
        assert _refusal(cfg).endswith("or raise modules.mean_probe.max_forcing_interval_h")
    from kelp.modules.windage import Windage
    fields = Windage.parse_config({"stream": "atmos", "wind_factor": 0.01}).required_fields()
    assert [f.cadence_key for f in fields] == [None]


def test_cadence_without_a_step_count(tmp_path):
    """Without a step count ``kelp info`` names what it could not check, the velocity by
    its variable; :func:`not_checked_lines` without the dataset says "the velocity"."""
    from kelp.engine.primary_cadence import not_checked_lines
    from kelp.readers import get_reader
    cfg = _case(tmp_path, {**TOP, "max_interval_s": DAY}, {**MEAN_T, "max_interval_s": DAY})
    line = ("  the record interval of {}: not checked (kelp info needs numerics.dt and the step "
            "count)")
    lines = _info(_edit(cfg, "b.yaml", time={"n_steps": None})).splitlines()
    assert lines.count(line.format("temp")) == 1 and lines.count(line.format("unod")) == 1
    config = load_config(str(cfg))
    with get_reader("fesom2").open_dataset(config.data.ncinput, mode_cfg=config.mode) as ds:
        assert not_checked_lines(registry.resolve_config(config), config, ds) == [
            line.format("unod"), line.format("temp")]
    assert not_checked_lines(registry.resolve_config(config))[0] == line.format("the velocity")
