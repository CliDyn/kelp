"""The ``windage`` module: the kernels, the configuration and the declarations.

The kernels add ``du = time_dir·alpha·w(d)·(U10 − u_rel)`` (and ``dv``
alike) at every integrator stage (Wagner et al. 2022, Eq. 6; the taper and
the relative wind of OpenDrift): ``w = 1`` in 2-D, ``clip(1 − d/D, 0, 1)``
with the taper depth ``D`` and ``select(d <= 0, 1, 0)`` for
``surface_only`` in 3-D, ``d = max(z, 0)`` and ``d = 0`` for a ``SURFACED``
particle (6); ``u_rel`` is the stage's physical ocean velocity with
``relative_wind`` and zero otherwise; ``fail = 1`` where a wind component is
missing and ``alpha·w > 0``.

The kernels are called in the host form (Python floats through
:mod:`kelp.api.ops`) and through the generated ``velocity_add`` driver.  The
expected values are the numbers of the module's equations with ``alpha =
0.03``, ``D = 0.1 m`` and a 10 m/s wind (absolute tolerance 1e-15), never
values computed by the code under test.  Each test names the mutants of the
source that turn it red.  Only synthetic data.
"""
from __future__ import annotations

import dataclasses
import inspect
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from kelp.api import KernelSpec, PropertySpec, RunShape
from kelp.core.config import load_config
from kelp.engine import preflight as pre
from kelp.engine import registry
from kelp.engine.capabilities import RunFacts
from kelp.modules import windage as wm
from tests import _column_mesh as cm

TOL = 1e-15
ALPHA = 0.03
D = 0.1
SURFACED = 6.0
ALIVE = 1.0
#: (depth form, relative wind) -> the kernel of the variant
FUNCS = {
    ("surface", False): wm.windage_2d_absolute,
    ("surface", True): wm.windage_2d_relative,
    ("taper", False): wm.windage_taper_absolute,
    ("taper", True): wm.windage_taper_relative,
    ("surface_only", False): wm.windage_surface_only_absolute,
    ("surface_only", True): wm.windage_surface_only_relative,
}
VARIANTS = tuple(FUNCS)
STREAMS = (("atmos", "cf_latlon", ("u10", "v10")),)
FIELDS = ("field.u10", "field.v10", "field_ok.u10", "field_ok.v10")


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


def _args(form, relative, *, time_dir=1.0, z=0.0, status=ALIVE, u_base=0.0, v_base=0.0,
          u10=10.0, v10=0.0, u_ok=1.0, v_ok=1.0, alpha=ALPHA, depth_m=D):
    """The positional arguments of the variant's kernel, in the order of its parameters:
    ``time_dir``, (``z``, ``status``), (``u_base``, ``v_base``), the wind and its flags,
    ``alpha``, (``depth_m``)."""
    args = [time_dir]
    if form != "surface":
        args += [z, status]
    if relative:
        args += [u_base, v_base]
    args += [u10, v10, u_ok, v_ok, alpha]
    if form == "taper":
        args.append(depth_m)
    return tuple(args)


def _call(form, relative, **row):
    return FUNCS[(form, relative)](*_args(form, relative, **row))


def _same(got, want):
    """``got`` equals ``want`` within TOL and, where ``want`` is a zero, with its sign; a NaN or
    an infinity never equals."""
    if not abs(got - want) <= TOL:
        return False
    if want == 0.0:
        return got == 0.0 and math.copysign(1.0, got) == math.copysign(1.0, want)
    return True


def _check(form, relative, want_du, want_dv, want_fail=0, **row):
    du, dv, fail = _call(form, relative, **row)
    label = (form, relative, row)
    assert _same(du, want_du) and _same(dv, want_dv), (label, du, dv, want_du, want_dv)
    assert fail == want_fail, (label, fail)


def _facts(vertical="2d", sigma_layer=None, sigma_mean=False, time_dir=1.0, streams=STREAMS):
    return RunFacts(backend="numba", mesh="fesom2", vertical=vertical, integrator="rk4",
                    diffusion="off", composition=None, time_dir=time_dir,
                    sigma_layer=sigma_layer, sigma_mean=sigma_mean, aux_streams=streams)


def _section(**kw):
    raw = {"stream": "atmos", "wind_factor": ALPHA}
    raw.update(kw)
    return raw


def _resolve(section, vertical="2d", **kw):
    return registry.resolve_modules({"windage": section}, _facts(vertical, **kw))


def _add_spec(resolved):
    (module,) = resolved.modules
    specs = [k for k in module.kernels if k.hook == "velocity_add"]
    assert len(specs) == 1
    return specs[0]


# ---------------------------------------------------------------------------
# 1. the kernel rows
# ---------------------------------------------------------------------------

def test_windage_kernel_rows():
    """alpha = 0.03, D = 0.1 m: an east wind of 10 m/s gives (0.3, 0.0) at the surface in every
    variant, a south wind (v10 = -10) (0.0, -0.3), the east wind backward (-0.3, -0.0); the taper
    at z = 0.05 gives half (0.15), at z = 0.2 nothing; surface_only gives 0.3 at z = 0 and
    nothing at z = 0.01; the relative wind with a current of 0.5 m/s east gives 0.03·9.5 =
    0.285, backward (-0.285, -0.0) (the physical current is subtracted before the time
    direction); a SURFACED particle (6) at z = 3 gets the full 0.3; the 2-D kernels have no
    depth parameter.  Zero components are checked with their sign.

    Mutants: sign reversed; alpha·100; no time_dir; the taper ignoring depth; U10 + u_base;
    surface_only applied below the surface; SURFACED not given d = 0; time_dir·u_base (the
    backward relative row gives -0.315); a NaN in place of a non-zero component -> each red."""
    for form, relative in VARIANTS:
        _check(form, relative, 0.3, 0.0)
        _check(form, relative, 0.0, -0.3, u10=0.0, v10=-10.0)
        _check(form, relative, -0.3, -0.0, time_dir=-1.0)
    for relative in (False, True):
        _check("taper", relative, 0.15, 0.0, z=0.05)
        _check("taper", relative, 0.0, 0.0, z=0.2)
        _check("surface_only", relative, 0.3, 0.0, z=0.0)
        _check("surface_only", relative, 0.0, 0.0, z=0.01)
        for form in ("taper", "surface_only"):
            _check(form, relative, 0.3, 0.0, z=3.0, status=SURFACED)
            _check(form, relative, 0.0, 0.0, z=3.0, status=ALIVE)
    for form in ("surface", "taper", "surface_only"):
        _check(form, True, 0.285, 0.0, u_base=0.5)
        _check(form, True, -0.285, -0.0, u_base=0.5, time_dir=-1.0)
        _check(form, True, 0.0, -0.3, u10=0.0, v10=-10.0, u_base=0.0, v_base=0.0)
        _check(form, True, 0.0, 0.006, u10=0.0, v10=0.0, v_base=-0.2)
    for relative in (False, True):
        params = inspect.signature(FUNCS[("surface", relative)]).parameters
        assert "z" not in params and "status" not in params
        assert ("u_base" in params) == relative
    # the 2-D kernels give the same at any state depth: they do not read it
    assert _call("surface", False) == (0.3, 0.0, 0)


# ---------------------------------------------------------------------------
# 2. a missing wind
# ---------------------------------------------------------------------------

def test_windage_missing_wind_failure():
    """A missing wind (both flags 0, the driver's zeros in the fields): alpha = 0.03 at d = 0
    fails (fail = 1, du = dv = 0) in every variant; alpha = 0 does not (du == 0.0); a particle
    below the taper (z = 0.2) or below the surface with surface_only (z = 0.01) does not fail;
    only the north flag 0 (the east flag 1) fails at d = 0; a valid wind never fails.

    Mutants: fail ignoring the flags; failing on alpha > 0 alone (a deep particle fails); only
    the east flag read -> each red."""
    missing = dict(u10=0.0, v10=0.0, u_ok=0.0, v_ok=0.0)
    for form, relative in VARIANTS:
        _check(form, relative, 0.0, 0.0, 1, **missing)
        du, dv, fail = _call(form, relative, alpha=0.0, **missing)
        assert du == 0.0 and dv == 0.0 and fail == 0, (form, relative)
        _check(form, relative, 0.3, 0.0, 0)
        _check(form, relative, 0.0, 0.0, 1, u10=0.0, v10=0.0, u_ok=1.0, v_ok=0.0)
        _check(form, relative, 0.0, 0.0, 1, u10=0.0, v10=0.0, u_ok=0.0, v_ok=1.0)
    for relative in (False, True):
        _check("taper", relative, 0.0, 0.0, 0, z=0.2, **missing)
        _check("surface_only", relative, 0.0, 0.0, 0, z=0.01, **missing)
        for form in ("taper", "surface_only"):
            _check(form, relative, 0.0, 0.0, 1, z=3.0, status=SURFACED, **missing)


def test_taper_edge_missing_wind_no_failure():
    """At the taper depth itself (z = D = 0.1) the weight is 0: a missing wind gives no term and
    no failure; just above it (z = 0.0999999, w = 1e-6) the particle fails.

    Mutant: the failure on alpha > 0 alone -> red at z = 0.1."""
    missing = dict(u10=0.0, v10=0.0, u_ok=0.0, v_ok=0.0)
    for relative in (False, True):
        du, dv, fail = _call("taper", relative, z=0.1, **missing)
        assert du == 0.0 and dv == 0.0 and fail == 0
        assert _call("taper", relative, z=0.0999999, **missing)[2] == 1


# ---------------------------------------------------------------------------
# 3. the declared inputs
# ---------------------------------------------------------------------------

#: (vertical, depth, relative, source) -> the velocity_add inputs
_INPUTS = {
    ("2d", 0.1, False, "constant"):
        ("time_dir", *FIELDS, "const.alpha"),
    ("2d", 0.1, True, "constant"):
        ("time_dir", "u_base", "v_base", *FIELDS, "const.alpha"),
    ("2d", "surface_only", False, "seed_column"):
        ("time_dir", *FIELDS, "wind_factor"),
    ("2d", 0.1, True, "seed_column"):
        ("time_dir", "u_base", "v_base", *FIELDS, "wind_factor"),
    ("z_level", 0.1, False, "constant"):
        ("time_dir", "z", "status", *FIELDS, "const.alpha", "const.depth_m"),
    ("z_level", 0.1, True, "constant"):
        ("time_dir", "z", "status", "u_base", "v_base", *FIELDS, "const.alpha", "const.depth_m"),
    ("z_level", 0.1, False, "seed_column"):
        ("time_dir", "z", "status", *FIELDS, "wind_factor", "const.depth_m"),
    ("z_level", 0.1, True, "seed_column"):
        ("time_dir", "z", "status", "u_base", "v_base", *FIELDS, "wind_factor", "const.depth_m"),
    ("z_level", "surface_only", False, "constant"):
        ("time_dir", "z", "status", *FIELDS, "const.alpha"),
    ("z_level", "surface_only", True, "constant"):
        ("time_dir", "z", "status", "u_base", "v_base", *FIELDS, "const.alpha"),
    ("z_level", "surface_only", False, "seed_column"):
        ("time_dir", "z", "status", *FIELDS, "wind_factor"),
    ("z_level", "surface_only", True, "seed_column"):
        ("time_dir", "z", "status", "u_base", "v_base", *FIELDS, "wind_factor"),
}
_FUNCTION = {("2d", False): "windage_2d_absolute", ("2d", True): "windage_2d_relative"}


def _section_of(depth, relative, source):
    factor = {"source": "seed_column", "column": 7} if source == "seed_column" else ALPHA
    return _section(wind_factor=factor, depth=depth, relative_wind=relative)


@pytest.mark.parametrize("key", sorted(_INPUTS, key=str))
def test_windage_kernel_inputs_exact(key):
    """Through resolve_modules: the velocity_add kernel of each (run, depth, wind, source) reads
    exactly the inputs of its function's parameters, in order, and outputs (du, dv, fail); a 2-D
    run reads neither z nor status, the absolute wind no u_base; the seed column adds the init
    kernel seed_column_7 -> wind_factor.  The function is the variant's.

    Mutant: an extra input (e.g. the depth of the first interface) -> red."""
    vertical, depth, relative, source = key
    resolved = _resolve(_section_of(depth, relative, source), vertical)
    spec = _add_spec(resolved)
    assert spec.inputs == _INPUTS[key]
    assert spec.outputs == ("du", "dv", "fail")
    if vertical == "2d":
        name = _FUNCTION[("2d", relative)]
        assert "z" not in spec.inputs and "status" not in spec.inputs
    else:
        form = "surface_only" if depth == "surface_only" else "taper"
        name = f"windage_{form}_{'relative' if relative else 'absolute'}"
    assert spec.function.__name__ == name
    assert ("u_base" in spec.inputs) == relative
    params = tuple(inspect.signature(spec.function).parameters)
    assert len(params) == len(spec.inputs)
    (module,) = resolved.modules
    inits = [k for k in module.kernels if k.hook == "init_particles"]
    if source == "seed_column":
        assert [(k.function, k.inputs, k.outputs) for k in inits] == [
            (wm.init_wind_factor, ("seed_column_7",), ("wind_factor",))]
    else:
        assert inits == []


# ---------------------------------------------------------------------------
# 4. the generated driver
# ---------------------------------------------------------------------------

#: one particle per row of the kernel tests: (z, status, u_base, v_base, u10, v10, u_ok, v_ok,
#: alpha)
_DRIVER_ROWS = (
    (0.0, ALIVE, 0.0, 0.0, 10.0, 0.0, 1.0, 1.0, ALPHA),
    (0.0, ALIVE, 0.0, 0.0, 0.0, -10.0, 1.0, 1.0, ALPHA),
    (0.05, ALIVE, 0.0, 0.0, 10.0, 0.0, 1.0, 1.0, ALPHA),
    (0.2, ALIVE, 0.0, 0.0, 10.0, 0.0, 1.0, 1.0, ALPHA),
    (0.01, ALIVE, 0.0, 0.0, 10.0, 0.0, 1.0, 1.0, ALPHA),
    (0.0, ALIVE, 0.5, 0.0, 10.0, 0.0, 1.0, 1.0, ALPHA),
    (0.0, ALIVE, 0.3, -0.7, 4.0, 7.0, 1.0, 1.0, ALPHA),
    (3.0, SURFACED, 0.0, 0.0, 10.0, 0.0, 1.0, 1.0, ALPHA),
    (0.0, ALIVE, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ALPHA),
    (0.0, ALIVE, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.2, ALIVE, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ALPHA),
    (0.01, ALIVE, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ALPHA),
    (0.0, ALIVE, 0.0, 0.0, 6.0, 0.0, 1.0, 0.0, ALPHA),
    (0.1, ALIVE, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ALPHA),
    (0.0999999, ALIVE, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ALPHA),
    (-0.4, ALIVE, -0.2, 0.1, -3.0, 9.0, 1.0, 1.0, 0.07),
)

#: the drivers built: every variant with the seed column (alpha per particle), and the
#: constant source of the 2-D absolute and the 3-D relative taper variants
_DRIVER_CASES = tuple((v, "seed_column") for v in VARIANTS) + (
    (("surface", False), "constant"), (("taper", True), "constant"))


def _bits(a):
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


@pytest.mark.parametrize("case", _DRIVER_CASES, ids=lambda c: f"{c[0][0]}-{c[0][1]}-{c[1]}")
def test_windage_driver_matches_host(case, tmp_path):
    """Each kernel through the generated velocity_add driver built from the resolved module
    (one particle per row of the kernel tests, every mask entry true, both time directions):
    du and dv equal the host form bit for bit (uint64 views), fail equal.  With the constant
    source only the rows of alpha = 0.03 run (alpha is a run constant there).

    Mutant: the driver binding field.v10 to the u10 slot -> red."""
    from kelp.backends.numba.driver_gen import bind_kernel
    from kelp.backends.numba.hook_drivers import AddDriver, field_key, field_ok_key, layout_of
    (form, relative), source = case
    vertical = "2d" if form == "surface" else "z_level"
    depth = "surface_only" if form == "surface_only" else D
    resolved = _resolve(_section_of(depth, relative, source), vertical)
    spec = _add_spec(resolved)
    kernel = bind_kernel(spec, wm.MODULE_ID)
    layout = layout_of((kernel,), "velocity_add", properties=resolved.properties)
    driver = AddDriver((kernel,), layout, folder=tmp_path / "gen")
    rows = [r for r in _DRIVER_ROWS if source == "seed_column" or r[8] == ALPHA]
    col = np.array(rows, dtype=np.float64).T
    z, status, u_base, v_base, u10, v10, u_ok, v_ok, alpha = (np.ascontiguousarray(c)
                                                              for c in col)
    n = z.size
    named = {"alpha": ALPHA, "depth_m": D}
    consts = np.array([named[k.split(":", 1)[1]] for k in layout.constants], dtype=np.float64)
    mid = wm.MODULE_ID
    fields = {field_key(mid, "u10"): u10, field_key(mid, "v10"): v10,
              field_ok_key(mid, "u10"): u_ok, field_ok_key(mid, "v10"): v_ok}
    properties = {"wind_factor": alpha} if source == "seed_column" else {}
    zeros = np.zeros(n)
    for time_dir in (1.0, -1.0):
        du, dv, fail = driver(np.ones(n, dtype=np.bool_), t=0.0, age=zeros, dt=600.0,
                              time_dir=time_dir, stage=0, c_stage=0.0, lon=zeros, lat=zeros,
                              z=z, lon_geo=zeros, lat_geo=zeros, u_base=u_base, v_base=v_base,
                              status=status, fields=fields, properties=properties,
                              consts=consts if consts.size else None)
        host = [_call(form, relative, time_dir=time_dir, z=r[0], status=r[1], u_base=r[2],
                      v_base=r[3], u10=r[4], v10=r[5], u_ok=r[6], v_ok=r[7], alpha=r[8])
                for r in rows]
        want_du = np.array([h[0] for h in host], dtype=np.float64)
        want_dv = np.array([h[1] for h in host], dtype=np.float64)
        want_fail = np.array([h[2] for h in host], dtype=np.uint8)
        assert np.array_equal(_bits(du), _bits(want_du)), (time_dir, du, want_du)
        assert np.array_equal(_bits(dv), _bits(want_dv)), (time_dir, dv, want_dv)
        assert np.array_equal(fail, want_fail), (time_dir, fail, want_fail)
        assert want_fail.any() and not want_fail.all()


# ---------------------------------------------------------------------------
# 5. parsing
# ---------------------------------------------------------------------------

_VALID_FACTOR = "valid: a fraction in [0, 0.1] (0.03 is 3 %), not a percent"
_VALID_COLUMN = "valid: an integer >= 7 (columns 1-6 are the seed file's own)"
_VALID_DEPTH = "valid: a finite depth in m with 0 < depth <= 10, or surface_only"
_REFUSALS = (
    ({"wind_factor": ALPHA},
     "stream is required; valid: the name of a data.aux_streams entry with the roles u10 and "
     "v10"),
    ({"stream": "atmos"},
     "wind_factor is required; valid: a fraction in [0, 0.1] (0.03 is 3 %), or {source: "
     "seed_column, column: k} with k >= 7"),
    (_section(wind_factor=3), f"wind_factor: 3; {_VALID_FACTOR}"),
    (_section(wind_factor=-0.01), f"wind_factor: -0.01; {_VALID_FACTOR}"),
    (_section(wind_factor=float("nan")), f"wind_factor: nan; {_VALID_FACTOR}"),
    (_section(wind_factor=True), f"wind_factor: True; {_VALID_FACTOR}"),
    (_section(wind_factor=0.10000000000000002), f"wind_factor: 0.10000000000000002; "
                                                f"{_VALID_FACTOR}"),
    (_section(wind_factor={"source": "uniform"}),
     "wind_factor.source: 'uniform'; valid: seed_column"),
    (_section(wind_factor={"source": "seed_column", "column": 3}),
     f"wind_factor.column: 3; {_VALID_COLUMN}"),
    (_section(wind_factor={"source": "seed_column", "column": True}),
     f"wind_factor.column: True; {_VALID_COLUMN}"),
    (_section(wind_factor={"source": "seed_column"}),
     f"wind_factor.column is required; {_VALID_COLUMN}"),
    (_section(depth=0), f"depth: 0; {_VALID_DEPTH}"),
    (_section(depth=10.5), f"depth: 10.5; {_VALID_DEPTH}"),
    (_section(depth=float("inf")), f"depth: inf; {_VALID_DEPTH}"),
    (_section(depth=float("nan")), f"depth: nan; {_VALID_DEPTH}"),
    (_section(depth="surface"), f"depth: 'surface'; {_VALID_DEPTH}"),
    (_section(depth=True), f"depth: True; {_VALID_DEPTH}"),
    (_section(relative_wind="yes"), "relative_wind: 'yes'; valid: true or false"),
    (_section(relative_wind=1), "relative_wind: 1; valid: true or false"),
    (_section(max_forcing_interval_h=0),
     "max_forcing_interval_h: 0; valid: a finite number of hours > 0"),
    (_section(max_forcing_interval_h=float("inf")),
     "max_forcing_interval_h: inf; valid: a finite number of hours > 0"),
    (_section(stokes_attribution="bad"),
     "stokes_attribution: 'bad'; valid: fitted_with_stokes, fitted_without_stokes, unknown"),
    (_section(stream=None),
     "stream is required; valid: the name of a data.aux_streams entry with the roles u10 and "
     "v10"),
    (_section(stream=""),
     "stream: ''; valid: the name of a data.aux_streams entry with the roles u10 and v10"),
    (_section(stream=123),
     "stream: 123; valid: the name of a data.aux_streams entry with the roles u10 and v10"),
    (_section(wind_factor={"column": 7}), "wind_factor.source is required; valid: seed_column"),
    (_section(wind_factor={"source": "seed_column", "column": 7, "extra": 1}),
     "wind_factor: unknown key extra; valid: source, column"),
    (_section(wind_factor={"source": "seed_column", "column": 7.0}),
     f"wind_factor.column: 7.0; {_VALID_COLUMN}"),
    (_section(depth=None), f"depth: None; {_VALID_DEPTH}"),
    (_section(relative_wind=None), "relative_wind: None; valid: true or false"),
    (_section(max_forcing_interval_h=None),
     "max_forcing_interval_h: None; valid: a finite number of hours > 0"),
    (_section(stokes_attribution=None),
     "stokes_attribution: None; valid: fitted_with_stokes, fitted_without_stokes, unknown"),
    (_section(wind_drift_factor=0.02),
     "unknown key wind_drift_factor; valid: stream, wind_factor, depth, relative_wind, "
     "stokes_attribution, max_forcing_interval_h"),
)


@pytest.mark.parametrize("raw, message", _REFUSALS, ids=[str(i) for i in range(len(_REFUSALS))])
def test_windage_parse_refusals(raw, message):
    """Every parse-time refusal of the configuration, with its exact message (the registry
    prefixes it with ``modules.windage: ``).

    Mutants: no range check on alpha; no upper bound on depth; an empty or non-string stream
    accepted; a wind_factor mapping without source taken as seed_column; an unknown key in the
    mapping ignored; a float column taken as an integer; an explicit null on depth,
    relative_wind or max_forcing_interval_h taken as the default -> each red."""
    with pytest.raises(ValueError) as err:
        wm.Windage.parse_config(raw)
    assert str(err.value) == message
    with pytest.raises(ValueError) as err:
        _resolve(raw)
    assert str(err.value) == f"modules.windage: {message}"


def test_windage_parse_accepted_and_canonical():
    """Accepted: wind_factor 0, 0.03, 0.1 and {source: seed_column, column: 7}; depth 10 and
    surface_only; max_forcing_interval_h 12; the defaults depth 0.1, relative_wind false and
    6 h.  The canonical configuration holds the numbers as floats (6 and 6.0 give one record)
    and stokes_attribution only when configured.

    Mutant: the integer 6 kept as an int -> red (two records)."""
    for factor in (0, 0.03, 0.1, {"source": "seed_column", "column": 7}):
        wm.Windage.parse_config(_section(wind_factor=factor))
    for depth in (10, "surface_only"):
        wm.Windage.parse_config(_section(depth=depth))
    assert wm.Windage.parse_config(_section(max_forcing_interval_h=12)).canonical_config()[
        "max_forcing_interval_h"] == 12.0
    plain = wm.Windage.parse_config(_section()).canonical_config()
    assert plain == {"stream": "atmos", "wind_factor": 0.03, "depth": 0.1,
                     "relative_wind": False, "max_forcing_interval_h": 6.0}
    six = wm.Windage.parse_config(_section(max_forcing_interval_h=6, wind_factor=0, depth=1))
    six_f = wm.Windage.parse_config(_section(max_forcing_interval_h=6.0, wind_factor=0.0,
                                             depth=1.0))
    assert registry._canonical_text(six.canonical_config()) == registry._canonical_text(
        six_f.canonical_config())
    assert type(six.canonical_config()["wind_factor"]) is float
    seeded = wm.Windage.parse_config(_section(
        wind_factor={"source": "seed_column", "column": 9}, depth="surface_only",
        relative_wind=True, stokes_attribution="unknown")).canonical_config()
    assert seeded == {"stream": "atmos", "wind_factor": {"source": "seed_column", "column": 9},
                      "depth": "surface_only", "relative_wind": True,
                      "max_forcing_interval_h": 6.0, "stokes_attribution": "unknown"}


# ---------------------------------------------------------------------------
# 6. the run shape
# ---------------------------------------------------------------------------

def test_windage_for_run_shapes():
    """Through resolve_modules: a 2-D run with mode.sigma_layer null or 0 is accepted, layer 3
    and mode.sigma_mean are refused with the run-shape messages; a 3-D z-level run is
    accepted; the depth form is surface in 2-D, taper or surface_only in 3-D; the recorded
    configuration is the parsed one; kernels() before for_run raises; for_run returns a new
    module and leaves the parsed one without a depth form.

    Mutants: sigma_layer != 0 accepted; sigma_mean not refused; for_run setting the form on
    the parsed module and returning it -> each red."""
    for layer in (None, 0):
        resolved = _resolve(_section(), "2d", sigma_layer=layer)
        assert resolved.modules[0].module.form == "surface"
    with pytest.raises(ValueError) as err:
        _resolve(_section(), "2d", sigma_layer=3)
    assert str(err.value) == ("modules.windage: the wind drag acts at the surface; this 2-D run "
                              "tracks layer 3 (mode.sigma_layer); valid: mode.sigma_layer null "
                              "or 0")
    with pytest.raises(ValueError) as err:
        _resolve(_section(), "2d", sigma_mean=True)
    assert str(err.value) == ("modules.windage: the wind drag acts at the surface; this 2-D run "
                              "asks for the vertical mean (mode.sigma_mean: true); valid: "
                              "mode.sigma_mean false")
    deep = _resolve(_section(), "z_level")
    assert deep.modules[0].module.form == "taper"
    assert _resolve(_section(depth="surface_only"), "z_level").modules[0].module.form \
        == "surface_only"
    assert _resolve(_section(depth="surface_only"), "2d").modules[0].module.form == "surface"
    assert deep.modules[0].config == wm.Windage.parse_config(_section()).canonical_config()
    with pytest.raises(RuntimeError):
        wm.Windage.parse_config(_section()).kernels()
    parsed = wm.Windage.parse_config(_section())
    shaped = parsed.for_run(RunShape("z_level"))
    assert type(shaped) is wm.Windage and shaped.form == "taper"
    assert shaped is not parsed and parsed.form is None


def test_windage_declarations():
    """The requirement: the vector u10/v10 of the stream at every stage, units m s-1, the
    record interval limit 3600·max_forcing_interval_h s; writes velocity.add (and the property
    wind_factor with the seed column); backward ALLOW; no random streams; the order of the
    resolved run records the wind and the property.

    Mutant: max_forcing_interval_h not mapped to the requirement -> red."""
    from kelp.api import BackwardPolicy, FieldRequirement
    module = wm.Windage.parse_config(_section(max_forcing_interval_h=3))
    assert module.required_fields() == (FieldRequirement(
        "atmos", "u10", "active_stage", north="v10", units="m s-1", warn_interval_s=10800.0),)
    assert module.resources().writes == frozenset({"velocity.add"})
    assert module.backward_policy() is BackwardPolicy.ALLOW
    assert module.rng_streams() == {}
    assert module.properties() == ()
    back = _resolve(_section(), "z_level", time_dir=-1.0)
    assert back.modules[0].backward is BackwardPolicy.ALLOW
    seeded = _resolve(_section(wind_factor={"source": "seed_column", "column": 7}), "2d")
    assert seeded.modules[0].writes == frozenset({"velocity.add", "extras.wind_factor"})
    assert seeded.velocity_writers == ("windage",)


# ---------------------------------------------------------------------------
# 7. preflight
# ---------------------------------------------------------------------------

def _context(tmp_path, *, column=None, three_d=False):
    """A PreflightContext of a run with ``len(column)`` seeds carrying ``column`` as column 7
    (no seed file without it)."""
    doc = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d, "time_dir": 1.0},
           "mesh": {"type": "fesom2"}, "numerics": {"integrator": "rk4"}, "data": {},
           "time": {}}
    Path(tmp_path).mkdir(parents=True, exist_ok=True)
    seeds = None
    n = 0
    if column is not None:
        n = len(column)
        seeds = Path(tmp_path) / "seeds.dat"
        rows = cm.seed_rows(np.zeros(n), columns=[column])
        seeds.write_text("".join(" ".join(repr(float(x)) for x in r) + "\n" for r in rows))
        doc["data"]["inicloud"] = str(seeds)
    path = Path(tmp_path) / "config.yaml"
    path.write_text(yaml.safe_dump(doc))
    cfg = load_config(str(path))
    return pre.build_context(
        cfg, cm.column_mesh(np.arange(0.0, 50.0 + 1e-9, 5.0)), dt=600.0, time_dir=1.0,
        integrator="rk4", time_units="seconds since 2000-01-01", calendar="standard",
        t_first=0.0, t_last=6000.0, n_particles=n, particle_offset=0, release_step=None,
        seed_path=seeds, first_record=None)


def _shaped(section, vertical="2d"):
    return wm.Windage.parse_config(section).for_run(RunShape(vertical))


_WAVES = {"source": "waves", "stream": "waves", "profile": "phillips"}
_FRACTION = {"source": "wind_fraction", "stream": "atmos", "wind_fraction": 0.015}


def test_windage_preflight_rules(tmp_path):
    """The rules beside the stokes module (from the context's module configurations): with
    stokes (source waves) the attribution is required, each of its three values accepted; an
    attribution without stokes is refused; stokes with source wind_fraction is refused with or
    without one.  The seed column's values: 3.0 at data row 5 and 11 more outside [0, 0.1] give
    the count 12 and the first row.  The run constants: alpha and depth_m for the constant
    taper, depth_m for the seed-column taper, alpha alone in 2-D and for surface_only.

    Mutants: the attribution not required; the wind-fraction pair accepted; the row numbered
    from 0 -> each red."""
    ctx = _context(tmp_path)
    with_waves = dataclasses.replace(ctx, modules={"stokes": _WAVES})
    with_fraction = dataclasses.replace(ctx, modules={"stokes": _FRACTION})
    with pytest.raises(ValueError) as err:
        _shaped(_section()).preflight(with_waves)
    assert str(err.value) == ("stokes_attribution is required with the stokes module: a wind "
                              "factor fitted to drifter tracks may already contain the Stokes "
                              "drift; valid: fitted_with_stokes, fitted_without_stokes, unknown")
    for value in ("fitted_with_stokes", "fitted_without_stokes", "unknown"):
        pf = _shaped(_section(stokes_attribution=value)).preflight(with_waves)
        assert dict(pf.constants) == {"alpha": 0.03}
    with pytest.raises(ValueError) as err:
        _shaped(_section(stokes_attribution="fitted_with_stokes")).preflight(ctx)
    assert str(err.value) == ("stokes_attribution: fitted_with_stokes has no effect without the "
                              "stokes module; remove it")
    fraction_text = ("the stokes module with source wind_fraction adds a fixed fraction of the "
                     "10-m wind along the wind, the same term as windage; use one of the two")
    for section in (_section(), _section(stokes_attribution="unknown")):
        with pytest.raises(ValueError) as err:
            _shaped(section).preflight(with_fraction)
        assert str(err.value) == fraction_text

    assert dict(_shaped(_section(), "z_level").preflight(ctx).constants) == {
        "alpha": 0.03, "depth_m": 0.1}
    assert dict(_shaped(_section(depth="surface_only"), "z_level").preflight(ctx).constants) \
        == {"alpha": 0.03}
    assert dict(_shaped(_section()).preflight(ctx).constants) == {"alpha": 0.03}

    seed = {"source": "seed_column", "column": 7}
    good = [0.0, 0.03, 0.1, 0.05] + [0.02] * 6
    ok_ctx = _context(tmp_path / "ok", column=good)
    assert dict(_shaped(_section(wind_factor=seed), "z_level").preflight(ok_ctx).constants) \
        == {"depth_m": 0.1}
    assert dict(_shaped(_section(wind_factor=seed)).preflight(ok_ctx).constants) == {}
    bad = [0.01, 0.02, 0.0, 0.1, 3.0, 0.05] + [-0.01, 0.2, 5.0] * 3 + [0.11, 1.0]
    bad_ctx = _context(tmp_path / "bad", column=bad)
    with pytest.raises(ValueError) as err:
        _shaped(_section(wind_factor=seed), "z_level").preflight(bad_ctx)
    assert str(err.value) == ("wind_factor (seed column 7): 12 particles outside [0, 0.1], the "
                              "first at seed row 5 (3.0); valid: fractions (0.03 is 3 %)")


def test_windage_preflight_in_the_registry(tmp_path):
    """Through preflight_modules: the module's refusal carries the module prefix, and a 2-D
    run with the seed column renders the init driver (the wind factor is set at release in 2-D
    too) and one add driver.

    Mutant: the init kernel left out of a 2-D run -> red (no init driver)."""
    seed = {"source": "seed_column", "column": 7}
    ctx = _context(tmp_path, column=[0.01, 0.02, 0.03])
    resolved = _resolve(_section(wind_factor=seed), "2d")
    got = pre.preflight_modules(resolved, ctx)
    assert got.plan.init is not None and got.plan.add is not None and len(got.plan.add) == 1
    assert got.plan.attributes["windage_wind_factor"] == 7
    with pytest.raises(ValueError) as err:
        pre.preflight_modules(_resolve(_section(stokes_attribution="unknown"), "2d"), ctx)
    assert str(err.value).startswith("modules.windage: stokes_attribution: unknown has no "
                                     "effect without the stokes module")


# ---------------------------------------------------------------------------
# 8. attributes
# ---------------------------------------------------------------------------

def test_windage_attributes(tmp_path):
    """The global attributes per configuration, values and types: a 2-D constant absolute run;
    a 3-D relative taper with the seed column 7 (the column index as an int); a 3-D
    surface_only run with the attribution unknown; each accepted by the preflight's attribute
    check (strings, ints and finite floats; a boolean is refused).

    Mutant: True for the relative-wind flag -> red (the type check and the attribute check)."""
    cases = (
        (_section(), "2d",
         {"windage_stream": "atmos", "windage_wind_factor_source": "constant",
          "windage_wind_factor": 0.03, "windage_depth_form": "surface",
          "windage_relative_wind": 0, "windage_max_forcing_interval_s": 21600.0}),
        (_section(wind_factor={"source": "seed_column", "column": 7}, relative_wind=True,
                  max_forcing_interval_h=1.5), "z_level",
         {"windage_stream": "atmos", "windage_wind_factor_source": "seed_column",
          "windage_wind_factor": 7, "windage_depth_form": "taper",
          "windage_taper_depth_m": 0.1, "windage_relative_wind": 1,
          "windage_max_forcing_interval_s": 5400.0}),
        (_section(depth="surface_only", stokes_attribution="unknown"), "z_level",
         {"windage_stream": "atmos", "windage_wind_factor_source": "constant",
          "windage_wind_factor": 0.03, "windage_depth_form": "surface_only",
          "windage_relative_wind": 0, "windage_max_forcing_interval_s": 21600.0,
          "windage_stokes_attribution": "unknown"}),
    )
    for section, vertical, want in cases:
        got = _shaped(section, vertical).attributes(None, None)
        assert got == want
        assert {k: type(v) for k, v in got.items()} == {k: type(v) for k, v in want.items()}
        assert pre._check_attributes("windage", got) == want


# ---------------------------------------------------------------------------
# 10. the wind factor of the seed column
# ---------------------------------------------------------------------------

def test_init_wind_factor_returns_the_column():
    """init_wind_factor returns the column value; the init kernel reads seed_column_7 and writes
    wind_factor, a float64 record-scope property that is not written to the trajectory output
    (the seed file holds it) and is kept in restarts.

    Mutant: the property written (to_write=True) -> red."""
    assert wm.init_wind_factor(0.01) == 0.01
    module = _shaped(_section(wind_factor={"source": "seed_column", "column": 7}), "z_level")
    (spec,) = module.properties()
    assert spec == PropertySpec("wind_factor", "float64", initial=0.0, units="1",
                                long_name="windage factor (fraction of the 10-m wind)",
                                to_write=False)
    assert spec.dtype == "float64" and spec.scope == "record" and spec.to_write is False
    assert spec.restart is True
    init = [k for k in module.kernels() if k.hook == "init_particles"]
    assert init == [KernelSpec("init_particles", wm.init_wind_factor, ("seed_column_7",),
                               ("wind_factor",))]
