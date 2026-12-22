"""The module contract of the ``post_step`` hook at resolve time: the hook in a 2-D run, the
dtypes of property inputs of every driven hook, property outputs under write masks, the inputs
that exist only with a masked primary field or with ``needs_geo_pos``, the reasons 5-10 a
proposal may carry, and the proposals a module allows in a backward run.

Refusals are checked through ``resolve_modules`` and, where a plain configuration can carry the
run, through ``load_config`` (the entry ``kelp run`` and ``kelp info`` both call first).  Each
test names the mutant of the source that turns it red.
"""
from __future__ import annotations

import math

import pytest
import yaml

from kelp.api import KernelSpec, ParticleStatus, PropertySpec, StatusReason
from kelp.core.config import load_config
from kelp.engine import registry
from kelp.engine.capabilities import RunFacts
from tests._module_masked import Masked
from tests._module_post2d import make_post2d

S = ParticleStatus
R = StatusReason
WHERE = "modules.post2d: kernel post2d_kernel"
TWO_D = (f"{WHERE}: a post_step kernel in a 2-D run cannot read z_top or z_bot or write z; "
         "valid: mode.Fdrift3D: true, or a kernel without them")
#: the facts of a run with a masked primary field that the facts checks accept
_PURE_ICE = dict(uv_interp="barycentric", elem_search="local", pchip=False, sigma_layer=None,
                 healpix_geometry="dual", on_exhausted="stop", var_uv_set=True,
                 clock_declared=True, wet_mask_vars_set=False)


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with no runtime module; restored after the test."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    return monkeypatch


def _facts(vertical="2d", time_dir=1.0, **kw):
    return RunFacts(backend="numba", mesh="fesom2", vertical=vertical, integrator="euler",
                    diffusion="off", composition=None, time_dir=time_dir, **kw)


def _yaml(folder, modules, *, three_d, time_dir=1.0):
    doc = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d, "time_dir": time_dir},
           "mesh": {"type": "fesom2"}, "numerics": {"integrator": "euler"}, "data": {}, "time": {},
           "modules": modules}
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(doc))
    return str(path)


def _resolve(raw, *, three_d=False, time_dir=1.0):
    return registry.resolve_modules(raw, _facts("z_level" if three_d else "2d", time_dir))


def _refused(raw, *, three_d=False, time_dir=1.0, folder=None):
    """The message of the refusal through ``resolve_modules`` (and through ``load_config`` when
    ``folder`` is given: both must agree)."""
    with pytest.raises(ValueError) as direct:
        _resolve(raw, three_d=three_d, time_dir=time_dir)
    if folder is not None:
        with pytest.raises(ValueError) as configured:
            load_config(_yaml(folder, raw, three_d=three_d, time_dir=time_dir))
        assert str(configured.value) == str(direct.value)
    return str(direct.value)


def _accepted(raw, *, three_d=False, time_dir=1.0, folder=None):
    got = _resolve(raw, three_d=three_d, time_dir=time_dir)
    if folder is not None:
        cfg = load_config(_yaml(folder, raw, three_d=three_d, time_dir=time_dir))
        assert cfg.modules == raw
    return got


# --- 1, 2: post_step in a 2-D run ------------------------------------------------------------

def test_post_step_accepted_in_2d_without_z(sandbox, tmp_path):
    """A ``post_step`` kernel reading ``status0``, ``status``, ``reason`` and ``depth_nn``, with
    the outputs ``(status, reason)``, resolves in a 2-D run (directly and through
    ``load_config``), its kernel kept as declared; the run needs reasons (the kernel reads
    one).

    Mutant: the old 2-D refusal of every ``post_step`` kernel kept -> red ("needs a 3-D
    run")."""
    registry.register_module(make_post2d(inputs=("status0", "status", "reason", "depth_nn")))
    got = _accepted({"post2d": {}}, folder=tmp_path)
    (kernel,) = got.modules[0].kernels
    assert (kernel.hook, kernel.inputs, kernel.outputs) == (
        "post_step", ("status0", "status", "reason", "depth_nn"), ("status", "reason"))
    assert got.needs_reasons is True


@pytest.mark.parametrize("inputs,outputs", [
    (("status0", "z_top"), ("status", "reason")),
    (("z_bot",), ("status", "reason")),
    (("status0",), ("status", "reason", "z")),
], ids=["z_top", "z_bot", "z_output"])
def test_post_step_2d_refuses_z_top_z_bot_and_z_output(sandbox, tmp_path, inputs, outputs):
    """In a 2-D run a ``post_step`` kernel may not read ``z_top`` or ``z_bot`` (the bounds of a
    column a 2-D run does not have) nor output ``z``: refused naming the module and the kernel,
    directly and through ``load_config``; the same module resolves in a 3-D run.

    Mutants: the rule dropped -> red (accepted in 2-D); the rule applied in 3-D -> red (the 3-D
    run refused); the ``z`` output left out of the rule -> red on ``z_output``."""
    registry.register_module(make_post2d(inputs=inputs, outputs=outputs))
    assert _refused({"post2d": {}}, folder=tmp_path / "two_d") == TWO_D
    _accepted({"post2d": {}}, three_d=True, folder=tmp_path / "three_d")


# --- 3: the dtypes of property inputs --------------------------------------------------------

@pytest.mark.parametrize("dtype,initial", [
    ("float64", 0.25), ("float32", -1.5), ("int32", -7), ("int8", 3), ("uint8", 255),
])
def test_property_input_dtypes_accepted(sandbox, dtype, initial):
    """A property of the dtype float64, float32, int32, int8 or uint8 with a finite initial value
    is an input of a ``post_step`` kernel, of a ``vertical_velocity`` kernel and of an
    ``init_particles`` kernel (each exactly representable in float64; the driver passes it as
    float64), whether written per record, per trajectory or not at all, and whether it belongs
    to the kernel's module or another.

    Mutant: the old rule "a float64 property of the run" -> red for every dtype but float64
    ("is not an input of the hook")."""
    prop = PropertySpec("p_in", dtype, initial=initial, to_write=False)
    registry.register_module(make_post2d(inputs=("status0", "p_in"), props=(prop,)))
    assert _resolve({"post2d": {}}).modules[0].kernels[0].inputs == ("status0", "p_in")
    column = make_post2d(hook="vertical_velocity", inputs=("p_in",), outputs=("dw",),
                         proposals=None, name="col", module_id=63)
    registry.register_module(column)
    _resolve({"post2d": {}, "col": {}}, three_d=True)      # another module's property
    init = make_post2d(hook="init_particles", inputs=("p_in", "z"), outputs=("p_out",),
                       props=(prop, "p_out"), proposals=None, writes=(), name="ini",
                       module_id=64)
    registry.register_module(init)
    _resolve({"ini": {}}, three_d=True)
    if dtype in ("float64", "float32"):
        traj = PropertySpec("p_in", dtype, initial=initial, scope="trajectory")
        registry.register_module(make_post2d(inputs=("status0", "p_in"), props=(traj,),
                                             name="traj", module_id=65))
        _resolve({"traj": {}})


def test_property_input_int64_and_nan_refused(sandbox, tmp_path):
    """An ``int64`` property (not exactly representable in float64) and a property with a NaN
    initial value (the driver owns NaN; kernels compute finite values) are not kernel inputs:
    refused naming the property, for a ``post_step`` and for a ``vertical_velocity`` kernel,
    also when the property belongs to another module or has the trajectory scope.

    Mutants: the int64 check dropped -> red (accepted); the NaN check dropped -> red
    (accepted: before it, every float64 property counted as an input, NaN-initial ones
    included); the NaN check on float64 only -> red on the float32 row."""
    i64 = PropertySpec("p_i64", "int64", initial=0, to_write=False)
    registry.register_module(make_post2d(inputs=("status0", "p_i64"), props=(i64,)))
    assert _refused({"post2d": {}}) == (
        f"{WHERE}: property p_i64 (int64) is not a kernel input; valid dtypes: float64, "
        "float32, int32, int8, uint8")
    for k, spec in enumerate((PropertySpec("p_nan", "float64", initial=math.nan, to_write=False),
                              PropertySpec("p_nan", "float32", initial=math.nan, to_write=False),
                              PropertySpec("p_nan", "float64", initial=math.nan,
                                           scope="trajectory"))):
        name = f"nan{k}"
        registry.register_module(make_post2d(inputs=("status0", "p_nan"), props=(spec,),
                                             name=name, module_id=70 + k))
        assert _refused({name: {}}) == (
            f"modules.{name}: kernel post2d_kernel: property p_nan has a NaN initial value, which "
            "no kernel reads; write it under a write mask (KernelSpec.write_when)")
    # a vertical_velocity kernel reading another module's NaN-initial property
    owner = make_post2d(props=(PropertySpec("q_nan", "float64", initial=math.nan,
                                            to_write=False),), name="owner", module_id=66)
    reader = make_post2d(hook="vertical_velocity", inputs=("q_nan",), outputs=("dw",),
                         proposals=None, name="reader", module_id=67)
    registry.register_module(owner)
    registry.register_module(reader)
    assert _refused({"owner": {}, "reader": {}}, three_d=True) == (
        "modules.reader: kernel post2d_kernel: property q_nan has a NaN initial value, which no "
        "kernel reads; write it under a write mask (KernelSpec.write_when)")


# --- 4: outputs and write masks --------------------------------------------------------------

_NAN = PropertySpec("p_nan", "float64", initial=math.nan, to_write=False)
_I32 = PropertySpec("p_i32", "int32", initial=-1, scope="trajectory")
_U8 = PropertySpec("p_u8", "uint8", initial=0, to_write=False)
_F32 = PropertySpec("p_f32", "float32", initial=0.0, to_write=False)
_I64 = PropertySpec("p_i64", "int64", initial=0, to_write=False)
_PROPS = (_NAN, _I32, _U8, _F32, _I64)
_HEAD = ("status", "reason")


def test_write_when_valid_kernel_resolves(sandbox, tmp_path):
    """A ``post_step`` kernel with the outputs ``(status, reason, p_nan, p_i32, p_u8, p_f32,
    mask.first, mask.second)``, ``p_nan`` and ``p_i32`` under ``mask.first``, ``p_u8`` under
    ``mask.second`` and ``p_f32`` without a mask (written wherever the kernel runs), resolves in
    2-D and keeps ``write_when`` as declared; so does a 3-D kernel with the depth output before
    its writes, and a kernel whose only write is a property without a mask.

    Mutants: write outputs refused (the old fixed output table) -> red; masks required on every
    property output -> red (``p_f32``)."""
    outputs = _HEAD + ("p_nan", "p_i32", "p_u8", "p_f32", "mask.first", "mask.second")
    ww = (("p_nan", "mask.first"), ("p_i32", "mask.first"), ("p_u8", "mask.second"))
    registry.register_module(make_post2d(outputs=outputs, write_when=ww, props=_PROPS))
    got = _resolve({"post2d": {}})
    (kernel,) = got.modules[0].kernels
    assert kernel.outputs == outputs and kernel.write_when == ww
    assert "extras.p_nan" in got.modules[0].writes
    registry.register_module(make_post2d(outputs=_HEAD + ("z", "p_nan", "mask.m"),
                                         write_when=(("p_nan", "mask.m"),), props=_PROPS,
                                         name="deep", module_id=63))
    _resolve({"deep": {}}, three_d=True)
    registry.register_module(make_post2d(outputs=_HEAD + ("p_f32",), props=_PROPS, name="bare",
                                         module_id=64))
    _resolve({"bare": {}})


_OTHER = make_post2d(props=("q_other",), name="other", module_id=69)


@pytest.mark.parametrize("outputs,ww,hook,message", [
    (_HEAD + ("p_nan", "mask.first"), (("p_nan", "mask.other"),), "post_step",
     "write_when entry ('p_nan', 'mask.other'): mask.other is not a mask output of the kernel; "
     "valid: mask.first"),
    (_HEAD + ("p_nan", "mask.first"), (), "post_step",
     "mask output mask.first is used by no write_when entry; valid: an entry (<property>, "
     "mask.first), or no such output"),
    (_HEAD + ("p_nan", "mask.first", "mask.second"),
     (("p_nan", "mask.first"), ("p_nan", "mask.second")), "post_step",
     "write_when entry ('p_nan', 'mask.second'): p_nan has a mask already (mask.first); valid: "
     "one mask per property"),
    (_HEAD + ("p_nan", "mask.first"), (("p_u8", "mask.first"),), "post_step",
     "write_when entry ('p_u8', 'mask.first'): p_u8 is not a property output of the kernel; "
     "valid: p_nan"),
    (_HEAD + ("q_other",), (), "post_step",
     "output 'q_other' is a property of the module other; valid: a property of the module "
     "post2d, or mask.<name>"),
    (_HEAD + ("wet_streak",), (), "post_step",
     "output 'wet_streak' is a core property, which no module writes; valid: a property of the "
     "module post2d, or mask.<name>"),
    (_HEAD + ("p_nan", "mask.1x"), (("p_nan", "mask.1x"),), "post_step",
     "output 'mask.1x': a write mask is named mask.<name> with <name> matching "
     "[a-z][a-z0-9_]*"),
    (_HEAD + ("p_nan", "mask."), (("p_nan", "mask."),), "post_step",
     "output 'mask.': a write mask is named mask.<name> with <name> matching [a-z][a-z0-9_]*"),
    (_HEAD + ("p_nan", "p_nan"), (), "post_step",
     "output 'p_nan' is given twice; valid: each written property and mask once"),
    (_HEAD + ("p_i64",), (), "post_step",
     "output 'p_i64' (int64) is not a kernel output; valid dtypes: float64, float32, int32, "
     "int8, uint8"),
    (_HEAD + ("speed",), (), "post_step",
     "output 'speed' is neither a property of the module post2d nor a write mask; valid: a "
     "property of the module post2d (p_f32, p_i32, p_i64, p_nan, p_u8), or mask.<name>"),
    (("reason", "status", "p_nan"), (), "post_step",
     "a post_step kernel has the outputs (status, reason[, z], <writes>...), got ('reason', "
     "'status', 'p_nan'); valid: status, reason and optionally z, in that order, then "
     "properties of the module post2d and mask.<name> outputs"),
    (_HEAD + ("p_nan", "z"), (), "post_step",
     "a post_step kernel has the outputs (status, reason[, z], <writes>...), got ('status', "
     "'reason', 'p_nan', 'z'); valid: status, reason and optionally z, in that order, then "
     "properties of the module post2d and mask.<name> outputs"),
    (_HEAD + ("p_nan", "mask.m"), "p_nan mask.m", "post_step",
     "write_when 'p_nan mask.m'; valid: a tuple of (property, mask) pairs of str"),
    (_HEAD + ("p_nan", "mask.m"), (("p_nan",),), "post_step",
     "write_when (('p_nan',),); valid: a tuple of (property, mask) pairs of str"),
    (("p_f32",), (("p_f32", "mask.m"),), "init_particles",
     "write_when is driven for post_step kernels only; valid: write_when=() on an "
     "init_particles kernel"),
], ids=["unknown_mask", "unused_mask", "property_twice", "entry_not_output", "other_module",
        "core_property", "mask_name_digit", "mask_name_empty", "output_twice", "int64_output",
        "unknown_name", "head_order", "z_after_writes", "write_when_str", "write_when_short",
        "init_hook"])
def test_write_when_rules(sandbox, tmp_path, outputs, ww, hook, message):
    """Each rule of the outputs and the write masks refused with its message naming the module,
    the kernel and the entry or output: a mask an entry names that is not an output, a mask
    output no entry uses, a property in two entries, an entry property that is not an output,
    another module's property, the core property ``wet_streak``, a bad mask name, an output
    twice, an ``int64`` output, an unknown name, the fixed head out of order or ``z`` after the
    writes, a ``write_when`` that is not a tuple of pairs, ``write_when`` on another hook.  The
    same kernel without the fault resolves (``test_write_when_valid_kernel_resolves``).

    Mutants: each rule dropped -> red on its row (accepted, or refused later with another
    message)."""
    registry.register_module(_OTHER)
    kw = dict(outputs=outputs, write_when=ww, props=_PROPS)
    if hook == "init_particles":
        kw.update(hook=hook, inputs=("z",), proposals=None, writes=())
    if isinstance(ww, str):
        kw["write_when"] = ()
    cls = make_post2d(**kw)
    if isinstance(ww, str):         # KernelSpec is data only: the registry checks the shape
        spec = cls.kernels(None)[0]
        bad = KernelSpec(spec.hook, spec.function, spec.inputs, spec.outputs, write_when=ww)
        cls.kernels = lambda self: (bad,)
    registry.register_module(cls)
    raw = {"post2d": {}, "other": {}}
    assert _refused(raw) == f"{WHERE}: {message}"


def test_init_particles_keeps_one_float64_output(sandbox):
    """An ``init_particles`` kernel still has exactly one float64 output of its own module: an
    ``int32`` or a second output is refused with the messages of that rule.

    Mutant: the init output rule widened to the post_step write rule -> red."""
    i32 = PropertySpec("p_i32", "int32", initial=0, to_write=False)
    registry.register_module(make_post2d(hook="init_particles", inputs=("z",), outputs=("p_i32",),
                                         props=(i32, "p_f"), proposals=None, writes=()))
    assert _refused({"post2d": {}}) == (
        f"{WHERE}: output 'p_i32' is not a float64 property of the module post2d; valid: p_f")
    registry.register_module(make_post2d(hook="init_particles", inputs=("z",),
                                         outputs=("p_f", "p_g"), props=("p_f", "p_g"),
                                         proposals=None, writes=(), name="two", module_id=63))
    assert _refused({"two": {}}) == (
        "modules.two: kernel post2d_kernel: an init_particles kernel has exactly one output, "
        "got 2; valid: one float64 property of the module two")


# --- 5: reasons up to ten --------------------------------------------------------------------

def test_reasons_up_to_ten_proposable(sandbox, tmp_path):
    """The proposals ``(RETIRED, ICE_ABSENT)`` and ``(BEACHED, LANDFAST)`` resolve, the run then
    declares the reasons 5 and 9 next to 0-4 (in code order) and the statuses ``RETIRED`` and
    ``BEACHED``; ``GROUNDED`` (10) is proposable too, a reason 12 or -1 is not.

    Mutants: the reasons limited to 0-4 -> red (refused); the reasons of the proposals not
    passed to the declared codes -> red (5 and 9 missing)."""
    pairs = ((int(S.RETIRED), int(R.ICE_ABSENT)), (int(S.BEACHED), int(R.LANDFAST)))
    registry.register_module(make_post2d(proposals=pairs))
    got = _accepted({"post2d": {}}, folder=tmp_path)
    assert got.declared.reasons == (0, 1, 2, 3, 4, 5, 9)
    assert int(S.RETIRED) in got.declared.statuses and int(S.BEACHED) in got.declared.statuses
    assert got.modules[0].optional["proposals"] == ((int(S.BEACHED), 9), (int(S.RETIRED), 5))
    registry.register_module(make_post2d(proposals=((int(S.ALIVE), int(R.GROUNDED)),),
                                         name="grounded", module_id=63))
    assert _resolve({"grounded": {}}).declared.reasons == (0, 1, 2, 3, 4, 10)
    for k, reason in enumerate((12, -1)):
        registry.register_module(make_post2d(proposals=((int(S.ALIVE), reason),),
                                             name=f"bad{k}", module_id=64 + k))
        assert _refused({f"bad{k}": {}}) == (
            f"modules.bad{k}: proposals[0]: reason {reason} is not written by this version of "
            "KELP; valid: 0-11")


# --- 6: backward proposals -------------------------------------------------------------------

def _backward_message(name, pairs):
    return (f"modules.{name}: the status proposals {pairs} cannot run backward (a proposed status "
            "change is not time-reversible); valid: a forward run")


def test_backward_proposals(sandbox, tmp_path):
    """Without ``backward_proposals()`` (default ``()``) a backward run of a module with a
    ``post_step`` kernel and proposals is refused as before; with ``backward_proposals()``
    giving every proposal it is accepted (the pairs kept sorted in ``optional``); with a subset,
    the message names only the pairs outside it; a pair in ``backward_proposals()`` that
    ``proposals()`` does not give is refused in either direction.

    Mutants: ``backward_proposals()`` ignored -> red (the second module refused); every pair
    printed instead of those outside the subset -> red; the subset check dropped -> red (the
    stray pair accepted)."""
    retired = (int(S.RETIRED), int(R.ICE_ABSENT))
    beached = (int(S.BEACHED), int(R.LANDFAST))
    registry.register_module(make_post2d(proposals=(retired, beached)))
    assert _refused({"post2d": {}}, time_dir=-1.0, folder=tmp_path / "a") == _backward_message(
        "post2d", "beached/landfast, retired/ice_absent")
    registry.register_module(make_post2d(proposals=(retired, beached),
                                         backward_proposals=(retired, beached), name="both",
                                         module_id=63))
    got = _accepted({"both": {}}, time_dir=-1.0, folder=tmp_path / "b")
    assert got.modules[0].optional["backward_proposals"] == (beached, retired)
    registry.register_module(make_post2d(proposals=(retired, beached),
                                         backward_proposals=[beached], name="part",
                                         module_id=64))
    assert _refused({"part": {}}, time_dir=-1.0) == _backward_message("part",
                                                                     "retired/ice_absent")
    _resolve({"part": {}})
    registry.register_module(make_post2d(proposals=(retired,), backward_proposals=(beached,),
                                         name="stray", module_id=65))
    message = ("modules.stray: backward_proposals gives (beached, landfast), which proposals() "
               "does not")
    assert _refused({"stray": {}}) == message
    assert _refused({"stray": {}}, time_dir=-1.0) == message
    registry.register_module(make_post2d(proposals=(retired,), backward_proposals=((1.5, 0),),
                                         name="typed", module_id=66))
    with pytest.raises(TypeError, match=r"modules\.typed: backward_proposals\[0\] must be a "
                                        r"\(status, reason\) pair of integers"):
        _resolve({"typed": {}})


# --- 7: the inputs of pure ice and the geographic position ------------------------------------

_ICE_INPUTS = ("ice_conc", "ice_conc_ok", "ice_conc0", "ice_conc0_ok", "ice_speed",
               "ice_all_masked", "ice_outside", "coastal")


def test_new_post_step_inputs_table():
    """``HOOK_INPUTS["post_step"]`` holds the fourteen inputs of this version, in order,
    after the older names and before the five ice inputs of two-state ice
    (``tests/test_module_lock_contract.py``); each is a reserved property name.

    Mutant: a name dropped or the order changed -> red."""
    from kelp.api import HOOK_INPUTS
    new = _ICE_INPUTS + ("depth_nn", "lon_geo", "lat_geo", "cal_md0", "cal_md", "cal_dyear")
    assert HOOK_INPUTS["post_step"][-19:-5] == new
    assert HOOK_INPUTS["post_step"][:-19] == (
        "t", "age", "dt", "time_dir", "z", "lon", "lat", "pid", "release_g", "g", "seed",
        "real_id", "module_id", "z_top", "z_bot", "status0", "reason0", "status", "reason")
    assert set(new) <= registry._HOOK_INPUT_NAMES


@pytest.mark.parametrize("x", _ICE_INPUTS)
def test_ice_inputs_need_a_masked_primary(sandbox, x):
    """``ice_*`` and ``coastal`` exist only in a run with a ``masked_uv`` field requirement:
    refused without one (naming the input and the condition), accepted with the module
    ``masked`` in the same run (facts of a pure-ice run).

    Mutants: the condition dropped -> red (accepted without the mask); the condition checked on
    the kernel's own module only -> red (refused with the mask in another module)."""
    registry.register_module(make_post2d(inputs=("status0", x)))
    registry.register_module(Masked)
    assert _refused({"post2d": {}}) == (
        f"{WHERE}: reads {x}, which needs a module with a masked_uv field requirement "
        "(pure-ice mode)")
    facts = RunFacts(backend="numba", mesh="fesom2", vertical="2d", integrator="rk4",
                     diffusion="off", composition=None, time_dir=1.0, **_PURE_ICE)
    got = registry.resolve_modules({"post2d": {}, "masked": {}}, facts)
    assert got.primary_mask == ("masked", "a_ice", 0.01)


@pytest.mark.parametrize("x", ["depth_nn", "cal_md0", "cal_md", "cal_dyear"])
def test_depth_and_calendar_inputs_in_any_run(sandbox, x):
    """``depth_nn`` and the calendar inputs need no masked primary field (the calendar epoch is
    checked at preflight): accepted in a 2-D and a 3-D run.

    Mutant: the masked-primary condition applied to them -> red."""
    registry.register_module(make_post2d(inputs=("status0", x)))
    _resolve({"post2d": {}})
    _resolve({"post2d": {}}, three_d=True)


@pytest.mark.parametrize("inputs,flag,message", [
    (("status0", "lon_geo"), False,
     "reads lon_geo, which needs KernelSpec(..., needs_geo_pos=True)"),
    (("lat_geo",), False, "reads lat_geo, which needs KernelSpec(..., needs_geo_pos=True)"),
    (("status0",), True,
     "needs_geo_pos=True, but the kernel reads neither lon_geo nor lat_geo; valid: "
     "needs_geo_pos=False, or the inputs lon_geo, lat_geo"),
    (("status0", "lon_geo", "lat_geo"), True, None),
    (("lat_geo",), True, None),
], ids=["lon_no_flag", "lat_no_flag", "flag_no_input", "both", "lat"])
def test_geo_inputs_on_post_step(sandbox, inputs, flag, message):
    """``lon_geo``/``lat_geo`` on a ``post_step`` kernel need ``needs_geo_pos=True``, and the
    flag needs one of them, as on ``vertical_velocity`` kernels; accepted in 2-D and 3-D.

    Mutants: ``post_step`` left out of the geographic hooks -> red (the flag refused on
    ``post_step``); the input check only for ``vertical_velocity`` -> red on the first two
    rows."""
    registry.register_module(make_post2d(inputs=inputs, needs_geo_pos=flag))
    if message is None:
        got = _resolve({"post2d": {}})
        assert got.modules[0].kernels[0].needs_geo_pos is True
        _resolve({"post2d": {}}, three_d=True)
    else:
        assert _refused({"post2d": {}}) == f"{WHERE}: {message}"


def test_ice_inputs_only_on_post_step(sandbox):
    """``ice_conc`` and ``depth_nn`` are inputs of the ``post_step`` hook only: a
    ``vertical_velocity`` kernel reading them is refused with the vocabulary message, even with
    a masked primary field.

    Mutant: the new names added to every hook -> red (accepted)."""
    for k, x in enumerate(("ice_conc", "depth_nn")):
        name = f"col{k}"
        registry.register_module(make_post2d(hook="vertical_velocity", inputs=(x,),
                                             outputs=("dw",), proposals=None, name=name,
                                             module_id=63 + k))
        message = _refused({name: {}}, three_d=True)
        assert message.startswith(f"modules.{name}: kernel post2d_kernel: input {x!r} is not an "
                                  "input of the hook vertical_velocity; valid: ")
        assert message.endswith(", a property of the run, const.<name>")
