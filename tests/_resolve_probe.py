"""Physics modules of the ``post_resolve`` hook, for tests (not collected).

:func:`make_probe` gives a fresh module class (default name ``resolve_probe``,
id 134) with one ``post_resolve`` kernel that books each step it is called
for, from the baseline (the resolved status of the previous step), the
step-start status and the resolved status:

- ``rp_calls`` (int32, per trajectory): the number of calls;
- ``rp_init`` (int32, per trajectory): the calls whose baseline is
  ``NOT_RELEASED`` (the particle was released in that step);
- ``rp_init_g`` (float64, per trajectory, -1 until written): ``g + 1`` of
  that call, under the write mask of the release;
- ``rp_last_g`` (float64, per record): ``g + 1`` of the last call;
- ``rp_base``, ``rp_status0``, ``rp_status`` (float64, per record): the
  three statuses of the last call;
- ``rp_t``, ``rp_dt`` (float64, per record): the inputs ``t`` and ``dt`` of
  the last call.

Options of :func:`make_probe`:

- ``geo``: the kernel also reads ``lon_geo``, ``lat_geo`` and writes them to
  ``rp_lon_geo``, ``rp_lat_geo`` (float64, per record);
- ``flag``: the module also has a ``post_step`` kernel (no proposal) that
  writes 1 to the restart-free property ``rp_flag`` (uint8, record scope,
  not written to the output) for every particle it runs on, and the
  ``post_resolve`` kernel adds ``rp_flag`` to ``rp_flag_sum`` (int32, per
  trajectory) and clears it to 0;
- ``summary``: the class has ``leg_summary(arrays)``, which returns
  ``probe: n <sum of rp_calls>``;
- ``streams``: the module declares the random stream ``book`` (0) (its
  ``post_resolve`` kernel is the one that may draw).

:func:`make_ice_probe` gives a module (default name ``resolve_ice``, id 135)
with a primary ``masked_uv`` requirement (pure-ice mode) whose
``post_resolve`` kernel writes ``ice_conc`` and ``ice_conc_ok`` to
``ri_conc``, ``ri_ok`` (float64, per record); with ``post`` it also has a
``post_step`` kernel writing the same two inputs to ``rs_conc``, ``rs_ok``.

:func:`make_ice_probe` with ``thick``: a ``conc_at`` requirement on the primary stream
(the thickness ``thick_var``) beside the ``masked_uv`` one, and the ``post_resolve`` kernel
also writes ``ice_thick``, ``ice_thick_ok`` and ``ice_end_all_masked`` to ``ri_thick``,
``ri_thick_ok``, ``ri_endm`` (float64, per record).

:func:`make_reason_probe` gives a module (default name ``reason_probe``, id 138) whose
``init_particles`` kernel gives every activated particle ``(SURFACED, FROZEN_IN)``, whose
``post_step`` kernel proposes ``(RETIRED, ICE_ABSENT)`` for the particle ``pid`` 1 in step
2, and whose ``post_resolve`` kernel books ``rq_calls`` (int32, per trajectory) and, per
record, the inputs of its last call: ``rq_base`` (``status_base``), ``rq_rbase``
(``reason_base``), ``rq_r0`` (``reason0``), ``rq_r`` (``reason``), ``rq_t``, ``rq_dt`` and
``rq_dir`` (``time_dir``).

(``retire=False``: no ``post_step`` kernel.)  The kernels are in ``KERNEL_FUNCTIONS``.
"""
from __future__ import annotations

from kelp.api import (BackwardPolicy, FieldRequirement, KernelSpec, ParticleStatus,
                      PropertySpec, Resources, StatusReason, ops)

#: the status code of a particle not yet released
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)
#: the one proposal of the post_step kernels here (never fired)
ALIVE_NONE = ((int(ParticleStatus.ALIVE), int(StatusReason.NONE)),)


def _book(t, dt, g, status_base, status0, status, rp_calls, rp_init):
    init = status_base == 4.0
    return (rp_calls + 1.0, rp_init + ops.select(init, 1.0, 0.0), g + 1.0,
            ops.select(init, 1.0, 0.0), g + 1.0, status_base + 0.0, status0 + 0.0,
            status + 0.0, t + 0.0, dt + 0.0)


def resolve_book(t, dt, g, status_base, status0, status, rp_calls, rp_init):
    """The booking of one step (see the module)."""
    return _book(t, dt, g, status_base, status0, status, rp_calls, rp_init)


def resolve_book_geo(t, dt, g, status_base, status0, status, rp_calls, rp_init, lon_geo,
                     lat_geo):
    """:func:`resolve_book` and the geographic position."""
    b = _book(t, dt, g, status_base, status0, status, rp_calls, rp_init)
    return (b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], lon_geo + 0.0,
            lat_geo + 0.0)


def resolve_book_flag(t, dt, g, status_base, status0, status, rp_calls, rp_init, rp_flag,
                      rp_flag_sum):
    """:func:`resolve_book`, ``rp_flag_sum + rp_flag`` and ``rp_flag`` cleared."""
    b = _book(t, dt, g, status_base, status0, status, rp_calls, rp_init)
    return (b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], rp_flag_sum + rp_flag,
            0.0)


def post_flag(g):
    """No change (status 0, reason 0); ``rp_flag = 1``."""
    return (0, 0, 1.0 + 0.0 * g)


def resolve_ice(ice_conc, ice_conc_ok):
    """The end-of-step concentration and its validity."""
    return (ice_conc + 0.0, ice_conc_ok + 0.0)


def post_ice(ice_conc, ice_conc_ok):
    """No change; the end-of-step concentration and its validity."""
    return (0, 0, ice_conc + 0.0, ice_conc_ok + 0.0)


def resolve_ice_thick(ice_conc, ice_conc_ok, ice_thick, ice_thick_ok, ice_end_all_masked):
    """:func:`resolve_ice` and the thickness, its validity and the end-of-step all-masked flag."""
    return (ice_conc + 0.0, ice_conc_ok + 0.0, ice_thick + 0.0, ice_thick_ok + 0.0,
            ice_end_all_masked + 0.0)


def init_frozen_in(g):
    """``(SURFACED, FROZEN_IN)``."""
    return (6, 11)


def post_retire(g, pid):
    """``(RETIRED, ICE_ABSENT)`` for the particle ``pid`` 1 in step 2, else no change."""
    hit = abs(pid - 1.0) < 0.5 and abs(g - 2.0) < 0.5
    return (ops.select(hit, 8, 0), ops.select(hit, 5, 0))


def resolve_reasons(t, dt, time_dir, status_base, reason_base, reason0, reason, rq_calls):
    """The count of calls and the inputs of this call."""
    return (rq_calls + 1.0, status_base + 0.0, reason_base + 0.0, reason0 + 0.0, reason + 0.0,
            t + 0.0, dt + 0.0, time_dir + 0.0)


KERNEL_FUNCTIONS = (resolve_book, resolve_book_geo, resolve_book_flag, post_flag, resolve_ice,
                    post_ice, resolve_ice_thick, init_frozen_in, post_retire, resolve_reasons)

_BOOK_INPUTS = ("t", "dt", "g", "status_base", "status0", "status", "rp_calls", "rp_init")
_BOOK_OUTPUTS = ("rp_calls", "rp_init", "rp_init_g", "mask.init", "rp_last_g", "rp_base",
                 "rp_status0", "rp_status", "rp_t", "rp_dt")


def _props(geo: bool, flag: bool):
    props = [PropertySpec("rp_calls", "int32", initial=0, scope="trajectory"),
             PropertySpec("rp_init", "int32", initial=0, scope="trajectory"),
             PropertySpec("rp_init_g", "float64", initial=-1.0, scope="trajectory"),
             PropertySpec("rp_last_g", "float64", initial=0.0),
             PropertySpec("rp_base", "float64", initial=0.0),
             PropertySpec("rp_status0", "float64", initial=0.0),
             PropertySpec("rp_status", "float64", initial=0.0),
             PropertySpec("rp_t", "float64", initial=0.0),
             PropertySpec("rp_dt", "float64", initial=0.0)]
    if geo:
        props += [PropertySpec("rp_lon_geo", "float64", initial=0.0),
                  PropertySpec("rp_lat_geo", "float64", initial=0.0)]
    if flag:
        props += [PropertySpec("rp_flag", "uint8", initial=0, to_write=False, restart=False),
                  PropertySpec("rp_flag_sum", "int32", initial=0, scope="trajectory")]
    return tuple(props)


def _kernels(geo: bool, flag: bool):
    if geo and flag:
        raise ValueError("a probe with geo and flag is not provided")
    if geo:
        book = KernelSpec("post_resolve", resolve_book_geo, _BOOK_INPUTS + ("lon_geo", "lat_geo"),
                          _BOOK_OUTPUTS + ("rp_lon_geo", "rp_lat_geo"),
                          needs_geo_pos=True, write_when=(("rp_init_g", "mask.init"),))
    elif flag:
        book = KernelSpec("post_resolve", resolve_book_flag,
                          _BOOK_INPUTS + ("rp_flag", "rp_flag_sum"),
                          _BOOK_OUTPUTS + ("rp_flag_sum", "rp_flag"),
                          write_when=(("rp_init_g", "mask.init"),))
    else:
        book = KernelSpec("post_resolve", resolve_book, _BOOK_INPUTS, _BOOK_OUTPUTS,
                          write_when=(("rp_init_g", "mask.init"),))
    kernels = (book,)
    if flag:
        kernels += (KernelSpec("post_step", post_flag, ("g",), ("status", "reason", "rp_flag")),)
    return kernels


def make_probe(*, geo: bool = False, flag: bool = False, summary: bool = False,
               streams: bool = False, name: str = "resolve_probe", module_id: int = 134):
    """A fresh module class (see the module docstring)."""
    props = _props(geo, flag)
    kernels = _kernels(geo, flag)
    writes = ("status.proposal",) if flag else ()
    members = {
        "name": name,
        "version": "1.0",
        "module_id": module_id,
        "parse_config": classmethod(lambda cls, raw: cls()),
        "canonical_config": lambda self: {},
        "properties": lambda self: props,
        "required_fields": lambda self: (),
        "resources": lambda self: Resources(writes=writes),
        "backward_policy": lambda self: BackwardPolicy.ALLOW,
        "rng_streams": lambda self: {"book": 0} if streams else {},
        "kernels": lambda self: kernels,
    }
    if flag:
        members["proposals"] = lambda self: ALIVE_NONE
    if summary:
        members["leg_summary"] = lambda self, arrays: f"probe: n {int(arrays['rp_calls'].sum())}"
    return type(f"ResolveProbe_{name}", (), members)


def make_ice_probe(*, post: bool = False, name: str = "resolve_ice", module_id: int = 135,
                   conc_var: str = "a_ice", thick: bool = False, thick_var: str = "h_ice"):
    """A fresh pure-ice module class (see the module docstring)."""
    props = (PropertySpec("ri_conc", "float64", initial=0.0),
             PropertySpec("ri_ok", "float64", initial=0.0))
    fields = (FieldRequirement("primary", conc_var, "active_stage", evaluator="masked_uv",
                               params={"floor": 0.01}),)
    if thick:
        props += tuple(PropertySpec(n, "float64", initial=0.0)
                       for n in ("ri_thick", "ri_thick_ok", "ri_endm"))
        fields += (FieldRequirement("primary", thick_var, "passive_step", evaluator="conc_at",
                                    params={"volume": 0.0}),)
        kernels = (KernelSpec("post_resolve", resolve_ice_thick,
                              ("ice_conc", "ice_conc_ok", "ice_thick", "ice_thick_ok",
                               "ice_end_all_masked"),
                              ("ri_conc", "ri_ok", "ri_thick", "ri_thick_ok", "ri_endm")),)
    else:
        kernels = (KernelSpec("post_resolve", resolve_ice, ("ice_conc", "ice_conc_ok"),
                              ("ri_conc", "ri_ok")),)
    writes = ()
    if post:
        props += (PropertySpec("rs_conc", "float64", initial=0.0),
                  PropertySpec("rs_ok", "float64", initial=0.0))
        kernels += (KernelSpec("post_step", post_ice, ("ice_conc", "ice_conc_ok"),
                               ("status", "reason", "rs_conc", "rs_ok")),)
        writes = ("status.proposal",)
    members = {
        "name": name,
        "version": "1.0",
        "module_id": module_id,
        "parse_config": classmethod(lambda cls, raw: cls()),
        "canonical_config": lambda self: {},
        "properties": lambda self: props,
        "required_fields": lambda self: fields,
        "resources": lambda self: Resources(writes=writes),
        "backward_policy": lambda self: BackwardPolicy.ALLOW,
        "rng_streams": lambda self: {},
        "kernels": lambda self: kernels,
    }
    if post:
        members["proposals"] = lambda self: ALIVE_NONE
    return type(f"ResolveIce_{name}", (), members)


def make_reason_probe(*, name: str = "reason_probe", module_id: int = 138,
                      retire: bool = True):
    """A fresh module class with an initial state, a retirement (``retire``; without it no
    ``post_step`` kernel and no proposal, so the module runs backward) and a booking of the
    reasons (see the module docstring)."""
    props = (PropertySpec("rq_calls", "int32", initial=0, scope="trajectory"),) + tuple(
        PropertySpec(n, "float64", initial=-1.0)
        for n in ("rq_base", "rq_rbase", "rq_r0", "rq_r", "rq_t", "rq_dt", "rq_dir"))
    retiring = ((KernelSpec("post_step", post_retire, ("g", "pid"), ("status", "reason")),)
                if retire else ())
    book = KernelSpec("post_resolve", resolve_reasons,
                      ("t", "dt", "time_dir", "status_base", "reason_base", "reason0",
                       "reason", "rq_calls"),
                      ("rq_calls", "rq_base", "rq_rbase", "rq_r0", "rq_r", "rq_t", "rq_dt",
                       "rq_dir"))
    kernels = ((KernelSpec("init_particles", init_frozen_in, ("g",), ("status", "reason")),)
               + retiring + (book,))
    members = {
        "name": name,
        "version": "1.0",
        "module_id": module_id,
        "parse_config": classmethod(lambda cls, raw: cls()),
        "canonical_config": lambda self: {},
        "properties": lambda self: props,
        "required_fields": lambda self: (),
        "resources": lambda self: Resources(
            writes=("status.initial",) + (("status.proposal",) if retire else ())),
        "backward_policy": lambda self: BackwardPolicy.ALLOW,
        "rng_streams": lambda self: {},
        "kernels": lambda self: kernels,
        "initial_pairs": lambda self: ((int(ParticleStatus.SURFACED),
                                        int(StatusReason.FROZEN_IN)),),
    }
    if retire:
        members["proposals"] = lambda self: ((int(ParticleStatus.RETIRED),
                                              int(StatusReason.ICE_ABSENT)),)
    return type(f"ReasonProbe_{name}", (), members)
