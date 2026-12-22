"""The sea-ice module (``modules.sea_ice``): its configuration, its declaration,
its run constants, its ``post_step`` kernel ``sea_ice_post`` and the booking of its
``post_resolve`` kernel ``sea_ice_pure_book`` (the Python
reference through :mod:`kelp.api.ops`).

The kernel's rules, per particle at the step end:

- the ice end: ``ice_free_streak`` counts the step ends with the
  concentration below ``conc_min`` or not valid (``conc_min`` itself is ice)
  and ends the particle ``RETIRED`` / ``ICE_ABSENT`` at
  ``min_ice_free_steps``; a step with an all-masked stage ends it at once,
  stamped at the step start; a step that ended outside neither counts nor
  resets the streak;
- LANDFAST entry (``ALIVE`` at the step start, a clean step, slow packed ice
  in the gate for ``n_fast`` steps, also when stranded in the same step) and
  release (the ice at the anchor moving for ``release_steps`` steps);
- the year class: +1 when ``(t_start, t_end]`` holds 15 September (north) or
  15 March (south) 00:00, forward only.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from kelp.core.particles import ParticleStatus, StatusReason
from kelp.modules import sea_ice
from kelp.modules.sea_ice import SeaIce, sea_ice_post, sea_ice_pure_book

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
RETIRED = int(ParticleStatus.RETIRED)
NONE = int(StatusReason.NONE)
OUT_OF_BOUNDS = int(StatusReason.OUT_OF_BOUNDS)
ICE_ABSENT = int(StatusReason.ICE_ABSENT)
LANDFAST = int(StatusReason.LANDFAST)

#: the outputs of sea_ice_post, in order
OUT = ("status", "reason", "ice_free_streak", "landfast_streak", "release_streak", "year_class")
#: the outputs of sea_ice_pure_book, in order
BOOKED = ("mask.end", "ice_end_n", "ice_end_kind", "mask.end_conc", "ice_end_conc",
          "landfast_entries", "mask.first", "landfast_first_n", "landfast_first_lon",
          "landfast_first_lat")

#: a particle ALIVE in thick, moving ice, mid-step on 2005-06-01; the defaults of the constants
BASE = dict(g=7.0, time_dir=1.0, status0=ALIVE, status=ALIVE, reason=NONE, ice_conc=0.9,
            ice_conc_ok=1.0, ice_conc0=0.9, ice_conc0_ok=1.0, ice_speed=0.1,
            ice_all_masked=0.0, ice_outside=0.0, coastal=0.0, depth_nn=1000.0,
            lon_geo=10.0, lat_geo=75.0, cal_md0=601.0, cal_md=602.0, cal_dyear=0.0,
            s=0.0, c=0.0, r=0.0, e=0.0, y=0.0, conc_min=0.15, n_free=1.0, landfast=1.0,
            u_fast=0.01, a_fast=0.85, n_fast=7.0, n_release=1.0, gate=1.0, depth_max=25.0,
            yc_on=1.0)


def _facts():
    """The run facts of a 2-D pure-ice FESOM2 run that the masked primary field accepts."""
    from kelp.engine.capabilities import RunFacts
    return RunFacts(backend="numba", mesh="fesom2", vertical="2d", integrator="rk4",
                    diffusion="off", composition=None, time_dir=1.0, uv_interp="barycentric",
                    elem_search="local", pchip=False, sigma_layer=None, healpix_geometry="dual",
                    on_exhausted="stop", var_uv_set=True, clock_declared=True,
                    wet_mask_vars_set=False)


def _call(kernel, names, args):
    given = kernel.__code__.co_varnames[:kernel.__code__.co_argcount]
    return dict(zip(names, kernel(*(args[n] for n in given))))


def post(settled=None, **kw):
    """``sea_ice_post`` on :data:`BASE` updated by ``kw`` and, for the pair the step is settled to
    (``settled``; default: the kernel's proposal, or the pair after the hook without one),
    ``sea_ice_pure_book``, as one dict of their outputs."""
    args = dict(BASE)
    unknown = set(kw) - set(args)
    assert not unknown, unknown
    args.update(kw)
    out = _call(sea_ice_post, OUT, args)
    now = args["status"], args["reason"]
    base = args["status0"], args["reason"] if args["status0"] == args["status"] else NONE
    settled = settled or ((out["status"], out["reason"]) if out["status"] else now)
    args.update(status_base=base[0], reason_base=base[1], status=settled[0], reason=settled[1])
    return {**out, **_call(sea_ice_pure_book, BOOKED, args)}


# ---------------------------------------------------------------------------
# 1. the configuration
# ---------------------------------------------------------------------------

def _parse(**raw):
    return SeaIce.parse_config(dict({"conc_var": "a_ice"}, **raw))


def test_parse_config_table():
    """Every row of the configuration table: the defaults; ``conc_floor =
    conc_min`` and ``conc_min = 0.4`` accepted; each refusal names its key
    and the valid values; the landfast keys refused without ``landfast:
    true`` ("has no effect without landfast: true"), ``depth_max`` without
    ``landfast_gate: depth``; a key of pure mode refused in ``mode: two_state``; a boolean
    for a number and a non-finite number refused; through the registry the
    message carries the ``modules.sea_ice:`` prefix.  ``conc_min`` above the
    default ``A_fast`` (0.9) is accepted without LANDFAST and refused with it.

    Mutants: ``bool`` accepted for ``min_ice_free_steps`` -> red (DID NOT
    RAISE); the LANDFAST bounds checked with ``landfast: false`` -> red
    (``conc_min: 0.9`` refused)."""
    m = _parse()
    assert m.canonical_config() == {
        "mode": "pure", "conc_var": "a_ice", "conc_floor": 0.01, "conc_min": 0.15,
        "min_ice_free_steps": 1, "landfast": False, "u_fast": 0.01, "A_fast": 0.85,
        "n_fast": None, "release_steps": 1, "landfast_gate": "coastal_element",
        "depth_max": 25.0, "year_class": False}
    assert _parse(conc_floor=0.15).conc_floor == 0.15
    assert _parse(conc_min=0.4).conc_min == 0.4
    # the LANDFAST bounds apply only with landfast: true (A_fast keeps its default 0.85)
    high = _parse(conc_min=0.9)
    assert (high.conc_min, high.landfast, high.canonical_config()["A_fast"]) == (0.9, False, 0.85)
    with pytest.raises(ValueError, match=r"^A_fast: 0.85 with conc_min 0.9; valid: conc_min <= "
                                         "A_fast < 1"):
        _parse(conc_min=0.9, landfast=True)
    assert _parse(conc_min=0.9, landfast=True, A_fast=0.95).A_fast == 0.95
    full = _parse(landfast=True, u_fast=0.02, A_fast=0.9, n_fast=3, release_steps=2,
                  landfast_gate="depth", depth_max=10, year_class=True, min_ice_free_steps=4)
    assert full.canonical_config() == {
        "mode": "pure", "conc_var": "a_ice", "conc_floor": 0.01, "conc_min": 0.15,
        "min_ice_free_steps": 4, "landfast": True, "u_fast": 0.02, "A_fast": 0.9,
        "n_fast": 3, "release_steps": 2, "landfast_gate": "depth", "depth_max": 10.0,
        "year_class": True}
    refusals = [
        ({"mode": "two_state"}, "conc_var belongs to mode: pure; in mode: two_state the stream's "
                                "roles name the variables"),
        ({"mode": "drift"}, "mode: 'drift'; valid: pure"),
        ({"conc_var": None}, "conc_var: None; valid: the name of the concentration variable"),
        ({"conc_var": ""}, "conc_var: ''; valid: the name"),
        ({"bogus": 1}, "unknown key bogus; valid: mode, conc_var"),
        ({"conc_floor": 0.0}, "conc_floor: 0.0 with conc_min 0.15; valid: 0 < conc_floor <= "
                              "conc_min"),
        ({"conc_floor": 0.2}, "conc_floor: 0.2 with conc_min 0.15"),
        ({"conc_min": 1.0}, "conc_min: 1.0 with conc_floor 0.01; valid: conc_floor <= conc_min < 1"),
        ({"conc_min": math.nan}, "conc_min: nan; valid: a finite number"),
        ({"conc_min": True}, "conc_min: True; valid: a finite number"),
        ({"min_ice_free_steps": True}, "min_ice_free_steps: True; valid: an integer >= 1"),
        ({"min_ice_free_steps": 0}, "min_ice_free_steps: 0; valid: an integer >= 1"),
        ({"min_ice_free_steps": 1.5}, "min_ice_free_steps: 1.5; valid: an integer >= 1"),
        ({"landfast": 1}, "landfast: 1; valid: true or false"),
        ({"year_class": "yes"}, "year_class: 'yes'; valid: true or false"),
        ({"u_fast": 0.02}, "u_fast: has no effect without landfast: true"),
        ({"A_fast": 0.9}, "A_fast: has no effect without landfast: true"),
        ({"n_fast": 3}, "n_fast: has no effect without landfast: true"),
        ({"n_fast": None}, "n_fast: has no effect without landfast: true"),
        ({"release_steps": 2}, "release_steps: has no effect without landfast: true"),
        ({"landfast_gate": "none"}, "landfast_gate: has no effect without landfast: true"),
        ({"landfast": True, "u_fast": 0.0}, "u_fast: 0.0; valid: a finite number > 0"),
        ({"landfast": True, "u_fast": math.inf}, "u_fast: inf; valid: a finite number"),
        ({"landfast": True, "A_fast": 0.1}, "A_fast: 0.1 with conc_min 0.15; valid: conc_min <= "
                                            "A_fast < 1"),
        ({"landfast": True, "A_fast": 1.0}, "A_fast: 1.0 with conc_min 0.15"),
        ({"landfast": True, "n_fast": 0}, "n_fast: 0; valid: an integer >= 1"),
        ({"landfast": True, "release_steps": False}, "release_steps: False; valid: an integer"),
        ({"landfast": True, "landfast_gate": "coast"}, "landfast_gate: 'coast'; valid: "
                                                       "coastal_element, depth, none"),
        ({"landfast": True, "depth_max": 10.0}, "depth_max: has no effect without landfast_gate: "
                                                "depth"),
        ({"landfast": True, "landfast_gate": "depth", "depth_max": -1.0},
         "depth_max: -1.0; valid: a finite number > 0"),
    ]
    for raw, message in refusals:
        doc = {"conc_var": "a_ice"}
        doc.update(raw)
        with pytest.raises(ValueError) as exc:
            SeaIce.parse_config(doc)
        assert message in str(exc.value), (raw, str(exc.value))
    with pytest.raises(ValueError, match="conc_var is required: name the concentration "
                                         r"variable \(e.g. a_ice, avg_siconc\)"):
        SeaIce.parse_config({})
    from kelp.engine.registry import resolve_modules
    with pytest.raises(ValueError, match=r"^modules.sea_ice: conc_min: 1.5 with conc_floor"):
        resolve_modules({"sea_ice": {"conc_var": "a_ice", "conc_min": 1.5}}, _facts())


# ---------------------------------------------------------------------------
# 2. the declaration
# ---------------------------------------------------------------------------

def test_declaration():
    """Name ``sea_ice``, version "3", id 34 (``kelp.api.ids``), the built-in
    entry; one requirement ``masked_uv`` on ``conc_var`` with ``params ==
    {"floor": conc_floor}``; proposals ``(RETIRED, ICE_ABSENT)`` and, with
    ``landfast``, ``(BEACHED, LANDFAST)`` and ``(ALIVE, NONE)``; the backward
    proposals the same; ``ALLOW``; no draws; one ``post_step`` kernel and one
    ``post_resolve`` kernel, which has the six write masks, both with the geographic position; every property in
    every configuration, the summaries of a feature that is off kept but not
    written; the comment of ``ice_end_n`` and ``landfast_first_n``; the
    flags of ``ice_end_kind``.

    Mutant: the landfast summaries declared as trajectory scope with the
    feature off -> red (scope)."""
    from kelp.api import BUILTIN_MODULE_IDS, BackwardPolicy
    from kelp.engine import registry
    assert BUILTIN_MODULE_IDS["sea_ice"] == 34 == sea_ice.MODULE_ID
    assert registry.BUILTIN_MODULES["sea_ice"] == "kelp.modules.sea_ice:SeaIce"
    m = SeaIce.parse_config({"conc_var": "avg_siconc", "conc_floor": 0.02})
    assert (m.name, m.version, m.module_id) == ("sea_ice", "3", 34)
    (req,) = m.required_fields()
    assert (req.stream, req.var, req.role, req.evaluator) == ("primary", "avg_siconc",
                                                              "active_stage", "masked_uv")
    assert dict(req.params) == {"floor": 0.02}
    assert dict(_parse().required_fields()[0].params) == {"floor": 0.01}
    assert m.proposals() == ((RETIRED, ICE_ABSENT),)
    lf = _parse(landfast=True, year_class=True)
    assert lf.proposals() == ((RETIRED, ICE_ABSENT), (BEACHED, LANDFAST), (ALIVE, NONE))
    assert lf.backward_proposals() == lf.proposals() and m.backward_proposals() == m.proposals()
    assert m.backward_policy() is BackwardPolicy.ALLOW
    assert m.rng_streams() == {}
    assert tuple(m.resources().writes) == ("status.proposal",)
    k, book = m.kernels()
    assert (k.hook, k.function, k.needs_geo_pos) == ("post_step", sea_ice_post, True)
    assert (book.hook, book.function, book.needs_geo_pos) == ("post_resolve", sea_ice_pure_book,
                                                              True)
    assert (k.outputs, book.outputs, k.write_when) == (OUT, BOOKED, ())
    assert dict(book.write_when) == {"ice_end_n": "mask.end", "ice_end_kind": "mask.end",
                                  "ice_end_conc": "mask.end_conc",
                                  "landfast_first_n": "mask.first",
                                  "landfast_first_lon": "mask.first",
                                  "landfast_first_lat": "mask.first"}

    comment = ("step-boundary index on the run's global step grid; the time is that of record "
               "boundary n (same convention as end_record end_n)")
    want = {  # name: (dtype, initial)
        "ice_free_streak": ("int32", 0), "ice_end_n": ("int32", -1),
        "ice_end_conc": ("float64", math.nan), "ice_end_kind": ("uint8", 0),
        "landfast_streak": ("int32", 0), "release_streak": ("int32", 0),
        "landfast_entries": ("int32", 0), "landfast_first_n": ("int32", -1),
        "landfast_first_lon": ("float64", math.nan), "landfast_first_lat": ("float64", math.nan),
        "year_class": ("int8", 0)}
    summaries_on = {"ice_end_n", "ice_end_conc", "ice_end_kind", "landfast_entries",
                    "landfast_first_n", "landfast_first_lon", "landfast_first_lat", "year_class"}
    for module, on in ((m, {"ice_end_n", "ice_end_conc", "ice_end_kind"}), (lf, summaries_on)):
        specs = {p.name: p for p in module.properties()}
        assert list(specs) == list(want)
        for name, (dtype, initial) in want.items():
            p = specs[name]
            assert p.dtype == dtype, name
            assert p.initial == initial or (math.isnan(initial) and math.isnan(p.initial)), name
            if name in on:
                assert (p.scope, p.to_write) == ("trajectory", True), name
            else:
                assert (p.scope, p.to_write) == ("record", False), name
        assert specs["ice_end_n"].comment == comment
        assert specs["ice_end_kind"].flags == ((0, "none"), (1, "threshold"), (2, "all_masked"))
        assert specs["ice_end_conc"].units == "1"
        assert specs["landfast_first_lon"].units == "degrees_east"
        assert specs["landfast_first_lat"].units == "degrees_north"
    assert {p.name: p.comment for p in lf.properties()}["landfast_first_n"] == comment
    resolved = registry.resolve_modules({"sea_ice": {"conc_var": "a_ice", "landfast": True}},
                                        _facts())
    assert resolved.primary_mask == ("sea_ice", "a_ice", 0.01)
    assert set(resolved.declared.reasons) == {0, 1, 2, 3, 4, 5, 9}


# ---------------------------------------------------------------------------
# 3. the run constants
# ---------------------------------------------------------------------------

def _context(dt, depth=(10.0, 30.0)):
    return SimpleNamespace(dt=dt, depth=np.asarray(depth, dtype=np.float64))


def test_preflight_constants():
    """``n_fast`` null resolves to ``ceil(7 d / |dt|)``: 7 at ``dt =
    86 400`` s, 168 at 3 600 s, 1 008 at 600 s (also backward, ``dt``
    negative), rounded up where ``dt`` does not divide 7 days (1 210 at
    500 s, 61 at 10 000 s); a given ``n_fast`` is kept; the other constants
    are the settings (``gate``: 0 none, 1 coastal element, 2 depth); the
    depth gate on a mesh whose every depth is <= 0 is refused, on a mesh
    with some nodes at depth 0 and some wet accepted; the attributes carry
    the settings and the resolved ``n_fast``.

    Mutants: ``n_fast`` from ``dt`` without the absolute value -> red (a
    negative count at ``dt = -600``); ``floor`` for ``ceil`` -> red (1 209
    at 500 s); the bathymetry test on every node instead of any node -> red
    (the mixed-depth mesh refused)."""
    lf = _parse(landfast=True)
    for dt, n in ((86400.0, 7), (3600.0, 168), (600.0, 1008), (-600.0, 1008), (500.0, 1210),
                  (-10000.0, 61)):
        assert lf.preflight(_context(dt)).constants["n_fast"] == n, dt
    assert _parse(landfast=True, n_fast=3).preflight(_context(600.0)).constants["n_fast"] == 3
    pf = _parse(landfast=True, landfast_gate="depth", depth_max=12.0, year_class=True,
                min_ice_free_steps=4, release_steps=2, A_fast=0.9, u_fast=0.02,
                conc_min=0.2).preflight(_context(86400.0))
    assert dict(pf.constants) == {"conc_min": 0.2, "n_free": 4.0, "landfast": 1.0,
                                  "u_fast": 0.02, "a_fast": 0.9, "n_fast": 7.0,
                                  "n_release": 2.0, "gate": 2.0, "depth_max": 12.0,
                                  "yc_on": 1.0}
    off = dict(_parse().preflight(_context(3600.0)).constants)
    assert (off["landfast"], off["yc_on"], off["gate"], off["n_fast"]) == (0.0, 0.0, 1.0, 168.0)
    assert _parse(landfast=True, landfast_gate="none").preflight(
        _context(3600.0)).constants["gate"] == 0.0
    with pytest.raises(ValueError, match="landfast_gate: depth needs the bed depth of the mesh, "
                                         r"and every mesh depth is <= 0 \(no bathymetry\)"):
        _parse(landfast=True, landfast_gate="depth").preflight(_context(600.0, (0.0, -2.0)))
    # the coastal gate and no gate need no bathymetry
    _parse(landfast=True).preflight(_context(600.0, (0.0, 0.0)))
    # a coastal mesh: land or boundary nodes at depth 0 next to wet ones
    mixed = _parse(landfast=True, landfast_gate="depth").preflight(_context(600.0, (0.0, 15.0)))
    assert mixed.constants["gate"] == 2.0
    attrs = lf.attributes(lf.preflight(_context(3600.0)), SimpleNamespace(n_sub=1, dt_sub=3600.0))
    assert attrs == {"sea_ice_mode": "pure", "sea_ice_conc_var": "a_ice",
                     "sea_ice_conc_floor": 0.01, "sea_ice_conc_min": 0.15,
                     "sea_ice_min_ice_free_steps": 1, "sea_ice_landfast": 1,
                     "sea_ice_year_class": 0, "sea_ice_u_fast": 0.01, "sea_ice_A_fast": 0.85,
                     "sea_ice_n_fast": 168, "sea_ice_release_steps": 1,
                     "sea_ice_landfast_gate": "coastal_element"}


# ---------------------------------------------------------------------------
# 4. with the resolver
# ---------------------------------------------------------------------------

def _resolve(status0, status, reason, outs, extra=()):
    """The resolver on one particle with the kernel's proposal (and ``extra``
    ``(status, reason)`` proposals of other sources)."""
    from kelp.engine.status import StatusProposal, resolve
    props = [StatusProposal(status=np.array([int(outs["status"])], dtype=np.int8),
                            reason=np.array([int(outs["reason"])], dtype=np.int8))]
    for st, rs in extra:
        props.append(StatusProposal(status=np.array([st], dtype=np.int8),
                                    reason=np.array([rs], dtype=np.int8)))
    s, r, _z = resolve(np.array([status0], dtype=np.int8), np.array([status], dtype=np.int8),
                       np.array([reason], dtype=np.int8), np.zeros(1), props)
    return int(s[0]), int(r[0])


def test_kernel_resolver_rows():
    """The kernel's proposals through the resolver (``engine.status.resolve``):

    - ``LANDFAST`` at the anchor, ice-free end -> ``RETIRED`` / ``ICE_ABSENT``;
    - all-masked and outside in one step: the step leaves the particle
      ``OUTSIDE``, the kernel is not run for it (it would propose nothing),
      and any proposal is ignored -> ``OUTSIDE``;
    - ``ALIVE``, the seventh slow packed step in a coastal element ->
      ``BEACHED`` / ``LANDFAST``, the streak back to 0, one entry, the first
      entry at ``g + 1`` and the geographic position;
    - stranded in the same step (``BEACHED`` / ``NONE`` after the beaching
      hook, ``ALIVE`` at the step start), the same entry -> ``LANDFAST`` (the
      larger reason); the same with the ``on_failure`` remap (outside) -> no
      entry, the landfast streak 0;
    - stranded in this step and ice-free -> ``RETIRED`` (the minimum residence
      keeps only lower ranks out);
    - ``LANDFAST`` with slow ice and another source's ``(BEACHED, NONE)`` ->
      stays ``LANDFAST``; ``LANDFAST`` with the ice moving -> ``ALIVE``;
    - ``RETIRED`` ignores every proposal.

    Mutant: the entry test on the post-hook status only (``status ==
    ALIVE``) -> red (the stranded row stays ``BEACHED`` / ``NONE``)."""
    slow = dict(ice_speed=0.004, ice_conc=0.95, coastal=1.0, c=6.0)
    out = post(status0=BEACHED, status=BEACHED, reason=LANDFAST, ice_conc=0.10)
    assert (out["status"], out["reason"]) == (RETIRED, ICE_ABSENT)
    assert _resolve(BEACHED, BEACHED, LANDFAST, out) == (RETIRED, ICE_ABSENT)

    out = post(status=OUTSIDE, reason=int(StatusReason.INTERPOLATION_FAILED),
               ice_all_masked=1.0, ice_outside=1.0)
    assert out["status"] == 0 and out["mask.end"] == 0.0
    assert _resolve(ALIVE, OUTSIDE, 1, {"status": RETIRED, "reason": ICE_ABSENT}) == (OUTSIDE, 1)

    out = post(**slow)
    assert (out["status"], out["reason"]) == (BEACHED, LANDFAST)
    assert (out["landfast_streak"], out["landfast_entries"], out["mask.first"]) == (0.0, 1.0, 1.0)
    assert (out["landfast_first_n"], out["landfast_first_lon"],
            out["landfast_first_lat"]) == (8.0, 10.0, 75.0)
    assert _resolve(ALIVE, ALIVE, NONE, out, [(ALIVE, NONE)]) == (BEACHED, LANDFAST)
    # a later entry: counted, not the first
    later = post(e=2.0, **slow)
    assert (later["landfast_entries"], later["mask.first"]) == (3.0, 0.0)

    out = post(status=BEACHED, reason=NONE, **slow)
    assert (out["status"], out["reason"]) == (BEACHED, LANDFAST)
    assert _resolve(ALIVE, BEACHED, NONE, out) == (BEACHED, LANDFAST)
    remap = post(status=BEACHED, reason=NONE, ice_outside=1.0, **slow)
    assert (remap["status"], remap["landfast_streak"], remap["mask.first"]) == (0, 0.0, 0.0)
    assert _resolve(ALIVE, BEACHED, NONE, remap) == (BEACHED, NONE)

    out = post(status=BEACHED, reason=NONE, ice_conc=0.10)
    assert _resolve(ALIVE, BEACHED, NONE, out, [(ALIVE, NONE)]) == (RETIRED, ICE_ABSENT)

    anchored = post(status0=BEACHED, status=BEACHED, reason=LANDFAST, **slow)
    assert anchored["status"] == 0 and anchored["release_streak"] == 0.0
    assert _resolve(BEACHED, BEACHED, LANDFAST, anchored, [(BEACHED, NONE)]) == (BEACHED, LANDFAST)
    moving = post(status0=BEACHED, status=BEACHED, reason=LANDFAST, ice_speed=0.0275)
    assert (moving["status"], moving["reason"], moving["release_streak"]) == (ALIVE, NONE, 0.0)
    assert _resolve(BEACHED, BEACHED, LANDFAST, moving) == (ALIVE, NONE)

    out = post(status0=RETIRED, status=RETIRED, reason=ICE_ABSENT, ice_conc=0.10)
    assert out["status"] == 0
    assert _resolve(RETIRED, RETIRED, ICE_ABSENT, {"status": ALIVE, "reason": NONE},
                    [(BEACHED, LANDFAST)]) == (RETIRED, ICE_ABSENT)


def test_landfast_streaks_and_gate():
    """The entry counts only slow (``ice_speed < u_fast``), packed
    (``ice_conc >= A_fast``, valid) steps inside the gate and resets on any
    other; ``n_fast`` such steps enter; the release needs ``release_steps``
    steps with ``ice_speed >= u_fast`` at the anchor; the gate ``none`` takes
    any position, ``depth`` the nearest-node depth ``<= depth_max``;
    ``landfast: false`` never enters or releases.

    Mutants: the release ignoring the anchor speed -> red (released on slow
    ice); ``>`` for ``>=`` in the release test -> red (``ice_speed ==
    u_fast`` not counted)."""
    base = dict(ice_speed=0.004, ice_conc=0.95, coastal=1.0)
    assert post(c=2.0, **base)["landfast_streak"] == 3.0
    assert post(c=2.0, **dict(base, ice_speed=0.01))["landfast_streak"] == 0.0
    assert post(c=2.0, **dict(base, ice_conc=0.84))["landfast_streak"] == 0.0
    assert post(c=2.0, **dict(base, ice_conc=0.85))["landfast_streak"] == 3.0
    assert post(c=2.0, **dict(base, ice_conc_ok=0.0))["landfast_streak"] == 0.0
    assert post(c=2.0, **dict(base, coastal=0.0))["landfast_streak"] == 0.0
    assert post(c=2.0, gate=0.0, **dict(base, coastal=0.0))["landfast_streak"] == 3.0
    assert post(c=2.0, gate=2.0, depth_nn=25.0, **dict(base, coastal=0.0))["landfast_streak"] == 3.0
    assert post(c=2.0, gate=2.0, depth_nn=25.5, **base)["landfast_streak"] == 0.0
    assert post(c=2.0, ice_all_masked=1.0, **base)["landfast_streak"] == 0.0
    assert post(c=5.0, **base)["status"] == 0
    assert post(c=6.0, landfast=0.0, **base)["status"] == 0
    assert post(c=6.0, status0=BEACHED, status=BEACHED, reason=NONE, **base)["status"] == 0
    held = dict(status0=BEACHED, status=BEACHED, reason=LANDFAST, n_release=2.0)
    first = post(ice_speed=0.02, **held)
    assert (first["status"], first["release_streak"]) == (0, 1.0)
    second = post(ice_speed=0.02, r=1.0, **held)
    assert (second["status"], second["release_streak"]) == (ALIVE, 0.0)
    assert post(ice_speed=0.009, r=1.0, **held)["release_streak"] == 0.0
    # the release threshold is inclusive: ice moving at exactly u_fast counts
    assert post(ice_speed=0.01, **held)["release_streak"] == 1.0
    assert post(ice_speed=0.01, r=1.0, **held)["status"] == ALIVE
    assert post(ice_speed=0.02, landfast=0.0, status0=BEACHED, status=BEACHED,
                reason=NONE)["status"] == 0


# ---------------------------------------------------------------------------
# 5. the year class
# ---------------------------------------------------------------------------

def test_year_class_crossing():
    """+1 when ``(t_start, t_end]`` holds 15 September 00:00 (``X = 915``,
    latitude >= 0) or 15 March 00:00 (``X = 315``, latitude < 0): with
    ``cal_dyear`` 0 when ``cal_md0 < X <= cal_md`` (a step ending exactly at
    915.0 counts, the next starting there does not); with ``cal_dyear`` 1
    when ``cal_md0 < X`` or ``cal_md >= X``; always with ``cal_dyear`` 2;
    never backward, on an all-masked end, with ``year_class: false``, for a
    particle neither ``ALIVE`` nor ``BEACHED``.

    Mutants: 15 September in both hemispheres -> red (the southern rows);
    the active test dropped from the year class -> red (the ``RETIRED``
    row)."""
    def yc(**kw):
        return post(**kw)["year_class"]
    assert yc(cal_md0=914.5, cal_md=915.0) == 1.0
    assert yc(cal_md0=915.0, cal_md=916.0) == 0.0
    assert yc(cal_md0=901.0, cal_md=930.0) == 1.0
    assert yc(cal_md0=915.0 - 1.0 / 86400.0, cal_md=915.0) == 1.0
    assert yc(cal_md0=914.0, cal_md=915.0 - 1.0 / 86400.0) == 0.0
    assert yc(cal_md0=914.5, cal_md=915.0, y=2.0) == 3.0
    # south: 15 March
    assert yc(lat_geo=-70.0, cal_md0=314.5, cal_md=315.0) == 1.0
    assert yc(lat_geo=-70.0, cal_md0=914.5, cal_md=915.0) == 0.0
    assert yc(lat_geo=0.0, cal_md0=914.5, cal_md=915.0) == 1.0
    assert yc(lat_geo=-1e-9, cal_md0=914.5, cal_md=915.0) == 0.0
    # across the new year
    assert yc(cal_md0=1231.5, cal_md=101.5, cal_dyear=1.0) == 0.0
    assert yc(cal_md0=800.0, cal_md=101.0, cal_dyear=1.0) == 1.0
    assert yc(cal_md0=1201.0, cal_md=1001.0, cal_dyear=1.0) == 1.0
    assert yc(lat_geo=-70.0, cal_md0=1231.0, cal_md=101.0, cal_dyear=1.0) == 0.0
    assert yc(lat_geo=-70.0, cal_md0=1231.0, cal_md=401.0, cal_dyear=1.0) == 1.0
    assert yc(cal_md0=1231.0, cal_md=101.0, cal_dyear=2.0) == 1.0
    # backward, all-masked, off, not active
    assert yc(time_dir=-1.0, cal_md0=914.5, cal_md=915.0) == 0.0
    assert yc(ice_all_masked=1.0, cal_md0=914.5, cal_md=915.0) == 0.0
    assert yc(yc_on=0.0, cal_md0=914.5, cal_md=915.0) == 0.0
    for code in (RETIRED, OUTSIDE, int(ParticleStatus.SURFACED)):
        assert yc(status0=code, status=code, cal_md0=914.5, cal_md=915.0) == 0.0
    # a threshold end in the crossing step still counts (the particle ended at the step end)
    assert yc(ice_conc=0.1, cal_md0=914.5, cal_md=915.0) == 1.0


# ---------------------------------------------------------------------------
# 6. the ice end
# ---------------------------------------------------------------------------

def test_end_writes_under_masks():
    """A threshold end in step ``g = 7``: ``mask.end`` 1, ``ice_end_n = g +
    1 = 8``, kind 1, ``ice_end_conc = ice_conc`` under ``mask.end_conc =
    ice_conc_ok``; an all-masked end: ``ice_end_n = g = 7``, kind 2,
    ``ice_end_conc = ice_conc0`` (here 0.9 >= ``conc_min``) under
    ``ice_conc0_ok``; an end with no valid concentration keeps
    ``ice_end_conc`` unwritten (its mask 0, so the NaN stays); no end: every
    mask 0.

    Mutants: the all-masked end stamped at the step end -> red
    (``ice_end_n`` 8); flagged as a threshold end -> red (kind 1)."""
    thr = post(ice_conc=0.10)
    assert (thr["status"], thr["reason"]) == (RETIRED, ICE_ABSENT)
    assert (thr["mask.end"], thr["ice_end_n"], thr["ice_end_kind"]) == (1.0, 8.0, 1.0)
    assert (thr["mask.end_conc"], thr["ice_end_conc"]) == (1.0, 0.10)
    am = post(ice_all_masked=1.0, ice_conc=0.005, ice_conc0=0.9, s=0.0, n_free=3.0)
    assert (am["status"], am["reason"]) == (RETIRED, ICE_ABSENT)
    assert (am["mask.end"], am["ice_end_n"], am["ice_end_kind"]) == (1.0, 7.0, 2.0)
    assert (am["mask.end_conc"], am["ice_end_conc"]) == (1.0, 0.9)
    assert post(ice_all_masked=1.0, ice_conc0_ok=0.0, ice_conc0=0.0)["mask.end_conc"] == 0.0
    nan_end = post(ice_conc_ok=0.0, ice_conc=0.0)
    assert (nan_end["status"], nan_end["mask.end"], nan_end["mask.end_conc"]) == (RETIRED, 1.0, 0.0)
    none = post()
    assert (none["status"], none["mask.end"], none["mask.end_conc"], none["mask.first"]) == (
        0, 0.0, 0.0, 0.0)


def test_booking_follows_the_settled_pair():
    """An ice end, an all-masked end and a ``LANDFAST`` entry are proposed in a step that is settled
    to a mortality, an exit or a stranding: nothing is booked, and the count of entries stays.  A
    ``LANDFAST`` particle that stays at its anchor is no new entry.

    Mutants: the end booked for every ``RETIRED`` particle -> red (the mortality); the entry booked
    for every ``BEACHED`` one -> red; the pair of the previous step not read -> red (the anchor)."""
    for proposed in (dict(ice_conc=0.10), dict(ice_all_masked=1.0),
                     dict(ice_speed=0.004, ice_conc=0.95, coastal=1.0, c=6.0)):
        for settled in ((RETIRED, int(StatusReason.MORTALITY)), (OUTSIDE, OUT_OF_BOUNDS),
                        (BEACHED, NONE)):
            out = post(settled=settled, **proposed)
            assert out["status"] != 0
            assert (out["mask.end"], out["mask.end_conc"], out["mask.first"],
                    out["landfast_entries"]) == (0.0, 0.0, 0.0, 0.0), (proposed, settled)
    held = post(status0=BEACHED, status=BEACHED, reason=LANDFAST, ice_speed=0.004, e=2.0)
    assert (held["landfast_entries"], held["mask.first"]) == (2.0, 0.0)


def test_stop_test_threshold_inclusive():
    """``ice_conc = conc_min = 0.15`` (valid) is ice and resets the streak;
    ``0.15 - 1e-12`` and a not valid concentration add one; 0.9 resets; with
    ``N = 1`` each ice-free step end ends the particle, with ``N = 3`` the
    third; a ``BEACHED`` particle of any reason is tested too.

    Mutants: a not valid concentration counted as ice -> red; ``<=`` in the
    stop test -> red (0.15 counted ice-free)."""
    assert post(ice_conc=0.15, s=2.0)["ice_free_streak"] == 0.0
    assert post(ice_conc=0.15)["status"] == 0
    assert post(ice_conc=0.15 - 1e-12, s=2.0)["ice_free_streak"] == 3.0
    assert post(ice_conc=0.15 - 1e-12)["status"] == RETIRED
    assert post(ice_conc=0.9, ice_conc_ok=0.0, s=2.0)["ice_free_streak"] == 3.0
    assert post(ice_conc=0.9, ice_conc_ok=0.0)["status"] == RETIRED
    assert post(ice_conc=0.9, s=2.0)["ice_free_streak"] == 0.0
    assert post(ice_conc=0.1, s=1.0, n_free=3.0)["status"] == 0
    assert post(ice_conc=0.1, s=2.0, n_free=3.0)["status"] == RETIRED
    for reason in (NONE, LANDFAST):
        assert post(status0=BEACHED, status=BEACHED, reason=reason,
                    ice_conc=0.1)["status"] == RETIRED


def test_exit_step_holds_streak():
    """``status = BEACHED``, ``reason = NONE`` (the ``on_failure`` remap of
    an arrival outside), ``ice_outside = 1``, ``ice_conc = 0.10``, ``N = 1``,
    ``s = 0``: no end (no proposal, ``mask.end`` 0) and ``ice_free_streak``
    stays 0 (also a streak of 2 stays 2, and ice does not reset it); the same
    inputs with ``ice_outside = 0`` end with kind 1.

    Mutant: the stop counted on an exit step -> red (``RETIRED``)."""
    exit_ = post(status=BEACHED, reason=NONE, ice_outside=1.0, ice_conc=0.10)
    assert (exit_["status"], exit_["mask.end"], exit_["ice_free_streak"]) == (0, 0.0, 0.0)
    assert post(status=BEACHED, reason=NONE, ice_outside=1.0, ice_conc=0.10,
                s=2.0, n_free=5.0)["ice_free_streak"] == 2.0
    assert post(status=BEACHED, reason=NONE, ice_outside=1.0, ice_conc=0.9,
                s=2.0, n_free=5.0)["ice_free_streak"] == 2.0
    clean = post(status=BEACHED, reason=NONE, ice_outside=0.0, ice_conc=0.10)
    assert (clean["status"], clean["ice_end_kind"], clean["mask.end"]) == (RETIRED, 1.0, 1.0)
