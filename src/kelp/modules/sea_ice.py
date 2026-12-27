"""Sea ice: particles that drift with the sea-ice velocity, for the whole run
(``mode: pure``) or while they are frozen in (``mode: two_state``).

Pure-ice mode
=============

The ice velocity is the run's primary 2-D field (``mode.var_u``,
``mode.var_v``).  The module asks the core to interpolate it with a
concentration mask: a field requirement on ``conc_var`` with the evaluator
``masked_uv`` and the floor ``conc_floor`` (stencil nodes with less ice, or
with no finite value, do not take part; the default 0.01 is the ice
threshold of the FESIM sea-ice model).  The core moves the particles, marks
a step whose stage found no ice node in its element (``ice_all_masked``) or
that ended outside the mesh (``ice_outside``), and evaluates, after the
beaching hook, the concentration ``A_p`` and the ice speed at the
particle's end-of-step position.  This mode's one ``post_step`` kernel,
:func:`sea_ice_post`, then applies the rules below and proposes the status
changes, which the core settles with every other proposal of the step.  The
summaries of an ice end and of a ``LANDFAST`` entry are written after that,
by the ``post_resolve`` kernel (:func:`sea_ice_pure_book`), only where that
end or that entry is the outcome of the step.

Configuration (``modules.sea_ice``)::

    mode: pure                  # the default
    conc_var: a_ice             # required: the concentration variable
    # conc_units: "1"           # "1" | "%": its units, read only where no record of the files
    #                           # holds ice (else the values decide)
    conc_floor: 0.01            # mask floor, 0 < conc_floor <= conc_min
    conc_min: 0.15              # ice end threshold, conc_floor <= conc_min < 1
    min_ice_free_steps: 1       # N, an integer >= 1
    landfast: false             # the LANDFAST state (the keys below need it)
    # u_fast: 0.01              # m/s, > 0
    # A_fast: 0.85              # conc_min <= A_fast < 1
    # n_fast: null              # steps; null: ceil(7 d / |dt|)
    # release_steps: 1          # an integer >= 1
    # landfast_gate: coastal_element   # coastal_element | depth | none
    # depth_max: 25.0           # m, > 0; with landfast_gate: depth only
    year_class: false           # count the summer minima survived
    diagnostics: false          # sampled diagnostics (below)
    # thickness_var: h_ice      # or volume_var: m_ice; with diagnostics: true only

**The ice end.**  A particle ``ALIVE`` or ``BEACHED`` counts the step
ends at which ``A_p`` is below ``conc_min`` or not finite
(``ice_free_streak``; ``A_p = conc_min`` is ice); the count resets at the
first step end with ice, and the particle becomes ``RETIRED`` with the
reason ``ICE_ABSENT`` when it reaches ``min_ice_free_steps``.  A step whose
stage found no ice node ends the particle at once, at its step-start
position (``ice_end_kind`` 2), whatever ``min_ice_free_steps`` is.  A step
that ended outside the mesh (also when ``beaching.on_failure`` then strands
the particle) neither counts nor resets the streak: an exit and an ice end
stay apart.  The end is recorded once per trajectory, where it is the
outcome of the step (a particle another module retires in the same step has
none): ``ice_end_n`` (the
step-boundary index of the end, on the run's global step grid: ``g + 1``
for an end after the stop test in step ``g``, ``g`` for an all-masked
end), ``ice_end_kind`` (1 threshold, 2 all-masked) and ``ice_end_conc``
(``A_p`` at the end, at the step start for an all-masked end; NaN where
no stencil node is finite).  In a backward run the end means the ice
formed there.

**LANDFAST** (``landfast: true``).  Following the slow, packed ice proxy
of landfast ice (Laliberte et al. 2018: weekly concentration above 85 %
and speed below 1 cm/s), a particle that is ``ALIVE`` at the step start,
moves through a clean step (no all-masked or outside stage) and sits in
slow, packed ice (ice speed ``< u_fast``, ``A_p >= A_fast``) inside the
gate counts ``landfast_streak``; at ``n_fast`` consecutive steps it becomes
``BEACHED`` with the reason ``LANDFAST`` at its post-step position, which
the core then holds.  The gate is the beaching layer's coastal element
(``coastal_element``), the bed depth at the nearest node at most
``depth_max`` (``depth``), or none.  A particle the beaching layer strands
in the same step enters too (``BEACHED`` / ``NONE`` becomes ``LANDFAST``).
A ``LANDFAST`` particle is released (``ALIVE``) once the ice at its anchor
moves at ``u_fast`` or faster for ``release_steps`` consecutive steps;
coastal resuspension does not release it, and the ice end applies at the
anchor.  ``landfast_entries`` counts the entries that are the outcome of
their step; ``landfast_first_n``,
``landfast_first_lon`` and ``landfast_first_lat`` hold the first (the
geographic position).

**Year class** (``year_class: true``).  In a forward run ``year_class``
grows by one in each step whose interval ``(t_start, t_end]`` holds
15 September 00:00 (geographic latitude >= 0) or 15 March 00:00 (south),
the dates of the first-year ice area of the CICE sea-ice model, in the
calendar of the forcing time axis; 0 is first-year ice at release.  A
step that ends the particle as all-masked does not count it; a backward
run leaves it at 0.

The calendar inputs need a time axis with a calendar epoch (``seconds
since ...``): a run on an axis without one is refused before any output.
Every property is checkpointed; the 1-D summaries (``ice_end_*``, and with
the features on ``landfast_entries``, ``landfast_first_*``, ``year_class``)
are written once per trajectory.

Two-state mode
==============

The particle drifts with the ocean and, while frozen in, with the ice.  The
ocean is the run's primary field; the ice velocity ``u``, ``v`` and the
concentration ``conc`` are roles of an auxiliary stream on the run's own mesh.
Configuration (``modules.sea_ice``)::

    mode: two_state
    stream: ice                 # required: a data.aux_streams entry (u, v, conc)
    conc_floor: 0.01            # mask floor, 0 < conc_floor <= A_out
    A_in: 0.40                  # entry threshold, A_out <= A_in < 1
    A_out: 0.15                 # release threshold
    n_in: 1                     # step ends at A_in or above before an entry
    N_out: 1                    # step ends below A_out before a release
    N_res_water: 1              # least steps in the water before an entry
    N_res_ice: 1                # least steps in the ice before a release
    # z_entrain: null           # m, 3-D: deepest entry; null: the top layer
    # H_entrain: null           # m: entry only over a bed this deep or shallower
    # z_release: 0              # m, 3-D: release depth, <= z_entrain
    initial_state: water        # water | ice
    backward: refuse            # refuse | symmetric
    landfast: false             # with the LANDFAST keys of pure mode
    diagnostics: false          # sampled diagnostics (below)
    # thickness_source: null    # the stream role: thickness | volume
    counts: false               # count the switches of each particle

**States.**  A particle is in the ice as ``SURFACED`` / ``FROZEN_IN`` or, held
in landfast ice, as ``BEACHED`` / ``LANDFAST``; it is in the water as
``ALIVE``, or ``SURFACED`` for another reason.  The state at the step start
holds for the whole step (:func:`sea_ice_lock`): in ice the particle takes the
masked ice velocity at every stage, no horizontal diffusion and no column.

**Switches.**  They are proposed from the state after the step, the
beaching hook included.  Water to ice: ``A_p >= A_in`` at ``n_in``
consecutive step ends (0.40 is the drift-ice threshold of Krumpen et al.
2020), inside the depth window ``z <= z_entrain`` (3-D) and over a bed no
deeper than ``H_entrain``; the particle goes to the surface.  Ice to water:
``A_p < A_out``, or not finite, at ``N_out`` consecutive step ends; the
particle goes to ``min(z_release, bed)``.  A switch waits until the particle
was ``N_res_water`` (``N_res_ice``) steps in its state.  A frozen-in particle
whose step found no ice node, or a ``LANDFAST`` one with none at its anchor,
is released at once.  ``LANDFAST`` has the tests of pure mode, but ice that
moves again takes the particle back as ``FROZEN_IN``.

**Booking.**  Everything that depends on the outcome is written after the
status changes of the step are settled: ``ice_entry_n``, ``ice_entry_lon``,
``ice_entry_lat`` and ``ice_exit_n``, ``ice_exit_lon``, ``ice_exit_lat`` (the
last entry and exit, geographic), ``landfast_entries`` and
``landfast_first_*``, and with ``counts: true`` the number of switches of
each kind and of the steps a switch waited (``ice_deferred_entries`` for a
particle still in the water, ``ice_deferred_releases`` for one still in the ice).  Backward (``symmetric``: the same thresholds in backward time) an
entry is a possible melt-out site and an exit a formation.

Diagnostics
===========

``diagnostics: true`` writes per trajectory ``ice_time_in`` (s; steps that
began in ice, except an all-masked step and, in pure mode, one that left
the mesh (a step stranded by depth, coastal element or chance counts), in
two-state mode one that ended outside or stranded) and ``ice_conc_min``; with a thickness (``thickness_var``,
``thickness_source: thickness``) or a volume per area (``volume_var``,
``thickness_source: volume``; divided by ``max(A, 0.001)``) also
``ice_thick_max``.  In pure mode also ``ice_conc_release`` and
``ice_thick_release`` at the release and ``ice_thick_end`` at the ice end.

This module imports only :mod:`kelp.api`, NumPy and the standard library.
"""
from __future__ import annotations

import math
import numbers
import warnings
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from kelp.api import ops
from kelp.api import (BackwardPolicy, FieldRequirement, KernelSpec, ParticleStatus,
                      Preflight, PropertySpec, Resources, StatusReason)

__all__ = ["KERNEL_FUNCTIONS", "MODULE_ID", "SeaIce", "sea_ice_lock", "sea_ice_post"]

#: the module id (kelp.api.ids.BUILTIN_MODULE_IDS["sea_ice"])
MODULE_ID = 34

# status and reason codes the kernels read and propose (kelp.api.ParticleStatus, StatusReason)
NO_CHANGE = 0
ALIVE = 1
BEACHED = 2
NOT_RELEASED = 4
SURFACED = 6
RETIRED = 8
REASON_NONE = 0
ICE_ABSENT = 5
LANDFAST = 9
FROZEN_IN = 11
#: 15 September and 15 March 00:00 as 100*month + day
YEAR_CLASS_NORTH = 915.0
YEAR_CLASS_SOUTH = 315.0


# ---------------------------------------------------------------------------
# Pure-ice mode: the kernel
# ---------------------------------------------------------------------------

def sea_ice_post(time_dir, status0, status, reason, ice_conc, ice_conc_ok, ice_speed,
                 ice_all_masked, ice_outside, coastal, depth_nn, lat_geo, cal_md0, cal_md,
                 cal_dyear, s, c, r, y, conc_min, n_free, landfast, u_fast, a_fast, n_fast,
                 n_release, gate, depth_max, yc_on):
    """The ``post_step`` rules of one particle: the ice end, LANDFAST entry and release,
    and the year class.

    ``s``, ``c``, ``r``, ``y`` are ``ice_free_streak``, ``landfast_streak``,
    ``release_streak`` and ``year_class``; the constants are those of
    :meth:`SeaIce.preflight` (``gate``: 0 none, 1 coastal element, 2 depth).
    Returns the proposal ``(status, reason)`` and the four properties above.
    The summaries of an end and of an entry are booked once the status is
    settled (:func:`_pure_events`).
    """
    f_act = ops.select((status == ALIVE) | (status == BEACHED), 1.0, 0.0)
    f_am = f_act * ops.select(ice_all_masked > 0.5, 1.0, 0.0)
    # not ok counts as ice-free; conc_min itself is ice
    f_ice = ops.select((ice_conc_ok > 0.5) & (ice_conc >= conc_min), 1.0, 0.0)
    # a step that ended outside is not an ice step: the streak holds
    f_out = ops.select(ice_outside > 0.5, 1.0, 0.0)
    s1 = ops.select((f_act > 0.5) & (f_out < 0.5), ops.select(f_ice > 0.5, 0.0, s + 1.0), s)
    f_thr = f_act * (1.0 - f_am) * (1.0 - f_out) * ops.select(s1 >= n_free, 1.0, 0.0)
    f_end = ops.maximum(f_am, f_thr)
    # LANDFAST entry: ALIVE at the step start, a clean step, ALIVE or stranded in this step
    f_ok = ops.select((ice_outside < 0.5) & (ice_all_masked < 0.5), 1.0, 0.0)
    f_cand = ops.select((status0 == ALIVE)
                        & ((status == ALIVE) | ((status == BEACHED) & (reason == REASON_NONE))),
                        1.0, 0.0)
    f_al = landfast * f_ok * f_cand * (1.0 - f_end)
    f_gate = ops.select(gate < 0.5, 1.0,
                        ops.select(gate < 1.5, ops.select(coastal > 0.5, 1.0, 0.0),
                                   ops.select(depth_nn <= depth_max, 1.0, 0.0)))
    f_slow = f_gate * ops.select((ice_speed < u_fast) & (ice_conc_ok > 0.5)
                                 & (ice_conc >= a_fast), 1.0, 0.0)
    c1 = f_al * ops.select(f_slow > 0.5, c + 1.0, 0.0)
    f_ent = f_al * ops.select(c1 >= n_fast, 1.0, 0.0)
    # release, at the anchor
    f_fast = (1.0 - f_end) * ops.select((status == BEACHED) & (reason == LANDFAST), 1.0, 0.0)
    r1 = f_fast * ops.select(ice_speed >= u_fast, r + 1.0, 0.0)
    f_rel = f_fast * ops.select(r1 >= n_release, 1.0, 0.0)
    # year class: forward, not on an all-masked end; the crossing of (t_start, t_end]
    x = ops.select(lat_geo >= 0.0, YEAR_CLASS_NORTH, YEAR_CLASS_SOUTH)
    f_x = ops.select((cal_dyear > 1.5)
                     | ((cal_dyear > 0.5) & (cal_dyear < 1.5) & ((cal_md0 < x) | (cal_md >= x)))
                     | ((cal_dyear < 0.5) & (cal_md0 < x) & (cal_md >= x)), 1.0, 0.0)
    f_fwd = ops.select(time_dir > 0.0, 1.0, 0.0)
    y1 = y + yc_on * f_fwd * f_act * (1.0 - f_am) * f_x
    status_out = ops.select(f_end > 0.5, RETIRED,
                            ops.select(f_ent > 0.5, BEACHED,
                                       ops.select(f_rel > 0.5, ALIVE, NO_CHANGE)))
    reason_out = ops.select(f_end > 0.5, ICE_ABSENT,
                            ops.select(f_ent > 0.5, LANDFAST, REASON_NONE))
    return (status_out, reason_out,
            s1,                                               # ice_free_streak
            ops.select(f_ent > 0.5, 0.0, c1),                 # landfast_streak
            ops.select(f_rel > 0.5, 0.0, r1),                 # release_streak
            y1)                                               # year_class


# ---------------------------------------------------------------------------
# Two-state mode: the rules, in helpers shared by the kernels
# ---------------------------------------------------------------------------

def _is_ice(status, reason):
    """1 for a particle in the state ICE: ``(SURFACED, FROZEN_IN)`` or ``(BEACHED,
    LANDFAST)``."""
    return ops.select(((status == SURFACED) & (reason == FROZEN_IN))
                      | ((status == BEACHED) & (reason == LANDFAST)), 1.0, 0.0)


def _is_water(status, reason):
    """1 for a particle in the state WATER: ``ALIVE``, or ``SURFACED`` for another reason than
    ``FROZEN_IN`` (a slick)."""
    return ops.select((status == ALIVE) | ((status == SURFACED) & (reason != FROZEN_IN)),
                      1.0, 0.0)


def _in_window(z, z_entrain):
    """1 where the depth ``z`` is inside the entrainment window (``z_entrain`` included)."""
    return ops.select(z <= z_entrain, 1.0, 0.0)


def _proposal_depth(status_out, z, z_top, z_bot, z_release):
    """The depth of a proposal: the surface for a particle in ice, ``z_release`` for a release
    (never below the bed), its own depth else."""
    return ops.select(status_out == SURFACED, z_top,
                      ops.select(status_out == ALIVE, ops.minimum(z_release, z_bot), z))


def _two_state_rules(status0, reason0, status, reason, in_window, ice_conc, ice_conc_ok,
                     ice_speed, ice_all_masked, ice_end_all_masked, coastal, depth_nn, res, s_in,
                     s_out, c, r, a_in, a_out, n_in, n_out, n_res_water, n_res_ice, h_gate,
                     h_entrain, landfast, u_fast, a_fast, n_fast, n_release, gate, depth_max):
    """The switches one particle proposes at the end of a step.

    ``status0``, ``reason0`` give the state the particle was in during the step;
    ``status``, ``reason`` are the pair after the beaching hook.  ``res`` is
    ``ice_res_steps``, ``s_in`` ``ice_entry_streak``, ``s_out``
    ``ice_free_streak``, ``c`` ``landfast_streak`` and ``r``
    ``release_streak``.  In this order:

    1. a particle neither in water nor in ice clears its streaks and ``res``;
    2. ``res`` counts the step;
    3. water: ``s_in`` counts the step ends inside the depth window and the
       bed-depth gate with a concentration of at least ``a_in``; at ``n_in``
       the particle enters the ice, once ``res >= n_res_water``;
    4. ice: a frozen-in particle whose stage found no ice node, or a
       ``LANDFAST`` one whose anchor has none at the step end, is released at
       once (forced); else ``s_out`` counts the step ends with a
       concentration below ``a_out`` or not valid, and at ``n_out`` the
       particle is released, once ``res >= n_res_ice``;
    5. ice without a release, with ``landfast``: a particle still frozen in
       after the beaching hook enters ``LANDFAST`` after ``n_fast`` steps in
       slow, packed ice inside the gate; a ``LANDFAST`` one is frozen in
       again after ``n_release`` steps with the ice moving at its anchor.

    Returns ``(status, reason, res, s_in, s_out, c, r, forced, deferred entry,
    deferred release)``.
    """
    f_ice = _is_ice(status0, reason0)
    f_water = _is_water(status0, reason0)
    f_landfast = f_ice * ops.select(status0 == BEACHED, 1.0, 0.0)
    f_frozen = f_ice - f_landfast
    res1 = (f_ice + f_water) * (res + 1.0)
    # water -> ice: a concentration that is not valid is not ice
    f_near = ops.select((h_gate < 0.5) | (depth_nn <= h_entrain), 1.0, 0.0)
    f_enter = (f_water * in_window * f_near
               * ops.select((ice_conc_ok > 0.5) & (ice_conc >= a_in), 1.0, 0.0))
    s_in1 = f_enter * (s_in + 1.0)
    f_want_in = f_water * ops.select(s_in1 >= n_in, 1.0, 0.0)
    f_in = f_want_in * ops.select(res1 >= n_res_water, 1.0, 0.0)
    # ice -> water: no ice to ride (no residence test), then the concentration
    f_forced = ops.maximum(f_frozen * ops.select(ice_all_masked > 0.5, 1.0, 0.0),
                           f_landfast * ops.select(ice_end_all_masked > 0.5, 1.0, 0.0))
    f_ride = f_ice * (1.0 - f_forced)
    f_free = f_ride * ops.select((ice_conc_ok > 0.5) & (ice_conc >= a_out), 0.0, 1.0)
    s_out1 = f_free * (s_out + 1.0)
    f_want_out = f_ride * ops.select(s_out1 >= n_out, 1.0, 0.0)
    f_out = f_want_out * ops.select(res1 >= n_res_ice, 1.0, 0.0)
    # LANDFAST, whenever no release is proposed (also when one is deferred)
    f_stay = landfast * f_ride * (1.0 - f_out)
    f_cand = f_stay * f_frozen * ops.select((status == SURFACED) & (reason == FROZEN_IN),
                                            1.0, 0.0)
    f_gate = ops.select(gate < 0.5, 1.0,
                        ops.select(gate < 1.5, ops.select(coastal > 0.5, 1.0, 0.0),
                                   ops.select(depth_nn <= depth_max, 1.0, 0.0)))
    f_slow = f_gate * ops.select((ice_speed < u_fast) & (ice_conc_ok > 0.5)
                                 & (ice_conc >= a_fast), 1.0, 0.0)
    c1 = f_cand * f_slow * (c + 1.0)
    f_stop = f_cand * ops.select(c1 >= n_fast, 1.0, 0.0)
    f_hold = f_stay * f_landfast
    r1 = f_hold * ops.select(ice_speed >= u_fast, r + 1.0, 0.0)
    f_move = f_hold * ops.select(r1 >= n_release, 1.0, 0.0)
    f_to_ice = ops.maximum(f_in, f_move)
    f_to_water = ops.maximum(f_forced, f_out)
    status_out = ops.select(f_to_ice > 0.5, SURFACED,
                            ops.select(f_to_water > 0.5, ALIVE,
                                       ops.select(f_stop > 0.5, BEACHED, NO_CHANGE)))
    reason_out = ops.select(f_to_ice > 0.5, FROZEN_IN,
                            ops.select(f_stop > 0.5, LANDFAST, REASON_NONE))
    return (status_out, reason_out, res1, s_in1, s_out1, c1, r1, f_forced, f_want_in - f_in,
            f_want_out - f_out)


def _switches(status_base, reason_base, status, reason, init_ice):
    """The change of state of one step: from the resolved pair of the previous step (the initial
    state for a particle released in this step) to the resolved pair of this one.  Returns
    ``(water to ice, ice to water, water to other, ice to other, other to water, any change,
    LANDFAST entered, LANDFAST left)``, each 0 or 1."""
    f_new = ops.select(status_base == NOT_RELEASED, 1.0, 0.0)
    i0 = ops.select(f_new > 0.5, init_ice, _is_ice(status_base, reason_base))
    w0 = ops.select(f_new > 0.5, 1.0 - init_ice, _is_water(status_base, reason_base))
    i1 = _is_ice(status, reason)
    w1 = _is_water(status, reason)
    o0 = 1.0 - i0 - w0
    o1 = 1.0 - i1 - w1
    l0 = ops.select((status_base == BEACHED) & (reason_base == LANDFAST), 1.0, 0.0)
    l1 = ops.select((status == BEACHED) & (reason == LANDFAST), 1.0, 0.0)
    return (w0 * i1, i0 * w1, w0 * o1, i0 * o1, o0 * w1, 1.0 - i0 * i1 - w0 * w1 - o0 * o1,
            l1 * (1.0 - l0), l0 * (1.0 - l1))


def _book(g, status_base, reason_base, status, reason, lon_geo, lat_geo, res, e, init_ice):
    """The bookings of every two-state run: ``res`` back to 0 at a switch, the last entry into
    and exit from the ice (step boundary ``g + 1``, geographic position), the ``LANDFAST``
    entries and the first of them, and ``ice_forced`` cleared; in the order of
    ``_BOOK_OUTPUTS``."""
    w_i, i_w, w_o, i_o, o_w, f_any, f_stop, f_go = _switches(status_base, reason_base, status,
                                                            reason, init_ice)
    return (ops.select(f_any > 0.5, 0.0, res),                # ice_res_steps
            e + f_stop,                                       # landfast_entries
            w_i, g + 1.0, lon_geo, lat_geo,                   # mask.entry, ice_entry_*
            i_w, g + 1.0, lon_geo, lat_geo,                   # mask.exit, ice_exit_*
            f_stop * ops.select(e < 0.5, 1.0, 0.0),           # mask.first
            g + 1.0, lon_geo, lat_geo,                        # landfast_first_*
            0.0)                                              # ice_forced


def _count_switches(status_base, reason_base, status, reason, forced, deferred, n_in, n_out,
                    n_forced, n_def_in, n_def_out, n_go, n_wo, n_io, n_ow, init_ice):
    """The switch counts of ``counts: true``, from the resolved pair, in the order of
    ``_COUNT_OUTPUTS``, and ``ice_deferred`` cleared.  A forced release counts only when it was
    the outcome; a deferred entry (``deferred`` 1) or release (2) only when the particle is
    still in the water or in the ice, waiting."""
    w_i, i_w, w_o, i_o, o_w, f_any, f_stop, f_go = _switches(status_base, reason_base, status,
                                                            reason, init_ice)
    f_def_in = _is_water(status, reason) * ops.select(deferred == 1.0, 1.0, 0.0)
    f_def_out = _is_ice(status, reason) * ops.select(deferred == 2.0, 1.0, 0.0)
    return (n_in + w_i, n_out + i_w, n_forced + i_w * ops.select(forced > 0.5, 1.0, 0.0),
            n_def_in + f_def_in, n_def_out + f_def_out,
            n_go + f_go, n_wo + w_o, n_io + i_o, n_ow + o_w,
            0.0)                                              # ice_deferred


# ---------------------------------------------------------------------------
# Pure-ice mode: the bookings of the settled step
# ---------------------------------------------------------------------------

def _pure_events(g, status_base, reason_base, status, reason, ice_all_masked, ice_conc,
                 ice_conc_ok, ice_conc0, ice_conc0_ok, lon_geo, lat_geo, e):
    """The ice end and the ``LANDFAST`` entry of a step, where they are its outcome, in the
    order of ``_PURE_EVENT_OUTPUTS``.  The end is stamped at the step end (boundary ``g + 1``,
    kind 1), or at the step start after an all-masked stage (``g``, kind 2); an entry is a
    ``LANDFAST`` pair the previous step did not end with (``e`` entries so far)."""
    f_end = ops.select((status == RETIRED) & (reason == ICE_ABSENT), 1.0, 0.0)
    f_am = ops.select(ice_all_masked > 0.5, 1.0, 0.0)
    f_stop = ops.select((status == BEACHED) & (reason == LANDFAST)
                        & ((status_base != BEACHED) | (reason_base != LANDFAST)), 1.0, 0.0)
    return (f_end, g + 1.0 - f_am,                            # mask.end, ice_end_n
            1.0 + f_am,                                       # ice_end_kind
            f_end * ops.select(f_am > 0.5, ice_conc0_ok, ice_conc_ok),    # mask.end_conc
            ops.select(f_am > 0.5, ice_conc0, ice_conc),      # ice_end_conc
            e + f_stop,                                       # landfast_entries
            f_stop * ops.select(e < 0.5, 1.0, 0.0),           # mask.first
            g + 1.0, lon_geo, lat_geo)                        # landfast_first_*


# ---------------------------------------------------------------------------
# The sampled diagnostics, both modes
# ---------------------------------------------------------------------------

def _running_min(prev, x, on):
    """The smallest sample so far (``prev < 0``: none yet)."""
    return ops.select(on > 0.5, ops.select(prev < 0.0, x, ops.minimum(prev, x)), prev)


def _running_max(prev, x, on):
    """The largest sample so far (``prev < 0``: none yet)."""
    return ops.select(on > 0.5, ops.select(prev < 0.0, x, ops.maximum(prev, x)), prev)


def _in_state_time(t_in, dt, f_start, f_end, ice_all_masked):
    """``ice_time_in`` after a step that started in ice (``f_start``), did not end in a third
    state (``f_end``) and moved with the ice (no all-masked stage)."""
    return t_in + ops.select((f_start > 0.5) & (f_end > 0.5) & (ice_all_masked < 0.5), dt, 0.0)


def _valid(ok):
    """The validity of a sample as 0 or 1."""
    return ops.select(ok > 0.5, 1.0, 0.0)


def _two_state_samples(dt, status0, reason0, status, reason, ice_all_masked, ice_conc,
                       ice_conc_ok, t_in, a_min):
    """``(ice_time_in, ice_conc_min)`` in two-state mode: a step released into the water counts
    its time, a step that ended neither in water nor in ice does not."""
    f_ice = _is_ice(status, reason)
    return (_in_state_time(t_in, dt, _is_ice(status0, reason0),
                           f_ice + _is_water(status, reason), ice_all_masked),
            _running_min(a_min, ice_conc, f_ice * _valid(ice_conc_ok)))


def _two_state_thickness(status, reason, ice_thick, ice_thick_ok, h_max):
    """``ice_thick_max`` in two-state mode."""
    return _running_max(h_max, ice_thick, _is_ice(status, reason) * _valid(ice_thick_ok))


def _rides(status, reason):
    """1 for a pure-ice particle in ice: ``ALIVE`` or ``(BEACHED, LANDFAST)``."""
    return ops.select((status == ALIVE) | ((status == BEACHED) & (reason == LANDFAST)), 1.0, 0.0)


def _at_release(g, release_g, ok):
    """1 in the particle's first step where the step-start sample is valid."""
    return ops.select(g == release_g, 1.0, 0.0) * _valid(ok)


def _pure_samples(g, release_g, dt, status0, reason0, status, reason, ice_all_masked,
                  ice_outside, ice_conc, ice_conc_ok, ice_conc0, ice_conc0_ok, t_in, a_min):
    """The pure-ice diagnostics without a thickness, in the order of ``_PURE_SAMPLE_OUTPUTS``:
    a step that ended outside the mesh adds no time, also where the particle was then
    stranded."""
    return (_in_state_time(t_in, dt, _rides(status0, reason0),
                           ops.select(ice_outside < 0.5, 1.0, 0.0), ice_all_masked),
            _running_min(a_min, ice_conc, _rides(status, reason) * _valid(ice_conc_ok)),
            _at_release(g, release_g, ice_conc0_ok), ice_conc0)


def _pure_thickness(g, release_g, status, reason, ice_all_masked, ice_thick, ice_thick_ok,
                    ice_thick0, ice_thick0_ok, h_max):
    """The pure-ice thickness diagnostics, in the order of ``_PURE_THICK_OUTPUTS``; the
    thickness at the ice end is that of the step end, or of the step start after an all-masked
    stage."""
    f_end = ops.select((status == RETIRED) & (reason == ICE_ABSENT), 1.0, 0.0)
    return (_running_max(h_max, ice_thick, _rides(status, reason) * _valid(ice_thick_ok)),
            _at_release(g, release_g, ice_thick0_ok), ice_thick0,
            f_end * _valid(ops.select(ice_all_masked > 0.5, ice_thick0_ok, ice_thick_ok)),
            ops.select(ice_all_masked > 0.5, ice_thick0, ice_thick))


# ---------------------------------------------------------------------------
# Two-state mode: the kernels (one function per combination of outputs)
# ---------------------------------------------------------------------------

def sea_ice_lock(status, reason):
    """``velocity_lock``: ``(alpha, kh_scale)`` is ``(1, 0)`` in ice (the ice velocity, no
    horizontal diffusion) and ``(0, 1)`` else.  A ``LANDFAST`` particle does not move, so its
    pair changes nothing; it is listed because it is ice."""
    f_ice = _is_ice(status, reason)
    return f_ice, 1.0 - f_ice


def sea_ice_init_state(g):
    """``init_particles`` with ``initial_state: ice``: every particle is released frozen in."""
    return SURFACED, FROZEN_IN


def sea_ice_two_state_post_2d(status0, reason0, status, reason, ice_conc, ice_conc_ok, ice_speed,
                              ice_all_masked, ice_end_all_masked, coastal, depth_nn, res, s_in,
                              s_out, c, r, a_in, a_out, n_in, n_out, n_res_water, n_res_ice,
                              h_gate, h_entrain, landfast, u_fast, a_fast, n_fast, n_release, gate,
                              depth_max):
    """``post_step`` in a 2-D run (every particle is in the depth window):
    :func:`_two_state_rules`."""
    p = _two_state_rules(status0, reason0, status, reason, 1.0, ice_conc, ice_conc_ok, ice_speed,
                         ice_all_masked, ice_end_all_masked, coastal, depth_nn, res, s_in, s_out,
                         c, r, a_in, a_out, n_in, n_out, n_res_water, n_res_ice, h_gate, h_entrain,
                         landfast, u_fast, a_fast, n_fast, n_release, gate, depth_max)
    return (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7])


def sea_ice_two_state_post_2d_counts(status0, reason0, status, reason, ice_conc, ice_conc_ok,
                                     ice_speed, ice_all_masked, ice_end_all_masked, coastal,
                                     depth_nn, res, s_in, s_out, c, r, a_in, a_out, n_in,
                                     n_out, n_res_water, n_res_ice, h_gate, h_entrain, landfast,
                                     u_fast, a_fast, n_fast, n_release, gate, depth_max):
    """``post_step`` in a 2-D run (every particle is in the depth window), with the deferred
    switch of the step (``ice_deferred``: 1 entry, 2 release): :func:`_two_state_rules`."""
    p = _two_state_rules(status0, reason0, status, reason, 1.0, ice_conc, ice_conc_ok, ice_speed,
                         ice_all_masked, ice_end_all_masked, coastal, depth_nn, res, s_in, s_out,
                         c, r, a_in, a_out, n_in, n_out, n_res_water, n_res_ice, h_gate, h_entrain,
                         landfast, u_fast, a_fast, n_fast, n_release, gate, depth_max)
    return (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8] + 2.0 * p[9])


def sea_ice_two_state_post_3d(status0, reason0, status, reason, z, z_top, z_bot, ice_conc,
                              ice_conc_ok, ice_speed, ice_all_masked, ice_end_all_masked, coastal,
                              depth_nn, res, s_in, s_out, c, r, a_in, a_out, n_in, n_out,
                              n_res_water, n_res_ice, h_gate, h_entrain, landfast, u_fast, a_fast,
                              n_fast, n_release, gate, depth_max, z_entrain, z_release):
    """``post_step`` in a 3-D run: :func:`_two_state_rules`."""
    p = _two_state_rules(status0, reason0, status, reason, _in_window(z, z_entrain), ice_conc,
                         ice_conc_ok, ice_speed, ice_all_masked, ice_end_all_masked, coastal,
                         depth_nn, res, s_in, s_out, c, r, a_in, a_out, n_in, n_out, n_res_water,
                         n_res_ice, h_gate, h_entrain, landfast, u_fast, a_fast, n_fast, n_release,
                         gate, depth_max)
    return (p[0], p[1], _proposal_depth(p[0], z, z_top, z_bot, z_release), p[2], p[3], p[4], p[5],
            p[6], p[7])


def sea_ice_two_state_post_3d_counts(status0, reason0, status, reason, z, z_top, z_bot, ice_conc,
                                     ice_conc_ok, ice_speed, ice_all_masked, ice_end_all_masked,
                                     coastal, depth_nn, res, s_in, s_out, c, r, a_in, a_out,
                                     n_in, n_out, n_res_water, n_res_ice, h_gate, h_entrain,
                                     landfast, u_fast, a_fast, n_fast, n_release, gate,
                                     depth_max, z_entrain, z_release):
    """``post_step`` in a 3-D run, with the deferred switch of the step (``ice_deferred``: 1 entry,
    2 release): :func:`_two_state_rules`."""
    p = _two_state_rules(status0, reason0, status, reason, _in_window(z, z_entrain), ice_conc,
                         ice_conc_ok, ice_speed, ice_all_masked, ice_end_all_masked, coastal,
                         depth_nn, res, s_in, s_out, c, r, a_in, a_out, n_in, n_out, n_res_water,
                         n_res_ice, h_gate, h_entrain, landfast, u_fast, a_fast, n_fast, n_release,
                         gate, depth_max)
    return (p[0], p[1], _proposal_depth(p[0], z, z_top, z_bot, z_release), p[2], p[3], p[4], p[5],
            p[6], p[7], p[8] + 2.0 * p[9])


def sea_ice_two_state_book(g, status_base, reason_base, status, reason, lon_geo, lat_geo, res, e,
                           init_ice):
    """``post_resolve``: :func:`_book`."""
    b = _book(g, status_base, reason_base, status, reason, lon_geo, lat_geo, res, e, init_ice)
    return (b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14])


def sea_ice_two_state_book_counts(g, status_base, reason_base, status, reason, lon_geo, lat_geo,
                                  res, e, forced, deferred, n_ent, n_rel, n_forced, n_def_in,
                                  n_def_out, n_go, n_wo, n_io, n_ow, init_ice):
    """``post_resolve``: :func:`_book`, the switch counts."""
    b = _book(g, status_base, reason_base, status, reason, lon_geo, lat_geo, res, e, init_ice)
    n = _count_switches(status_base, reason_base, status, reason, forced, deferred, n_ent, n_rel,
                        n_forced, n_def_in, n_def_out, n_go, n_wo, n_io, n_ow, init_ice)
    return (b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14], n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7], n[8], n[9])


def sea_ice_two_state_book_diag(g, status_base, reason_base, status, reason, lon_geo, lat_geo, res,
                                e, dt, status0, reason0, ice_all_masked, ice_conc, ice_conc_ok,
                                t_in, a_min, init_ice):
    """``post_resolve``: :func:`_book`, the diagnostics."""
    b = _book(g, status_base, reason_base, status, reason, lon_geo, lat_geo, res, e, init_ice)
    d = _two_state_samples(dt, status0, reason0, status, reason, ice_all_masked, ice_conc,
                           ice_conc_ok, t_in, a_min)
    return (b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14], d[0], d[1])


def sea_ice_two_state_book_counts_diag(g, status_base, reason_base, status, reason, lon_geo,
                                       lat_geo, res, e, forced, deferred, n_ent, n_rel, n_forced,
                                       n_def_in, n_def_out, n_go, n_wo, n_io, n_ow, dt, status0,
                                       reason0, ice_all_masked, ice_conc, ice_conc_ok, t_in,
                                       a_min, init_ice):
    """``post_resolve``: :func:`_book`, the switch counts and the diagnostics."""
    b = _book(g, status_base, reason_base, status, reason, lon_geo, lat_geo, res, e, init_ice)
    n = _count_switches(status_base, reason_base, status, reason, forced, deferred, n_ent, n_rel,
                        n_forced, n_def_in, n_def_out, n_go, n_wo, n_io, n_ow, init_ice)
    d = _two_state_samples(dt, status0, reason0, status, reason, ice_all_masked, ice_conc,
                           ice_conc_ok, t_in, a_min)
    return (b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14], n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7], n[8], n[9], d[0], d[1])


def sea_ice_two_state_book_diag_thick(g, status_base, reason_base, status, reason, lon_geo,
                                      lat_geo, res, e, dt, status0, reason0, ice_all_masked,
                                      ice_conc, ice_conc_ok, t_in, a_min, ice_thick, ice_thick_ok,
                                      h_max, init_ice):
    """``post_resolve``: :func:`_book`, the diagnostics with a thickness."""
    b = _book(g, status_base, reason_base, status, reason, lon_geo, lat_geo, res, e, init_ice)
    d = _two_state_samples(dt, status0, reason0, status, reason, ice_all_masked, ice_conc,
                           ice_conc_ok, t_in, a_min)
    return (b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14], d[0], d[1], _two_state_thickness(status, reason, ice_thick, ice_thick_ok,
            h_max))


def sea_ice_two_state_book_counts_diag_thick(g, status_base, reason_base, status, reason, lon_geo,
                                             lat_geo, res, e, forced, deferred, n_ent, n_rel,
                                             n_forced, n_def_in, n_def_out, n_go, n_wo, n_io,
                                             n_ow, dt, status0, reason0, ice_all_masked,
                                             ice_conc, ice_conc_ok, t_in, a_min, ice_thick,
                                             ice_thick_ok, h_max, init_ice):
    """``post_resolve``: :func:`_book`, the switch counts and the diagnostics with a thickness."""
    b = _book(g, status_base, reason_base, status, reason, lon_geo, lat_geo, res, e, init_ice)
    n = _count_switches(status_base, reason_base, status, reason, forced, deferred, n_ent, n_rel,
                        n_forced, n_def_in, n_def_out, n_go, n_wo, n_io, n_ow, init_ice)
    d = _two_state_samples(dt, status0, reason0, status, reason, ice_all_masked, ice_conc,
                           ice_conc_ok, t_in, a_min)
    return (b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14], n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7], n[8], n[9], d[0], d[1],
            _two_state_thickness(status, reason, ice_thick, ice_thick_ok, h_max))


def sea_ice_pure_book(g, status_base, reason_base, status, reason, ice_all_masked, ice_conc,
                      ice_conc_ok, ice_conc0, ice_conc0_ok, lon_geo, lat_geo, e):
    """``post_resolve`` of pure mode: :func:`_pure_events`."""
    b = _pure_events(g, status_base, reason_base, status, reason, ice_all_masked, ice_conc,
                     ice_conc_ok, ice_conc0, ice_conc0_ok, lon_geo, lat_geo, e)
    return (b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9])


def sea_ice_pure_book_diag(g, status_base, reason_base, status, reason, ice_all_masked, ice_conc,
                           ice_conc_ok, ice_conc0, ice_conc0_ok, lon_geo, lat_geo, e, release_g,
                           dt, status0, reason0, ice_outside, t_in, a_min):
    """``post_resolve`` of pure mode: :func:`_pure_events`, the diagnostics."""
    b = _pure_events(g, status_base, reason_base, status, reason, ice_all_masked, ice_conc,
                     ice_conc_ok, ice_conc0, ice_conc0_ok, lon_geo, lat_geo, e)
    p = _pure_samples(g, release_g, dt, status0, reason0, status, reason, ice_all_masked,
                      ice_outside, ice_conc, ice_conc_ok, ice_conc0, ice_conc0_ok, t_in, a_min)
    return (b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], p[0], p[1], p[2], p[3])


def sea_ice_pure_book_diag_thick(g, status_base, reason_base, status, reason, ice_all_masked,
                                 ice_conc, ice_conc_ok, ice_conc0, ice_conc0_ok, lon_geo, lat_geo,
                                 e, release_g, dt, status0, reason0, ice_outside, t_in, a_min,
                                 ice_thick, ice_thick_ok, ice_thick0, ice_thick0_ok, h_max):
    """``post_resolve`` of pure mode: :func:`_pure_events`, the diagnostics with a thickness."""
    b = _pure_events(g, status_base, reason_base, status, reason, ice_all_masked, ice_conc,
                     ice_conc_ok, ice_conc0, ice_conc0_ok, lon_geo, lat_geo, e)
    p = _pure_samples(g, release_g, dt, status0, reason0, status, reason, ice_all_masked,
                      ice_outside, ice_conc, ice_conc_ok, ice_conc0, ice_conc0_ok, t_in, a_min)
    h = _pure_thickness(g, release_g, status, reason, ice_all_masked, ice_thick, ice_thick_ok,
                        ice_thick0, ice_thick0_ok, h_max)
    return (b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], p[0], p[1], p[2], p[3],
            h[0], h[1], h[2], h[3], h[4])


#: the pure-mode post_resolve kernels by (diagnostics, thickness)
_PURE_BOOK = {(False, False): sea_ice_pure_book, (True, False): sea_ice_pure_book_diag,
              (True, True): sea_ice_pure_book_diag_thick}
#: the two-state post_step kernels by (2-D run, counts)
_TWO_STATE_POST = {
    (True, False): sea_ice_two_state_post_2d, (True, True): sea_ice_two_state_post_2d_counts,
    (False, False): sea_ice_two_state_post_3d, (False, True): sea_ice_two_state_post_3d_counts}
#: the two-state post_resolve kernels by (counts, diagnostics, thickness)
_TWO_STATE_BOOK = {
    (False, False, False): sea_ice_two_state_book,
    (True, False, False): sea_ice_two_state_book_counts,
    (False, True, False): sea_ice_two_state_book_diag,
    (True, True, False): sea_ice_two_state_book_counts_diag,
    (False, True, True): sea_ice_two_state_book_diag_thick,
    (True, True, True): sea_ice_two_state_book_counts_diag_thick}
#: every function a KernelSpec of this module may hold
KERNEL_FUNCTIONS = ((sea_ice_post, sea_ice_lock, sea_ice_init_state)
                    + tuple(_TWO_STATE_POST.values()) + tuple(_TWO_STATE_BOOK.values())
                    + tuple(_PURE_BOOK.values()))

_POST_INPUTS = ("time_dir", "status0", "status", "reason", "ice_conc", "ice_conc_ok",
                "ice_speed", "ice_all_masked", "ice_outside", "coastal", "depth_nn", "lat_geo",
                "cal_md0", "cal_md", "cal_dyear", "ice_free_streak", "landfast_streak",
                "release_streak", "year_class", "const.conc_min", "const.n_free",
                "const.landfast", "const.u_fast", "const.a_fast", "const.n_fast",
                "const.n_release", "const.gate", "const.depth_max", "const.yc_on")
_POST_OUTPUTS = ("status", "reason", "ice_free_streak", "landfast_streak", "release_streak",
                 "year_class")

# the inputs, outputs and masks of the two-state kernels, in the order of their functions
_RULE_INPUTS = ("ice_conc", "ice_conc_ok", "ice_speed", "ice_all_masked", "ice_end_all_masked",
                "coastal", "depth_nn", "ice_res_steps", "ice_entry_streak", "ice_free_streak",
                "landfast_streak", "release_streak")
_RULE_CONSTANTS = ("const.a_in", "const.a_out", "const.n_in", "const.n_out",
                   "const.n_res_water", "const.n_res_ice", "const.h_gate", "const.h_entrain",
                   "const.landfast", "const.u_fast", "const.a_fast", "const.n_fast",
                   "const.n_release", "const.gate", "const.depth_max")
_RULE_OUTPUTS = ("ice_res_steps", "ice_entry_streak", "ice_free_streak", "landfast_streak",
                 "release_streak", "ice_forced")
_BOOK_INPUTS = ("g", "status_base", "reason_base", "status", "reason", "lon_geo", "lat_geo",
                "ice_res_steps", "landfast_entries")
_BOOK_OUTPUTS = ("ice_res_steps", "landfast_entries",
                 "mask.entry", "ice_entry_n", "ice_entry_lon", "ice_entry_lat",
                 "mask.exit", "ice_exit_n", "ice_exit_lon", "ice_exit_lat",
                 "mask.first", "landfast_first_n", "landfast_first_lon", "landfast_first_lat",
                 "ice_forced")
_BOOK_WHEN = (("ice_entry_n", "mask.entry"), ("ice_entry_lon", "mask.entry"),
              ("ice_entry_lat", "mask.entry"), ("ice_exit_n", "mask.exit"),
              ("ice_exit_lon", "mask.exit"), ("ice_exit_lat", "mask.exit"),
              ("landfast_first_n", "mask.first"), ("landfast_first_lon", "mask.first"),
              ("landfast_first_lat", "mask.first"))
_COUNTS = ("ice_entries", "ice_releases", "ice_forced_releases", "ice_deferred_entries",
           "ice_deferred_releases", "landfast_exits", "water_to_other", "ice_to_other",
           "other_to_water")
_COUNT_OUTPUTS = _COUNTS + ("ice_deferred",)
_SAMPLE_INPUTS = ("dt", "status0", "reason0", "ice_all_masked", "ice_conc", "ice_conc_ok",
                  "ice_time_in", "ice_conc_min")
_SAMPLE_OUTPUTS = ("ice_time_in", "ice_conc_min")
_THICK_INPUTS = ("ice_thick", "ice_thick_ok", "ice_thick_max")
# the inputs, outputs and masks of the post_resolve kernels of pure mode: the end and the entry,
# then with diagnostics the samples and the thickness
_PURE_EVENT_INPUTS = ("g", "status_base", "reason_base", "status", "reason", "ice_all_masked",
                      "ice_conc", "ice_conc_ok", "ice_conc0", "ice_conc0_ok", "lon_geo",
                      "lat_geo", "landfast_entries")
_PURE_EVENT_OUTPUTS = ("mask.end", "ice_end_n", "ice_end_kind", "mask.end_conc", "ice_end_conc",
                       "landfast_entries", "mask.first", "landfast_first_n",
                       "landfast_first_lon", "landfast_first_lat")
_PURE_EVENT_WHEN = (("ice_end_n", "mask.end"), ("ice_end_kind", "mask.end"),
                    ("ice_end_conc", "mask.end_conc"), ("landfast_first_n", "mask.first"),
                    ("landfast_first_lon", "mask.first"), ("landfast_first_lat", "mask.first"))
_PURE_SAMPLE_INPUTS = ("release_g", "dt", "status0", "reason0", "ice_outside", "ice_time_in",
                       "ice_conc_min")
_PURE_SAMPLE_OUTPUTS = ("ice_time_in", "ice_conc_min", "mask.conc_release", "ice_conc_release")
_PURE_SAMPLE_WHEN = (("ice_conc_release", "mask.conc_release"),)
_PURE_THICK_INPUTS = ("ice_thick", "ice_thick_ok", "ice_thick0", "ice_thick0_ok",
                      "ice_thick_max")
_PURE_THICK_OUTPUTS = ("ice_thick_max", "mask.thick_release", "ice_thick_release",
                       "mask.thick_end", "ice_thick_end")
_PURE_THICK_WHEN = (("ice_thick_release", "mask.thick_release"),
                    ("ice_thick_end", "mask.thick_end"))


# ---------------------------------------------------------------------------
# The configuration
# ---------------------------------------------------------------------------

#: the keys of mode: pure, in the order of canonical_config
KEYS = ("mode", "conc_var", "conc_floor", "conc_min", "min_ice_free_steps", "landfast",
        "u_fast", "A_fast", "n_fast", "release_steps", "landfast_gate", "depth_max",
        "year_class")
#: the keys that act only with landfast: true
LANDFAST_KEYS = ("u_fast", "A_fast", "n_fast", "release_steps", "landfast_gate", "depth_max")
#: a key of mode: pure in canonical_config only when set: the units of conc_var where no record
#: holds ice
PURE_UNITS_KEY = "conc_units"
CONC_UNITS = ("1", "%")
#: the diagnostics keys of mode: pure (in canonical_config with diagnostics: true only)
PURE_DIAGNOSTIC_KEYS = ("diagnostics", "thickness_var", "volume_var")
#: the keys of mode: two_state, in the order of canonical_config
TWO_STATE_KEYS = ("mode", "stream", "conc_floor", "A_in", "A_out", "n_in", "N_out",
                  "N_res_water", "N_res_ice", "z_entrain", "H_entrain", "z_release",
                  "initial_state", "backward") + ("landfast",) + LANDFAST_KEYS + (
                  "diagnostics", "thickness_source", "counts")
MODES = ("pure", "two_state")
INITIAL_STATES = ("water", "ice")
BACKWARD = ("refuse", "symmetric")
#: the stream roles thickness_source may name
THICKNESS_ROLES = ("thickness", "volume")
#: records of the ice stream further apart draw a warning, s
WARN_ICE_INTERVAL_S = 86400.0
GATES = ("coastal_element", "depth", "none")
#: the proposed and initial pair of a particle frozen in
_ICE_PAIR = (int(ParticleStatus.SURFACED), int(StatusReason.FROZEN_IN))
_GATE_CODES = {"none": 0.0, "coastal_element": 1.0, "depth": 2.0}
DEFAULTS: Mapping[str, Any] = {
    "mode": "pure", "conc_floor": 0.01, "conc_min": 0.15, "min_ice_free_steps": 1,
    "landfast": False, "u_fast": 0.01, "A_fast": 0.85, "n_fast": None, "release_steps": 1,
    "landfast_gate": "coastal_element", "depth_max": 25.0, "year_class": False,
}
TWO_STATE_DEFAULTS: Mapping[str, Any] = {
    "mode": "two_state", "conc_floor": 0.01, "A_in": 0.40, "A_out": 0.15, "n_in": 1, "N_out": 1,
    "N_res_water": 1, "N_res_ice": 1, "z_entrain": None, "H_entrain": None, "z_release": 0.0,
    "initial_state": "water", "backward": "refuse", "landfast": False, "u_fast": 0.01,
    "A_fast": 0.85, "n_fast": None, "release_steps": 1, "landfast_gate": "coastal_element",
    "depth_max": 25.0, "diagnostics": False, "thickness_source": None, "counts": False,
}
#: the settings of pure mode without diagnostics that canonical_config leaves out
_PURE_OFF: Mapping[str, Any] = {"diagnostics": False, "thickness_var": None, "volume_var": None}
#: the span of the landfast streak when n_fast is null: 7 days
FAST_SPAN_S = 7.0 * 86400.0

_END_COMMENT = ("step-boundary index on the run's global step grid; the time is that of record "
                "boundary n (same convention as end_record end_n)")
_NO_SAMPLE_COMMENT = "-1: no sample in ice"


def _is_bool(value) -> bool:
    return isinstance(value, (bool, np.bool_))


def _number(key: str, value, valid: str) -> float:
    """A finite real number (a bool refused) as a float."""
    if _is_bool(value) or not isinstance(value, numbers.Real):
        raise ValueError(f"{key}: {value!r}; valid: {valid}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{key}: {value!r}; valid: {valid}")
    return value


def _count(key: str, value) -> int:
    """An integer >= 1 (a bool refused)."""
    if _is_bool(value) or not isinstance(value, numbers.Integral) or int(value) < 1:
        raise ValueError(f"{key}: {value!r}; valid: an integer >= 1")
    return int(value)


def _flag(key: str, value) -> bool:
    if not _is_bool(value):
        raise ValueError(f"{key}: {value!r}; valid: true or false")
    return bool(value)


def _choice(key: str, value, valid: Tuple[str, ...], note: str = "") -> str:
    """One of the texts ``valid``."""
    if not isinstance(value, str) or value not in valid:
        raise ValueError(f"{key}: {value!r}; valid: {', '.join(valid)}{note}")
    return value


def _refuse_unknown(raw: Mapping[str, Any], valid: Tuple[str, ...]) -> None:
    unknown = sorted(str(k) for k in raw if k not in valid)
    if unknown:
        raise ValueError(f"unknown key{'s' if len(unknown) > 1 else ''} "
                         f"{', '.join(unknown)}; valid: {', '.join(valid)}")


def _parse_landfast(raw: Mapping[str, Any], out: Dict[str, Any], low_key: str) -> None:
    """The LANDFAST keys of ``raw`` into ``out`` (the numbers are read already): without
    ``landfast`` they are refused, and their bounds (the defaults' too) apply only with
    ``landfast``, so the threshold ``low_key`` may exceed the default ``A_fast``."""
    low = out[low_key]
    if not out["landfast"]:
        given = [k for k in LANDFAST_KEYS if k in raw]
        if given:
            raise ValueError(f"{given[0]}: has no effect without landfast: true; valid: "
                             "landfast: true, or leave the key out")
    if "depth_max" in raw and out["landfast_gate"] != "depth":
        raise ValueError(f"depth_max: has no effect without landfast_gate: depth (the gate "
                         f"is {out['landfast_gate']}); valid: landfast_gate: depth, or "
                         "leave the key out")
    if out["landfast"]:
        bounded = ("u_fast", "depth_max") if out["landfast_gate"] == "depth" else ("u_fast",)
        for key in bounded:
            if not out[key] > 0.0:
                raise ValueError(f"{key}: {out[key]!r}; valid: a finite number > 0")
        if not low <= out["A_fast"] < 1.0:
            raise ValueError(f"A_fast: {out['A_fast']!r} with {low_key} {low!r}; valid: "
                             f"{low_key} <= A_fast < 1")


def _parse_pure(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """The settings of ``mode: pure``; the diagnostics keys only with ``diagnostics: true``."""
    given = [k for k in TWO_STATE_KEYS
             if k in raw and k not in KEYS and k not in PURE_DIAGNOSTIC_KEYS]
    if given:
        raise ValueError(f"{given[0]} belongs to mode: two_state; valid: mode: two_state, or "
                         "leave the key out")
    _refuse_unknown(raw, KEYS + (PURE_UNITS_KEY,) + PURE_DIAGNOSTIC_KEYS)
    out: Dict[str, Any] = dict(DEFAULTS)
    if "conc_var" not in raw:
        raise ValueError("conc_var is required: name the concentration variable (e.g. "
                         "a_ice, avg_siconc)")
    conc_var = raw["conc_var"]
    if not isinstance(conc_var, str) or not conc_var.strip():
        raise ValueError(f"conc_var: {conc_var!r}; valid: the name of the concentration "
                         "variable (e.g. a_ice, avg_siconc)")
    out["conc_var"] = conc_var
    units = raw.get(PURE_UNITS_KEY)
    if units is not None:
        out[PURE_UNITS_KEY] = str(units)
        if _is_bool(units) or str(units) not in CONC_UNITS:
            raise ValueError(f'conc_units: {units!r}; valid: "1" (a fraction) or "%"')
    for key in ("conc_floor", "conc_min", "u_fast", "A_fast", "depth_max"):
        if key in raw:
            out[key] = _number(key, raw[key], "a finite number")
    for key in ("min_ice_free_steps", "release_steps"):
        if key in raw:
            out[key] = _count(key, raw[key])
    if "n_fast" in raw and raw["n_fast"] is not None:
        out["n_fast"] = _count("n_fast", raw["n_fast"])
    for key in ("landfast", "year_class"):
        if key in raw:
            out[key] = _flag(key, raw[key])
    if "landfast_gate" in raw:
        gate = raw["landfast_gate"]
        if not isinstance(gate, str) or gate not in GATES:
            raise ValueError(f"landfast_gate: {gate!r}; valid: {', '.join(GATES)}")
        out["landfast_gate"] = gate
    floor, cmin = out["conc_floor"], out["conc_min"]
    if not 0.0 < floor <= cmin:
        raise ValueError(f"conc_floor: {floor!r} with conc_min {cmin!r}; valid: 0 < "
                         "conc_floor <= conc_min (the default 0.01 is the ice threshold of "
                         "the FESIM sea-ice model)")
    if not cmin < 1.0:
        raise ValueError(f"conc_min: {cmin!r} with conc_floor {floor!r}; valid: conc_floor "
                         "<= conc_min < 1")
    _parse_landfast(raw, out, "conc_min")
    diagnostics = _flag("diagnostics", raw["diagnostics"]) if "diagnostics" in raw else False
    thick: Dict[str, Any] = {"thickness_var": None, "volume_var": None}
    for key in thick:
        if raw.get(key) is None:
            continue
        if not diagnostics:
            raise ValueError(f"{key} has no effect without diagnostics: true")
        if not isinstance(raw[key], str) or not raw[key].strip():
            raise ValueError(f"{key}: {raw[key]!r}; valid: the name of a variable of the "
                             "primary dataset, or null")
        thick[key] = raw[key]
    if thick["thickness_var"] is not None and thick["volume_var"] is not None:
        raise ValueError("thickness_var and volume_var are both given; valid: at most one (a "
                         "thickness in m, or a volume per area in m)")
    out.update(thick, diagnostics=diagnostics)
    return {k: out[k] for k in KEYS + ((PURE_UNITS_KEY,) if units is not None else ())
            + (PURE_DIAGNOSTIC_KEYS if diagnostics else ())}


def _parse_two_state(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """The settings of ``mode: two_state``."""
    given = [k for k in KEYS + (PURE_UNITS_KEY,) + PURE_DIAGNOSTIC_KEYS
             if k in raw and k not in TWO_STATE_KEYS]
    if given:
        raise ValueError(f"{given[0]} belongs to mode: pure; in mode: two_state the stream's "
                         "roles name the variables")
    _refuse_unknown(raw, TWO_STATE_KEYS)
    out: Dict[str, Any] = dict(TWO_STATE_DEFAULTS)
    stream = raw.get("stream")
    if stream is None:
        raise ValueError("stream is required in mode: two_state; valid: the name of a "
                         "data.aux_streams entry with the roles u, v and conc")
    if not isinstance(stream, str) or not stream.strip():
        raise ValueError(f"stream: {stream!r}; valid: the name of a data.aux_streams entry with "
                         "the roles u, v and conc")
    out["stream"] = stream
    for key in ("conc_floor", "A_in", "A_out", "z_release", "u_fast", "A_fast", "depth_max"):
        if key in raw:
            out[key] = _number(key, raw[key], "a finite number")
    for key in ("z_entrain", "H_entrain"):
        if raw.get(key) is not None:
            out[key] = _number(key, raw[key], "a finite number (metres), or null")
    for key in ("n_in", "N_out", "N_res_water", "N_res_ice", "release_steps"):
        if key in raw:
            out[key] = _count(key, raw[key])
    if raw.get("n_fast") is not None:
        out["n_fast"] = _count("n_fast", raw["n_fast"])
    for key in ("landfast", "diagnostics", "counts"):
        if key in raw:
            out[key] = _flag(key, raw[key])
    for key, valid, note in (
            ("landfast_gate", GATES, ""), ("initial_state", INITIAL_STATES, ""),
            ("backward", BACKWARD, " (a frozen state is an ocean-only or pure-ice run)")):
        if key in raw:
            out[key] = _choice(key, raw[key], valid, note)
    if raw.get("thickness_source") is not None:
        out["thickness_source"] = _choice("thickness_source", raw["thickness_source"],
                                          THICKNESS_ROLES)
        if not out["diagnostics"]:
            raise ValueError("thickness_source has no effect without diagnostics: true")
    floor, a_in, a_out = out["conc_floor"], out["A_in"], out["A_out"]
    if not floor > 0.0:
        raise ValueError(f"conc_floor: {floor!r}; valid: 0 < conc_floor <= A_out")
    if floor > a_out:
        raise ValueError(f"conc_floor {floor!r} is above A_out {a_out!r}; valid: 0 < conc_floor "
                         "<= A_out")
    if a_in < a_out:
        raise ValueError(f"A_in {a_in!r} is below A_out {a_out!r}; valid: conc_floor <= A_out <= "
                         "A_in < 1")
    if not a_in < 1.0:
        raise ValueError(f"A_in: {a_in!r}; valid: conc_floor <= A_out <= A_in < 1")
    z_entrain, h_entrain = out["z_entrain"], out["H_entrain"]
    if z_entrain is not None and z_entrain < 0.0:
        raise ValueError(f"z_entrain: {z_entrain!r}; valid: a finite number >= 0 (metres, "
                         "positive down), or null (the top layer)")
    if h_entrain is not None and not h_entrain > 0.0:
        raise ValueError(f"H_entrain: {h_entrain!r}; valid: a finite number > 0 (metres), or "
                         "null (no gate)")
    if out["z_release"] < 0.0:
        raise ValueError(f"z_release: {out['z_release']!r}; valid: 0 <= z_release <= z_entrain "
                         "(metres, positive down)")
    if z_entrain is not None:
        _check_release_depth(out["z_release"], z_entrain)
    _parse_landfast(raw, out, "A_out")
    if a_in == a_out:
        warnings.warn(f"modules.sea_ice: A_in equals A_out ({a_in:g}): entry and release share "
                      "one threshold, so particles near it may switch at every step; set A_in "
                      "above A_out for a hysteresis band", UserWarning, stacklevel=3)
    return {k: out[k] for k in TWO_STATE_KEYS}


def _check_release_depth(z_release: float, z_entrain: float, whence: str = "") -> None:
    if z_release > z_entrain:
        raise ValueError(f"z_release {z_release!r} is deeper than z_entrain {z_entrain!r}"
                         f"{whence}; valid: 0 <= z_release <= z_entrain (metres, positive down)")


def _feature(on: bool) -> Dict[str, Any]:
    """The scope of a summary of a feature: written with it, else only kept."""
    return {"scope": "trajectory", "to_write": True} if on else {"to_write": False}


def _has_depths(context) -> bool:
    """The mesh has a bed depth above 0 somewhere."""
    depth = np.asarray(context.depth, dtype=np.float64)
    return bool(depth.size and np.any(depth > 0.0))


def _decimals(value: float, n: int) -> str:
    """``value`` with up to six digits and at least ``n`` decimals."""
    text = f"{float(value):.6g}"
    if "e" in text:
        return text
    whole, _point, part = text.partition(".")
    return f"{whole}.{part:0<{n}}"


# ---------------------------------------------------------------------------
# The module
# ---------------------------------------------------------------------------

class SeaIce:
    """Particles drifting with the sea ice, in one of two modes (the module docstring has the
    settings): ``pure``, the whole run on the concentration-masked ice velocity, with the ice
    end, LANDFAST and the year class; ``two_state``, an ocean run whose particles freeze into
    the ice, move with it and are released again.  Both with the sampled diagnostics of
    ``diagnostics: true``.

    ``two_d`` (two-state mode) is the dimension of the run, set by :meth:`for_run`; None
    before it.  ``z_release_given``: the configuration names ``z_release``."""
    name = "sea_ice"
    version = "3"
    module_id = MODULE_ID

    def __init__(self, settings: Mapping[str, Any], *, two_d: Optional[bool] = None,
                 z_release_given: bool = False) -> None:
        #: every key of the mode with its value (defaults filled, ``n_fast`` as given); in pure
        #: mode the diagnostics keys only with ``diagnostics: true``
        self.settings: Dict[str, Any] = dict(settings)
        self._two_d = two_d
        self._z_release_given = bool(z_release_given)

    def __getattr__(self, key: str):
        settings = self.__dict__.get("settings")
        if settings is not None:
            if key in settings:
                return settings[key]
            if key in _PURE_OFF and settings["mode"] == "pure":
                return _PURE_OFF[key]
        raise AttributeError(key)

    @property
    def _pure(self) -> bool:
        return self.settings["mode"] == "pure"

    def _thickness(self) -> Optional[Tuple[str, bool]]:
        """``(variable or stream role, it is a volume per area)`` of the thickness source; None
        without one."""
        if self._pure:
            if self.volume_var is not None:
                return self.volume_var, True
            return None if self.thickness_var is None else (self.thickness_var, False)
        source = self.thickness_source
        return None if source is None else (source, source == "volume")

    def _shaped(self) -> bool:
        """Two-state mode: the run is 2-D."""
        if self._two_d is None:
            raise RuntimeError("modules.sea_ice: the kernels of mode: two_state depend on the "
                               "run's dimension; call for_run first")
        return self._two_d

    # --- the configuration ---------------------------------------------------------------------

    @classmethod
    def parse_config(cls, raw: Mapping[str, Any]) -> "SeaIce":
        """The configured module; refuses (ValueError) naming the key and the valid values."""
        mode = _choice("mode", raw.get("mode", "pure"), MODES)
        if mode == "pure":
            return cls(_parse_pure(raw))
        # the default z_release and a given 0 are one configuration, but a 2-D run refuses the key
        return cls(_parse_two_state(raw), z_release_given="z_release" in raw)

    def canonical_config(self) -> Dict[str, Any]:
        """Every key of the mode with its value (defaults filled, ``n_fast`` as given: null or a
        count; the diagnostics keys of pure mode only with ``diagnostics: true``)."""
        return dict(self.settings)

    def for_run(self, shape) -> "SeaIce":
        """Pure mode: the module itself.  Two-state mode: a copy for the run's dimension; a 2-D
        run refuses the depth keys and a tracked level other than the surface."""
        if self._pure:
            return self
        two_d = shape.vertical == "2d"
        if two_d:
            if self.z_entrain is not None:
                raise ValueError("z_entrain is a depth and this run is 2-D; valid: leave it out "
                                 "(every particle is in the entrainment window)")
            if self._z_release_given:
                raise ValueError("z_release is a depth and this run is 2-D; valid: leave it out")
            if shape.sigma_layer not in (None, 0) or shape.sigma_mean:
                raise ValueError("mode: two_state follows ice at the sea surface, and this 2-D "
                                 "run tracks another level; valid: mode.sigma_layer null or 0 "
                                 "and no depth mean")
        return type(self)(self.settings, two_d=two_d, z_release_given=self._z_release_given)

    # --- the declaration -----------------------------------------------------------------------

    def properties(self):
        """Every property of the mode; the summaries of a feature that is off are kept, not
        written (one kernel serves both settings), but those of ``counts`` and ``diagnostics``
        exist only with the key."""
        if self._pure:
            return self._pure_properties() + self._diagnostic_properties()
        return self._two_state_properties() + self._diagnostic_properties()

    def _landfast_properties(self) -> Tuple[PropertySpec, ...]:
        lf = _feature(self.landfast)
        return (
            PropertySpec("landfast_streak", "int32", initial=0, to_write=False,
                         long_name="consecutive steps in slow, packed ice inside the gate"),
            PropertySpec("release_streak", "int32", initial=0, to_write=False,
                         long_name="consecutive steps with the ice moving at the anchor"),
            PropertySpec("landfast_entries", "int32", initial=0,
                         long_name="number of LANDFAST entries", **lf),
            PropertySpec("landfast_first_n", "int32", initial=-1,
                         long_name="step boundary of the first LANDFAST entry (-1: none)",
                         comment=_END_COMMENT if self.landfast else None, **lf),
            PropertySpec("landfast_first_lon", "float64", initial=math.nan, units="degrees_east",
                         long_name="longitude of the first LANDFAST entry", **lf),
            PropertySpec("landfast_first_lat", "float64", initial=math.nan,
                         units="degrees_north",
                         long_name="latitude of the first LANDFAST entry", **lf),
        )

    def _pure_properties(self) -> Tuple[PropertySpec, ...]:
        return (
            PropertySpec("ice_free_streak", "int32", initial=0, to_write=False,
                         long_name="consecutive step ends with the concentration below conc_min"),
            PropertySpec("ice_end_n", "int32", initial=-1, scope="trajectory",
                         long_name="step boundary of the ice end (-1: none)",
                         comment=_END_COMMENT),
            PropertySpec("ice_end_conc", "float64", initial=math.nan, scope="trajectory",
                         units="1",
                         long_name="sea-ice concentration at the particle at the ice end"),
            PropertySpec("ice_end_kind", "uint8", initial=0, scope="trajectory",
                         long_name="kind of the ice end",
                         flags=((0, "none"), (1, "threshold"), (2, "all_masked"))),
        ) + self._landfast_properties() + (
            PropertySpec("year_class", "int8", initial=0,
                         long_name="summer minima survived (0: first-year ice at release)",
                         **_feature(self.year_class)),
        )

    def _two_state_properties(self) -> Tuple[PropertySpec, ...]:
        out = (
            PropertySpec("ice_res_steps", "int32", initial=0, to_write=False,
                         long_name="steps in the current state (water or ice)"),
            PropertySpec("ice_entry_streak", "int32", initial=0, to_write=False,
                         long_name="consecutive step ends that meet the entry test"),
            PropertySpec("ice_free_streak", "int32", initial=0, to_write=False,
                         long_name="consecutive step ends with the concentration below A_out"),
        ) + self._landfast_properties()
        for key, word, what in (("entry", "entry into", "enters the ice"),
                                ("exit", "exit from", "leaves the ice for the water")):
            out += (
                PropertySpec(f"ice_{key}_n", "int32", initial=-1, scope="trajectory",
                             long_name=f"step boundary of the last {word} the ice (-1: none)",
                             comment=_END_COMMENT),
                PropertySpec(f"ice_{key}_lon", "float64", initial=math.nan, scope="trajectory",
                             units="degrees_east",
                             long_name=f"longitude where the particle last {what}"),
                PropertySpec(f"ice_{key}_lat", "float64", initial=math.nan, scope="trajectory",
                             units="degrees_north",
                             long_name=f"latitude where the particle last {what}"))
        out += (PropertySpec("ice_forced", "uint8", initial=0, to_write=False, restart=False,
                             long_name="a release without ice to ride was proposed in this step"),)
        if self.counts:
            out += (PropertySpec("ice_deferred", "uint8", initial=0, to_write=False,
                                 restart=False, long_name="a switch waited for the residence "
                                 "time in this step (1: entry, 2: release)"),)
            out += tuple(PropertySpec(name, "int32", initial=0, scope="trajectory",
                                      long_name=text) for name, text in (
                ("ice_entries", "number of switches from water to ice"),
                ("ice_releases", "number of switches from ice to water"),
                ("ice_forced_releases", "number of releases without ice to ride"),
                ("ice_deferred_entries", "steps an entry waited for the residence time"),
                ("ice_deferred_releases", "steps a release waited for the residence time"),
                ("landfast_exits", "number of LANDFAST exits"),
                ("water_to_other", "number of changes from water to a state that is neither "
                                   "water nor ice"),
                ("ice_to_other", "number of changes from ice to a state that is neither water "
                                 "nor ice"),
                ("other_to_water", "number of returns to the water from a state that is neither "
                                   "water nor ice")))
        return out

    def _diagnostic_properties(self) -> Tuple[PropertySpec, ...]:
        if not self.diagnostics:
            return ()
        thick = self._thickness() is not None

        def summary(name, initial, text, units, comment=None):
            return PropertySpec(name, "float64", initial=initial, scope="trajectory",
                                units=units, long_name=text, comment=comment)
        out = (summary("ice_time_in", 0.0, "time in ice", "s"),
               summary("ice_conc_min", -1.0, "smallest sea-ice concentration at the particle in "
                       "ice", "1", _NO_SAMPLE_COMMENT))
        if self._pure:
            out += (summary("ice_conc_release", math.nan, "sea-ice concentration at the release "
                            "point and time", "1"),)
        if thick:
            out += (summary("ice_thick_max", -1.0, "largest sea-ice thickness at the particle in "
                            "ice", "m", _NO_SAMPLE_COMMENT),)
            if self._pure:
                out += (summary("ice_thick_release", math.nan, "sea-ice thickness at the release "
                                "point and time", "m"),
                        summary("ice_thick_end", math.nan, "sea-ice thickness at the particle at "
                                "the ice end", "m"))
        return out

    def required_fields(self):
        """The ice velocity interpolated with the concentration mask, from the primary field
        (pure) or the ice stream (two-state); with a thickness source also its sample."""
        floor = {"floor": float(self.conc_floor)}
        if self._pure:
            stream = "primary"
            out = (FieldRequirement(stream, self.conc_var, "active_stage",
                                    evaluator="masked_uv", params=floor),)
        else:
            stream = self.stream
            out = (FieldRequirement(stream, "conc", "active_stage", evaluator="masked_uv",
                                    params=floor, warn_interval_s=WARN_ICE_INTERVAL_S),)
        thick = self._thickness()
        if thick is not None:
            out += (FieldRequirement(stream, thick[0], "passive_step", evaluator="conc_at",
                                     params={"volume": 1.0 if thick[1] else 0.0}),)
        return out

    def resources(self) -> Resources:
        if self._pure:
            return Resources(writes=("status.proposal",))
        writes = ("velocity.lock", "diffusion.kh_scale", "status.proposal")
        return Resources(writes=writes + (("status.initial",) if self._starts_in_ice() else ()))

    def _starts_in_ice(self) -> bool:
        return not self._pure and self.initial_state == "ice"

    def backward_policy(self) -> BackwardPolicy:
        """ALLOW: the ice end means formation backward, and LANDFAST is symmetric in time.
        Two-state switching is refused by :meth:`preflight` unless ``backward: symmetric``."""
        return BackwardPolicy.ALLOW

    def rng_streams(self) -> Dict[str, int]:
        return {}

    def capability_name(self) -> str:
        """The name the capability matrix matches: ``sea_ice/pure`` or ``sea_ice/two_state``."""
        return f"sea_ice/{self.settings['mode']}"

    def kernels(self):
        if self._pure:
            return self._pure_kernels()
        return self._two_state_kernels()

    def _pure_kernels(self) -> Tuple[KernelSpec, ...]:
        """:func:`sea_ice_post` and the ``post_resolve`` booking, with ``diagnostics`` also the
        samples of the step."""
        thick = self._thickness() is not None
        inputs, outputs, when = _PURE_EVENT_INPUTS, _PURE_EVENT_OUTPUTS, _PURE_EVENT_WHEN
        if self.diagnostics:
            inputs += _PURE_SAMPLE_INPUTS + (_PURE_THICK_INPUTS if thick else ())
            outputs += _PURE_SAMPLE_OUTPUTS + (_PURE_THICK_OUTPUTS if thick else ())
            when += _PURE_SAMPLE_WHEN + (_PURE_THICK_WHEN if thick else ())
        return (KernelSpec("post_step", sea_ice_post, _POST_INPUTS, _POST_OUTPUTS,
                           needs_geo_pos=True),
                KernelSpec("post_resolve", _PURE_BOOK[(bool(self.diagnostics), thick)], inputs,
                           outputs, needs_geo_pos=True, write_when=when))

    def _two_state_kernels(self) -> Tuple[KernelSpec, ...]:
        """The lock, the ``post_step`` rules for the run's dimension, the ``post_resolve``
        booking and, with ``initial_state: ice``, the initial state; each function has exactly
        the outputs its options need."""
        two_d, counts = self._shaped(), bool(self.counts)
        thick = self._thickness() is not None
        inputs = ("status0", "reason0", "status", "reason")
        outputs = ("status", "reason")
        if not two_d:
            inputs += ("z", "z_top", "z_bot")
            outputs += ("z",)
        inputs += _RULE_INPUTS + _RULE_CONSTANTS
        outputs += _RULE_OUTPUTS + (("ice_deferred",) if counts else ())
        if not two_d:
            inputs += ("const.z_entrain", "const.z_release")
        book_in, book_out = _BOOK_INPUTS, _BOOK_OUTPUTS
        if counts:
            book_in += ("ice_forced", "ice_deferred") + _COUNTS
            book_out += _COUNT_OUTPUTS
        if self.diagnostics:
            book_in += _SAMPLE_INPUTS + (_THICK_INPUTS if thick else ())
            book_out += _SAMPLE_OUTPUTS + (("ice_thick_max",) if thick else ())
        book_in += ("const.init_ice",)
        out = (KernelSpec("velocity_lock", sea_ice_lock, ("status", "reason"),
                          ("alpha", "kh_scale"), vel_lock_kind="state"),
               KernelSpec("post_step", _TWO_STATE_POST[(two_d, counts)], inputs, outputs),
               KernelSpec("post_resolve",
                          _TWO_STATE_BOOK[(counts, bool(self.diagnostics), thick)], book_in,
                          book_out, needs_geo_pos=True, write_when=_BOOK_WHEN))
        if self._starts_in_ice():
            out += (KernelSpec("init_particles", sea_ice_init_state, ("g",),
                               ("status", "reason")),)
        return out

    def initial_pairs(self):
        """``(SURFACED, FROZEN_IN)`` with ``initial_state: ice``, else none."""
        return (_ICE_PAIR,) if self._starts_in_ice() else ()

    def proposals(self):
        """Pure mode: ``(RETIRED, ICE_ABSENT)``; with ``landfast`` also ``(BEACHED, LANDFAST)``
        and ``(ALIVE, NONE)``.  Two-state mode: ``(SURFACED, FROZEN_IN)`` and ``(ALIVE,
        NONE)``; with ``landfast`` also ``(BEACHED, LANDFAST)``."""
        if not self._pure:
            pairs = (_ICE_PAIR, (int(ParticleStatus.ALIVE), int(StatusReason.NONE)))
            if self.landfast:
                pairs += ((int(ParticleStatus.BEACHED), int(StatusReason.LANDFAST)),)
            return pairs
        out: Tuple[Tuple[int, int], ...] = ((int(ParticleStatus.RETIRED),
                                             int(StatusReason.ICE_ABSENT)),)
        if self.landfast:
            out += ((int(ParticleStatus.BEACHED), int(StatusReason.LANDFAST)),
                    (int(ParticleStatus.ALIVE), int(StatusReason.NONE)))
        return out

    def backward_proposals(self):
        """Every proposal: the rules hold in both directions of time."""
        return self.proposals()

    # --- before the run --------------------------------------------------------------------------

    def n_fast_steps(self, dt: float) -> int:
        """``n_fast``, or ``ceil(7 d / |dt|)`` when it is null."""
        if self.n_fast is not None:
            return int(self.n_fast)
        return max(1, int(math.ceil(FAST_SPAN_S / abs(float(dt)))))

    def preflight(self, context) -> Preflight:
        """The run constants of the kernels; refuses the depth gate on a mesh without
        bathymetry.  Pure mode: the calendar inputs are checked by the core (every such run
        needs a time axis with a calendar epoch).  Two-state mode: see
        :meth:`_two_state_preflight`."""
        if not self._pure:
            return self._two_state_preflight(context)
        self._check_landfast_depth(context)
        constants = {"conc_min": float(self.conc_min), "n_free": float(self.min_ice_free_steps)}
        constants.update(self._landfast_constants(context))
        constants["yc_on"] = 1.0 if self.year_class else 0.0
        return Preflight(constants=constants)

    def _check_landfast_depth(self, context) -> None:
        if self.landfast and self.landfast_gate == "depth" and not _has_depths(context):
            raise ValueError("landfast_gate: depth needs the bed depth of the mesh, and "
                             "every mesh depth is <= 0 (no bathymetry); valid: "
                             "landfast_gate: coastal_element or none, or a mesh with "
                             "bathymetry")

    def _landfast_constants(self, context) -> Dict[str, float]:
        return {
            "landfast": 1.0 if self.landfast else 0.0,
            "u_fast": float(self.u_fast),
            "a_fast": float(self.A_fast),
            "n_fast": float(self.n_fast_steps(context.dt)),
            "n_release": float(self.release_steps),
            "gate": _GATE_CODES[self.landfast_gate],
            "depth_max": float(self.depth_max),
        }

    def _two_state_preflight(self, context) -> Preflight:
        """The run constants and the ``kelp info`` lines of two-state mode.  In 3-D
        ``z_entrain`` resolves to the bottom of the top layer; refused: a level table that does
        not start at 0, a release depth below ``z_entrain``, a depth gate on a mesh without
        bathymetry, and a backward run with ``backward: refuse``."""
        two_d = self._shaped()
        constants: Dict[str, float] = {}
        from_mesh = self.z_entrain is None
        if not two_d:
            levels = context.z_levels
            if context.z_top != 0.0:
                raise ValueError(f"a frozen-in particle sits at z = 0, and this mesh's top "
                                 f"interface is at {context.z_top:g} m; valid: a level table "
                                 "starting at 0")
            if from_mesh and levels is None:
                raise ValueError("z_entrain: null takes the top layer of the mesh, and here the layers "
                                 "follow the bottom: it is as thick as the water is deep, from cell to "
                                 "cell; valid: a depth in m, >= 0")
            z_entrain = float(levels[1] if from_mesh else self.z_entrain)
            _check_release_depth(self.z_release, z_entrain,
                                 " (z_entrain from the top layer)" if from_mesh else "")
            constants.update(z_entrain=z_entrain, z_release=float(self.z_release))
        if self.H_entrain is not None and not _has_depths(context):
            raise ValueError("H_entrain needs the bed depth and every mesh depth is <= 0 (the "
                             "mesh has no bathymetry); valid: a mesh with depths, or leave "
                             "H_entrain out")
        self._check_landfast_depth(context)
        backward = context.time_dir < 0
        if backward and self.backward == "refuse":
            raise ValueError("two-state switching is not time-reversible; valid: backward: "
                             "symmetric (the same thresholds applied in backward time), or a "
                             "forward run")
        constants.update({
            "a_in": float(self.A_in), "a_out": float(self.A_out),
            "n_in": float(self.n_in), "n_out": float(self.N_out),
            "n_res_water": float(self.N_res_water), "n_res_ice": float(self.N_res_ice),
            "h_gate": 0.0 if self.H_entrain is None else 1.0,
            "h_entrain": 0.0 if self.H_entrain is None else float(self.H_entrain),
            "init_ice": 1.0 if self._starts_in_ice() else 0.0,
        })
        constants.update(self._landfast_constants(context))
        return Preflight(constants=constants, notes=self._notes(context, constants, from_mesh),
                         metadata={"backward": int(backward)})

    def _notes(self, context, constants, from_mesh: bool) -> Tuple[str, ...]:
        """The six ``kelp info`` lines of two-state mode."""
        info = context.stream_fields.get((self.stream, "conc"))
        units = {"fraction": " as a fraction", "percent": " in percent"}.get(
            getattr(info, "ice_units", None), "")
        window = "every particle (2-D run)"
        release = ""
        if not self._two_d:
            window = (f"z <= {_decimals(constants['z_entrain'], 1)} m"
                      + (" (top layer)" if from_mesh else ""))
            release = f"; release at z = {_decimals(constants['z_release'], 1)} m"
        gate = ("no bed-depth gate" if self.H_entrain is None
                else f"bed depth <= {_decimals(self.H_entrain, 1)} m")
        if self.backward == "refuse":
            back = "refused (forward run)"
        else:
            back = f"symmetric ({'backward' if context.time_dir < 0 else 'forward'} run)"
        size = {p.name: np.dtype(p.dtype).itemsize for p in self.properties()}
        kept = sum(size[p.name] for p in self.properties() if p.restart)
        return (
            f"two-state ice: water <-> frozen in at A_in {_decimals(self.A_in, 2)} / A_out "
            f"{_decimals(self.A_out, 2)} (residence {self.N_res_water} / {self.N_res_ice} "
            f"steps, streaks {self.n_in} / {self.N_out})",
            f"ice velocity: stream '{self.stream}' (u, v masked where conc < "
            f"{_decimals(self.conc_floor, 2)}), concentration 'conc'{units}",
            f"entrainment window: {window}; {gate}{release}",
            "lock: frozen-in particles move with the ice; no horizontal diffusion in ice",
            f"initial state: {self.initial_state}; backward: {back}",
            f"per particle: {sum(size.values())} bytes (checkpoint {kept})")

    def leg_summary(self, arrays: Mapping[str, np.ndarray]) -> Optional[str]:
        """The sums of the switch counts for the run log; None without ``counts: true``."""
        if self._pure or not self.counts:
            return None
        return "sea_ice: " + ", ".join(
            f"{word} {int(np.sum(arrays[name], dtype=np.int64))}" for word, name in (
                ("entries", "ice_entries"), ("releases", "ice_releases"),
                ("forced", "ice_forced_releases"), ("deferred in", "ice_deferred_entries"),
                ("deferred out", "ice_deferred_releases")))

    def attributes(self, preflight, run) -> Dict[str, Any]:
        """The global attributes: the settings and, with ``landfast``, the resolved
        ``n_fast``; in two-state mode also the resolved ``z_entrain`` (3-D) and what an entry
        and an exit mean in the run's direction of time."""
        if not self._pure:
            return self._two_state_attributes(preflight)
        out: Dict[str, Any] = {
            "sea_ice_mode": str(self.mode),
            "sea_ice_conc_var": str(self.conc_var),
            "sea_ice_conc_floor": float(self.conc_floor),
            "sea_ice_conc_min": float(self.conc_min),
            "sea_ice_min_ice_free_steps": int(self.min_ice_free_steps),
            "sea_ice_landfast": int(bool(self.landfast)),
            "sea_ice_year_class": int(bool(self.year_class)),
        }
        out.update(self._landfast_attributes(preflight))
        if self.diagnostics:
            out["sea_ice_diagnostics"] = 1
            for key in ("thickness_var", "volume_var"):
                if self.settings[key] is not None:
                    out[f"sea_ice_{key}"] = str(self.settings[key])
        return out

    def _landfast_attributes(self, preflight) -> Dict[str, Any]:
        if not self.landfast:
            return {}
        out = {
            "sea_ice_u_fast": float(self.u_fast),
            "sea_ice_A_fast": float(self.A_fast),
            "sea_ice_n_fast": int(preflight.constants["n_fast"]),
            "sea_ice_release_steps": int(self.release_steps),
            "sea_ice_landfast_gate": str(self.landfast_gate),
        }
        if self.landfast_gate == "depth":
            out["sea_ice_depth_max"] = float(self.depth_max)
        return out

    def _two_state_attributes(self, preflight) -> Dict[str, Any]:
        out: Dict[str, Any] = {"sea_ice_mode": str(self.mode), "sea_ice_stream": str(self.stream)}
        for key in ("conc_floor", "A_in", "A_out"):
            out[f"sea_ice_{key}"] = float(self.settings[key])
        for key in ("n_in", "N_out", "N_res_water", "N_res_ice"):
            out[f"sea_ice_{key}"] = int(self.settings[key])
        if not self._shaped():
            out["sea_ice_z_entrain"] = float(preflight.constants["z_entrain"])
            out["sea_ice_z_release"] = float(self.z_release)
        if self.H_entrain is not None:
            out["sea_ice_H_entrain"] = float(self.H_entrain)
        out["sea_ice_initial_state"] = str(self.initial_state)
        out["sea_ice_backward"] = str(self.settings["backward"])
        out["sea_ice_landfast"] = int(bool(self.landfast))
        out.update(self._landfast_attributes(preflight))
        out["sea_ice_diagnostics"] = int(bool(self.diagnostics))
        if self.thickness_source is not None:
            out["sea_ice_thickness_source"] = str(self.thickness_source)
        out["sea_ice_counts"] = int(bool(self.counts))
        entry, leave = (("possible melt-out site", "formation") if preflight.metadata["backward"]
                        else ("freeze-in", "release"))
        out["sea_ice_entry_meaning"] = entry
        out["sea_ice_exit_meaning"] = leave
        return out
