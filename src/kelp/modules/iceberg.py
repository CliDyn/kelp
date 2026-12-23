"""Icebergs: bergs that drift with the current and the wind, melt, capsize and run aground.

A particle is one iceberg, or ``berg_scale`` equal ones.  It drifts at the sea surface (status
``SURFACED`` with the reason ``ICEBERG``, depth 0), rests while it is aground (``SETTLED``,
``GROUNDED``) and ends when it has melted (``RETIRED``, ``MELTED``).

Processes and their sources
===========================

- **Wind drift**: the closed solution of the balance of the Coriolis force, the water drag and the
  air drag (Wagner et al. 2017a, Eqs. 6-9), added to the current averaged over the draft.  A
  small berg moves with the wind at about 2 % of its speed; a large one moves with the current and
  slowly across the wind, to the right of it in the northern hemisphere and to the left in the
  southern one.  The article prints the two drag coefficients exchanged; 1.3 belongs to the air and
  0.9 to the water, as in the NEMO iceberg code.
- **Sea ice**: in dense, strong ice the berg moves with the ice.  Its share grows from 0 to 1
  between the concentrations 0.86 and 0.90 and between the ice strengths 7000 and 10 000 N/m;
  the strength is ``20 000 h exp(-20 (1 - A))`` with the ice volume per area ``h`` (Rackow et al.
  2017, and the FESOM2 iceberg code, which starts the second ramp at 7000 N/m, not at the 8000
  N/m of the article).
- **Melt at the base**: ``0.58 du^0.8 (T + 4) / L^0.2`` m/day with the speed ``du`` of the water
  past the berg and the length ``L`` (Bigg et al. 1997 as in the NEMO code), only where the water
  at the surface is above its freezing point.
- **Melt at the sides**: ``7.62e-3 T + 1.29e-3 T^2`` m/day, never below 0, averaged over the draft
  (Merino et al. 2016) or at the surface; or with the temperature above the freezing point
  in place of ``T`` (Rackow et al. 2017).
- **Erosion by waves** at the sides: ``(T + 2)/12`` times the sea state ``1.5 w^0.5 + 0.1 w`` of the
  wind ``w`` relative to the surface current (NEMO), or the form of England et al. (2020) with the
  wind alone; both times ``1 + cos(pi A^3)``, so that dense ice damps the waves.
- **Capsize**: a berg rolls over its long side, and its width and thickness change places, when
  the width falls below ``sqrt(6 r (1 - r))`` times the thickness, ``r`` the density of the berg
  over that of the water (Wagner et al. 2017b, Eq. 3).
- **Grounding**: a berg rests while its draft exceeds the depth of the bed plus the elevation of
  the sea surface; it goes on melting and floats again when it is thin enough (Rackow et al. 2017).

The melt of a step is taken from the thickness first, then from the sides by melt and by erosion
(the splitting of the NEMO code).  Masses are kept as whole multiples of a quantum, so that the
present mass and the three melted masses always add up exactly to the released mass.

References
==========

- Bigg, G. R. et al. (1997), Cold Reg. Sci. Technol. 26, 113-135.
- England, M. R., T. J. W. Wagner and I. Eisenman (2020), Sci. Adv. 6, eabd1273.
- Merino, N. et al. (2016), Ocean Modelling 104, 99-110.
- Rackow, T. et al. (2017), J. Geophys. Res. Oceans 122, 3170-3190.
- Wagner, T. J. W., R. W. Dell and I. Eisenman (2017a), J. Phys. Oceanogr. 47, 1605-1616.
- Wagner, T. J. W., A. A. Stern, R. W. Dell and I. Eisenman (2017b), Ocean Modelling 117, 88-96.

This module imports only :mod:`kelp.api`.
"""
from __future__ import annotations

from kelp.api import ops

__all__ = ["KERNEL_FUNCTIONS", "iceberg_book", "iceberg_drift", "iceberg_init_draft",
           "iceberg_init_longer", "iceberg_init_mass", "iceberg_init_quanta",
           "iceberg_init_shorter", "iceberg_init_status", "iceberg_init_value",
           "iceberg_init_volume", "iceberg_lock", "iceberg_lock_strong", "iceberg_step",
           "iceberg_step_2d"]

# Statuses in the kernels: 6 SURFACED, 7 SETTLED, 8 RETIRED; reasons: 6 MELTED, 10 GROUNDED,
# 12 ICEBERG (kelp.api.ParticleStatus, StatusReason).

PI = 3.141592653589793
DEG2RAD = PI / 180.0
OMEGA = 7.2921e-5           # rotation of the Earth, s-1
DAY = 86400.0               # s
F_MIN = 1e-7                # s-1: the least Coriolis parameter in the wind drift (the equator)
S_MIN = 1.0                 # m: the least size L W/(L + W) in the wind drift
A_ZONE = 0.86               # the ice concentration where the berg starts to follow the ice ...
A_SILL = 0.90               # ... and where it follows it fully
P_ZONE = 7000.0             # N m-1: the same for the strength of the ice
P_SILL = 10000.0
P_STAR = 20000.0            # N m-2: the ice strength per metre of ice ...
C_STAR = 20.0               # ... and its decay with the open water
T_ICE = -4.0                # degC: the temperature of the berg
A1 = 8.7e-6                 # England et al. (2020): the erosion per (wind speed)^0.5 ...
A2 = 5.8e-7                 # ... and per wind speed


# ---------------------------------------------------------------------------
# Release
# ---------------------------------------------------------------------------

def iceberg_init_status():
    """The initial state of a berg: ``SURFACED`` (6) with the reason ``ICEBERG`` (12)."""
    return (6, 12)


def iceberg_init_longer(a, b):
    """The length: the longer of the two horizontal sides, m."""
    return ops.maximum(a, b)


def iceberg_init_shorter(a, b):
    """The width: the shorter of the two horizontal sides, m."""
    return ops.minimum(a, b)


def iceberg_init_value(x):
    """A property that starts at the value given (the thickness, the number of bergs)."""
    return x


def iceberg_init_draft(berg_thickness, ratio):
    """The draft, m; ``ratio`` is the density of the berg over that of the water."""
    return ratio * berg_thickness


def iceberg_init_volume(berg_length, berg_width, berg_thickness):
    """The volume of one berg, m3."""
    return berg_length * berg_width * berg_thickness


def iceberg_init_quanta(berg_v0, berg_scale, rho, q):
    """The released mass of all ``berg_scale`` bergs in quanta of ``q`` kg, a whole number."""
    return ops.rint(berg_scale * rho * berg_v0 / q)


def iceberg_init_mass(berg_q0, q):
    """The released mass, kg."""
    return berg_q0 * q


# ---------------------------------------------------------------------------
# Drift
# ---------------------------------------------------------------------------

def _wagner_ab(lam):
    """The shares ``(a, b)`` of the wind drift across and along the wind: ``-alpha`` and ``beta``
    of Wagner et al. (2017a, Eq. 8), written without their cancelling differences.  One form
    below ``lam = 1`` and one above, each on a limited argument, so neither can overflow."""
    lo = ops.minimum(lam, 1.0)
    lo2 = lo * lo
    lo4 = lo2 * lo2
    s = ops.sqrt(1.0 + 4.0 * lo4)
    a_lo = 2.0 * lo / (1.0 + s)
    b_lo = lo * lo2 * ops.sqrt(2.0 / ((1.0 + lo4) * s + 1.0 + 3.0 * lo4))
    u = 1.0 / ops.maximum(lam, 1.0)
    u2 = u * u
    u4 = u2 * u2
    t = ops.sqrt(u4 + 4.0)
    a_hi = 2.0 * u / (u2 + t)
    b_hi = ops.sqrt(2.0 / ((u4 + 1.0) * t + u4 * u2 + 3.0 * u2))
    return ops.select(lam > 1.0, a_hi, a_lo), ops.select(lam > 1.0, b_hi, b_lo)


def iceberg_drift(status, time_dir, lat_geo, u_anom, v_anom, u_anom_ok, v_anom_ok, u10, v10,
                  u10_ok, v10_ok, berg_length, berg_width, gamma, c_water):
    """``(du, dv)``, the velocity of a drifting berg relative to the top layer of the ocean: the
    current averaged over the draft minus that of the top layer (``u_anom``, ``v_anom``) plus
    the wind drift of Wagner et al. (2017a, Eqs. 6-9).  A missing wind gives no wind drift, a
    missing column the velocity of the top layer; any status but ``SURFACED`` gives +0.0."""
    column_ok = (u_anom_ok != 0) & (v_anom_ok != 0)
    wind_ok = (u10_ok != 0) & (v10_ok != 0)
    ua = ops.select(wind_ok, u10, 0.0)
    va = ops.select(wind_ok, v10, 0.0)
    f = 2.0 * OMEGA * ops.sin(lat_geo * DEG2RAD)
    sides = berg_length + berg_width
    size = berg_length * berg_width / ops.select(sides > 0.0, sides, 1.0)
    lam = (gamma * c_water * ops.sqrt(ua * ua + va * va)
           / (PI * ops.maximum(ops.abs(f), F_MIN) * ops.maximum(size, S_MIN)))
    a, b = _wagner_ab(lam)
    a = ops.select(f < 0.0, -a, a)     # to the right of the wind in the north, left in the south
    du = ops.select(column_ok, u_anom, 0.0) + gamma * (a * va + b * ua)
    dv = ops.select(column_ok, v_anom, 0.0) + gamma * (b * va - a * ua)
    on = status == 6
    return ops.select(on, time_dir * du, 0.0), ops.select(on, time_dir * dv, 0.0)


# ---------------------------------------------------------------------------
# Sea-ice lock
# ---------------------------------------------------------------------------

def _ramp(x, zone, sill):
    """0 below ``zone``, 1 above ``sill``, linear between."""
    return ops.clip((x - zone) / (sill - zone), 0.0, 1.0)


def iceberg_lock(lock_conc, lock_conc_ok, lock_uv_ok):
    """The share of the ice velocity in the velocity of the berg, from the ice concentration
    alone; 0 without a concentration or an ice velocity."""
    ok = (lock_conc_ok != 0) & (lock_uv_ok != 0)
    return ops.select(ok, _ramp(ops.clip(lock_conc, 0.0, 1.0), A_ZONE, A_SILL), 0.0)


def iceberg_lock_strong(lock_conc, lock_conc_ok, lock_uv_ok, lock_thick, lock_thick_ok):
    """As :func:`iceberg_lock`, times the ramp of the ice strength; 0 also without a thickness.
    ``lock_thick`` is the thickness of the ice itself, the volume per area over the concentration
    as sampled (a remapped one may exceed 1): the product with that concentration gives the
    volume back."""
    conc = ops.clip(lock_conc, 0.0, 1.0)
    strength = P_STAR * (lock_thick * lock_conc) * ops.exp(-C_STAR * (1.0 - conc))
    ok = (lock_conc_ok != 0) & (lock_uv_ok != 0) & (lock_thick_ok != 0)
    return ops.select(ok, _ramp(conc, A_ZONE, A_SILL) * _ramp(strength, P_ZONE, P_SILL), 0.0)


# ---------------------------------------------------------------------------
# Melt, capsize and grounding, once per step
# ---------------------------------------------------------------------------

def _t_freeze(s, p):
    """The freezing point of sea water, degC, at the practical salinity ``s`` and the pressure
    ``p`` in dbar (UNESCO, as in the NEMO code)."""
    return (-0.0575 + 1.710523e-3 * ops.sqrt(ops.abs(s)) - 2.154996e-4 * s) * s - 7.53e-4 * p


def _melt_rates(slip, t_top, t_keel, side_rate, t_mean, s_top, s_mean, u_top, v_top, u10, v10,
                conc, berg_length, berg_draft, cb, b1, b2, t_offset, basal_keel, gate, side_kind,
                england):
    """``(basal, side, erosion)``, the loss of the thickness and, twice, of the length and the
    width, in m/day.  The ``side_rate`` is a mean over the draft in m/day already; the
    temperatures are the stored ones, ``t_offset`` above degC."""
    top = t_top - t_offset
    base = ops.select(basal_keel != 0, t_keel - t_offset, top)
    length = ops.select(berg_length > 0.0, berg_length, 1.0)
    basal = ops.maximum(cb * ops.pow(slip, 0.8) * (base - T_ICE) / ops.pow(length, 0.2), 0.0)
    basal = ops.select((gate == 0) | (top > _t_freeze(s_top, 0.0)), basal, 0.0)
    # the pressure at half the draft: 1 dbar per metre
    drive = ops.maximum(t_mean - t_offset - _t_freeze(s_mean, 0.5 * berg_draft), 0.0)
    side = ops.select(side_kind == 0, side_rate,
                      ops.select(side_kind == 1, ops.maximum(b1 * top + b2 * top * top, 0.0),
                                 (b1 + b2 * drive) * drive))
    damp = 1.0 + ops.cos(PI * (conc * conc * conc))
    du = u10 - u_top
    dv = v10 - v_top
    w = ops.sqrt(du * du + dv * dv)
    waves = ops.maximum((1.0 / 12.0) * (top + 2.0) * (1.5 * ops.sqrt(w) + 0.1 * w) * damp, 0.0)
    wind = ops.sqrt(u10 * u10 + v10 * v10)
    waves_england = 0.5 * damp * (A1 * ops.sqrt(wind) + A2 * wind) * DAY
    return basal, side, ops.select(england != 0, waves_england, waves)


def _quanta(volume, berg_v0, berg_q0, cap):
    """The mass of the berg in quanta at a ``volume``, at most ``cap``."""
    v0 = ops.select(berg_v0 > 0.0, berg_v0, 1.0)
    return ops.minimum(ops.rint(berg_q0 * (volume / v0)), cap)


def _step(dt, status0, held, depth_nn, eta_nn, u_start, v_start, u_ref, v_ref, u_ref_ok, v_ref_ok,
          u_top, v_top, u_top_ok, v_top_ok, t_top, t_top_ok, t_keel, t_keel_ok, side_rate, side_ok,
          t_mean, t_mean_ok, s_top, s_top_ok, s_mean, s_mean_ok, u10, v10, u10_ok, v10_ok, conc,
          conc_ok, thick_ok, all_masked, berg_length, berg_width, berg_thickness, berg_draft,
          berg_v0, berg_q0, berg_melt_basal, berg_melt_side, berg_melt_erosion, berg_n_capsized,
          berg_n_held, berg_n_no_wind, berg_n_no_water, berg_n_no_ice, berg_n_no_bed, ratio, q,
          eps_c, slip_floor, cb, b1, b2, t_offset, decay, basal_keel, gate, side_kind, england,
          capsize, grounding, lock_on, strength_on):
    """The step of one berg: melt, capsize, then the grounding test with the new draft.
    ``(status, reason)`` and the fifteen properties of :func:`iceberg_step`."""
    # the speed of the water past the berg; a berg aground or held at a coast is at rest
    rest = (status0 == 7) | (held != 0)
    du = ops.select(rest, 0.0, u_start) - u_ref
    dv = ops.select(rest, 0.0, v_start) - v_ref
    slip = ops.maximum(ops.sqrt(du * du + dv * dv), slip_floor)

    # melt; a sample that is missing and needed leaves the berg as it is
    water_ok = ((u_ref_ok != 0) & (v_ref_ok != 0) & (u_top_ok != 0) & (v_top_ok != 0)
                & (t_top_ok != 0) & (t_keel_ok != 0) & (side_ok != 0) & (t_mean_ok != 0)
                & (s_top_ok != 0) & (s_mean_ok != 0))
    wind_ok = (u10_ok != 0) & (v10_ok != 0)
    melts = (decay != 0) & water_ok
    ice = ops.select(conc_ok != 0, ops.clip(conc, 0.0, 1.0), 0.0)
    ua = ops.select(wind_ok, u10, 0.0)
    va = ops.select(wind_ok, v10, 0.0)
    basal, side, erosion = _melt_rates(slip, t_top, t_keel, side_rate, t_mean, s_top, s_mean, u_top,
                                       v_top, ua, va, ice, berg_length, berg_draft, cb, b1, b2,
                                       t_offset, basal_keel, gate, side_kind, england)
    d_basal = ops.select(melts, basal, 0.0) / DAY * dt
    d_side = ops.select(melts, side, 0.0) / DAY * dt
    d_erosion = ops.select(melts, erosion, 0.0) / DAY * dt
    h = ops.maximum(berg_thickness - d_basal, 0.0)
    l1 = ops.maximum(berg_length - d_side, 0.0)
    w1 = ops.maximum(berg_width - d_side, 0.0)
    l2 = ops.maximum(l1 - d_erosion, 0.0)
    w2 = ops.maximum(w1 - d_erosion, 0.0)

    # the mass in quanta: the three losses add up to the difference
    q_old = berg_q0 - berg_melt_basal - berg_melt_side - berg_melt_erosion
    q1 = ops.select(melts, _quanta(berg_length * berg_width * h, berg_v0, berg_q0, q_old), q_old)
    q2 = ops.select(melts, _quanta(l1 * w1 * h, berg_v0, berg_q0, q1), q_old)
    q3 = ops.select(melts, _quanta(l2 * w2 * h, berg_v0, berg_q0, q2), q_old)
    gone = q3 == 0.0
    l2 = ops.select(gone, 0.0, l2)
    w2 = ops.select(gone, 0.0, w2)
    h = ops.select(gone, 0.0, h)

    # capsize
    rolls = (capsize != 0) & (h > 0.0) & (w2 / ops.select(h > 0.0, h, 1.0) < eps_c)
    length = ops.select(rolls, ops.maximum(l2, h), l2)
    width = ops.select(rolls, ops.minimum(l2, h), w2)
    thickness = ops.select(rolls, w2, h)
    draft = ratio * thickness

    # grounding; equality floats
    column = depth_nn + eta_nn
    bed_ok = ops.isfinite(column)
    tests = (grounding != 0) & bed_ok & (gone == 0)
    aground = status0 == 7
    grounds = tests & (draft > column) & (aground == 0)
    floats = tests & (draft <= column) & aground
    status = ops.select(gone, 8, ops.select(grounds, 7, ops.select(floats, 6, 0)))
    reason = ops.select(gone, 6, ops.select(grounds, 10, ops.select(floats, 12, 0)))

    # the ice samples that the lock needed in this step
    no_ice = ((lock_on != 0) & (status0 == 6) & (ice >= A_ZONE)
              & ((all_masked != 0) | ((strength_on != 0) & (thick_ok == 0))))
    return (status, reason, length, width, thickness, draft, q3 * q,
            berg_melt_basal + (q_old - q1), berg_melt_side + (q1 - q2),
            berg_melt_erosion + (q2 - q3), (q_old - q3) * q,
            berg_n_capsized + ops.select(rolls, 1.0, 0.0),
            berg_n_held + ops.select(held != 0, 1.0, 0.0),
            berg_n_no_wind + ops.select(wind_ok == 0, 1.0, 0.0),
            berg_n_no_water + ops.select((decay != 0) & (water_ok == 0), 1.0, 0.0),
            berg_n_no_ice + ops.select(no_ice, 1.0, 0.0),
            berg_n_no_bed + ops.select((grounding != 0) & (bed_ok == 0), 1.0, 0.0))


def iceberg_step(dt, status0, held, z_top, depth_nn, eta_nn, u_start, v_start, u_ref, v_ref,
                 u_ref_ok, v_ref_ok, u_top, v_top, u_top_ok, v_top_ok, t_top, t_top_ok, t_keel,
                 t_keel_ok, side_rate, side_ok, t_mean, t_mean_ok, s_top, s_top_ok, s_mean,
                 s_mean_ok, u10, v10, u10_ok, v10_ok, conc, conc_ok, thick_ok, all_masked,
                 berg_length, berg_width, berg_thickness, berg_draft, berg_v0, berg_q0,
                 berg_melt_basal, berg_melt_side, berg_melt_erosion, berg_n_capsized, berg_n_held,
                 berg_n_no_wind, berg_n_no_water, berg_n_no_ice, berg_n_no_bed, ratio, q, eps_c,
                 slip_floor, cb, b1, b2, t_offset, decay, basal_keel, gate, side_kind, england,
                 capsize, grounding, lock_on, strength_on):
    """One step of a berg in a 3-D run: ``(status, reason, z)`` and the properties ``berg_length``,
    ``berg_width``, ``berg_thickness``, ``berg_draft``, ``berg_mass``, ``berg_melt_basal``,
    ``berg_melt_side``, ``berg_melt_erosion``, ``berg_dmelt``, ``berg_n_capsized``, ``berg_n_held``,
    ``berg_n_no_wind``, ``berg_n_no_water``, ``berg_n_no_ice``, ``berg_n_no_bed``.

    The samples are those of the step start, each with its validity (1 where the options do not
    ask for it); ``u_start``, ``v_start`` is the velocity of the berg there, ``u_ref``, ``v_ref``
    the current that its slip refers to.  The ice, the bed depth ``depth_nn`` and the elevation
    ``eta_nn`` are those of the step end.  ``side_kind`` is 0 for the mean of the rate over the
    draft, 1 for the surface, 2 for the temperature above the freezing point."""
    (status, reason, length, width, thickness, draft, mass, melt_basal, melt_side, melt_erosion,
     dmelt, n_capsized, n_held, n_no_wind, n_no_water, n_no_ice, n_no_bed) = _step(
        dt, status0, held, depth_nn, eta_nn, u_start, v_start, u_ref, v_ref, u_ref_ok, v_ref_ok,
        u_top, v_top, u_top_ok, v_top_ok, t_top, t_top_ok, t_keel, t_keel_ok, side_rate, side_ok,
        t_mean, t_mean_ok, s_top, s_top_ok, s_mean, s_mean_ok, u10, v10, u10_ok, v10_ok, conc,
        conc_ok, thick_ok, all_masked, berg_length, berg_width, berg_thickness, berg_draft,
        berg_v0, berg_q0, berg_melt_basal, berg_melt_side, berg_melt_erosion, berg_n_capsized,
        berg_n_held, berg_n_no_wind, berg_n_no_water, berg_n_no_ice, berg_n_no_bed, ratio, q,
        eps_c, slip_floor, cb, b1, b2, t_offset, decay, basal_keel, gate, side_kind, england,
        capsize, grounding, lock_on, strength_on)
    return (status, reason, z_top, length, width, thickness, draft, mass, melt_basal,
            melt_side, melt_erosion, dmelt, n_capsized, n_held, n_no_wind,
            n_no_water, n_no_ice, n_no_bed)


def iceberg_step_2d(dt, status0, held, depth_nn, eta_nn, u_start, v_start, u_ref, v_ref, u_ref_ok,
                    v_ref_ok, u_top, v_top, u_top_ok, v_top_ok, t_top, t_top_ok, t_keel, t_keel_ok,
                    side_rate, side_ok, t_mean, t_mean_ok, s_top, s_top_ok, s_mean, s_mean_ok, u10,
                    v10, u10_ok, v10_ok, conc, conc_ok, thick_ok, all_masked, berg_length,
                    berg_width, berg_thickness, berg_draft, berg_v0, berg_q0, berg_melt_basal,
                    berg_melt_side, berg_melt_erosion, berg_n_capsized, berg_n_held,
                    berg_n_no_wind, berg_n_no_water, berg_n_no_ice, berg_n_no_bed, ratio, q, eps_c,
                    slip_floor, cb, b1, b2, t_offset, decay, basal_keel, gate, side_kind, england,
                    capsize, grounding, lock_on, strength_on):
    """:func:`iceberg_step` in a 2-D run: the same without the depth."""
    return _step(dt, status0, held, depth_nn, eta_nn, u_start, v_start, u_ref, v_ref, u_ref_ok,
                 v_ref_ok, u_top, v_top, u_top_ok, v_top_ok, t_top, t_top_ok, t_keel, t_keel_ok,
                 side_rate, side_ok, t_mean, t_mean_ok, s_top, s_top_ok, s_mean, s_mean_ok, u10,
                 v10, u10_ok, v10_ok, conc, conc_ok, thick_ok, all_masked, berg_length, berg_width,
                 berg_thickness, berg_draft, berg_v0, berg_q0, berg_melt_basal, berg_melt_side,
                 berg_melt_erosion, berg_n_capsized, berg_n_held, berg_n_no_wind, berg_n_no_water,
                 berg_n_no_ice, berg_n_no_bed, ratio, q, eps_c, slip_floor, cb, b1, b2, t_offset,
                 decay, basal_keel, gate, side_kind, england, capsize, grounding, lock_on,
                 strength_on)


def iceberg_book(status0, status, reason, berg_n_grounded, berg_n_refloated):
    """``(berg_n_grounded, berg_n_refloated)`` once the status of the step is settled.  A berg that
    runs aground in the step of its release counts."""
    grounded = (status == 7) & (reason == 10) & (status0 != 7)
    refloated = (status0 == 7) & (status == 6)
    return (berg_n_grounded + ops.select(grounded, 1.0, 0.0),
            berg_n_refloated + ops.select(refloated, 1.0, 0.0))


#: every kernel of the module
KERNEL_FUNCTIONS = (iceberg_init_status, iceberg_init_longer, iceberg_init_shorter,
                    iceberg_init_value, iceberg_init_draft, iceberg_init_volume,
                    iceberg_init_quanta, iceberg_init_mass, iceberg_drift, iceberg_lock,
                    iceberg_lock_strong, iceberg_step, iceberg_step_2d, iceberg_book)
