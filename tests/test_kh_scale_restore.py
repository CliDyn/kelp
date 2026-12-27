"""The ``kh_scale`` restore after the horizontal diffusion kick.

A module whose ``velocity_lock`` kernel gives ``kh_scale`` (kind ``state``, 0 or 1 per
particle from the step-start state) takes the horizontal diffusion kick back where
``kh_scale == 0``: the step functions (``euler_step``, ``rk2_step``, ``rk4_step``) run the
kick (``split`` uniform, ``split_rk`` Euler-Maruyama or Milstein) on every moving particle
as without the module, then select every array the kick may change (``lon``, ``lat``,
``z``, ``nearest_node``, ``elem``, ``status``, ``failure_reason``) from the state before
the kick for those particles, and only then run the vertical ``A_z`` kick.  The draws are
keyed per particle, so a particle with ``kh_scale == 1`` keeps the bits of the run without
the module, and a locked particle with ``kh_scale == 0`` keeps the bits of the run without
diffusion.  ``composition: combined`` (the kick inside the Euler step) is refused with a
lock writer.

Only synthetic data: the FESOM2 equator patch of ``tests/test_velocity_add.py`` with an
ice stream file (``tests/test_velocity_lock.py``), the 7 x 7 node patch of
``tests/test_integrator_dispatch.py`` (3-D, nodes of two bottom depths) for direct step
calls, and the lock probe ``tests/_lock_probe.py`` (id 171).  Each test names the mutant of
the source that turns it red.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import kelp.numerics.integrators as integ
from kelp.core.particles import FailureReason, ParticleStatus, make_state
from kelp.numerics.diffusion import DiffusionStepArgs
from tests.test_velocity_add import _edit, _info, _out, _run, _track
from tests.test_velocity_lock import _deg, _lock_case, _same_bits, _seeds, mods  # noqa: F401

ALIVE = int(ParticleStatus.ALIVE)
SURFACED = int(ParticleStatus.SURFACED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
OOB = int(FailureReason.OUT_OF_BOUNDS)
#: the arrays the restore selects (and the velocities, which the kick never changes)
FIELDS = ("lon", "lat", "z", "u", "v", "w", "status", "failure_reason", "nearest_node", "elem")
C = {"euler": (0.0,), "rk2": (0.0, 0.5), "rk4": (0.0, 0.5, 0.5, 1.0)}
STEP = {"euler": integ.euler_step, "rk2": integ.rk2_step, "rk4": integ.rk4_step}
KH = 100.0
#: the probe's lock with ``kh_scale = 1 - alpha``: ``alpha = 1`` for ``(SURFACED, FROZEN_IN)``
LOCK_KH = {"lock": "frozen", "initial": "column", "kh": True}


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _diffusion(scheme, kh=KH):
    """The ``numerics.diffusion`` block: ``uniform`` (split, constant ``kh``) or ``em`` /
    ``m1`` (split_rk, the dataset fields ``kh_x``, ``kh_y``)."""
    if scheme == "uniform":
        return {"enabled": True, "scheme": "uniform", "kh_zonal": kh, "kh_meridional": kh,
                "seed": 5}
    return {"enabled": True, "scheme": scheme, "composition": "split_rk",
            "var_kh_zonal": "kh_x", "var_kh_meridional": "kh_y", "dres_m": 2000.0,
            "seed": 5}


def _with_kh_fields(cfg, kh=KH):
    """The ocean file of ``cfg`` with node fields ``kh_x = kh_y = kh`` added."""
    cfg = Path(cfg)
    with xr.open_dataset(cfg.parent / "uv.nc", decode_times=False) as ds:
        ds = ds.load()
    from tests.test_velocity_add import _mesh
    n = _mesh().n_nodes
    ds["kh_x"] = (("nod2",), np.full(n, kh))
    ds["kh_y"] = (("nod2",), np.full(n, kh))
    ds.to_netcdf(cfg.parent / "uv_kh.nc")
    return _edit(cfg, lambda d: d["data"].update(ncinput=str(cfg.parent / "uv_kh.nc")))


def _case(tmp, *, integrator, scheme, module, path="fused", direction=1, seeds,
          diffusion=True, ice=None, u0=0.05, kh=KH):
    """A run of the equator patch (``tests/test_velocity_lock.py``) with the diffusion of
    ``scheme`` (``diffusion=False``: none) and the lock probe settings ``module`` (None: no
    module, no stream)."""
    num = {"diffusion": _diffusion(scheme, kh)} if diffusion else None
    cfg = _lock_case(tmp, path=path, integrator=integrator, direction=direction, u0=u0,
                     seeds=seeds, module=module, numerics=num,
                     ice=ice or {"u": -0.10, "conc": 0.9})
    if diffusion and scheme != "uniform":
        cfg = _with_kh_fields(cfg, kh)
    return cfg


#: two frozen-in particles (seed column 7 above 0.5) and three water particles
ROWS = [(-0.4, 0.3, 0.0, 0.9), (0.7, -0.6, 0.0, 0.1), (0.2, 0.9, 0.0, 0.1),
        (-1.1, -0.2, 0.0, 0.9), (1.3, 0.4, 0.0, 0.1)]
LOCKED = [0, 3]
WATER = [1, 2, 4]

#: (integrator, scheme): ``split`` uniform on the three integrators, ``split_rk`` em/m1
#: on RK2/RK4 (Euler takes em/m1 only as ``combined``, refused with a lock)
KICKS = [("euler", "uniform"), ("rk2", "uniform"), ("rk4", "uniform"), ("rk2", "em"),
         ("rk4", "em"), ("rk4", "m1")]


def _quiet_run(cfg):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _run(cfg)


# ---------------------------------------------------------------------------
# 1. the select keeps a signed zero (the helper)
# ---------------------------------------------------------------------------

def test_restore_keeps_minus_zero():
    """The reference case of the select: one uniform kick (``dt = 6 h``, ``Kh = 100``
    m2/s) with a particle at ``(x, y) = (-0.0, 10 km)`` locked (``kh_scale = 0``) and the
    same position free (``kh_scale = 1``) in another slot of the same draw: after the kick
    and the restore the locked slot's longitude is ``-0.0`` (sign -1) and its nearest node,
    element, status and reason are the state's before the kick; the free slot equals the
    kick bit for bit.  The draw of the slots is eastward (checked), so an arithmetic restore
    ``lon + kh_scale·(kicked - lon)`` gives ``+0.0``.  With no slot locked, or a kick that
    returned the state before it, the helper returns its argument itself.  Mutants: the
    arithmetic restore -> red (sign +1); the restore skips ``elem`` -> red; either early
    return dropped -> red (a new object).  Red on the old source: the helper is missing."""
    from tests.test_velocity_add import _mesh
    from kelp.core.io import VelocityField
    from kelp.core.mesh import find_nearest_nodes
    mesh = _mesh()
    y = _deg(10000.0)
    # the slots of the draw: the first eastward one is taken
    n = 64
    lon = np.full(n, -0.0)
    lat = np.full(n, y)
    st = make_state(lon, lat)
    st = st.replace(nearest_node=find_nearest_nodes(mesh, lon, lat).astype(np.int32),
                    failure_reason=np.zeros(n, dtype=np.int8))
    vel = VelocityField(u=np.zeros(mesh.n_nodes), v=np.zeros(mesh.n_nodes),
                        eta=np.zeros(mesh.n_nodes), uv_layout="node")
    args = DiffusionStepArgs(scheme="uniform", kh_x=KH, kh_y=KH, seed=5, real_id=0, step_i=1)
    kicked = integ._apply_split_diffusion_kick(st, st, mesh, 6 * 3600.0, args, vel)
    # the kick leaves the element alone: give both states their own, so the select shows
    st = st.replace(elem=np.arange(n, dtype=np.int32))
    kicked = kicked.replace(elem=np.arange(n, dtype=np.int32) + n)
    east = np.flatnonzero(kicked.lon > 0.0)
    assert east.size >= 2, kicked.lon
    kh_scale = np.ones(n)
    kh_scale[east[0]] = 0.0
    out = integ._restore_locked_kick(st, kicked, kh_scale)
    i, j = east[0], east[1]
    assert math.copysign(1.0, out.lon[i]) == -1.0, out.lon[i]
    _same_bits(out.lon[[i]], [-0.0], "locked lon")
    _same_bits(out.lat[[i]], [y], "locked lat")
    for name in ("lon", "lat", "z", "status", "nearest_node", "elem", "failure_reason"):
        a, b = getattr(out, name), getattr(kicked, name)
        np.testing.assert_array_equal(np.delete(a, i), np.delete(b, i), err_msg=name)
    _same_bits(out.lon[[j]], kicked.lon[[j]], "free lon")
    assert out.nearest_node[i] == st.nearest_node[i]
    assert out.elem[i] == st.elem[i]
    # no slot with kh_scale 0, or no kick: the argument itself
    assert integ._restore_locked_kick(st, kicked, np.ones(n)) is kicked
    assert integ._restore_locked_kick(st, st, np.zeros(n)) is st


@pytest.mark.parametrize("bad", [0.25, -1.0, 2.0, np.nan], ids=["quarter", "neg", "two", "nan"])
@pytest.mark.parametrize("call", ["kicked", "no_kick", "none_locked"])
def test_restore_refuses_other_kh_scale(bad, call):
    """A direct caller's ``kh_scale`` other than 0 or 1 (NaN included) is refused with a
    message naming the value, also where the helper would return early (no kick; no
    particle with ``kh_scale == 0``) — it would otherwise give the full kick silently.
    Mutants: the check dropped -> red; the check after either early return -> red."""
    st = make_state(np.zeros(3), np.zeros(3))
    kicked = st if call == "no_kick" else st.replace(lon=st.lon + 0.1)
    first = 1.0 if call == "none_locked" else 0.0
    with pytest.raises(ValueError) as exc:
        integ._restore_locked_kick(st, kicked, np.array([first, bad, 1.0]))
    assert str(exc.value) == f"kh_scale must be 0 or 1, got {float(bad)!r}"


# ---------------------------------------------------------------------------
# 2. a water particle's kick is the run's without the module
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("integrator,scheme,direction",
                         [(i, s, 1) for i, s in KICKS]
                         + [("rk2", "em", -1), ("rk4", "uniform", -1)])
def test_water_kick_bitwise(tmp_path, mods, integrator, scheme, direction):
    """Frozen-in and water particles of a run with diffusion (``Kh = 100`` m2/s; split
    uniform, split_rk em and m1) and the probe lock giving ``kh_scale = 1 - alpha``: every
    water particle (``kh_scale = 1``) equals the run without the module bit for bit
    (positions, velocities, statuses), and every frozen-in particle (``kh_scale = 0``) the
    run with the module and without diffusion, forward and backward.  Mutants: the restore
    for every particle (``kh_scale`` not read) -> red (the water particles not kicked); no
    restore -> red (the frozen-in particles kicked); the restore only forward -> red in the
    backward cases."""
    seeds = _seeds(ROWS)
    on = _case(tmp_path / "on", integrator=integrator, scheme=scheme, module=LOCK_KH,
               seeds=seeds, direction=direction)
    off = _case(tmp_path / "off", integrator=integrator, scheme=scheme, module=None,
                seeds=seeds, direction=direction)
    det = _case(tmp_path / "det", integrator=integrator, scheme=scheme, module=LOCK_KH,
                seeds=seeds, diffusion=False, direction=direction)
    for cfg in (on, off, det):
        _quiet_run(cfg)
    a, b, c = (_out(Path(cfg).parent / "out.nc") for cfg in (on, off, det))
    for name in ("lon", "lat", "vel_u", "vel_v"):
        _same_bits(a[name].values[WATER], b[name].values[WATER], f"water {name}")
        _same_bits(a[name].values[LOCKED], c[name].values[LOCKED], f"locked {name}")
    np.testing.assert_array_equal(a["status"].values[WATER], b["status"].values[WATER])
    np.testing.assert_array_equal(a["status"].values[LOCKED], SURFACED)
    # the kick does move the water particles
    lon_d, _ = _track(c)
    lon_a, _ = _track(a)
    assert not np.array_equal(lon_a[WATER], lon_d[WATER])


# ---------------------------------------------------------------------------
# 3. every array the kick changes is restored (3-D, direct step calls)
# ---------------------------------------------------------------------------

def _patch3d():
    """The 7 x 7 node patch (+-0.15 degrees, z-levels 0 ... 200 m) with the bottom at 200 m
    and 60 m on alternate nodes (a checkerboard): a kick of a particle at 150 m ends at another
    200 m node, or it is refused at the bed (``tests/test_kick_at_bed.py``)."""
    from tests.test_integrator_dispatch import NX, _mesh
    mesh = _mesh()
    i, j = np.divmod(np.arange(mesh.n_nodes), NX)
    mesh.depth = np.where((i + j) % 2 == 0, 200.0, 60.0)
    return mesh


def _lock_terms(integrator, state, alpha, kh_scale, mesh):
    """``VelocityTerms`` without additions and with the lock ``alpha`` / ``kh_scale`` on an
    ice stream at rest (``u = v = 0``, ``A = 0.9`` everywhere)."""
    from kelp.engine.velocity_terms import VelocityTerms
    from kelp.numerics.ice_drift import IceStreamRecords, LockTerms
    N = mesh.n_nodes
    rec = IceStreamRecords(times=np.array([-1e7, 1e7]), u=np.zeros((2, N)),
                           v=np.zeros((2, N)), conc=np.full((2, N), 0.9), thick=None,
                           thick_is_volume=False, scale=1.0, floor=0.15, band=1e-6)
    lock = LockTerms(alpha=alpha, kh_scale=kh_scale, records=rec,
                     all_masked=np.zeros(state.n_particles, dtype=np.uint8), time_dir=1.0)
    return VelocityTerms(c=C[integrator], t_start=0.0,
                         status=state.status.astype(np.float64), lock=lock)


def _differs(a, b, slots):
    out = []
    for name in FIELDS:
        va, vb = getattr(a, name), getattr(b, name)
        if (va is None) != (vb is None):
            out.append(name)
        elif va is not None and not np.array_equal(
                np.ascontiguousarray(va[slots]).view(np.uint8),
                np.ascontiguousarray(vb[slots]).view(np.uint8)):
            out.append(name)
    return out


@pytest.mark.parametrize("az", [False, True], ids=["kh", "kh_az"])
@pytest.mark.parametrize("integrator,uv_interp,family", [
    ("euler", "leastsq", "euler_3d"), ("rk2", "barycentric", "rk2_3d_bary_tinterp"),
    ("rk4", "barycentric", "unfused")])
def test_restore_every_array(integrator, uv_interp, family, az):
    """3-D, ice at rest, ``Kh = 10^4`` m2/s, 600 s steps: particles locked
    (``alpha = 1``, ``kh_scale = 0``) at 150 m beside nodes whose neighbours have a 60 m
    bottom, and one at the patch edge; after each of three steps every array of the locked
    particles — position, depth, nearest node, element, status, reason — equals the step
    without diffusion bit for bit, while without the restore (the lock without
    ``kh_scale``) the kick changes the nearest node and puts the edge particle ``OUTSIDE``
    (checked, so each mutant shows); it leaves the depth alone.  The free particles are
    kicked as without the lock.  With the vertical ``A_z`` kick as well (``kh_az``,
    ``A_z = 10^-3`` m2/s) the locked particles equal the step with ``A_z`` alone: the
    ``A_z`` kick runs after the restore, on the restored depth and anchor.  Mutants: the
    restore skips ``nearest_node`` -> red; skips ``status`` /
    ``failure_reason`` -> red; placed after the ``A_z`` kick -> red (``kh_az``: the
    vertical kick taken back too).  Red on the old source: the locked particles kicked."""
    from tests.test_integrator_dispatch import _rng_field
    from kelp.core.mesh import find_nearest_nodes
    mesh = _patch3d()
    layout = "element" if uv_interp == "leastsq" else "node"
    vel = _rng_field(mesh, 1, layout=layout, three_d=True, scale=0.02)
    rng = np.random.default_rng(4)
    deep = np.flatnonzero(mesh.depth == 200.0)
    interior = deep[(np.abs(mesh.nodes_lon[deep]) < 0.1) & (np.abs(mesh.nodes_lat[deep]) < 0.1)]
    pick = interior[rng.integers(0, interior.size, 12)]
    lon = np.concatenate([mesh.nodes_lon[pick] + rng.uniform(-0.02, 0.02, 12), [0.149, 0.0]])
    lat = np.concatenate([mesh.nodes_lat[pick] + rng.uniform(-0.02, 0.02, 12), [0.0, 0.07]])
    z = np.concatenate([np.full(12, 150.0), [20.0, 30.0]])
    P = lon.size
    st = make_state(lon, lat, z)
    st = st.replace(nearest_node=find_nearest_nodes(mesh, lon, lat).astype(np.int32),
                    failure_reason=np.zeros(P, dtype=np.int8))
    alpha = np.ones(P)
    alpha[-1] = 0.0                                  # one free particle
    locked = np.flatnonzero(alpha == 1.0)
    kw = {"uv_interp": uv_interp, "w_interp": "nearest" if uv_interp != "leastsq" else "leastsq"}
    assert integ._fused_choice(st, vel, None, mesh, integrator, **kw) == family
    dt = 600.0
    a = b = c = st
    seen = {"nearest_node": False, "z": False, "status": False}
    for k in range(3):
        az_kw = {"az_enabled": True, "az_const": 1e-3} if az else {}
        diff = DiffusionStepArgs(scheme="uniform", kh_x=1e4, kh_y=1e4, seed=7, real_id=0,
                                 step_i=k, **az_kw)
        ref = DiffusionStepArgs(scheme="uniform", kh_x=0.0, kh_y=0.0, seed=7, real_id=0,
                                step_i=k, **az_kw) if az else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            a1 = STEP[integrator](a, vel, mesh, dt, 1.0, 0, diffusion=diff,
                                  terms=_lock_terms(integrator, a, alpha, 1.0 - alpha, mesh),
                                  **kw)
            b1 = STEP[integrator](b, vel, mesh, dt, 1.0, 0, diffusion=ref,
                                  terms=_lock_terms(integrator, b, alpha, 1.0 - alpha, mesh),
                                  **kw)
            c1 = STEP[integrator](a, vel, mesh, dt, 1.0, 0, diffusion=diff,
                                  terms=_lock_terms(integrator, a, alpha, None, mesh), **kw)
        bad = _differs(a1, b1, locked)
        assert not bad, (k, bad)
        free = np.array([P - 1])
        assert not _differs(a1, c1, free), k
        seen["nearest_node"] |= bool(np.any(c1.nearest_node[locked] != a1.nearest_node[locked]))
        seen["z"] |= bool(np.any(c1.z[locked] != a1.z[locked]))
        seen["status"] |= bool(np.any((c1.status[locked] == OUTSIDE)
                                      & (c1.failure_reason[locked] == OOB)))
        a, b = a1, b1
    # with A_z the edge particle that is OUTSIDE has no vertical kick; the horizontal one keeps z
    assert seen == {"nearest_node": True, "z": az, "status": True}, seen
    assert np.all(a.status[locked] == ALIVE)
    if az:
        assert np.all(a.z[:12] != 150.0)             # the vertical kick did act
    else:
        np.testing.assert_array_equal(a.z[:12], 150.0)


# ---------------------------------------------------------------------------
# 4. combined is refused with a lock
# ---------------------------------------------------------------------------

#: the refusal of the combined composition for a run with a velocity writer (the lock
#: kernel makes the module one); it comes before the pair rule ``lock_combined``, which
#: refuses the same configuration with its own reason
COMBINED = ("modules.lock_probe: the combined composition adds the diffusion kick inside the "
            "Euler step, where velocity terms are not composed in this version; valid: "
            "numerics.diffusion.composition split or split_rk, or the uniform scheme")


@pytest.mark.parametrize("composition", ["combined", None])
def test_combined_refused(tmp_path, mods, composition):
    """Euler with ``scheme: em`` (``composition: combined``, or no composition, which
    resolves to combined on Euler) and the probe lock with ``kh_scale``: ``kelp run`` and
    ``kelp info`` refuse the configuration before any output with the message of the
    velocity writers' scope, unchanged.  Mutants: the combined check of that scope dropped
    -> red (the pair rule ``lock_combined`` refuses with its own message); both dropped ->
    red (the run goes on and the kick is never scaled)."""
    seeds = _seeds(ROWS)
    cfg = _case(tmp_path, integrator="euler", scheme="em", module=LOCK_KH, seeds=seeds)
    _edit(cfg, lambda d: (d["numerics"]["diffusion"].pop("composition")
                          if composition is None
                          else d["numerics"]["diffusion"].update(composition=composition)))
    with pytest.raises(ValueError) as exc:
        _quiet_run(cfg)
    assert str(exc.value) == COMBINED
    rc, out, err = _info(cfg)
    assert rc != 0 and COMBINED in out + err, (rc, out, err)


# ---------------------------------------------------------------------------
# 5. the restore after the kick on the generic driver's result
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("integrator,scheme,path,family", [
    ("euler", "uniform", "fused", "euler_2d_ls"),
    ("rk4", "uniform", "fused", "rk4_2d_bary_tinterp"),
    ("rk4", "uniform", "unfused", "unfused"),
    ("rk4", "em", "fused", "rk4_2d_bary_tinterp"),
    ("rk2", "m1", "unfused", "unfused")])
def test_restore_on_generic_path(tmp_path, mods, integrator, scheme, path, family):
    """The probe lock (``alpha = 1``, ``kh_scale = 0`` for the frozen-in particles) runs
    the generic RK driver (the fused twin or the unfused path); with ``Kh = 100`` m2/s
    (split uniform, split_rk em / m1) every frozen-in particle equals the run without
    diffusion bit for bit over four steps and moves with the ice (-0.10 m/s, along its latitude).  Mutant: the
    restore placed inside the generic driver, before the kick -> red (the frozen-in
    particles kicked)."""
    seeds = _seeds(ROWS)
    on = _case(tmp_path / "on", integrator=integrator, scheme=scheme, module=LOCK_KH,
               seeds=seeds, path=path)
    det = _case(tmp_path / "det", integrator=integrator, scheme=scheme, module=LOCK_KH,
                seeds=seeds, path=path, diffusion=False)
    log = _quiet_run(on)
    _quiet_run(det)
    fams = sorted({line.split("family ")[1].strip() for line in log.splitlines()
                   if "velocity terms: step" in line and "family " in line})
    assert fams == [family], log
    a, c = _out(Path(on).parent / "out.nc"), _out(Path(det).parent / "out.nc")
    for name in ("lon", "lat", "vel_u", "vel_v"):
        _same_bits(a[name].values[LOCKED], c[name].values[LOCKED], f"locked {name}")
    np.testing.assert_array_equal(a["status"].values[LOCKED], SURFACED)
    lon, lat = _track(a)
    np.testing.assert_array_equal(lat[LOCKED], np.repeat(lat[LOCKED][:, :1], lat.shape[1], 1))
    want = _deg(-0.10 * 3600.0) / np.cos(np.deg2rad(lat[LOCKED][:, 1:]))
    np.testing.assert_allclose(np.diff(lon[LOCKED], axis=1), want, rtol=0, atol=1e-9)


# ---------------------------------------------------------------------------
# 6. split_rk: a kick that would take a locked particle outside the mesh
# ---------------------------------------------------------------------------

#: frozen-in particles 110 m inside the north and south edges of the patch, one water
#: particle at its centre
EDGE_ROWS = [(lon, lat, 0.0, 0.9) for lon in (-1.0, 0.0, 1.0) for lat in (-1.999, 1.999)]
EDGE_ROWS.append((0.0, 0.0, 0.0, 0.1))


@pytest.mark.parametrize("integrator,scheme", [("rk2", "em"), ("rk4", "m1")])
def test_restore_kick_out_of_mesh(tmp_path, mods, integrator, scheme):
    """``split_rk`` with ``Kh = 10^5`` m2/s (a kick of about 27 km per step) and frozen-in
    particles beside the edge of the patch: without ``kh_scale`` the kick takes some of
    them ``OUTSIDE`` (checked); with ``kh_scale = 0`` every one stays ``SURFACED`` and
    equals the run without diffusion bit for bit, status reason included.  Mutant: the
    ``split_rk`` restore left out for the particles whose kick failed -> red."""
    seeds = _seeds(EDGE_ROWS)
    n = len(EDGE_ROWS) - 1
    kw = dict(integrator=integrator, scheme=scheme, seeds=seeds, kh=1e5)
    on = _case(tmp_path / "on", module=LOCK_KH, **kw)
    unscaled = _case(tmp_path / "unscaled", module=dict(LOCK_KH, kh=False), **kw)
    det = _case(tmp_path / "det", module=LOCK_KH, diffusion=False, **kw)
    for cfg in (on, unscaled, det):
        _quiet_run(cfg)
    a, b, c = (_out(Path(cfg).parent / "out.nc") for cfg in (on, unscaled, det))
    assert np.any(b["status"].values[:n] == OUTSIDE), b["status"].values[:n]
    np.testing.assert_array_equal(a["status"].values[:n], SURFACED)
    for name in ("lon", "lat", "vel_u", "vel_v"):
        _same_bits(a[name].values[:n], c[name].values[:n], f"locked {name}")
    np.testing.assert_array_equal(a["failure_reason"].values[:n],
                                  c["failure_reason"].values[:n])
