"""Windage and Stokes drift in configured runs: positions against the physics.

Every case is a run configured by YAML (``kelp run --resume`` through
``tests/_surface_drift_synth.run``) over a synthetic FESOM2 (or HEALPix) mesh
with a zero or analytic ocean and ``cf_latlon`` wind and wave streams, all
written to ``tmp_path``.  The expected positions are computed by the test's
own float64 code (``tests/_surface_drift_synth.rk4_exact`` and ``rk4_geo``,
the recurrences below), never by the code under test; the numbers of the
uniform cases are analytic (``alpha = 0.03`` of a
10 m/s wind ``(8, -6)``; Stokes ``u_s0 = (0.08, 0.06)``, ``H_s = 2`` m,
``T_m01 = 6`` s, transport factor 0.86).

The kernels' formulas are those of ``kelp.modules.windage`` and
``kelp.modules.stokes``: the windage ``time_dir·alpha·w(d)·(U10 − u_rel)`` with
the taper ``w(d) = clip(1 − d/D, 0, 1)`` (Wagner et al. 2022, Eq. 6; OpenDrift's
taper and relative wind), the Stokes drift ``time_dir·u_s0·F(d)`` with the
Phillips profile (Breivik et al. 2016, Eqs. 19, 22-23, ``beta = 1``) and the
transport ``V_s = c_V·(2π/T)·H_s²/16`` (Breivik et al. 2014, Eq. 35).  Each
test names the mutant that turns it red.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from kelp.core.particles import FailureReason, ParticleStatus
from tests import _surface_drift_synth as sd

H = sd.H
M = sd.M
TOL_DEG = 1e-9
ALPHA = 0.03
WIND = (8.0, -6.0)


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


def _windage(**kw):
    return {"windage": {"stream": "atmos", "wind_factor": ALPHA, **kw}}


def _bits(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64)).view(np.uint64)


def _same(got, want, label):
    a, b = np.asarray(got), np.asarray(want)
    assert a.shape == b.shape, (label, a.shape, b.shape)
    if a.dtype.kind == "f":
        bad = _bits(a) != _bits(b)
        assert not bad.any(), (label, int(bad.sum()), a[bad][:5], b[bad][:5])
    else:
        assert np.array_equal(a, b), label


# ---------------------------------------------------------------------------
# 1. a uniform wind on FESOM2
# ---------------------------------------------------------------------------

#: the exact end of the uniform-wind case (the analytic solution of dlat/dt = v/M,
#: dlon/dt = u/(M cos lat), M = 111 120 m, 21 600 s from (10 E, 40 N))
UNIFORM_END = (10.060884616383674, 39.96501079913607)
UNIFORM_STEPS, UNIFORM_DT = 36, 600.0


def _uniform_case(tmp, *, n_rec=8):
    data = Path(tmp) / "data"
    mesh = sd.fesom2_mesh(data, lon0=9.8, lat0=39.8, nx=9, ny=9, step=0.05)
    times = sd.hourly(n_rec)
    flow = sd.fesom2_flow(data / "uv.nc", mesh, times, 0.0, 0.0)
    wind = sd.wind_file(data / "wind.nc", times, WIND[0], WIND[1],
                        lon=np.arange(9.0, 11.01, 0.5), lat=np.arange(39.0, 41.01, 0.5))
    return mesh, flow, {"atmos": sd.stream(wind, sd.WIND_ROLES)}


def _recurrence(integrator, lon, lat, u, v, dt, n):
    """The test's own Euler (step-start metric) or RK2 (midpoint stage) recurrence of a
    constant velocity in degrees, the run's metric ``max(cos(lat)·M, 1)``."""
    def d(la):
        return u / max(math.cos(math.radians(la)) * M, 1.0), v / M
    for _ in range(n):
        if integrator == "euler":
            a, b = d(lat)
        else:
            a1, b1 = d(lat)
            a, b = d(lat + 0.5 * dt * b1)
        lon, lat = lon + dt * a, lat + dt * b
    return lon, lat


def test_uniform_wind_rk4_exact_and_return(tmp_path):
    """2-D FESOM2 patch around (10 E, 40 N), zero ocean, an hourly wind ``(8, -6)`` m/s,
    ``alpha = 0.03``, one particle from (10, 40), 36 RK4 steps of 600 s: the end lies within
    1e-9 degrees of the exact end ``(10.060884616383674, 39.96501079913607)``, the
    displacement is (5184, -3888) m (0.01 m, the mean-latitude metric), RK4 backward from
    the end returns to (10, 40) within 1e-9 degrees, and Euler and RK2 equal the test's
    own recurrences (Euler with the step-start metric; RK2 the midpoint stage) within
    1e-12 degrees.  Mutant: the windage sign reversed -> red (the end 0.12 degrees off)."""
    mesh, flow, streams = _uniform_case(tmp_path)
    T = UNIFORM_STEPS * UNIFORM_DT
    u, v = ALPHA * WIND[0], ALPHA * WIND[1]
    want = sd.rk4_exact(10.0, 40.0, u, v, T)
    assert abs(want[0] - UNIFORM_END[0]) < 1e-13 and abs(want[1] - UNIFORM_END[1]) < 1e-13
    out = sd.run(sd.config(tmp_path / "fwd", mesh, flow, modules=_windage(), streams=streams,
                           n_steps=UNIFORM_STEPS, seeds=[(10.0, 40.0)]))
    t = sd.traj(out["traj"])
    lon1, lat1 = float(t["lon"][0, -1]), float(t["lat"][0, -1])
    assert abs(lon1 - UNIFORM_END[0]) <= TOL_DEG and abs(lat1 - UNIFORM_END[1]) <= TOL_DEG, (lon1, lat1)
    de, dn = sd.local_m(10.0, 40.0, lon1, lat1)
    assert abs(de - 5184.0) <= 0.01 and abs(dn + 3888.0) <= 0.01, (de, dn)
    assert (t["status"] == int(ParticleStatus.ALIVE)).all()

    back = sd.run(sd.config(tmp_path / "bwd", mesh, flow, modules=_windage(), streams=streams,
                            n_steps=UNIFORM_STEPS, start=6, time_dir=-1.0, seeds=[(lon1, lat1)]))
    b = sd.traj(back["traj"])
    assert abs(b["lon"][0, -1] - 10.0) <= TOL_DEG and abs(b["lat"][0, -1] - 40.0) <= TOL_DEG

    for integ in ("euler", "rk2"):
        o = sd.run(sd.config(tmp_path / integ, mesh, flow, modules=_windage(), streams=streams,
                             integrator=integ, n_steps=UNIFORM_STEPS, seeds=[(10.0, 40.0)]))
        e = sd.traj(o["traj"])
        rl, rb = _recurrence(integ, 10.0, 40.0, u, v, UNIFORM_DT, UNIFORM_STEPS)
        assert abs(e["lon"][0, -1] - rl) <= 1e-12 and abs(e["lat"][0, -1] - rb) <= 1e-12, (
            integ, e["lon"][0, -1] - rl, e["lat"][0, -1] - rb)


# ---------------------------------------------------------------------------
# 2. the same on a HEALPix dual mesh, the wind on the run's own nside
# ---------------------------------------------------------------------------

NSIDE = 16


def _hp_block(lon, lat, half=2):
    """The NEST pixels of a ``(2 half + 1)²`` block of face pixels holding the pixel of
    ``(lon, lat)`` (centred on it where the face allows)."""
    import healpy
    p = int(healpy.ang2pix(NSIDE, lon, lat, nest=True, lonlat=True))
    x, y, f = (int(a) for a in healpy.pix2xyf(NSIDE, p, nest=True))
    x0 = min(max(x - half, 0), NSIDE - 2 * half - 1)
    y0 = min(max(y - half, 0), NSIDE - 2 * half - 1)
    xs, ys = np.meshgrid(np.arange(x0, x0 + 2 * half + 1), np.arange(y0, y0 + 2 * half + 1))
    return np.sort(healpy.xyf2pix(NSIDE, xs.ravel(), ys.ravel(), f, nest=True))


def _hp_store(path, fields, times, units=None):
    """A HEALPix NEST store (``crs`` with ``nside`` 16) of ``(time, value)`` fields
    ``{name: (npix,) values}`` at ``times`` (s since the epoch)."""
    import xarray as xr
    npix = 12 * NSIDE * NSIDE
    data = {}
    for nm, a in fields.items():
        arr = np.broadcast_to(np.asarray(a, dtype=np.float64), (npix,))
        data[nm] = (("time", "value"), np.repeat(arr[None, :], len(times), axis=0),
                    {"units": (units or {}).get(nm, "m s-1")})
    ds = xr.Dataset(data, coords={"time": ("time", np.asarray(times, dtype=np.float64),
                                           {"units": sd.EPOCH, "calendar": "standard"})})
    ds["crs"] = ((), np.int32(0), {"grid_mapping_name": "healpix", "healpix_nside": NSIDE,
                                   "healpix_order": "nest"})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)
    return Path(path)


def _hp_config(tmp, ocean, wind, seeds, **kw):
    import yaml
    cfg = sd.config(tmp, ocean, ocean, modules=_windage(),
                    streams={"atmos": sd.stream(wind, sd.WIND_ROLES, reader="healpix")},
                    seeds=seeds, n_steps=UNIFORM_STEPS, **kw)
    doc = yaml.safe_load(cfg.read_text())
    doc["mesh"] = {"type": "healpix", "meshpath": str(ocean)}
    doc["mode"].update(var_u="uo", var_v="vo")
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    return cfg


def test_uniform_wind_healpix_own_nside(tmp_path):
    """The uniform-wind case on a HEALPix dual mesh at nside 16 (the 5 x 5 face pixels
    around (10 E, 40 N), zero ocean ``uo``, ``vo``, NaN elsewhere) with the wind ``(8, -6)``
    as a ``healpix`` stream on the run's own nside (hourly records): RK4 ends within 1e-9
    degrees of the exact end and RK4 backward returns to the start within 1e-9 degrees.
    Mutant: the windage sign reversed -> red."""
    times = sd.hourly(8)
    npix = 12 * NSIDE * NSIDE
    block = _hp_block(10.0, 40.0)
    zero = np.full(npix, np.nan)
    zero[block] = 0.0
    ocean = _hp_store(tmp_path / "data" / "ocean.nc", {"uo": zero, "vo": zero}, times)
    wind = _hp_store(tmp_path / "data" / "wind.nc", {"u10": WIND[0], "v10": WIND[1]}, times)
    out = sd.run(_hp_config(tmp_path / "fwd", ocean, wind, [(10.0, 40.0)]))
    t = sd.traj(out["traj"])
    lon1, lat1 = float(t["lon"][0, -1]), float(t["lat"][0, -1])
    assert abs(lon1 - UNIFORM_END[0]) <= TOL_DEG and abs(lat1 - UNIFORM_END[1]) <= TOL_DEG, (lon1, lat1)
    back = sd.run(_hp_config(tmp_path / "bwd", ocean, wind, [(lon1, lat1)], start=6,
                             time_dir=-1.0))
    b = sd.traj(back["traj"])
    assert abs(b["lon"][0, -1] - 10.0) <= TOL_DEG and abs(b["lat"][0, -1] - 40.0) <= TOL_DEG


# ---------------------------------------------------------------------------
# 3. the Stokes profile in depth
# ---------------------------------------------------------------------------

LEVELS = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)
#: east/north displacements (m) after 36 RK4 steps of 600 s at d = 0, 0.5, 2, 10 m
#: (analytic: Phillips profile, u_s0 = (0.08, 0.06), H_s = 2, T_m01 = 6)
STOKES_DEPTHS = (0.0, 0.5, 2.0, 10.0)
STOKES_DISP = ((1728.0, 1296.0), (1021.0454445146983, 765.7840833860237),
               (549.202400955371, 411.9018007165282), (75.29171716090065, 56.468787870675484))
US0 = (0.08, 0.06)


def _waves(path, times, *, lon, lat, **kw):
    return sd.wave_file(path, times, US0[0], US0[1], 2.0, 6.0, lon=lon, lat=lat, **kw)


def test_stokes_profile_in_depth_run(tmp_path):
    """3-D z-level FESOM2 mesh (interfaces 0, 1, 2, 5, 10, 20, 50 m), zero ocean, ``w = 0``,
    no ``A_z``, uniform waves ``u_s0 = (0.08, 0.06)`` m/s, ``H_s = 2`` m, ``T_m01 = 6`` s,
    particles at (10 E, 40 N) at d = 0, 0.5, 2 and 10 m, 36 RK4 steps of 600 s: each ends
    within 1e-9 degrees of the exact end of its constant drift, the displacements 1728.0 /
    1296.0, 1021.0454445146983 / 765.7840833860237, 549.202400955371 / 411.9018007165282,
    75.29171716090065 / 56.468787870675484 m; ``z`` unchanged bit for bit.  The same in 2-D
    (only the roles ``ust0``, ``vst0``): every particle 1728.0 / 1296.0 m.
    Mutants: the Phillips erfc term dropped -> red; ``1/T`` in place of ``2π/T`` -> red;
    the ``phillips`` profile dispatched to the exponential kernel -> red."""
    data = tmp_path / "data"
    mesh3 = sd.fesom2_mesh(data, lon0=9.8, lat0=39.8, nx=9, ny=9, step=0.05, z_levels=LEVELS,
                           name="mesh3")
    times = sd.hourly(8)
    flow3 = sd.fesom2_flow(data / "uvw.nc", mesh3, times, 0.0, 0.0, 0.0)
    waves = _waves(data / "waves.nc", times, lon=np.arange(9.0, 11.01, 0.5),
                   lat=np.arange(39.0, 41.01, 0.5))
    T = UNIFORM_STEPS * UNIFORM_DT
    seeds = [(10.0, 40.0, d) for d in STOKES_DEPTHS]
    out = sd.run(sd.config(tmp_path / "three_d", mesh3, flow3, three_d=True,
                           modules={"stokes": {"stream": "waves"}},
                           streams={"waves": sd.stream(waves, sd.WAVE_ROLES)},
                           n_steps=UNIFORM_STEPS, seeds=seeds))
    t = sd.traj(out["traj"])
    for p, (de, dn) in enumerate(STOKES_DISP):
        want = sd.rk4_exact(10.0, 40.0, de / T, dn / T, T)
        got = (float(t["lon"][p, -1]), float(t["lat"][p, -1]))
        assert abs(got[0] - want[0]) <= TOL_DEG and abs(got[1] - want[1]) <= TOL_DEG, (
            STOKES_DEPTHS[p], (got[0] - want[0]) * M, (got[1] - want[1]) * M)
        _same(t["z"][p], np.full(t["z"].shape[1], STOKES_DEPTHS[p]), f"z[{p}]")

    mesh2 = sd.fesom2_mesh(data, lon0=9.8, lat0=39.8, nx=9, ny=9, step=0.05, name="mesh2")
    flow2 = sd.fesom2_flow(data / "uv.nc", mesh2, times, 0.0, 0.0)
    out = sd.run(sd.config(tmp_path / "two_d", mesh2, flow2, modules={"stokes": {"stream": "waves"}},
                           streams={"waves": sd.stream(waves, {"ust0": "ust0", "vst0": "vst0"})},
                           n_steps=UNIFORM_STEPS, seeds=[(10.0, 40.0)] * 4))
    t = sd.traj(out["traj"])
    want = sd.rk4_exact(10.0, 40.0, 1728.0 / T, 1296.0 / T, T)
    assert np.abs(t["lon"][:, -1] - want[0]).max() <= TOL_DEG
    assert np.abs(t["lat"][:, -1] - want[1]).max() <= TOL_DEG


# ---------------------------------------------------------------------------
# 4. the rotated frame
# ---------------------------------------------------------------------------

STARTS = [(0.0, 45.0), (-30.0, 65.0), (150.0, -60.0), (100.0, 10.0)]
ROT_WIND = (7.0, 3.0)
ROT_DT, ROT_STEPS = 120.0, 30
#: the displacement of every particle (m), 30 RK4 steps of 120 s at 0.03 x (7, 3) m/s
ROT_DISPLACEMENT_M = 823.058


@pytest.mark.parametrize("module", ["windage", "stokes"])
def test_rotated_frame_windage_and_stokes(tmp_path, module):
    """FESOM2 patches (0.12 degrees wide, 0.02-degree nodes) loaded with ``mesh.rotation:
    fesom2`` (Euler angles 50, 15, -90) around (0 E, 45 N), (30 W, 65 N), (150 E, 60 S) and
    (100 E, 10 N), zero ocean, 30 RK4 steps of 120 s: ``windage`` (``alpha = 0.03``) of a
    uniform geographic wind (7, 3) m/s on a global 1-degree ``cf_latlon`` grid, or ``stokes``
    (2-D) of a uniform geographic Stokes vector (0.21, 0.09) m/s: the written (geographic)
    end lies within 1e-3 m of the test's own geographic RK4 integration, every particle
    823.058 m from its start.  Mutants: the vector not rotated into the tracking frame ->
    red (137 to 244 m off); rotated twice -> red."""
    data = tmp_path / "data"
    lon_g = np.arange(0.0, 360.0, 1.0)
    lat_g = np.arange(-90.0, 90.5, 1.0)
    times = sd.hourly(3)
    du, dv = ALPHA * ROT_WIND[0], ALPHA * ROT_WIND[1]
    if module == "windage":
        f = sd.wind_file(data / "wind.nc", times, ROT_WIND[0], ROT_WIND[1], lon=lon_g, lat=lat_g)
        streams, modules = {"atmos": sd.stream(f, sd.WIND_ROLES)}, _windage()
    else:
        f = sd.wave_file(data / "waves.nc", times, du, dv, lon=lon_g, lat=lat_g)
        streams = {"waves": sd.stream(f, {"ust0": "ust0", "vst0": "vst0"})}
        modules = {"stokes": {"stream": "waves"}}
    lon0 = np.array([p[0] for p in STARTS])
    lat0 = np.array([p[1] for p in STARTS])
    g_lon, g_lat = sd.rk4_geo(lon0, lat0, lambda t, lo, la: (np.full_like(lo, du),
                                                             np.full_like(lo, dv)),
                              ROT_DT, ROT_STEPS)
    assert np.abs(sd.chord_m(lon0, lat0, g_lon, g_lat) - ROT_DISPLACEMENT_M).max() < 1e-3
    for k, (lo, la) in enumerate(STARTS):
        mesh = sd.fesom2_mesh(data, lon0=lo - 0.06, lat0=la - 0.06, nx=7, ny=7, step=0.02,
                              name=f"mesh{k}")
        flow = sd.fesom2_flow(data / f"uv{k}.nc", mesh, times, 0.0, 0.0)
        out = sd.run(sd.config(tmp_path / f"p{k}", mesh, flow, modules=modules,
                               streams=streams, rotation="fesom2", dt=ROT_DT,
                               n_steps=ROT_STEPS, seeds=[(lo, la)]))
        t = sd.traj(out["traj"])
        miss = sd.chord_m(t["lon"][0, -1], t["lat"][0, -1], g_lon[k], g_lat[k])
        assert miss < 1e-3, (STARTS[k], float(miss))


# ---------------------------------------------------------------------------
# 5. zero terms leave the run's bytes
# ---------------------------------------------------------------------------

N_ID, ID_STEPS = 1002, 24
ID_COMPARED = ("lon", "lat", "z", "vel_u", "vel_v", "status", "failure_reason")


def _identity_seeds(three_d):
    """1000 seeds uniform in [-20, 20] x [-5, 60] (none within 0.1 degrees of 15 E, so the
    particles east of 15 E are known from the seeds), then (-0.0, -0.0) and (0.0, 0.0)."""
    rng = np.random.default_rng(12345)
    lon = rng.uniform(-20.0, 20.0, 1300)
    lat = rng.uniform(-5.0, 60.0, 1300)
    keep = np.abs(lon - 15.0) > 0.1
    lon, lat = lon[keep][:1000], lat[keep][:1000]
    lon = np.concatenate([lon, [-0.0, 0.0]])
    lat = np.concatenate([lat, [-0.0, 0.0]])
    z = rng.uniform(0.0, 0.2, N_ID) if three_d else np.zeros(N_ID)
    return lon, lat, z


def _ocean_u(t, lon, lat):
    wall = (lat >= 50.0) | (np.abs(lat) <= 1.0)
    return np.where(wall, 0.0, 0.3 * np.cos(2 * np.pi * t / 44700.0)
                    + 0.1 * np.sin(np.deg2rad(3.0 * lon)))


def _ocean_v(t, lon, lat):
    wall = (lat >= 50.0) | (np.abs(lat) <= 1.0)
    return np.where(wall, 0.0, 0.2 * np.sin(2 * np.pi * t / 86400.0)
                    * np.cos(np.deg2rad(2.0 * lat)))


def _identity_files(data, three_d):
    times = sd.hourly(ID_STEPS * 600 // 3600 + 1)
    mesh = sd.fesom2_mesh(data, lon0=-23.0, lat0=-8.0, nx=47, ny=72, step=1.0,
                          z_levels=LEVELS if three_d else None)
    flow = sd.fesom2_flow(data / "uv.nc", mesh, times, _ocean_u, _ocean_v,
                          0.0 if three_d else None)
    glon, glat = np.arange(-25.0, 25.01, 1.0), np.arange(-10.0, 65.01, 1.0)
    nan_east = lambda t, lo, la: lo > 15.0
    wind = sd.wind_file(data / "wind.nc", times,
                        lambda t, lo, la: -6.0 + 2.0 * np.sin(2 * np.pi * t / 86400.0),
                        -4.0, lon=glon, lat=glat, nan_box=nan_east)
    waves = sd.wave_file(data / "waves.nc", times, 0.0, 0.0, 2.0, 6.0, lon=glon, lat=glat,
                         masks={"tm01": nan_east})
    wave_roles = sd.WAVE_ROLES if three_d else {"ust0": "ust0", "vst0": "vst0"}
    return mesh, flow, {"atmos": sd.stream(wind, sd.WIND_ROLES),
                        "waves": sd.stream(waves, wave_roles)}


def _identity_run(tmp, mesh, flow, streams, modules, seeds, direction, three_d):
    used = {}
    for m in (modules or {}):
        key = "atmos" if m == "windage" else "waves"
        used[key] = streams[key]
    out = sd.run(sd.config(tmp, mesh, flow, modules=modules, streams=used or None,
                           three_d=three_d, n_steps=ID_STEPS, seeds=seeds,
                           start=0 if direction > 0 else ID_STEPS * 600 // 3600,
                           time_dir=float(direction), track_failure_reason=True))
    return sd.traj(out["traj"])


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("three_d", [False, True], ids=["2d", "3d"])
def test_zero_terms_bit_identical(tmp_path, three_d, direction):
    """1002 particles (1000 uniform in [-20, 20] x [-5, 60], then (-0.0, -0.0) and (0.0,
    0.0)) over a FESOM2 ocean that is exactly zero for lat >= 50 and |lat| <= 1, 24 RK4 steps
    of 600 s, forward and backward (where the zero ocean is written as -0.0), 2-D and 3-D
    (``w = 0``, depths in [0, 0.2] m), ``mode.track_failure_reason: true``: (i) ``windage`` with
    a seed column of ``alpha = 0`` under a wind NaN east of 15 E; (ii) ``stokes`` with
    ``u_s0 = 0`` everywhere and (3-D) the period NaN east of 15 E; (iii) both (attribution
    ``unknown``): positions, ``u``, ``v``, status and reason equal the run without modules bit
    for bit (``uint64`` views) and no particle fails.  (iv) ``alpha = 1e-12``: the positions
    differ and exactly the particles seeded east of 15 E end ``OUTSIDE`` with
    ``INTERPOLATION_FAILED`` (in 3-D only those above the 0.1-m taper depth: 122 of 1002 in
    2-D, 57 in 3-D, counted from the seeds).  Mutants: the plain sum ``U + S`` (the ``S == 0`` guard
    removed) -> red (the written velocities of the zero-ocean particles); a calm sea with a
    missing period flagged -> red (3-D, every particle east of 15 E fails)."""
    data = tmp_path / "data"
    mesh, flow, streams = _identity_files(data, three_d)
    lon, lat, z = _identity_seeds(three_d)

    def seeds(alpha):
        return [(lon[i], lat[i], z[i], 0.0, 1.0, 0.0, alpha) for i in range(N_ID)]

    base = _identity_run(tmp_path / "base", mesh, flow, streams, None, seeds(0.0), direction,
                         three_d)
    assert (base["status"] == int(ParticleStatus.ALIVE)).all()
    # the zero ocean: exact zeros in the written velocities (-0.0 inside a backward run)
    assert (base["vel_u"] == 0.0).sum() > 0
    seeded = {"source": "seed_column", "column": 7}
    cases = {
        "windage": {"windage": {"stream": "atmos", "wind_factor": seeded}},
        "stokes": {"stokes": {"stream": "waves"}},
        "both": {"windage": {"stream": "atmos", "wind_factor": seeded,
                             "stokes_attribution": "unknown"},
                 "stokes": {"stream": "waves"}},
    }
    for label, modules in cases.items():
        got = _identity_run(tmp_path / label, mesh, flow, streams, modules, seeds(0.0),
                            direction, three_d)
        for name in ID_COMPARED:
            _same(got[name], base[name], f"{label}.{name}")
    tiny = _identity_run(tmp_path / "tiny", mesh, flow, streams, cases["windage"],
                         seeds(1e-12), direction, three_d)
    # the particles that feel the missing wind: east of 15 E, and in 3-D above the
    # 0.1-m taper depth (below it alpha·w(d) = 0, no failure)
    east = (lon > 15.0) & (z < 0.1)
    assert east.sum() == (57 if three_d else 122)
    st, rs = tiny["status"][:, -1], tiny["failure_reason"][:, -1]
    assert (st[east] == int(ParticleStatus.OUTSIDE)).all()
    assert (rs[east] == int(FailureReason.INTERPOLATION_FAILED)).all()
    assert (st[~east] == int(ParticleStatus.ALIVE)).all()
    assert (_bits(tiny["lon"][~east, -1]) != _bits(base["lon"][~east, -1])).any()


# ---------------------------------------------------------------------------
# 6. backward returns on analytic streams
# ---------------------------------------------------------------------------

RETURN_STEPS = 144
#: the largest return miss (m) measured on 2026-12-21 over the four configurations
#: (2-D absolute 1.02e-8, 2-D relative 9.6e-9, 3-D absolute 8.9e-9, 3-D relative 1.11e-8)
RETURN_MISS_MEASURED = 1.12e-8
#: the pinned bound: 10 x the measured miss
RETURN_MISS_PIN = 10.0 * RETURN_MISS_MEASURED


def _return_files(data, three_d):
    times = sd.hourly(25)
    mesh = sd.fesom2_mesh(data, lon0=0.0, lat0=30.0, nx=25, ny=25, step=0.25,
                          z_levels=LEVELS if three_d else None)
    flow = sd.fesom2_flow(
        data / "uv.nc", mesh, times,
        lambda t, lo, la: 0.25 * np.cos(2 * np.pi * t / 44700.0) + 0.1 * np.sin(np.deg2rad(5 * lo)),
        lambda t, lo, la: 0.15 * np.sin(2 * np.pi * t / 86400.0) * np.cos(np.deg2rad(3 * la)),
        0.0 if three_d else None)
    glon, glat = np.arange(-1.0, 7.01, 0.5), np.arange(29.0, 37.01, 0.5)
    wind = sd.wind_file(
        data / "wind.nc", times,
        lambda t, lo, la: 7.0 + 3.0 * np.sin(2 * np.pi * t / 86400.0) + np.cos(np.deg2rad(4 * la)),
        lambda t, lo, la: -2.0 + 4.0 * np.cos(2 * np.pi * t / 43200.0) + 0.5 * np.sin(np.deg2rad(4 * lo)),
        lon=glon, lat=glat)
    waves = sd.wave_file(
        data / "waves.nc", times,
        lambda t, lo, la: 0.08 + 0.02 * np.sin(2 * np.pi * t / 43200.0) + 0.0 * lo,
        lambda t, lo, la: 0.03 * np.cos(np.deg2rad(2 * la)), 2.0, 6.0, lon=glon, lat=glat)
    roles = sd.WAVE_ROLES if three_d else {"ust0": "ust0", "vst0": "vst0"}
    return mesh, flow, {"atmos": sd.stream(wind, sd.WIND_ROLES),
                        "waves": sd.stream(waves, roles)}


def _return_miss(tmp, three_d, relative):
    data = tmp / "data"
    mesh, flow, streams = _return_files(data, three_d)
    rng = np.random.default_rng(4)
    lon0 = rng.uniform(2.0, 4.0, 100)
    lat0 = rng.uniform(32.0, 34.0, 100)
    z0 = np.where(np.arange(100) % 2 == 0, 0.05, 1.0) if three_d else np.zeros(100)
    modules = {"windage": {"stream": "atmos", "wind_factor": ALPHA, "relative_wind": relative,
                           "stokes_attribution": "fitted_without_stokes"},
               "stokes": {"stream": "waves"}}
    kw = dict(modules=modules, streams=streams, three_d=three_d, n_steps=RETURN_STEPS)
    fwd = sd.traj(sd.run(sd.config(tmp / "fwd", mesh, flow,
                                   seeds=[(lon0[i], lat0[i], z0[i]) for i in range(100)],
                                   **kw))["traj"])
    lon1, lat1, z1 = fwd["lon"][:, -1], fwd["lat"][:, -1], fwd["z"][:, -1]
    assert (fwd["status"][:, -1] == int(ParticleStatus.ALIVE)).all()
    assert sd.chord_m(lon0, lat0, lon1, lat1).min() > 3e3      # every particle moved
    bwd = sd.traj(sd.run(sd.config(tmp / "bwd", mesh, flow, start=24, time_dir=-1.0,
                                   seeds=[(lon1[i], lat1[i], z1[i]) for i in range(100)],
                                   **kw))["traj"])
    assert (bwd["status"][:, -1] == int(ParticleStatus.ALIVE)).all()
    return float(sd.chord_m(lon0, lat0, bwd["lon"][:, -1], bwd["lat"][:, -1]).max())


@pytest.mark.parametrize("relative", [False, True], ids=["absolute", "relative"])
@pytest.mark.parametrize("three_d", [False, True], ids=["2d", "3d"])
def test_backward_return_analytic_streams(tmp_path, three_d, relative):
    """Windage 0.03 (absolute, or ``relative_wind: true``) plus Phillips Stokes drift over an
    analytic ocean (``u = 0.25 cos(2πt/44700) + 0.1 sin(5 lon)``, ``v = 0.15 sin(2πt/86400)
    cos(3 lat)``), wind (``u = 7 + 3 sin(2πt/86400) + cos(4 lat)``, ``v = -2 + 4
    cos(2πt/43200) + 0.5 sin(4 lon)``) and waves (``u_s0 = 0.08 + 0.02 sin(2πt/43200)``,
    ``v_s0 = 0.03 cos(2 lat)``, ``H_s = 2`` m, ``T = 6`` s) on hourly records (angles in
    degrees): 100 particles, 144 RK4 steps of 600 s forward then
    backward from the end positions and time (every particle more than 3 km from its start);
    2-D, and 3-D with particles at 0.05 m and 1 m.
    The largest return miss stays below 1 m and below the pinned bound, 10 x the largest
    miss measured on 2026-12-21 (1.12e-8 m; RK4 truncation only).  Mutants: windage without ``time_dir`` -> red; Stokes drift without ``time_dir``
    -> red (misses of kilometres)."""
    miss = _return_miss(tmp_path, three_d, relative)
    assert miss < 1.0, miss
    assert miss < RETURN_MISS_PIN, miss


# ---------------------------------------------------------------------------
# 7. the relative wind takes each stage's current
# ---------------------------------------------------------------------------

A_OCEAN, B_OCEAN, U10_REL = 0.2, 1e-5, 10.0


@pytest.mark.parametrize("direction", [1, -1])
def test_relative_wind_stage_currents(tmp_path, direction):
    """2-D equator patch, ``u10 = 10`` m/s, a spatially uniform ocean ``u = a + b·t`` (``a =
    0.2`` m/s, ``b = 1e-5`` m/s², hourly records, linear in time between them),
    ``relative_wind: true``, ``alpha = 0.03``, RK4 with ``dt = 1`` h, 4 steps: each step
    moves the particle by ``∫((1 − alpha)(a + b t) + 10 alpha) dt`` over the step (RK4
    integrates a linear function exactly; ``cos 0 = 1``) to 1e-12 relative, forward and
    backward.  Mutant: the step-start ``u_base`` at every stage -> red (off by
    ``alpha·b·dt²/2`` = 1.944 m per step)."""
    data = tmp_path / "data"
    n_rec, n = 6, 4
    times = sd.hourly(n_rec)
    mesh = sd.fesom2_mesh(data, lon0=-1.0, lat0=-0.5, nx=9, ny=5, step=0.25)
    flow = sd.fesom2_flow(data / "uv.nc", mesh, times, lambda t, lo, la: A_OCEAN + B_OCEAN * t,
                          0.0)
    wind = sd.wind_file(data / "wind.nc", times, U10_REL, 0.0, lon=np.arange(-2.0, 2.01, 0.5),
                        lat=np.arange(-1.0, 1.01, 0.5))
    t0 = 0.0 if direction > 0 else (n_rec - 1) * H
    cfg = sd.config(tmp_path / "run", mesh, flow, modules=_windage(relative_wind=True),
                    streams={"atmos": sd.stream(wind, sd.WIND_ROLES)}, dt=H, n_steps=n,
                    start=0 if direction > 0 else n_rec - 1, time_dir=float(direction),
                    seeds=[(0.0, 0.0)])
    t = sd.traj(sd.run(cfg)["traj"])
    lon = np.concatenate([[0.0], t["lon"][0]])
    for g in range(n):
        ta = t0 + direction * g * H
        tb = ta + direction * H
        metres = ((1 - ALPHA) * (A_OCEAN * (tb - ta) + B_OCEAN * (tb * tb - ta * ta) / 2.0)
                  + ALPHA * U10_REL * (tb - ta))
        want = metres / M
        assert abs((lon[g + 1] - lon[g]) - want) <= 1e-12 * abs(want), (g, lon[g + 1] - lon[g],
                                                                       want)
    np.testing.assert_array_equal(t["lat"], 0.0)


# ---------------------------------------------------------------------------
# 8. the taper at the stage depths
# ---------------------------------------------------------------------------

W_DOWN, D0, TAPER, U10_T = 2e-5, 0.09, 0.1, 10.0


def test_taper_stage_depths(tmp_path):
    """3-D z-level patch on the equator, zero horizontal ocean, ``w = 2e-5`` m/s downward
    (written ``-2e-5``, positive up), a particle at ``d = 0.09`` m under the 0.1-m taper,
    ``u10 = 10`` m/s, ``alpha = 0.03``, one RK4 step of 600 s (it sinks 0.012 m, crossing
    the taper depth): the east displacement equals the RK4 sum ``dt·Σ b_k·alpha·w(d_k)·u10``
    with ``d_k = 0.09 + c_k·0.012`` (``c = 0, 1/2, 1/2, 1``; ``b = 1/6, 1/3, 1/3, 1/6``),
    computed here, to 1e-9 relative (the run forms the stage depths in its own order: 3.5e-12
    relative apart); the particle ends at 0.102 m.  Mutant: the step-start
    depth at every stage -> red (18 m in place of 7.8 m)."""
    data = tmp_path / "data"
    times = sd.hourly(3)
    mesh = sd.fesom2_mesh(data, lon0=-0.5, lat0=-0.5, nx=5, ny=5, step=0.25, z_levels=LEVELS)
    flow = sd.fesom2_flow(data / "uvw.nc", mesh, times, 0.0, 0.0, -W_DOWN)
    wind = sd.wind_file(data / "wind.nc", times, U10_T, 0.0, lon=np.arange(-2.0, 2.01, 0.5),
                        lat=np.arange(-1.0, 1.01, 0.5))
    dt = 600.0
    cfg = sd.config(tmp_path / "run", mesh, flow, three_d=True, modules=_windage(depth=TAPER),
                    streams={"atmos": sd.stream(wind, sd.WIND_ROLES)}, dt=dt, n_steps=1,
                    seeds=[(0.0, 0.0, D0)])
    t = sd.traj(sd.run(cfg)["traj"])
    c, b = (0.0, 0.5, 0.5, 1.0), (1 / 6, 1 / 3, 1 / 3, 1 / 6)
    metres = 0.0
    for ck, bk in zip(c, b):
        d = D0 + ck * dt * W_DOWN
        metres += dt * bk * ALPHA * min(max(1.0 - d / TAPER, 0.0), 1.0) * U10_T
    want = metres / M
    got = float(t["lon"][0, -1])
    assert abs(got - want) <= 1e-9 * want, (got * M, metres)
    assert abs(float(t["z"][0, -1]) - (D0 + dt * W_DOWN)) <= 1e-12
