"""Wind and wave drift in 3-D runs with velocities on the cell sides.

A term is added to the ocean velocity of every stage at the stage's position and at its depth
in metres, measured in the cell the stage lies in.  A step that ends above a floor too shallow
for the particle puts it on that bed.  The meshes are those of
``tests/test_side_reader_contract.py`` (four tiles, layers of 10, 20, 30 and 40 m); the
expected numbers come from the formulas written out here.  Positions are in cells of ``H``
degrees around the point where the tiles meet.
"""
import dataclasses
import math
from types import SimpleNamespace

import numba
import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.cli.main import main as kelp
from kelp.core.config import load_config
from kelp.core.mesh import find_nearest_nodes
from kelp.core.particles import ParticleStatus, make_state
from kelp.numerics.integrators import euler_step, rk2_step, rk4_step
from kelp.numerics.side_velocity import BED_GAP, interp_side_velocity_3d
from kelp.tracking import run_tracking
from tests import _side_reader, _surface_drift_synth as sd
from tests import test_side_reader_contract as contract
from tests._nemo_cgrid_orca import strip
from tests.test_nemo_cgrid import _orca_fields
from tests.test_side_diffusion import _draws, _mesh, _one_kick
from tests.test_side_drift import (ALIVE, DT, FACTOR, GRID, OUTSIDE, SPAN, T0, TILES, _assert_ends,
                                   _config, _integrate, _ramp, _refused, _run, _wind,
                                   the_reader)  # noqa: F401  (registers the reader)
from tests.test_side_modules import _case, _sinking
from tests.test_side_reader_contract import Flow, H, M, N, ZW, _write

REST = Flow.uniform(0.0, 0.0)
STEP = {"euler": euler_step, "rk2": rk2_step, "rk4": rk4_step}
#: the stage fractions and the weights of the schemes
C = {"euler": (0.0,), "rk2": (0.0, 0.5), "rk4": (0.0, 0.5, 0.5, 1.0)}
B = {"euler": (1.0,), "rk2": (0.0, 1.0), "rk4": (1 / 6, 1 / 3, 1 / 3, 1 / 6)}


def _waves(folder, u, v, hs, period, profile, *, n=2):
    """The modules and data sections of ``stokes`` under uniform, steady waves."""
    sd.wave_file(folder / "waves.nc", T0 + SPAN * np.arange(n), u, v, hs, period, **GRID)
    return {"modules": {"stokes": {"stream": "waves", "profile": profile}}, "data": {
        "aux_streams": {"waves": sd.stream(folder / "waves.nc", sd.WAVE_ROLES)}}}


def _transport(hs, period):
    """The Stokes transport (m2/s) of waves of the height ``hs`` and the mean period."""
    return 0.86 * 2.0 * math.pi / period * hs ** 2 / 16.0


def _phillips(d, u0, vs):
    q = 2.0 * d * u0 / (6.0 * vs)
    return math.exp(-q) - math.sqrt(math.pi * q) * math.erfc(math.sqrt(q))


def _exponential(d, u0, vs):
    kd = 0.16761068060392414 * u0 / vs * d
    return math.exp(-2.0 * kd) / (1.0 + 8.0 * kd)


def _monochromatic(d, u0, vs):
    return math.exp(-2.0 * d * u0 / (2.0 * vs))


PROFILES = {"phillips": _phillips, "exponential": _exponential, "monochromatic": _monochromatic}


class Recorder:
    """In place of the velocity terms: adds ``add`` m/s to the east and keeps the depths the
    step hands to every stage."""
    lock = None

    def __init__(self, scheme, add=0.0):
        self.c, self.add, self.depths = C[scheme], add, []

    def stage(self, n, lon, lat, z, U, V, ok, mask, step_len, time_dir):
        assert n == len(self.depths)
        self.depths.append(np.array(z))
        return U + self.add, V, ok


def _step(scheme, state, vel, mesh, terms, dt=600.0):
    return STEP[scheme](state, vel, mesh, dt, 1.0, 0, uv_interp="side", terms=terms)


# ---------------------------------------------------------------------------
# the depth of the term
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("profile", sorted(PROFILES))
def test_profiles_in_still_water(tmp_path, profile):
    """Uniform waves of (0.08, 0.06) m/s, 2 m and 6 s over still water: every particle goes the
    surface drift times the profile (Breivik et al. 2014, 2016) at its depth below the surface,
    and keeps that depth to the last bit.  The numbers of the Phillips profile are also those of
    ``test_surface_drift_runs.py`` on a node mesh.
    Mutants, each red: the depth 0 at every stage; the height above the bed as the depth."""
    _write(tmp_path, REST, three_d=True, flat=True, dt_file=SPAN)
    depths = np.array([0.0, 0.5, 1.0, 2.0, 10.0, 25.0, 60.0, 70.0])
    more = _waves(tmp_path, 0.08, 0.06, 2.0, 6.0, profile)
    x, y, out, _ = _run(_config(tmp_path, "profile", np.column_stack([TILES, depths]), more,
                                three_d=True))
    share = np.array([PROFILES[profile](d, 0.1, _transport(2.0, 6.0)) for d in depths])
    np.testing.assert_allclose((y[:, -1] - y[:, 0]) * M, 0.06 * share * 6 * DT, rtol=0, atol=1e-6)
    want = _integrate("rk4", TILES, lambda t: (0.08 * share, 0.06 * share), 6)
    np.testing.assert_allclose([x * M, y * M], want * M, rtol=0, atol=1e-6)
    if profile == "phillips":
        np.testing.assert_allclose((y[:, -1] - y[:, 0])[[0, 1, 3, 4]] * M, [
            1296.0, 765.7840833860237, 411.9018007165282, 56.468787870675484], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(out["z"], np.repeat(depths[:, None], 6, axis=1))
    assert (out["status"] == ALIVE).all()


@pytest.mark.parametrize("scheme", sorted(C))
def test_the_depth_of_every_stage(tmp_path, monkeypatch, scheme):
    """Still water that sinks at one speed: stage ``k`` sees the depth ``0.09 + c_k D`` with
    ``D`` the way down of the whole step.  In a run with a wind of 10 m/s and a taper of 0.1 m
    the particle therefore goes ``dt sum(b_k 0.03 w(d_k) 10)``.
    Mutant: the depth at the start of the step at every stage -> red in ``rk2`` and ``rk4``."""
    mesh, vel, *_ = _mesh(tmp_path, monkeypatch, bottom=40.0)
    read = _side_reader.SideReader.read_velocities

    def sinking(*args, **kw):
        field = read(*args, **kw)
        return dataclasses.replace(field, w=np.full_like(field.w, 2e-5))
    vel = dataclasses.replace(vel, w=np.full_like(vel.w, 2e-5))
    start = make_state([0.5 * H], [0.5 * H], [0.09])
    *_, ds, _ = interp_side_velocity_3d(
        start.lon, start.lat, start.z / 10.0, start.alive_mask, mesh, vel,
        find_nearest_nodes(mesh, start.lon, start.lat))
    way = 600.0 * float(ds[0]) * 10.0                   # levels per second in a layer of 10 m
    assert 0.011 < way < 0.014
    terms = Recorder(scheme)
    end = _step(scheme, start, vel, mesh, terms)
    np.testing.assert_allclose(np.concatenate(terms.depths), 0.09 + np.array(C[scheme]) * way,
                               rtol=1e-12)
    np.testing.assert_allclose(end.z, 0.09 + way, rtol=1e-12)

    monkeypatch.setattr(_side_reader.SideReader, "read_velocities", staticmethod(sinking))
    more = _wind(tmp_path, 10.0, 0.0, n=5)
    more["modules"]["windage"]["depth"] = 0.1
    x, _, out, _ = _run(_config(tmp_path, "taper", [[0.5, 0.5, 0.09]], more, n_steps=1,
                                three_d=True, dt=600, integrator=scheme))
    np.testing.assert_allclose(out["z"], 0.09 + way, rtol=1e-12)
    metres = 600.0 * sum(b * 0.03 * max(1.0 - (0.09 + c * way) / 0.1, 0.0) * 10.0
                         for b, c in zip(B[scheme], C[scheme]))
    assert metres > 5.0 and (scheme == "euler" or metres < 8.0)
    np.testing.assert_allclose((x[0, 1] - x[0, 0]) * M * math.cos(math.radians(0.5 * H)), metres,
                               rtol=1e-9)


def _bottom_step(folder, monkeypatch):
    """Four layers with the floor at 100 m, east of ``x = 1`` two with the floor at 20 m."""
    east = np.arange(2 * N)[:, None] >= N + 1
    shape = np.ones((2 * N, 2 * N))
    return _mesh(folder, monkeypatch, levels=(np.where(east, 2, 4) * shape).astype(int),
                 bottom=np.where(east, 10.0, 40.0) * shape)


def test_the_depth_in_the_cell_of_the_stage(tmp_path, monkeypatch):
    """The term carries three particles a fifth of a cell, over a bottom step from the second
    stage on.  There the second layer is 10 m thick, not 20 m: a particle six tenths down in it
    is at 16 m, not at 22 m.  One below the floor keeps its depth at the trial points and ends
    on the bed.  Mutant: the depth measured in the start cell -> red."""
    mesh, vel, *_ = _bottom_step(tmp_path, monkeypatch)
    start = make_state(np.full(3, 0.95 * H), np.full(3, 0.5 * H), np.array([22.0, 60.0, 5.0]))
    terms = Recorder("rk4", add=0.2 * M / 600.0)
    end = _step("rk4", start, vel, mesh, terms)
    np.testing.assert_array_equal(terms.depths[0], start.z)
    np.testing.assert_allclose(terms.depths[1:], [[16.0, 60.0, 5.0]] * 3, rtol=1e-12)
    np.testing.assert_allclose(end.z, [16.0, 20.0 - BED_GAP, 5.0], rtol=1e-12)
    np.testing.assert_allclose(end.lon / H, 1.15, rtol=1e-6)
    assert (end.status == ALIVE).all()


# ---------------------------------------------------------------------------
# the end of a step
# ---------------------------------------------------------------------------

def test_over_a_bottom_step(tmp_path, monkeypatch):
    """Long waves over still water carry particles from 80 m of water over a ledge three cells
    wide with the floor at 20 m.  There the one of 5 m stays at 5 m, the one of 22 m is at 16 m
    (six tenths down its layer) and the one of 60 m lies on the bed, 1 mm above the floor.  All
    three go on, with the drift of the depth they have now.
    Mutants, each red: no projection (60 m, below the floor); the floor in place of the bed."""
    lev = np.full((2 * N, 2 * N), 4)
    lev[N + 3:N + 6] = 2
    _case(tmp_path, monkeypatch, REST, levels=lev, bottom=0.5 * contract.DZ[lev - 1],
          dt_file=4 * SPAN)
    more = _waves(tmp_path, 0.3, 0.0, 20.0, 14.0, "monochromatic", n=5)
    seeds = np.array([[2.7, 5.5, 5.0], [2.7, 5.5, 22.0], [2.7, 5.5, 60.0]])
    x, _, out, _ = _run(_config(tmp_path, "ledge", seeds, more, n_steps=20, three_d=True))
    assert (out["status"] == ALIVE).all()
    z = np.column_stack([seeds[:, 2], out["z"]])
    ledge = (x > 3.0) & (x < 6.0)
    assert (ledge.sum(axis=1) >= 8).all() and not ledge[:, 0].any()
    for p, (deep, shallow) in enumerate([(5.0, 5.0), (22.0, 16.0), (60.0, 20.0 - BED_GAP)]):
        np.testing.assert_allclose(z[p, ledge[p]], shallow, rtol=0, atol=1e-10)
        np.testing.assert_allclose(z[p, x[p] < 3.0], deep, rtol=0, atol=1e-10)
    inside = ledge[:, :-1] & ledge[:, 1:]
    want = [0.3 * _monochromatic(d, 0.3, _transport(20.0, 14.0)) * DT for d in z[:, :-1][inside]]
    np.testing.assert_allclose(np.diff(x, axis=1)[inside] * M * math.cos(math.radians(5.5 * H)),
                               want, rtol=1e-9)


def test_without_wind_nothing_changes(tmp_path):
    """A wind of 0 beside a run without modules, in a rotating flow over uneven ground: the
    particles that never were below their bed or on land hold the same bytes.  Those released
    below the bed come to it in the first step.
    Mutant: the stages read in the start cell (``elems`` of the first stage) -> red."""
    lev, bottom = _write(tmp_path, Flow.rotation(2e-6), three_d=True, dt_file=SPAN)
    rng = np.random.default_rng(0)
    seeds = np.column_stack([rng.uniform(-22.0, 22.0, (3000, 2)), rng.uniform(0.0, 95.0, 3000)])
    *_, calm, _ = _run(_config(tmp_path, "calm", seeds, _wind(tmp_path, 0.0, 0.0), three_d=True))
    x, y, bare, _ = _run(_config(tmp_path, "bare", seeds, {}, three_d=True))

    cell = tuple(np.floor(p).astype(int) + N for p in (x, y))
    bed = np.where(lev > 0, ZW[lev - 1] + bottom - BED_GAP, np.nan)[cell]    # NaN on land
    z = np.column_stack([seeds[:, 2], bare["z"]])
    free = (z <= bed).all(axis=1)
    assert free.sum() > 1900 and (x[free, 0] != x[free, -1]).sum() > 1200
    for name in ("lon", "lat", "z", "vel_u", "vel_v", "vel_w", "status"):
        np.testing.assert_array_equal(calm[name][free], bare[name][free], err_msg=name)
    below = z[:, 0] > bed[:, 0] + BED_GAP
    assert below.sum() > 500
    np.testing.assert_array_equal(calm["lon"][below, 0], bare["lon"][below, 0])
    np.testing.assert_allclose(calm["z"][below, 0], bed[below, 0], rtol=1e-14)


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------

def test_a_lock_has_no_3d_side_step(tmp_path, monkeypatch):
    """The generic driver takes the terms, not a velocity lock.  Mutant: the check dropped ->
    red (the lock would be passed over in silence)."""
    mesh, vel, *_ = _mesh(tmp_path, monkeypatch, bottom=40.0)
    terms = Recorder("rk4")
    terms.lock = SimpleNamespace(alpha=np.zeros(1), time_dir=1.0, all_masked=np.zeros(1, np.uint8))
    with pytest.raises(ValueError, match="a velocity lock has no 3-D step with velocities on the "
                                         "cell sides in this version"):
        _step("rk4", make_state([0.02], [0.02], [5.0]), vel, mesh, terms)
    assert not terms.depths


def test_what_a_3d_run_takes(tmp_path, capsys):
    """Another module is refused by the run and by ``kelp info`` with the list of those that
    run, wind and waves among them.  Mutant: the text of the row as before -> red."""
    _write(tmp_path, REST, three_d=True, dt_file=SPAN)
    more = _wind(tmp_path, 5.0, 0.0)
    more["modules"]["oil"] = {
        "rho_kgm3": 880, "mu_pas": 0.05, "sigma_ow": 0.022, "temp_var": "temp", "salt_var": "salt",
        "evaporation": "none", "windage": 0, "entrainment": False}
    _refused(_config(tmp_path, "oil", [[0.5, 0.5, 0.0]], more, three_d=True), capsys,
             "module 'oil", "row 'side_3d': with velocities on the cell sides a 3-D run takes "
             "buoyancy, dvm, biofouling, regulated_sinking, bgc_traits, windage and stokes")


# ---------------------------------------------------------------------------
# configured runs
# ---------------------------------------------------------------------------

def _xyz(x, y, z):
    return np.column_stack([x, y, np.broadcast_to(z, np.shape(x))])


def _with(more, *others):
    """The modules and data sections of several of them together."""
    out = {"modules": dict(more["modules"]), "data": {"aux_streams": dict(
        more["data"]["aux_streams"])}}
    for other in others:
        out["modules"].update(other.get("modules", {}))
        out["data"]["aux_streams"].update(other.get("data", {}).get("aux_streams", {}))
    return out


def _bytes_equal(got, want, names=("lon", "lat", "z", "vel_u", "vel_v", "vel_w", "status")):
    for name in names:
        np.testing.assert_array_equal(got[name], want[name], err_msg=name)


@pytest.mark.parametrize("scheme,module", [("euler", "stokes"), ("rk2", "windage"),
                                           ("rk4", "stokes"), ("rk4", "windage")])
def test_at_the_surface_3d_is_2d(tmp_path, scheme, module):
    """A uniform current, and a wind (or Stokes drift) that turns between its records, over a
    flat floor: a particle at the surface goes the way of the 2-D run.
    The vertical velocity of the uniform current is round-off, 1e-14 m of depth; the profile of
    the Stokes drift falls with the square root of the depth, so there that is 1e-8 m/s.
    Mutant: the term of the first stage at every stage -> red in ``rk2`` and ``rk4``."""
    u, v = _ramp(9.0, 3.0), _ramp(-4.0, 8.0)
    runs = []
    for three_d in (False, True):
        folder = tmp_path / str(three_d)
        _write(folder, Flow.uniform(-0.2, 0.25), three_d=three_d, flat=True, dt_file=SPAN)
        if module == "windage":
            more = _wind(folder, u, v)
        else:
            sd.wave_file(folder / "waves.nc", T0 + SPAN * np.arange(2),
                         lambda *a: FACTOR * u(*a), lambda *a: FACTOR * v(*a), 2.0, 6.0, **GRID)
            roles = sd.WAVE_ROLES if three_d else {"ust0": "ust0", "vst0": "vst0"}
            more = {"modules": {"stokes": {"stream": "waves"}}, "data": {"aux_streams": {
                "waves": sd.stream(folder / "waves.nc", roles)}}}
        seeds = _xyz(*TILES.T, 0.0) if three_d else TILES
        runs.append(_run(_config(folder, "surface", seeds, more, three_d=three_d,
                                 integrator=scheme))[:3])
    (x2, y2, flat), (x3, y3, deep) = runs
    np.testing.assert_allclose([x3 * M, y3 * M], [x2 * M, y2 * M], rtol=0,
                               atol=1e-6 if module == "windage" else 1e-3)
    for name in ("vel_u", "vel_v"):
        np.testing.assert_allclose(deep[name], flat[name], rtol=0,
                                   atol=1e-12 if module == "windage" else 1e-7)
    np.testing.assert_allclose(deep["z"], 0.0, rtol=0, atol=1e-12)
    assert (deep["status"] == ALIVE).all() and (flat["status"] == ALIVE).all()
    assert np.abs(x3[:, -1] - x3[:, 0]).min() * M > 100.0


@pytest.mark.parametrize("sinking", [False, True])
def test_the_coast_ends_the_same_particles_as_in_2d(tmp_path, sinking):
    """Wind onto a shore, an island and the open southern edge: at the surface the same
    particles end in the same step as in 2-D, where that step began, with and without
    ``buoyancy`` (speed 0).  Off the shore a particle at 5 m, below the taper, stays.
    Mutant: no coast rule in 3-D -> red."""
    seeds = np.array([[-22.5, 5.5], [-20.7, -21.4], [5.5, -23.99], [5.5, 5.5]])
    n, runs = 10, []
    for three_d in (False, True):
        folder = tmp_path / str(three_d)
        _write(folder, REST, three_d=three_d, flat=True, dt_file=2 * SPAN)
        more = _wind(folder, -10.0, -1.0, n=3)
        if three_d and sinking:
            more["modules"].update(_sinking(0.0))
        rows = np.vstack([_xyz(*seeds.T, 0.0), [-22.5, 5.5, 5.0]]) if three_d else seeds
        runs.append(_run(_config(folder, "shore", rows, more, n_steps=n, three_d=three_d))[:3])
    (x2, y2, flat), (x3, y3, deep) = runs
    for name in ("status", "failure_reason"):
        np.testing.assert_array_equal(deep[name][:4], flat[name], err_msg=name)
    np.testing.assert_allclose([x3[:4] * M, y3[:4] * M], [x2 * M, y2 * M], rtol=0, atol=1e-6)
    _assert_ends(x3, y3, deep, 0, 3)
    _assert_ends(x3, y3, deep, 1, 2)
    assert (deep["status"][2] == OUTSIDE).all() and (deep["status"][3:] == ALIVE).all()
    np.testing.assert_allclose([x3[4] * M, y3[4] * M], [[x3[4, 0] * M] * (n + 1),
                                                       [y3[4, 0] * M] * (n + 1)], rtol=0, atol=1e-6)


def _orca_3d(folder, n, dt):
    """The tripolar-like grid of ``tests/test_nemo_cgrid.py`` (seam and north fold) with two
    layers of 10 m and a current of 0.5 m/s to the north, at rest in time."""
    g, flon, flat, tmask, e2u, e1v, u, v = _orca_fields("F", True)
    ny, nx = g.raw.raw_shape
    times = np.datetime64("2020-01-01", "ns") + np.array([0, int(n * dt)]) * np.timedelta64(1, "s")
    deep = lambda a: np.stack([np.stack([strip(a, True)] * 2)] * 2)
    xr.Dataset({"ssh": (("time_counter", "y", "x"), np.zeros((2, ny, nx)))},
               coords={"time_counter": times}).to_netcdf(folder / "EXP_grid_T.nc")
    for grid, name, a in (("U", "uo", u), ("V", "vo", v)):
        xr.Dataset({name: (("time_counter", "depth" + grid.lower(), "y", "x"), deep(a))},
                   coords={"time_counter": times}).to_netcdf(folder / f"EXP_grid_{grid}.nc")
    d2 = lambda a: (("y", "x"), strip(a, True))
    d3 = lambda a: (("z", "y", "x"), np.stack([strip(a, True)] * 2))
    ten, e1t = np.full(tmask.shape, 10.0), np.full(tmask.shape, 3e4)
    xr.Dataset({"tmask": d3(tmask), "nav_lon": (("y", "x"), g.xy["T"][0]),
                "nav_lat": (("y", "x"), g.xy["T"][1]), "glamf": d2(flon), "gphif": d2(flat),
                "e2u": d2(e2u), "e1v": d2(e1v), "e1t": d2(e1t), "e2t": d2(e1t),
                "e3t_1d": (("z",), np.full(2, 10.0)), "e3t_0": d3(ten), "e3u_0": d3(ten),
                "e3v_0": d3(ten)}).to_netcdf(folder / "mesh_mask.nc")


@pytest.mark.parametrize("rotation", [None, "fesom2"])
def test_frames_in_3d(tmp_path, rotation):
    """A current to the north and the wind take particles across the seam and the fold, where
    the axes of the grid turn round; also in a rotated frame.  At 5 m, half of the taper, the
    wind counts half.  Mutant: the stream vector not rotated -> red with ``fesom2``."""
    dt, n = 1800.0, 60
    seeds = np.array([[1.4, -0.4, 0.0], [0.3, -0.4, 0.0], [1.4, -0.4, 5.0]])
    _orca_3d(tmp_path, n, dt)
    wind = (5.0, 10.0)
    more = _wind(tmp_path, *wind, n=6)
    more["modules"]["windage"]["depth"] = 10.0
    np.savetxt(tmp_path / "s.dat", seeds, fmt="%.17g")
    raw = {"mode": {"Fdrift2D": False, "Fdrift3D": True},
           "numerics": {"dt": dt, "integrator": "rk4", "temporal_interp": True},
           "mesh": {"type": "nemo", "nemo_grid": "cgrid", "meshpath": "mesh_mask.nc"},
           "data": {"ncinput": "EXP_grid_T.nc", "inicloud": "s.dat", "time_averaging": "instant",
                    "output_path": "seam.zarr", **more["data"]},
           "modules": more["modules"], "time": {"start_time_idx": 0, "n_steps": n}}
    if rotation:
        raw["mesh"]["rotation"] = rotation
    (tmp_path / "seam.yaml").write_text(yaml.safe_dump(raw))
    x, y, out, _ = _run(tmp_path / "seam.yaml")
    assert (out["status"] == ALIVE).all()
    share = np.array([1.0, 1.0, 0.5])
    want = _integrate("rk4", seeds[:, :2] / H, lambda t: (
        FACTOR * wind[0] * share, 0.5 + FACTOR * wind[1] * share), n, dt)
    assert (y[:2, -1] * H > 0.3).all() and y[2, -1] * H > 0.1      # y = 0 is the seam and the fold
    np.testing.assert_allclose([x * H, y * H], want * H, rtol=0, atol=2e-3)
    np.testing.assert_allclose(out["z"], np.repeat(seeds[:, 2:], n, axis=1), rtol=0, atol=1e-6)


def test_beside_other_modules(tmp_path, monkeypatch):
    """``buoyancy`` of speed 0 changes no byte.  A sinking one acts after the drift, which is
    that of the start depth, and stops on the floor of the cell the drift ends in.  A
    ``SURFACED`` particle gets the whole wind.  Wind and waves add; a relative wind is that of
    the wind over the current."""
    lat_m = M * math.cos(math.radians(0.5 * H))
    # speed 0, a rotating flow over uneven ground
    a = tmp_path / "zero"
    _write(a, Flow.rotation(2e-6), three_d=True, dt_file=SPAN)
    rng = np.random.default_rng(1)
    seeds = np.column_stack([rng.uniform(-22.0, 22.0, (500, 2)), rng.uniform(0.0, 12.0, 500)])
    wind = _wind(a, 7.0, -5.0)
    wind["modules"]["windage"]["depth"] = 10.0
    *_, alone, _ = _run(_config(a, "alone", seeds, wind, three_d=True))
    wind["modules"].update(_sinking(0.0))
    *_, beside, _ = _run(_config(a, "beside", seeds, wind, three_d=True))
    _bytes_equal(beside, alone)

    # sinking, over a bottom step
    b = tmp_path / "sink"
    _bottom_step(b, monkeypatch)
    more = _wind(b, 10.0, 0.0)
    more["modules"]["windage"]["depth"] = 10.0
    more["modules"].update(_sinking(0.05))
    x, _, out, _ = _run(_config(b, "sink", [[0.95, 0.5, 5.0], [0.5, 0.5, 5.0]], more,
                                n_steps=1, three_d=True))
    np.testing.assert_allclose((x[:, 1] - x[:, 0]) * lat_m, 0.5 * 0.3 * DT, rtol=1e-6)
    assert x[0, 1] > 1.0 > x[1, 1]
    np.testing.assert_allclose(out["z"][:, 0], [20.0 - BED_GAP, 100.0 - BED_GAP], rtol=1e-12)
    monkeypatch.undo()

    # rising to the surface
    c = tmp_path / "rise"
    _write(c, REST, three_d=True, flat=True, dt_file=SPAN)
    more = _wind(c, 10.0, 0.0)
    more["modules"]["windage"]["depth"] = 10.0
    rise = _sinking(-0.01)
    rise["buoyancy"]["surface_outcome"] = "to_surfaced"
    more["modules"].update(rise)
    x, _, out, _ = _run(_config(c, "rise", [[0.5, 0.5, 5.0]], more, n_steps=2, three_d=True))
    assert (out["status"] == int(ParticleStatus.SURFACED)).all() and (out["z"] == 0.0).all()
    np.testing.assert_allclose(np.diff(x[0]) * lat_m, [0.5 * 0.3 * DT, 0.3 * DT], rtol=1e-6)

    # wind and waves, to the north
    wind = _wind(c, 0.0, 8.0)
    wind["modules"]["windage"]["depth"] = 10.0
    waves = _waves(c, 0.0, 0.1, 2.0, 6.0, "phillips")
    both = _with(wind, waves)
    both["modules"]["windage"] = {**both["modules"]["windage"], "stokes_attribution": "unknown"}
    seeds = _xyz(np.full(4, 0.5), np.full(4, 0.5), [0.0, 0.05, 2.0, 5.0])
    got = {}
    for tag, m in (("wind", wind), ("waves", waves), ("both", both)):
        _, y, out, _ = _run(_config(c, tag, seeds, m, three_d=True))
        got[tag] = (y[:, -1] - y[:, 0]) * M, out["vel_v"]
    assert got["wind"][0].min() > 100.0 and got["waves"][0].min() > 100.0
    for k, atol in ((0, 1e-8), (1, 1e-15)):
        np.testing.assert_allclose(got["both"][k], got["wind"][k] + got["waves"][k], rtol=0,
                                   atol=atol)

    # relative wind over a current
    d = tmp_path / "relative"
    _write(d, Flow.uniform(-0.2, 0.25), three_d=True, flat=True, dt_file=SPAN)
    more = _wind(d, 10.0, -6.0)
    more["modules"]["windage"].update(depth=10.0, relative_wind=True)
    seeds = [[0.5, 0.5, 0.0], [0.5, 0.5, 5.0]]
    *_, bare, _ = _run(_config(d, "bare", seeds, {}, n_steps=1, three_d=True))
    *_, out, _ = _run(_config(d, "relative", seeds, more, n_steps=1, three_d=True))
    share = np.array([1.0, 0.5]) * FACTOR
    for name, w in (("vel_u", 10.0), ("vel_v", -6.0)):
        cur = bare[name][:, 0]
        assert (np.abs(cur) > 0.1).all()
        np.testing.assert_allclose(out[name][:, 0], cur + share * (w - cur), rtol=1e-12)


def test_beside_mixing(tmp_path, monkeypatch):
    """One step with ``Kh`` and a constant ``A_z``: the drift with the term, the depth put on
    the bed of the cell it ends in, then the horizontal kick from there and the vertical kick
    in the cell of its end, each from its draw.  ``buoyancy`` of speed 0, whose column step
    makes the vertical kick, changes no byte.  Mutant: the projection after the kicks -> red."""
    _bottom_step(tmp_path, monkeypatch)
    more = _waves(tmp_path, 0.3, 0.0, 20.0, 14.0, "monochromatic")
    P = 300
    seeds = _xyz(np.full(P, 0.97), np.linspace(-5.0, 5.0, P), np.tile([5.0, 60.0], P // 2))
    kh, az = 10.0, 1e-2
    mixing = {"diffusion": {"enabled": True, "scheme": "uniform", "kh_zonal": kh,
                            "kh_meridional": kh, "seed": 0, "az_enabled": True, "az_const": az}}

    def one(tag, modules, **numerics):
        m = {**more, "modules": modules}
        return _run(_config(tmp_path, tag, seeds, m, n_steps=1, three_d=True, integrator="euler",
                            **numerics))
    xd, yd, drift, _ = one("drift", more["modules"])
    x, y, out, _ = one("mixed", more["modules"], **mixing)
    lon, lat, z = xd[:, 1] * H, yd[:, 1] * H, drift["z"][:, 0]
    shallow = xd[:, 1] > 1.0
    deep_seed = seeds[:, 2] == 60.0
    assert shallow[deep_seed].all()
    np.testing.assert_allclose(z[deep_seed], 20.0 - BED_GAP, rtol=1e-12)

    lon_k, lat_k = _draws(make_state(lon, lat), kh, DT)
    there = lon_k > H                                   # east of the step: the floor at 20 m
    done = z <= np.where(there, 20.0, 100.0) - BED_GAP
    lon_end = np.where(done, lon_k, lon)
    np.testing.assert_allclose(x[:, 1] * H, lon_end, rtol=0, atol=1e-12)
    np.testing.assert_allclose(y[:, 1] * H, np.where(done, lat_k, lat), rtol=0, atol=1e-12)
    bed = np.where(lon_end > H, 20.0, 100.0) - BED_GAP
    want = np.array([_one_kick(z[i], az, 0.0, DT, i, bed[i])[1] for i in range(P)])
    np.testing.assert_allclose(out["z"][:, 0], want, rtol=1e-12)
    # some leave the shallow side and go deeper than its floor
    assert ((lon > H) & (lon_end < H) & (want > 20.0)).sum() >= 10

    _, _, beside, _ = one("column", {**more["modules"], **_sinking(0.0)}, **mixing)
    _bytes_equal(beside, out)


def test_there_and_back(tmp_path):
    """Forward and back again with a uniform current and a wind that turns, the taper down to
    10 m: every particle returns to its start.  Mutant: the term without the sign of the time
    -> red."""
    _write(tmp_path, Flow.uniform(-0.1, 0.15), three_d=True, flat=True, dt_file=SPAN)
    more = _wind(tmp_path, _ramp(9.0, 3.0), _ramp(-4.0, 8.0))
    more["modules"]["windage"]["depth"] = 10.0
    seeds = _xyz(*TILES.T, np.tile([0.0, 2.0, 5.0, 12.0], 2))
    x, y, fwd, _ = _run(_config(tmp_path, "forward", seeds, more, three_d=True))
    assert (fwd["status"] == ALIVE).all()
    assert np.hypot(x[:, -1] - x[:, 0], y[:, -1] - y[:, 0]).min() * M > 1000.0
    back = {**more, "mode": {"track_failure_reason": True, "time_dir": -1.0},
            "time": {"start_date": "2020-01-01T06:00", "n_steps": 6}}
    ends = _xyz(x[:, -1], y[:, -1], fwd["z"][:, -1])
    xb, yb, bwd, _ = _run(_config(tmp_path, "backward", ends, back, three_d=True))
    assert (bwd["status"] == ALIVE).all()
    miss = np.hypot(xb[:, -1] - x[:, 0], yb[:, -1] - y[:, 0]) * M
    assert miss.max() < 1e-3, miss.max()
    np.testing.assert_allclose(bwd["z"][:, -1], seeds[:, 2], rtol=0, atol=1e-9)


def test_cut_and_split(tmp_path):
    """Wind, waves with a hole and ``Kh`` in a rotating flow: a run resumed after step 3, two
    shards, 8 threads and the background reading write the bytes of the whole run, the count of
    missing wave steps included."""
    _write(tmp_path, Flow.rotation(2e-6), three_d=True, dt_file=SPAN)
    box = (0.4, 3.0, -3.0, 3.0)
    sd.wave_file(tmp_path / "waves.nc", T0 + SPAN / 2 * np.arange(3), 0.1, _ramp(0.0, 0.2), 2.0,
                 6.0, masks={"ust0": box, "vst0": box}, **GRID)
    more = _wind(tmp_path, _ramp(9.0, 3.0), _ramp(-4.0, 8.0))
    more["modules"]["windage"].update(depth=10.0, stokes_attribution="unknown")
    more["modules"]["stokes"] = {"stream": "waves"}
    more["data"]["aux_streams"]["waves"] = sd.stream(tmp_path / "waves.nc", sd.WAVE_ROLES)
    rng = np.random.default_rng(2)
    seeds = np.column_stack([rng.uniform(-15.0, 15.0, (40, 2)), rng.uniform(0.0, 9.0, 40)])
    kick = {"diffusion": {"enabled": True, "scheme": "uniform", "kh_zonal": 10.0,
                          "kh_meridional": 10.0, "seed": 4}}
    names = ("lon", "lat", "z", "vel_u", "vel_v", "vel_w", "status", "stokes_missing_steps")

    def run(tag, threads=1, rows=seeds, header="", **numerics):
        path = _config(tmp_path, tag, rows, more, three_d=True, **kick, **numerics)
        if header:
            seed_file = tmp_path / f"{tag}.dat"
            seed_file.write_text(header + seed_file.read_text())
        before = numba.get_num_threads()
        numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
        try:
            out = dict(_run(path)[2])
        finally:
            numba.set_num_threads(before)
        with xr.open_zarr(tmp_path / f"{tag}.zarr", decode_times=False) as ds:
            out["stokes_missing_steps"] = ds["stokes_missing_steps"].values
        return out
    whole = run("whole", prefetch_background=0)
    missing = whole["stokes_missing_steps"]
    assert (whole["status"] == ALIVE).all()
    assert (missing > 0).sum() > 5 and (missing == 0).sum() > 5
    for tag, kw in (("cut", {"resume": "auto", "stop_every": 3}), ("threads", {"threads": 8}),
                    ("ahead", {"prefetch_background": 2})):
        _bytes_equal(run(tag, **kw), whole, names)
    parts = [run("first", rows=seeds[:17], header="# kelp particle_offset 0\n"),
             run("second", rows=seeds[17:], header="# kelp particle_offset 17\n")]
    _bytes_equal({k: np.concatenate([p[k] for p in parts]) for k in names}, whole, names)


@pytest.mark.parametrize("what,words", [
    ("oil", ("module 'oil", "row 'side_3d'")),
    ("sea_ice", ("module 'sea_ice", "row 'side_3d'")),
    ("beaching", ("beaching",)),
    ("rk45", ("row 'rk45'",)),
    ("wind_fraction", ("wind_fraction", "refused in 3-D")),
])
def test_what_stays_refused(tmp_path, capsys, what, words):
    """Beside ``windage`` in 3-D, refused by the run and by ``kelp info``, before any output."""
    _write(tmp_path, REST, three_d=True, dt_file=SPAN)
    more = _wind(tmp_path, 5.0, 0.0)
    numerics = {}
    if what == "oil":
        more["modules"]["oil"] = {
            "rho_kgm3": 880, "mu_pas": 0.05, "sigma_ow": 0.022, "temp_var": "temp",
            "salt_var": "salt", "evaporation": "none", "windage": 0, "entrainment": False}
    elif what == "sea_ice":
        more["modules"]["sea_ice"] = {"mode": "pure", "conc_var": "a_ice"}
    elif what == "beaching":
        numerics["beaching"] = {"enabled": True, "criteria": ["coastal_element"]}
    elif what == "rk45":
        numerics["integrator"] = "rk45"
    else:
        more["modules"] = {"stokes": {"source": "wind_fraction", "stream": "atmos",
                                      "wind_fraction": 0.015}}
    path = _config(tmp_path, what, [[0.5, 0.5, 0.0]], more, three_d=True, **numerics)
    if what != "beaching":
        return _refused(path, capsys, *words)
    # the step's own list of what it lacks: a NotImplementedError in the run
    capsys.readouterr()
    assert kelp(["info", str(path)]) == 1
    err = capsys.readouterr().err
    with pytest.raises(NotImplementedError) as why:
        run_tracking(load_config(str(path)))
    for text in (err, str(why.value)):
        assert "do not support: beaching" in text, text
    assert not path.with_suffix(".zarr").exists()
