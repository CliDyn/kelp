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

import numpy as np
import pytest

from kelp.core.mesh import find_nearest_nodes
from kelp.core.particles import make_state
from kelp.numerics.integrators import euler_step, rk2_step, rk4_step
from kelp.numerics.side_velocity import BED_GAP, interp_side_velocity_3d
from tests import _side_reader, _surface_drift_synth as sd
from tests import test_side_reader_contract as contract
from tests.test_side_diffusion import _mesh
from tests.test_side_drift import (ALIVE, DT, GRID, SPAN, T0, TILES, _config, _integrate, _refused,
                                   _run, _wind, the_reader)  # noqa: F401  (registers the reader)
from tests.test_side_modules import _case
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
