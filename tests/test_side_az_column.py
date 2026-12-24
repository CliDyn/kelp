"""The vertical ``A_z`` kick of runs with a vertical physics module on meshes with velocities on
the cell sides (``mesh.sides``).

With such a module the kick is made in the column step (``engine/column.py``) and no more in the
step function; both give the same numbers.  ``STILL`` is ``buoyancy`` at speed 0: the column step
runs and moves nothing of its own.  The meshes are lattices of the small reader of
``tests/_side_reader.py`` with a sea floor given in each test, the runs go through YAML.
"""
import math

import numpy as np
import pytest
import xarray as xr

from kelp.core.geometry import METERS_PER_DEG_LAT
from kelp.core.particles import ParticleStatus, make_state
from kelp.engine import preflight as engine_preflight
from kelp.engine import capabilities, registry
from kelp.numerics.side_velocity import BED_GAP
from tests import test_side_reader_contract as contract
from tests._shelf_case import kelp, line
from tests._stage2_modules import BedProbe
from tests.test_side_diffusion import (REST, _basin, _draws, _exact, _mixing, _one_kick,
                                       _where, _with_az)
from tests.test_side_modules import _case, _sinking
from tests.test_side_reader_contract import two_names  # noqa: F401  (registers the reader)

N, H = contract.N, contract.H
ALIVE, OUTSIDE, SURFACED, SETTLED = (int(getattr(ParticleStatus, n)) for n in (
    "ALIVE", "OUTSIDE", "SURFACED", "SETTLED"))
STILL = _sinking(0.0)
#: a module without a vertical term: the kick stays in the step function, the coast rule runs
LIGHT = {"bgc_traits": {"m0": 1e-6}}


def _yaml(folder, tag, seeds, *, dt, n_steps=1, modules=None, numerics=None, **diffusion):
    """The configuration of an Euler run with ``diffusion`` (none: without the block) of
    particles released at ``seeds``: degrees and metres, kept to the last digit."""
    path = contract._yaml(folder, "sidea", tag, dt=dt, n_steps=n_steps, three_d=True, numerics={
        "dt": dt, "integrator": "euler", "temporal_interp": True, **(numerics or {}),
        **(_mixing(**diffusion) if diffusion else {})}, modules=modules or {})
    np.savetxt(folder / f"{tag}.dat", np.atleast_2d(seeds), fmt="%.17g")
    return path


def _run(*args, **kw):
    """The trajectories of the run :func:`_yaml` describes."""
    return contract._track(_yaml(*args, **kw))[2]


def _same(a, b, names=("lon", "lat", "z", "status")):
    for name in names:
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)


# ---------------------------------------------------------------------------
# the kick in the column step
# ---------------------------------------------------------------------------

def test_a_particle_takes_the_column_it_was_kicked_into(tmp_path, monkeypatch):
    """300 m west of a side: west of it four layers with ``A_z`` = 1e-3, east of it one layer
    of 9 m with 4e-3 at the surface.  Each particle gets the vertical kick of the cell its own
    horizontal draw puts it into, wherever the kick is made.
    Mutants, each red: the cell of before the horizontal kick, in ``apply_side_kicks`` or (with
    ``state_pre``) in the column step; the nearest node as the column."""
    lev, bottom = np.full((2 * N, 2 * N), 4), np.full((2 * N, 2 * N), 40.0)
    lev[N:], bottom[N:] = 1, 9.0
    az = np.full((4, 2 * N, 2 * N), 1e-3)
    az[0, N:] = 4e-3
    _case(tmp_path, monkeypatch, REST, levels=lev, bottom=bottom, fields={"avt": (az, "m2 s-1")})
    P = 200
    lon = _exact(np.full(P, -300.0 / METERS_PER_DEG_LAT))
    lat = np.full(P, 0.5 * H)
    seeds = np.column_stack([lon, lat, np.full(P, 8.0)])
    lon1, lat1 = _draws(make_state(lon, lat, seeds[:, 2]), 100.0, 600.0)
    east = lon1 > 0.0
    assert 20 <= east.sum() < 100
    # the columns of the two cells: the line to 0 at the floor, 100 m and 9 m
    field = np.array([[1e-3] * 4 + [0.0], 4e-3 * ((9.0 - contract.ZW) / 9.0)]).T.copy()
    floors = np.array([100.0, 9.0])
    z1 = [_one_kick(8.0, contract.ZW, field[:, c], 300.0, i, floors[c] - BED_GAP, n=2)[1]
          for i, c in enumerate(east.astype(int))]
    runs = [_run(tmp_path, f"run{k}", seeds, dt=600, modules=m, kh_zonal=100.0,
                 kh_meridional=100.0, az_enabled=True, var_az="avt")
            for k, m in enumerate((None, LIGHT, STILL))]
    for name, want in (("lon", lon1), ("lat", lat1)):
        np.testing.assert_array_equal(runs[0][name][:, 0], want, err_msg=name)
    np.testing.assert_allclose(runs[0]["z"][:, 0], z1, rtol=1e-11)
    for other in runs[1:]:
        _same(other, runs[0])


@pytest.mark.parametrize("kh", [0.0, 50.0])
@pytest.mark.parametrize("keys", [{}, {"az_dt_sub_max": 700.0}])
def test_the_two_places_give_the_same_numbers(tmp_path, monkeypatch, kh, keys):
    """A field over an uneven floor and a current across it, ten steps: the runs with the kick
    in the column step and in the step function hold the same bytes, also for the particles
    that the current brings into a shallower cell, under its bed.
    Mutants, each red: the depth at the nodes as the floor; no projection."""
    rng = np.random.default_rng(21)
    lev = rng.integers(1, 5, (2 * N, 2 * N))
    bottom = (0.3 + 0.6 * rng.random(lev.shape)) * contract.DZ[lev - 1]
    az = rng.uniform(1e-4, 1e-2, (4, 2 * N, 2 * N))
    lev, floor = _case(tmp_path, monkeypatch, contract.Flow.uniform(0.3, 0.1), levels=lev,
                       bottom=bottom, fields={"avt": (az, "m2 s-1")})
    P = 2000
    x, y = rng.uniform(-12, 8, (2, P))
    bed = floor[tuple(np.floor(p).astype(int) + N for p in (x, y))]
    seeds = np.column_stack([x * H, y * H, rng.uniform(0.0, 1.0, P) * (bed - 0.01)])
    runs = [_run(tmp_path, f"run{k}", seeds, dt=3600, n_steps=10, modules=m, kh_zonal=kh,
                 kh_meridional=kh, az_enabled=True, var_az="avt", **keys)
            for k, m in enumerate((None, LIGHT, STILL))]
    assert (runs[0]["status"] == ALIVE).all()
    for other in runs[1:]:
        _same(other, runs[0])
    out = runs[0]
    beds = np.stack([floor[_where(make_state(out["lon"][:, k], out["lat"][:, k]))]
                     for k in range(10)], axis=1) - BED_GAP
    assert (out["z"] <= beds).all()
    before = np.column_stack([seeds[:, 2], out["z"][:, :-1]])
    assert (before > beds + 1.0).any(axis=1).sum() >= 20


def test_a_grain_held_under_mixing_is_known_as_held(tmp_path, monkeypatch):
    """Sinking, both kicks and a current over an uneven floor: the input ``on_bed`` of the next
    step names exactly the particles the column step left at the bed.
    Mutant: the column step holds them at the floor itself -> red."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(BedProbe)
    monkeypatch.setattr(capabilities, "ROWS",
                        tuple(row for row in capabilities.ROWS if row.row_id != "side_3d"))
    rng = np.random.default_rng(22)
    lev = rng.integers(2, 5, (2 * N, 2 * N))
    bottom = (0.3 + 0.6 * rng.random(lev.shape)) * contract.DZ[lev - 1]
    lev, floor = _case(tmp_path, monkeypatch, contract.Flow.uniform(0.3, 0.1), levels=lev,
                       bottom=bottom, fields={"avt": (np.full((4,) + lev.shape, 1e-3), "m2 s-1")})
    x, y = rng.uniform(-12, 8, (2, 400))
    seeds = np.column_stack([x * H, y * H, floor[_where(make_state(x * H, y * H))] - 1.0])
    out = _run(tmp_path, "run", seeds, dt=3600, n_steps=8, modules={
        **_sinking(1e-3), "bed_probe": {}}, kh_zonal=50.0, kh_meridional=50.0, az_enabled=True,
        var_az="avt", az_dt_sub_max=600.0)
    beds = floor[_where(make_state(out["lon"].ravel(), out["lat"].ravel()))] - BED_GAP
    held = (out["z"] == beds.reshape(out["z"].shape))[:, :-1]
    assert held.sum() > 200 and (~held).sum() > 200
    np.testing.assert_array_equal(out["bp_on_bed"][:, 1:], held)


def test_the_modules_see_the_table_and_the_wet_cells(tmp_path, monkeypatch):
    """A last layer thicker than the table (a field of ``A_z`` with one more interface) and a
    mesh with dry cells: the modules' preflight sees the table and the floors of the wet cells,
    in the run and in ``kelp info``."""
    seen = []
    build = engine_preflight.build_context
    monkeypatch.setattr(engine_preflight, "build_context",
                        lambda *a, **kw: seen.append(build(*a, **kw)) or seen[-1])
    lev = np.full((2 * N, 2 * N), 4)
    lev[0] = 0
    _, floor = _case(tmp_path, monkeypatch, REST, levels=lev, bottom=60.0)
    _with_az(tmp_path, [0.06] * 4)
    path = _yaml(tmp_path, "thick", [0.5 * H, 0.5 * H, 110.0], dt=100, modules=STILL,
                 az_enabled=True, var_az="avt")
    for command in ("info", "run"):
        ran = kelp(command, path)
        assert ran.code == 0, ran.err
    assert len(seen) == 2
    for context in seen:
        np.testing.assert_array_equal(context.z_levels, contract.ZW)
        np.testing.assert_array_equal(context.depth, np.full((lev > 0).sum(), 120.0))


#: from runs of the version before the kick: longitude, depth and status after each of two steps
#: (the first particle starts below the floor, without a current)
DRIFTING = [[0.020000000000010232, 0.025399568363525304],
            [0.025399568363525304, 0.0307991368218552],
            [0.023239741018102222, 0.026479482069476035]]
BEFORE = {"clamp_alive": (DRIFTING, [ALIVE] * 2),
          "to_settled": ([[0.020000000000010232] * 2] + DRIFTING[1:], [SETTLED] * 2)}


@pytest.mark.parametrize("bed", ["clamp_alive", "to_settled"])
def test_a_module_run_without_diffusion_keeps_its_depths(tmp_path, monkeypatch, bed):
    """Without a kick the column step gets the depths as they are: a seed 5 m below the floor
    comes to the bed by the outcome of the bed.  Mutant: the projection without a kick -> red
    with ``to_settled`` (the particle stays ALIVE)."""
    _case(tmp_path, monkeypatch, contract.Flow.uniform(0.1, 0.05), levels=2, bottom=12.0)
    seeds = [[0.5 * H, 0.5 * H, z] for z in (27.0, 21.5, 5.0)]
    out = _run(tmp_path, "run", seeds, dt=3600, n_steps=2, modules=_sinking(0.0, bed))
    lon, first = BEFORE[bed]
    np.testing.assert_allclose(out["lon"], lon, rtol=1e-13)
    np.testing.assert_allclose(out["z"], [[21.999] * 2, [21.5] * 2, [5.0] * 2], rtol=1e-14)
    np.testing.assert_array_equal(out["status"], [first, [ALIVE] * 2, [ALIVE] * 2])


def test_a_sinking_grain_under_mixing(tmp_path, monkeypatch):
    """Sinking at 1 mm/s against ``A_z`` = 1e-2 m2/s in 60 m of water: the profile
    ``exp(w z / A_z)``, 63.4 % of the grains in the lowest 10 m.
    Mutant: the kick made in the step function too (``hand_over_kick``) -> red."""
    _case(tmp_path, monkeypatch, REST, bottom=30.0, dz=[10.0, 20.0, 30.0], dt_file=5 * 86400)
    P = 5000
    seeds = np.tile([0.5 * H, 0.5 * H, 30.0], (P, 1))
    out = _run(tmp_path, "run", seeds, dt=3600, n_steps=120, modules=_sinking(1e-3),
               numerics={"output_freq": 120}, az_enabled=True, az_const=1e-2, az_dt_sub_max=60.0)
    z = out["z"][:, -1]
    assert (out["status"][:, -1] == ALIVE).all() and z.max() <= 60.0 - BED_GAP
    share = (1.0 - math.exp(-1.0)) / (1.0 - math.exp(-6.0))
    assert abs((z > 50.0).mean() - share) < 0.03


def test_surfaced_and_settled(tmp_path, monkeypatch):
    """Both kicks in a flow with W down at the surface, 1.8 m in a step.  A particle that rose to
    the surface stays at exactly 0 and SURFACED while ``Kh`` moves it, also over cells 1 m deep,
    and never onto land, where the kick is not done; one that settled moves no more at all.
    Mutants, each red: SURFACED and SETTLED particles kicked in the column step; the mask of the
    SURFACED ones not handed to the horizontal kick."""
    lev, bottom = np.full((2 * N, 2 * N), 4), np.full((2 * N, 2 * N), 40.0)
    lev[N], bottom[N] = 1, 1.0
    lev[N + 1:] = 0
    lev[N - 1, N - 1] = 0
    lev, _ = _case(tmp_path, monkeypatch, contract.Flow.spreading(3e-5), levels=lev, bottom=bottom)
    P, near = 300, 300.0 / METERS_PER_DEG_LAT
    seeds = np.tile([-near, near, 2.0], (P, 1))
    kicks = {"kh_zonal": 100.0, "kh_meridional": 100.0, "az_enabled": True, "az_const": 1e-2}
    up = _sinking(-0.004)
    up["buoyancy"]["surface_outcome"] = "to_surfaced"
    out = _run(tmp_path, "up", seeds, dt=600, n_steps=40, modules=up, **kicks)
    status, lon, lat = out["status"], out["lon"], out["lat"]
    assert set(np.unique(status)) <= {ALIVE, SURFACED}
    on = status == SURFACED
    first = on.argmax(axis=1)
    assert on.any(axis=1).mean() > 0.9
    assert all(on[i, k:].all() for i, k in enumerate(first) if on[i, k])
    assert (out["z"][on] == 0.0).all()
    levels = lev[_where(make_state(lon.ravel(), lat.ravel()))].reshape(lon.shape)
    assert (levels > 0).all() and ((levels == 1) & on).any(axis=1).sum() >= 20
    # v = 0: the latitude changes with every kick that is done, and with nothing else
    still = (lat[:, 1:] == lat[:, :-1]) & on[:, :-1]
    assert still.sum() >= 50 and (~still & on[:, :-1]).sum() > still.sum()

    seeds[:, 2] = 99.0
    down = _run(tmp_path, "down", seeds, dt=600, n_steps=40,
                modules=_sinking(0.001, "to_settled"), **kicks)
    on = down["status"] == SETTLED
    first = on.argmax(axis=1)
    assert set(np.unique(down["status"])) <= {ALIVE, SETTLED} and on.any(axis=1).mean() > 0.8
    for name in ("status", "lon", "lat", "z"):
        assert all((down[name][i, k:] == down[name][i, k]).all()
                   for i, k in enumerate(first) if on[i, k]), name


def test_a_kick_never_ends_on_land(tmp_path, monkeypatch):
    """A closed basin with islands, 200 steps of 490 m: the coast rule of the modules finds
    nobody on land.  Mutant: a kick onto land done -> red."""
    rng = np.random.default_rng(23)
    lev, bottom = _basin(rng, contract.DZ, 1, 4)
    _case(tmp_path, monkeypatch, REST, levels=lev, bottom=bottom, dt_file=200 * 600)
    x, y = rng.uniform(-10, 10, (2, 800))
    wet = lev[tuple(np.floor(p).astype(int) + N for p in (x, y))] > 0
    seeds = np.column_stack([x[wet] * H, y[wet] * H, np.full(wet.sum(), 1.0)])
    path = _yaml(tmp_path, "coast", seeds, dt=600, n_steps=200, modules=STILL,
                 numerics={"output_freq": 200}, kh_zonal=200.0, kh_meridional=200.0,
                 az_enabled=True, az_const=1e-3)
    ran = kelp("run", path)
    assert ran.code == 0
    assert line(ran.out, "Particles at end:") == f"Particles at end: alive {wet.sum()}"
    assert "left the water at the coast" not in ran.out and "land cell" not in ran.out
    with xr.open_zarr(tmp_path / "coast.zarr", decode_times=False) as ds:
        moved = np.abs(ds["lon"].values[:, -1] - seeds[:, 0])
    assert np.median(moved) > 0.5 * H
