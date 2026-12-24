"""The vertical ``A_z`` kick of runs with a vertical physics module on meshes with velocities on
the cell sides (``mesh.sides``), and the bound of its step.

With such a module the kick is made in the column step (``engine/column.py``) and no more in the
step function; both give the same numbers.  ``STILL`` is ``buoyancy`` at speed 0: the column step
runs and moves nothing of its own.  The meshes are lattices of the small reader of
``tests/_side_reader.py`` with a sea floor given in each test, the runs go through YAML.
"""
import math
import re

import numpy as np
import pytest
import xarray as xr

from kelp.core.geometry import METERS_PER_DEG_LAT
from kelp.core.particles import ParticleStatus, make_state
from kelp.engine import preflight as engine_preflight
from kelp.engine import capabilities, registry
from kelp.numerics.az_substeps import az_columns, az_curvature_bound
from kelp.numerics.diffusion import _az_curvature_scan, az_column_value_gradient
from kelp.numerics.side_velocity import BED_GAP
from tests import test_side_reader_contract as contract
from tests._shelf_case import kelp, line
from tests._stage2_modules import BedProbe
from tests.test_side_diffusion import (REST, _az, _basin, _draws, _exact, _mesh, _mixing,
                                       _one_kick, _where, _with_az)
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
    column = [az_column_value_gradient(field, contract.ZW, c, 8.0, floors[c]) for c in (0, 1)]
    np.testing.assert_allclose(column, [(1e-3, 0.0), (4e-3 / 9.0, -4e-3 / 9.0)], rtol=1e-13)
    z1 = [_one_kick(8.0, *column[c], 600.0, i, floors[c] - BED_GAP)[1]
          for i, c in enumerate(east.astype(int))]
    runs = [_run(tmp_path, f"run{k}", seeds, dt=600, modules=m, kh_zonal=100.0,
                 kh_meridional=100.0, az_enabled=True, var_az="avt")
            for k, m in enumerate((None, LIGHT, STILL))]
    for name, want in (("lon", lon1), ("lat", lat1), ("z", z1)):
        np.testing.assert_array_equal(runs[0][name][:, 0], want, err_msg=name)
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


def test_the_preflight_takes_the_axis_of_az(tmp_path, monkeypatch):
    """A last layer thicker than the table (a field with one more interface) and a mesh with dry
    cells: the modules' preflight takes the field with its own axis and floors, in the run and
    in ``kelp info``; what the modules see stays the table and the floors of the wet cells."""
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
    assert "A_z records:" in ran.out
    assert len(seen) == 2
    for context in seen:
        np.testing.assert_array_equal(context.z_levels, contract.ZW)
        np.testing.assert_array_equal(context.depth, np.full((lev > 0).sum(), 120.0))
        z, depth, partial_bottom = context._az_columns
        assert partial_bottom
        np.testing.assert_array_equal(z, np.r_[contract.ZW, 120.0])
        assert depth.shape == (lev.size,) and (depth[(lev > 0).sum():] == 0.0).all()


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


# ---------------------------------------------------------------------------
# the bound of the step of the kick
# ---------------------------------------------------------------------------

def test_the_interface_above_a_partial_cell():
    """``A_z`` = 0.02 down to 10 m, then the line to 0 at the floor at 12 m: the slope changes by
    0.01 over the mean of 10 m and the 2 m of water, 1/600 per second.
    Mutants, each red: the full layer in the mean (1000 s); the slope over the 2 m (120 s)."""
    z, az = np.array([0.0, 10.0, 20.0]), np.array([[0.02], [0.02], [-0.08]])
    got = az_curvature_bound(az, z, np.array([12.0]), 0.01, 60.0, partial_bottom=True)
    assert got == pytest.approx((600.0, 6.0, 1.0), rel=1e-12)
    assert az_curvature_bound(az, z, np.array([12.0]), 0.01, 60.0) == (math.inf, math.inf, 0.0)


#: ``A_z`` at the tops of layers of 5, 5, 10, 20 and 20 m, as in ``test_side_diffusion``
LAYERS, TOPS = np.array([5.0, 5.0, 10.0, 20.0, 20.0]), [1e-4, 2e-2, 5e-2, 4e-2, 1e-4]


def test_the_scale_of_a_three_layer_column(tmp_path, monkeypatch):
    """Three layers of that field with 10 m and with 3 m of bottom cell; and over the basin of
    the test of the uniform cloud the smallest scale of a plain loop over the cells."""
    edges = np.r_[0.0, LAYERS.cumsum()]
    for thick, scale in ((10.0, 681.818), (3.0, 176.471)):
        column = TOPS[2] * ((10.0 + thick - edges) / thick)
        column[:3] = TOPS[:3]
        got = az_curvature_bound(column[:, None], edges, np.array([10.0 + thick]), 0.01,
                                 partial_bottom=True)
        assert got[0] == pytest.approx(scale, rel=1e-5)
    rng = np.random.default_rng(11)
    lev, bottom = _basin(rng, LAYERS, 3, 5)
    mesh, _, lev, _ = _mesh(tmp_path, monkeypatch, levels=lev, bottom=bottom, dz=LAYERS)
    largest = 0.0
    for n, thick in zip(lev[lev > 0], bottom[lev > 0]):
        dz = np.r_[LAYERS[:n - 1], thick]
        slope = np.diff(np.r_[TOPS[:n], 0.0]) / dz
        largest = max(largest, np.abs(np.diff(slope) / (0.5 * (dz[1:] + dz[:-1]))).max())
    z, floor, partial_bottom = az_columns(mesh)
    got = az_curvature_bound(_az(mesh, TOPS), z, floor, 0.01, partial_bottom=partial_bottom)
    assert got[0] == pytest.approx(1.0 / largest, rel=1e-9)


def _old_scan(az, z, depth, dt_sub, f):
    """The scan of the node meshes before the partial cells, line by line."""
    entries, violating, of_node = 0, 0, np.zeros(depth.size)
    for n in range(depth.size):
        for k in range(1, z.size - 1):
            if not z[k + 1] <= depth[n]:
                continue
            below, above = z[k + 1] - z[k], z[k] - z[k - 1]
            c = ((az[k + 1, n] - az[k, n]) / below
                 - (az[k, n] - az[k - 1, n]) / above) / (0.5 * (below + above))
            if not math.isfinite(c):
                continue
            entries += 1
            of_node[n] = max(of_node[n], abs(c))
            violating += dt_sub * abs(c) > f
    return entries, violating, of_node


def _scan(az, z, depth, dt_sub, f, partial_bottom):
    of_node = np.zeros(depth.size)
    return (*_az_curvature_scan(az, z, depth, dt_sub, f, of_node, partial_bottom), of_node)


def test_the_scan_of_node_meshes_is_unchanged():
    """Without the flag: a random field with gaps, floors on and between the interfaces.
    Mutant: the interface above a floor between two interfaces always counted -> red."""
    rng = np.random.default_rng(31)
    z = np.r_[0.0, rng.uniform(2.0, 40.0, 49).cumsum()]
    depth = np.where(rng.random(3000) < 0.3, rng.choice(z, 3000), rng.uniform(0.0, z[-1], 3000))
    az = 10.0 ** rng.uniform(-6, -1, (50, 3000))
    az[rng.random(az.shape) < 0.01] = np.nan
    want = _old_scan(az, z, depth, 600.0, 0.5)
    got = _scan(az, z, depth, 600.0, 0.5, False)
    assert got[:2] == want[:2] and 0 < want[1] < want[0]
    np.testing.assert_array_equal(got[2], want[2])
    assert _scan(az, z, depth, 600.0, 0.5, True)[0] > want[0]


def test_dry_full_and_thick_cells():
    """A dry column counts nothing, whatever it holds; a floor on an interface has the same
    entries with and without the flag; under a floor below its layer the line goes on straight:
    one more entry, of size 0 but for rounding, also at an interface past the table."""
    z = np.array([0.0, 10.0, 20.0, 30.0])

    def line_to(floor, n, top=0.03):
        column = np.r_[[top] * n, np.zeros(4 - n)]
        column[n:] = top * ((floor - z[n:]) / (floor - z[n - 1]))
        return column

    def scan(floor, column, flag=True, z=z):
        entries, _, (largest,) = _scan(column[:, None].copy(), z, np.array([floor]), 1.0, 1.0, flag)
        return entries, largest
    rng = np.random.default_rng(32)
    assert scan(0.0, rng.random(4)) == (0, 0.0)
    full = line_to(20.0, 2)
    assert scan(20.0, full) == scan(20.0, full, False) and scan(20.0, full)[0] == 1
    # n = 2, floor at 25 m: the interface at 10 m as in a cell without the last 5 m, 20 m new
    entries, _ = scan(25.0, line_to(25.0, 2))
    assert entries == 2
    alone = line_to(25.0, 2)
    alone[0] = alone[1] - (alone[2] - alone[1])             # one line from the surface down
    entries, largest = scan(25.0, alone)
    assert entries == 2 and largest < 1e-15
    # the extra interface at 40 m, the floor of the deepest cell: 30 m now has two segments
    deep = np.r_[0.03, 0.02, 0.01, 0.0]
    entries, largest = scan(40.0, np.r_[0.04, deep], z=np.r_[z, 40.0])
    assert entries == 3 and largest < 1e-15


_NUMBERS = re.compile(r"its step of (\S+) s is (\S+) times .*az_dt_sub_max: (\S+) .*1/\|A_z''\|, "
                      r"(\S+) s, is exceeded at (\S+) of")


def _bounds(texts):
    return [_NUMBERS.search(t).groups() for t in texts if "the A_z kick: its step" in t]


def test_run_info_and_modules_say_the_same_bound(tmp_path, monkeypatch):
    """``A_z`` is constant down to the lowest interface, every bottom cell is partial: the only
    curvature lies above it.  The run and ``kelp info`` warn with one set of numbers, with the
    kick in the step function and in the column step.
    Mutant: the flag not handed over at one of the four places -> red."""
    rng = np.random.default_rng(33)
    bottom = 40.0 * rng.uniform(0.3, 0.9, (2 * N, 2 * N))
    _case(tmp_path, monkeypatch, REST, bottom=bottom)
    _with_az(tmp_path, [0.02] * 4)
    curved = (0.02 / bottom) / (0.5 * (bottom + 30.0))
    said = []
    for k, modules in enumerate((None, STILL)):
        path = _yaml(tmp_path, f"run{k}", [0.5 * H, 0.5 * H, 50.0], dt=3600, modules=modules,
                     az_enabled=True, var_az="avt", az_dt_sub_max=900.0)
        info, ran = kelp("info", path), kelp("run", path)
        assert info.code == ran.code == 0
        said += [_bounds(info.out.splitlines()), _bounds(ran.warned)]
    assert all(len(texts) == 1 for texts in said), said
    assert said == [said[0]] * 4
    assert float(said[0][0][3]) == pytest.approx(0.01 / curved.max(), rel=1e-5)


@pytest.mark.parametrize("modules", [None, STILL])
def test_a_later_record_is_told_at_the_end(tmp_path, monkeypatch, modules):
    """Two records with one line down to the floor, then one that is curved above the partial
    cells: nothing at the start, one warning at the end, with that record."""
    tops = np.r_[0.0, 10.0, 30.0, 60.0]
    az = np.stack([1e-4 * (80.0 - tops)] * 2 + [np.full(4, 0.02)] * 2)
    az = np.broadcast_to(az[:, :, None, None], (4, 4, 2 * N, 2 * N))
    _case(tmp_path, monkeypatch, REST, bottom=20.0, amp=(1.0,) * 4, dt_file=7200,
          fields={"avt": (az, "m2 s-1")})
    path = _yaml(tmp_path, "run", [0.5 * H, 0.5 * H, 50.0], dt=3600, n_steps=6, modules=modules,
                 az_enabled=True, var_az="avt")
    assert _bounds(kelp("info", path).out.splitlines()) == []
    ran = kelp("run", path)
    said = [w for w in ran.warned if "the A_z kick" in w]
    assert len(said) == 1 and "of the record of 2020-01-01 04:00" in said[0], said
    # 0.02 over the lowest 20 m, against no slope above: 1e-3 over 25 m
    assert float(_bounds(said)[0][3]) == pytest.approx(250.0)
    assert "at the record of 2020-01-01 04:00" in line(ran.out, "A_z records:")
