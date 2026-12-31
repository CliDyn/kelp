"""Wind and wave drift in 2-D runs with velocities on the cell sides.

The ocean is the mosaic of ``tests/test_side_reader_contract.py`` (four tiles whose
axes point in different directions, a shore along the west edge, water flowing out at
the others), the wind and the waves are latitude-longitude files, and the expected
positions come from :func:`_integrate`, plain float64 code of this file.  Positions
are in cells of ``H`` degrees around the point where the four tiles meet.
"""
import gc
import re
import weakref

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp import readers, tracking
from kelp.cli.main import main as kelp
from kelp.core.config import load_config
from kelp.core.mesh import find_containing_elements, find_nearest_nodes
from kelp.core.particles import FailureReason, ParticleStatus, make_state
from kelp.writers import load_trajectories
from tests import _side_reader, _surface_drift_synth as sd
from tests.test_side_reader_contract import Flow, H, M, _write, _yaml

ALIVE, OUTSIDE = int(ParticleStatus.ALIVE), int(ParticleStatus.OUTSIDE)
SHORE = -23.0                       # the cells west of it are land
FACTOR = 0.03
DT = 3600.0
SPAN = 21600.0                      # s between two records of the ocean and of the wind
#: the start of the ocean files on the clock of the stream files
T0 = float((np.datetime64("2020-01-01") - np.datetime64("2005-01-01")) / np.timedelta64(1, "s"))
GRID = {"lon": np.arange(-3.0, 3.1, 0.5), "lat": np.arange(-3.0, 3.1, 0.5)}
NAME = "sidedrift"


@pytest.fixture(scope="module", autouse=True)
def the_reader():
    readers.register(NAME, _side_reader.DECLARATION)(_side_reader.SideReader)
    yield
    del readers._READERS[NAME], readers._DECLARATIONS[NAME]


def _ramp(a, b, span=SPAN):
    """A value that goes from ``a`` to ``b`` over the first ``span`` seconds."""
    return lambda t, lon, lat: a + (b - a) * (t - T0) / span


def _wind(folder, u, v, *, span=SPAN, n=2, lon=GRID["lon"], lat=GRID["lat"]):
    """The modules and data sections of ``windage`` under the wind ``(u, v)``."""
    sd.wind_file(folder / "wind.nc", T0 + span * np.arange(n), u, v, lon=lon, lat=lat)
    return {"modules": {"windage": {"stream": "atmos", "wind_factor": FACTOR}},
            "data": {"aux_streams": {"atmos": sd.stream(folder / "wind.nc", sd.WIND_ROLES)}}}


def _config(folder, tag, seeds, more, *, n_steps=6, three_d=False, **numerics):
    more = {"mode": {"track_failure_reason": True}, **more,
            "numerics": {"integrator": "rk4", **numerics}}
    return _yaml(folder, NAME, tag, seeds, n_steps=n_steps, three_d=three_d, **more)


def _run(path, capsys=None):
    """``x``, ``y`` in cells with the release first, every variable, and the log."""
    codes = [kelp(["run", str(path)])]
    while codes[-1] == 75:
        codes.append(kelp(["run", str(path)]))
    assert codes[-1] == 0
    out = load_trajectories(load_config(str(path)).data.output_path)
    x, y = (np.column_stack([out[f"release_{c}"], out[c]]) / H for c in ("lon", "lat"))
    return x, y, out, "" if capsys is None else capsys.readouterr().out


def _integrate(scheme, seeds, velocity, n, dt=DT):
    """Euler, midpoint or classical RK4 of ``velocity(t) -> (u, v)`` (m/s, uniform in
    space) on the sphere's local plane; positions in cells, the release first."""
    c, b = {"euler": ([0.0], [1.0]), "rk2": ([0.0, 0.5], [0.0, 1.0]),
            "rk4": ([0.0, 0.5, 0.5, 1.0], [1 / 6, 1 / 3, 1 / 3, 1 / 6])}[scheme]
    lon, lat = np.asarray(seeds, float).T * H
    out = [(lon, lat)]
    for g in range(n):
        k = (0.0, 0.0)
        step = np.zeros((2, lon.size))
        for ci, bi in zip(c, b):
            u, v = velocity((g + ci) * dt)
            la = lat + ci * dt * k[1]
            k = u / (111120.0 * np.cos(np.deg2rad(la))), v / 111120.0 + 0.0 * la
            step += bi * dt * np.array(k)
        lon, lat = lon + step[0], lat + step[1]
        out.append((lon, lat))
    return np.moveaxis(np.array(out), 0, -1) / H


#: two seeds in each tile, one of them a tenth of a cell from a joint
TILES = np.array([[-9.7, -5.4], [-3.4, -0.1], [-9.7, 5.4], [-0.1, 7.3],
                  [9.3, -5.4], [0.1, -7.3], [9.3, 5.4], [3.4, 0.1]])


# ---------------------------------------------------------------------------
# the drift
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("module", ["windage", "stokes"])
@pytest.mark.parametrize("scheme", ["euler", "rk2", "rk4"])
def test_wind_in_still_water(tmp_path, scheme, module):
    """The wind turns from (9, -4) to (3, 8) m/s between its two records: the particles
    go ``factor x wind x time``, the same way in every tile.  The Stokes drift of a wave
    file is the same path with a factor of 1."""
    _write(tmp_path, Flow.uniform(0.0, 0.0), dt_file=SPAN)
    u, v = (9.0, 3.0), (-4.0, 8.0)
    if module == "windage":
        more = _wind(tmp_path, _ramp(*u), _ramp(*v))
    else:
        sd.wave_file(tmp_path / "waves.nc", T0 + SPAN * np.arange(2),
                     _ramp(*(FACTOR * a for a in u)), _ramp(*(FACTOR * a for a in v)), **GRID)
        more = {"modules": {"stokes": {"stream": "waves"}}, "data": {"aux_streams": {
            "waves": sd.stream(tmp_path / "waves.nc", {"ust0": "ust0", "vst0": "vst0"})}}}
    n = 6
    x, y, out, _ = _run(_config(tmp_path, "still", TILES, more, n_steps=n, integrator=scheme))
    want = _integrate(scheme, TILES, lambda t: tuple(
        FACTOR * (a + (b - a) * t / SPAN) for a, b in (u, v)), n)
    np.testing.assert_allclose([x, y], want, rtol=0, atol=1e-9)
    mean = (v[0] + v[1]) / 2 if scheme != "euler" else v[0] + (v[1] - v[0]) * (n - 1) / (2 * n)
    np.testing.assert_allclose((y[:, -1] - y[:, 0]) * M, FACTOR * mean * n * DT, rtol=1e-9)
    assert (out["status"] == ALIVE).all()


@pytest.mark.parametrize("how", ["local", "walk", "split diffusion of zero"])
def test_wind_and_current_add(tmp_path, how):
    """A uniform current and a steady wind, across the joints of the tiles.  The current
    alone is met to 5e-4 of its way (``test_a_uniform_flow_moves_by_u_dt``)."""
    current, wind, n = (-0.2, 0.25), (12.0, -3.0), 12
    _write(tmp_path, Flow.uniform(*current), dt_file=n * DT)
    more = _wind(tmp_path, *wind, n=3)
    numerics = {"local": {"elem_search": "local"}, "walk": {"elem_search": "walk"}, "split diffusion of zero": {
        "diffusion": {"enabled": True, "scheme": "uniform", "composition": "split",
                      "kh_zonal": 0.0, "kh_meridional": 0.0, "seed": 3}}}[how]
    x, y, out, _ = _run(_config(tmp_path, "both", TILES, more, n_steps=n, **numerics))
    want = _integrate("rk4", TILES, lambda t: tuple(
        c + FACTOR * w for c, w in zip(current, wind)), n)
    np.testing.assert_allclose([x, y], want, rtol=0, atol=5e-4 * 0.3 * n * DT / M)
    assert (out["status"] == ALIVE).all()
    assert (np.sign(x[:, 0]) != np.sign(x[:, -1])).any()
    if how != "local":
        x0, y0, *_ = _run(_config(tmp_path, "plain", TILES, more, n_steps=n, elem_search="local"))
        np.testing.assert_array_equal([x, y], [x0, y0])


@pytest.mark.parametrize("rotation", [None, "fesom2"])
def test_wind_and_current_add_across_the_seam(tmp_path, rotation):
    """A NEMO grid closed by an east-west seam and a north fold: a current of 0.5 m/s to
    the north and the wind take one particle across the seam and one across the fold,
    where the axes of the grid turn round; also in a rotated frame."""
    from tests.test_nemo_cgrid import _orca_case
    dt, n = 1800.0, 60
    seeds = np.array([[1.4, -0.4], [0.3, -0.4]])
    _orca_case(tmp_path, "F", True, seeds=seeds)
    for g in "TUV":
        ds = xr.load_dataset(tmp_path / f"EXP_grid_{g}.nc")
        later = ds.assign_coords(time_counter=ds.time_counter + np.timedelta64(int(n * dt), "s"))
        (tmp_path / f"EXP_grid_{g}.nc").unlink()
        xr.concat([ds, later], "time_counter").to_netcdf(tmp_path / f"EXP_grid_{g}.nc")
    wind = (5.0, 10.0)
    more = _wind(tmp_path, *wind, n=6)
    np.savetxt(tmp_path / "s.dat", seeds, fmt="%.17g")
    raw = {"mode": {"Fdrift2D": True, "Fdrift3D": False},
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
    want = _integrate("rk4", seeds / H, lambda t: (FACTOR * wind[0], 0.5 + FACTOR * wind[1]), n, dt)
    assert (y[:, -1] * H > 0.3).all()                               # y = 0 is the seam and the fold
    np.testing.assert_allclose([x * H, y * H], want * H, rtol=0, atol=2e-3)


# ---------------------------------------------------------------------------
# the coast
# ---------------------------------------------------------------------------

def _assert_ends(x, y, out, p, step, reason=FailureReason.OUT_OF_BOUNDS):
    """Particle ``p`` ends in step ``step`` (1 = the first) where that step began."""
    status = out["status"][p]
    assert (status[:step - 1] == ALIVE).all() and (status[step - 1:] == OUTSIDE).all(), p
    assert (out["failure_reason"][p, step - 1:] == reason).all()
    for a in (x[p], y[p]):
        np.testing.assert_array_equal(a[step:], a[step - 1])


@pytest.mark.parametrize("search", ["local", "walk"])
def test_wind_onto_land_ends_the_particle(tmp_path, capsys, search):
    """0.3 m/s to the west is 0.243 cells in a step: from x = -22.5 the third end point
    lies on land.  Another particle meets an island from the east, a third leaves the
    water at the open southern edge, which is not the coast."""
    _write(tmp_path, Flow.uniform(0.0, 0.0), dt_file=2 * SPAN)
    more = _wind(tmp_path, -10.0, -1.0, n=3)
    # the island is the cell -22 <= x < -21, -22 <= y < -21
    seeds = np.array([[-22.5, 5.5], [-20.7, -21.4], [5.5, -23.99], [5.5, 5.5]])
    n = 10
    x, y, out, log = _run(_config(tmp_path, "shore", seeds, more, n_steps=n, elem_search=search),
                          capsys)
    want = _integrate("rk4", seeds, lambda t: (-0.3, -0.03), n)
    _assert_ends(x, y, out, 0, 3)
    _assert_ends(x, y, out, 1, 2)
    _assert_ends(x, y, out, 2, 1, FailureReason.INTERPOLATION_FAILED)       # a stage left the mesh
    assert (out["status"][3] == ALIVE).all()
    np.testing.assert_allclose([x[0, :3], y[0, :3]], want[:, 0, :3], atol=1e-9)
    np.testing.assert_allclose([x[1, :2], y[1, :2]], want[:, 1, :2], atol=1e-9)
    assert want[0, 0, 3] < SHORE < x[0, -1] and want[0, 1, 2] < -21.0 < x[1, -1]
    assert "alive 1, outside (beyond the grid or no data there) 1, outside (out_of_bounds) 2\n" in log
    assert "outside: 2 left the water at the coast in this call (pushed onto or across land)\n" in log


def test_a_cut_run_ends_the_same_particles(tmp_path, capsys):
    _write(tmp_path, Flow.uniform(-0.1, 0.05), dt_file=2 * SPAN)
    more = _wind(tmp_path, -10.0, 2.0, n=3)
    seeds = np.column_stack([np.linspace(-22.9, -20.0, 12), np.linspace(-9.0, 9.0, 12)])
    kick = {"diffusion": {"enabled": True, "scheme": "uniform", "kh_zonal": 20.0,
                          "kh_meridional": 20.0, "seed": 5}, "elem_search": "walk"}
    *_, whole, log = _run(_config(tmp_path, "whole", seeds, more, n_steps=9, **kick), capsys)
    *_, cut, logs = _run(_config(tmp_path, "cut", seeds, more, n_steps=9, resume="auto",
                                 stop_every=4, **kick), capsys)
    ended = int((whole["status"][:, -1] == OUTSIDE).sum())
    assert 3 < ended < 12 and f"outside: {ended} left the water at the coast" in log
    legs = [int(k) for k in re.findall(r"outside: (\d+) left the water at the coast", logs)]
    assert len(legs) == 2 and sum(legs) == ended
    for key in whole:
        np.testing.assert_array_equal(cut[key], whole[key], err_msg=key)


@pytest.mark.parametrize("search", ["local", "walk"])
def test_a_kick_onto_land_ends_the_particle(tmp_path, capsys, search):
    """The wind blows along the shore, so the end point of the drift is in the water: only
    the diffusion kick (0.13 cells) crosses the shore."""
    _write(tmp_path, Flow.uniform(0.0, 0.0), dt_file=SPAN)
    more = _wind(tmp_path, 0.0, 5.0)
    seeds = np.column_stack([np.full(60, -22.9), np.linspace(-15.0, 10.0, 60)])
    x, y, out, log = _run(_config(
        tmp_path, "kick", seeds, more, elem_search=search, diffusion={
            "enabled": True, "scheme": "uniform", "composition": "split", "kh_zonal": 50.0,
            "kh_meridional": 50.0, "seed": 11}), capsys)
    ended = out["status"][:, -1] == OUTSIDE
    assert 10 < ended.sum() < 60 and (x > SHORE).all()
    for p in np.flatnonzero(ended):
        _assert_ends(x, y, out, p, int(np.argmax(out["status"][p] == OUTSIDE)) + 1)
    assert f"outside: {ended.sum()} left the water at the coast" in log


def test_a_seed_on_land_ends_at_once(tmp_path, capsys):
    """Also where its first step would reach the water, and in a later pulse."""
    _write(tmp_path, Flow.uniform(0.0, 0.0), dt_file=SPAN)
    more = _wind(tmp_path, 10.0, 0.0)
    more["time"] = {"start_date": "2020-01-01T00:00", "n_steps": 6, "n_pulses": 2,
                    "pulse_interval": 2 * DT}
    seeds = np.array([[-23.1, 5.5], [-23.9, -5.5], [-22.9, 5.5]])
    x, y, out, log = _run(_config(tmp_path, "land", seeds, more), capsys)
    late = np.argmax(out["status"] == OUTSIDE, axis=1)
    np.testing.assert_array_equal(late, [0, 0, 0, 2, 2, 0])
    np.testing.assert_array_equal(out["status"][:, -1], [OUTSIDE, OUTSIDE, ALIVE] * 2)
    for p in (0, 1, 3, 4):
        np.testing.assert_array_equal(x[p, late[p] + 1:], x[p, 0])
    assert "outside: 4 started in a land cell of the mesh\n" in log and "left the water" not in log


@pytest.mark.parametrize("scheme", ["euler", "rk4"])
def test_a_seed_on_land_at_the_rim_of_the_mesh(tmp_path, capsys, scheme):
    """The first step from x = -23.9 leaves the mesh itself, so the step function has ended the
    particle: it started on land all the same.  The one beside it leaves by the open edge."""
    _write(tmp_path, Flow.uniform(0.0, 0.0), dt_file=SPAN)
    more = _wind(tmp_path, -10.0, -1.0)
    more["time"] = {"start_date": "2020-01-01T00:00", "n_steps": 4, "n_pulses": 2,
                    "pulse_interval": 2 * DT}
    seeds = np.array([[-23.9, 5.5], [5.5, -23.99]])
    *_, out, log = _run(_config(tmp_path, "rim", seeds, more, n_steps=4, integrator=scheme), capsys)
    assert (out["status"][:, -1] == OUTSIDE).all()
    assert (out["failure_reason"][[0, 2], -1] == FailureReason.OUT_OF_BOUNDS).all()
    assert "outside: 2 started in a land cell of the mesh\n" in log


def test_a_trial_point_on_land_is_no_end(tmp_path):
    """The zonal wind turns from west to east within one step: the second RK4 stage lies on
    land, the end point where the particle was.  On land the stage has no current, only
    the drift: the current of 0.2 m/s along the shore counts in 4 of 6 parts."""
    _write(tmp_path, Flow.uniform(0.0, 0.2), dt_file=DT)
    more = _wind(tmp_path, _ramp(-10.0, 10.0, DT), 4.0, span=DT)
    seeds = np.array([[-22.9, 5.5], [-20.5, 5.5]])
    x, y, out, _ = _run(_config(tmp_path, "trial", seeds, more, n_steps=1))
    assert -22.9 - 0.5 * 0.3 * DT / M < SHORE
    assert (out["status"] == ALIVE).all()
    np.testing.assert_allclose(x[:, 1], seeds[:, 0], atol=1e-4)
    moved = (y[:, 1] - y[:, 0]) * M / DT
    np.testing.assert_allclose(moved, [0.12 + 0.2 * 4 / 6, 0.12 + 0.2], rtol=1e-3)


@pytest.mark.parametrize("reason", [True, False])
def test_what_an_ended_particle_gets_back(tmp_path, reason):
    """Its position, the anchor of that position (a particle released in this step carries
    none) and its element; one already dead, and one in the water, stay as they are."""
    _write(tmp_path, Flow.uniform(0.0, 0.0))
    mesh = _side_reader.SideReader.load_mesh(load_config(str(
        _yaml(tmp_path, NAME, "m", [[0.5, 0.5]]))).mesh)
    lon = np.array([-22.6, -22.6, 3.4]) * H
    lat = np.array([5.5, 5.5, 5.5]) * H
    nn = find_nearest_nodes(mesh, lon, lat)
    elem, _ = find_containing_elements(mesh, lon, lat, nn)
    before = make_state(lon, lat).replace(
        nearest_node=np.full(3, -1, np.int32), elem=elem.astype(np.int32),
        status=np.array([ALIVE, OUTSIDE, ALIVE], np.int32),
        failure_reason=np.zeros(3, np.int8) if reason else None)
    lon1 = lon - 0.6 * H
    nn1 = find_nearest_nodes(mesh, lon1, lat)
    elem1, _ = find_containing_elements(mesh, lon1, lat, nn1)
    after = before.replace(lon=lon1, nearest_node=nn1, elem=elem1.astype(np.int32))
    got, n = tracking._end_on_land(before, after, mesh)
    assert n == 1
    np.testing.assert_array_equal(got.lon, [lon[0], lon1[1], lon1[2]])
    np.testing.assert_array_equal(got.nearest_node, [nn[0], nn1[1], nn1[2]])
    np.testing.assert_array_equal(got.elem, [elem[0], elem1[1], elem1[2]])
    np.testing.assert_array_equal(got.status, [OUTSIDE, OUTSIDE, ALIVE])
    if reason:
        np.testing.assert_array_equal(got.failure_reason, [FailureReason.OUT_OF_BOUNDS, 0, 0])
    else:
        assert got.failure_reason is None
    np.testing.assert_array_equal(after.lon, lon1)              # the input is not written to
    same, none = tracking._end_on_land(before, before, mesh)
    assert same is before and none == 0


@pytest.mark.parametrize("three_d", [False, True])
def test_a_step_of_the_current_alone_onto_land(tmp_path, capsys, three_d):
    """No module, no beaching: a current of 2 m/s to the west, 0 at the shore, and an Euler step
    longer than its way there.  The particle ends as in a run with a module, where the step began;
    one released on land ends at once, one in open water goes on.  Mutants: the rule for runs
    with modules or beaching only; for 2-D only."""
    _write(tmp_path, Flow.uniform(-2.0, 0.0), dt_file=SPAN, three_d=three_d)
    seeds = np.array([[-22.5, 5.5, 1.0], [-23.5, 5.5, 1.0], [15.5, 5.5, 1.0]])
    x, y, out, log = _run(_config(tmp_path, "bare", seeds if three_d else seeds[:, :2], {},
                                  n_steps=3, three_d=three_d, integrator="euler"), capsys)
    _assert_ends(x, y, out, 0, 1)
    _assert_ends(x, y, out, 1, 1)
    np.testing.assert_allclose(x[:2, -1], [-22.5, -23.5], rtol=0, atol=1e-9)
    assert (out["status"][2] == ALIVE).all() and x[2, -1] < 12.0
    assert ("outside: 1 left the water at the coast in this call (pushed onto or across land), "
            "1 started in a land cell of the mesh\n") in log
    assert "alive:" not in log


@pytest.mark.parametrize("three_d", [False, True])
def test_a_step_over_the_whole_rim_of_land(tmp_path, capsys, three_d):
    """The land in the west is one cell wide and the mesh ends behind it: an Euler step of 3.2 cells
    leaves the mesh, but the particle met the coast first and is counted there.  The one that
    leaves by the open edge in the south is not.  Mutants: only the particles still in the mesh
    counted; all of those outside."""
    _write(tmp_path, Flow.uniform(-8.0, -4.0), dt_file=SPAN, three_d=three_d)
    seeds = np.array([[-22.05, 5.5, 1.0], [15.5, -23.5, 1.0], [15.5, 5.5, 1.0]])
    x, y, out, log = _run(_config(tmp_path, "rim", seeds if three_d else seeds[:, :2], {},
                                  n_steps=1, three_d=three_d, integrator="euler"), capsys)
    np.testing.assert_array_equal(out["status"][:, -1], [OUTSIDE, OUTSIDE, ALIVE])
    assert "outside: 1 left the water at the coast in this call (pushed onto or across land)\n" in log


@pytest.mark.parametrize("search", ["walk", "local"])
def test_a_later_pulse_on_land_without_modules(tmp_path, capsys, search):
    """Every seed is asked in the step of its release, also in a later pulse.  Mutants: in the first
    step of the run only (the seed then ends a step later, as pushed); without the search of the
    nearest node, which a particle just released has not yet (seen with ``local``)."""
    _write(tmp_path, Flow.uniform(0.0, 0.0), dt_file=SPAN)
    more = {"time": {"start_date": "2020-01-01T00:00", "n_steps": 6, "n_pulses": 2,
                     "pulse_interval": 2 * DT}}
    *_, out, log = _run(_config(tmp_path, "pulses", np.array([[-23.5, 5.5], [-22.9, 5.5]]), more,
                                elem_search=search), capsys)
    np.testing.assert_array_equal(np.argmax(out["status"] == OUTSIDE, axis=1), [0, 0, 2, 0])
    np.testing.assert_array_equal(out["status"][:, -1], [OUTSIDE, ALIVE] * 2)
    assert "outside: 2 started in a land cell of the mesh\n" in log and "left the water" not in log


def test_a_kick_onto_land_without_modules(tmp_path, capsys):
    """A random walk alone in 2-D: whoever is kicked onto land ends where that step began."""
    _write(tmp_path, Flow.uniform(0.0, 0.0), dt_file=SPAN)
    seeds = np.column_stack([np.full(40, -22.9), np.linspace(-15.0, 10.0, 40)])
    x, y, out, log = _run(_config(tmp_path, "bare", seeds, {}, diffusion={
        "enabled": True, "scheme": "uniform", "kh_zonal": 50.0, "kh_meridional": 50.0,
        "seed": 11}), capsys)
    ended = out["status"][:, -1] == OUTSIDE
    assert 3 < ended.sum() < 40 and (x > SHORE).all()
    for p in np.flatnonzero(ended):
        _assert_ends(x, y, out, p, int(np.argmax(out["status"][p] == OUTSIDE)) + 1)
    assert f"outside: {ended.sum()} left the water at the coast" in log


@pytest.mark.parametrize("speed", [0.0, -2.0])
def test_a_walk_that_looks_at_the_coast_without_modules(tmp_path, capsys, speed):
    """``hastings1970`` in 3-D: its kick is not done where it would end on land, so in still water no
    particle ends; whom the current of 2 m/s carries onto land ends where that step began, without
    a kick.  Mutants: that kick done over the shore; the end at the place after the kick."""
    _write(tmp_path, Flow.uniform(speed, 0.0), dt_file=SPAN, three_d=True)
    seeds = np.column_stack([np.full(40, -22.5), np.linspace(-15.0, 10.0, 40), np.full(40, 1.0)])
    x, y, out, log = _run(_config(tmp_path, "walk", seeds, {}, three_d=True, integrator="euler", diffusion={
        "enabled": True, "scheme": "hastings1970", "kh_zonal": 50.0, "kh_meridional": 50.0, "seed": 11}), capsys)
    if speed == 0.0:
        assert (out["status"] == ALIVE).all() and (x > SHORE).all() and "outside:" not in log
        assert (np.abs(np.diff(x, axis=1)) > 0).mean() > 0.5 and x.min() < SHORE + 0.1
        return
    assert (out["status"] == OUTSIDE).all()
    for p in range(40):
        _assert_ends(x, y, out, p, 1)
    np.testing.assert_allclose(x[:, -1], -22.5, rtol=0, atol=1e-9)


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------

def _refused(path, capsys, *words):
    """``kelp info`` and the run refuse with the same words, before any output."""
    capsys.readouterr()
    assert kelp(["info", str(path)]) == 1
    err = capsys.readouterr().err
    with pytest.raises(ValueError) as why:
        tracking.run_tracking(load_config(str(path)))
    for text in (err, str(why.value)):
        assert all(w in text for w in words), text
    assert not path.with_suffix(".zarr").exists()


def test_the_scope_of_velocity_terms():
    """The check behind the capability row, and its text for the other meshes."""
    from tests.test_module_registry import _facts
    from kelp.engine import registry
    scope = registry._VelocityScope(("windage",), None)
    for vertical in ("2d", "z_level"):
        registry._check_velocity_terms(scope, _facts(mesh="side", vertical=vertical))
    with pytest.raises(ValueError, match="on this mesh in this version .mesh nemo, vertical 2d"):
        registry._check_velocity_terms(scope, _facts(mesh="nemo", vertical="2d"))


@pytest.mark.parametrize("reader,words", [(NAME, ("sea ice", "reader cf_latlon")),
                                          ("fesom2", ("atmos", "mesh"))])
def test_refused_wind_on_a_mesh(tmp_path, capsys, reader, words):
    """A stream on the C-grid itself, or on the nodes of a mesh the run does not have."""
    _write(tmp_path, Flow.uniform(0.0, 0.0), dt_file=SPAN)
    more = _wind(tmp_path, 5.0, 0.0)
    more["data"]["aux_streams"]["atmos"]["reader"] = reader
    _refused(_config(tmp_path, "own", [[0.5, 0.5]], more), capsys, *words)


def test_a_wind_file_that_was_replaced_is_read_anew(tmp_path, monkeypatch):
    """Two runs in one Python process with a new wind file of the same name between them: the
    second drifts with the new wind, and the stream of the first is gone when it opens its own
    (xarray 2026.12 gives the old file as long as one opening of it is alive).  The mutant without
    ``gc.collect`` in ``load_run_mesh`` is red, with any xarray."""
    from kelp.readers.cf_latlon import CfLatLonReader
    opened, alive, plain = [], [], CfLatLonReader.open_stream

    def watched(*args, **kwargs):
        alive.append([r() is not None for r in opened])
        ds = plain(*args, **kwargs)
        opened.append(weakref.ref(ds))
        return ds

    monkeypatch.setattr(CfLatLonReader, "open_stream", staticmethod(watched))
    _write(tmp_path, Flow.uniform(0.0, 0.0), dt_file=SPAN)
    was = gc.isenabled()
    gc.disable()                    # else the collector may come between the two by chance
    try:
        path = _config(tmp_path, "one", [[0.5, 0.5]], _wind(tmp_path, 10.0, 0.0))
        assert kelp(["run", str(path)]) == 0
        x, y, *_ = _run(_config(tmp_path, "two", [[0.5, 0.5]], _wind(tmp_path, 0.0, 10.0)))
    finally:
        if was:
            gc.enable()
    assert alive == [[], [False]]
    np.testing.assert_allclose(x[0, -1], x[0, 0], rtol=0, atol=1e-9)
    np.testing.assert_allclose((y[0, -1] - y[0, 0]) * M, FACTOR * 10.0 * SPAN, rtol=1e-5)
