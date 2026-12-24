"""Beaching and resuspension in runs with velocities on the cell sides, 2-D and 3-D.

No current crosses a closed side; wind, waves and, in 2-D, the kick of the horizontal diffusion
reach land.  With beaching on, a step that ends on land strands the particle where the step
began.  Land at the border of the model's arrays has no cells in the mesh: a step over it leaves
the mesh, as one over an open edge does, and the closed sides tell the two apart.

The ocean is that of ``tests/test_side_drift.py`` (a shore along the west edge, a few islands,
the other three edges open), and small closed boxes and open crops of the two C-grid readers.
Positions are in cells of ``H`` degrees around the point where the four tiles meet.  A wind of
10 m/s with the factor 0.03 moves a particle by 0.243 cells in a step.
"""
import numba
import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.core.particles import FailureReason, ParticleStatus
from kelp.numerics.beaching import COMP_BEACH, COMP_RESUSP, _u01
from kelp.statistics import open_statistics
from tests import _mitgcm_files, _surface_drift_synth as sd
from tests._nemo_cgrid_orca import NC, canon_layout, strip
from tests.test_nemo_cgrid import _orca_case, _orca_fields
from tests.test_nemo_cgrid3d import D, DZ, K, NX, NY, _write_case
from tests.test_side_drift import (ALIVE, DT, FACTOR, OUTSIDE, SHORE, SPAN, T0, _config, _run,
                                   _ramp, _wind, the_reader)  # noqa: F401  (registers the reader)
from tests.test_side_drift_3d import _bytes_equal
from tests.test_side_reader_contract import Flow, H, _write

BEACHED = int(ParticleStatus.BEACHED)
OUT_OF_BOUNDS = int(FailureReason.OUT_OF_BOUNDS)
REST = Flow.uniform(0.0, 0.0)


def _beaching(*criteria, **more):
    """The section of ``numerics``; ``on_failure`` is always among the criteria."""
    return {"beaching": {"enabled": True, "criteria": ["on_failure", *criteria], **more}}


def _kh(kh, seed=11):
    return {"diffusion": {"enabled": True, "scheme": "uniform", "kh_zonal": kh,
                          "kh_meridional": kh, "seed": seed}}


def _surface(xy, three_d):
    xy = np.asarray(xy, dtype=float)
    return np.column_stack([xy, np.zeros(len(xy))]) if three_d else xy


def _shore(P, x=-22.5):
    """``P`` seeds in the cells beside the shore."""
    return np.column_stack([np.full(P, x), np.linspace(-15.0, 15.0, P)])


def _first(status, value):
    """The step (1 = the first) at whose end each particle first has the status; 0 = never."""
    hit = status == value
    return np.where(hit.any(axis=1), np.argmax(hit, axis=1) + 1, 0)


# ---------------------------------------------------------------------------
# a step onto land
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("three_d", [False, True], ids=["2d", "3d"])
def test_wind_strands_at_the_last_wet_position(tmp_path, capsys, three_d):
    """The shore, an island, the open edge, the middle of the water, and a seed on land.  Those
    that strand are those that leave the water at the coast in the run without beaching, in the
    same step at the same position.
    Mutants, each red: the seed on land strands too; the end of the step as the position."""
    _write(tmp_path, REST, dt_file=2 * SPAN, three_d=three_d)
    more = _wind(tmp_path, -10.0, -1.0, n=3)
    seeds = _surface([[-22.5, 5.5], [-20.7, -21.4], [5.5, -23.99], [5.5, 5.5], [-23.5, 3.5]],
                     three_d)
    x0, y0, bare, _ = _run(_config(tmp_path, "bare", seeds, more, n_steps=10, three_d=three_d))
    capsys.readouterr()
    x, y, out, log = _run(_config(tmp_path, "beach", seeds, more, n_steps=10, three_d=three_d,
                                  **_beaching()), capsys)
    assert _first(out["status"], BEACHED).tolist() == [3, 2, 0, 0, 0]
    assert _first(out["status"], OUTSIDE).tolist() == [0, 0, 1, 0, 1]
    assert _first(bare["status"], OUTSIDE).tolist() == [3, 2, 1, 0, 1]
    np.testing.assert_allclose(x[0, 2:], -22.986, atol=5e-4)
    assert (x[:2] > [[SHORE], [-21.0]]).all()
    np.testing.assert_array_equal([x, y], [x0, y0])
    for p, step in ((0, 3), (1, 2)):
        assert (out["status"][p, step - 1:] == BEACHED).all()
        assert (out["failure_reason"][p] == 0).all()
        assert np.isnan(out["vel_u"][p, step - 1:]).all() and np.isfinite(out["lon"][p]).all()
    assert (out["failure_reason"][4] == OUT_OF_BOUNDS).all()
    if three_d:
        np.testing.assert_array_equal(out["z"], bare["z"])
    assert "Particles at end:  alive 1, beached 2, outside" in log
    assert "    outside: 1 started in a land cell of the mesh\n" in log


@pytest.mark.parametrize("search", ["local", "walk"])
def test_without_modules_the_rule_runs(tmp_path, capsys, search):
    """Mixing alone, 2-D: kicks of 600 m from 0.1 cells (440 m) beside the shore strand; the
    seed on land ends as outside.  With resuspension in the same step the shore is a wall: all
    stay in the water.  Mutant: the rule only in a run with modules -> red."""
    _write(tmp_path, REST, dt_file=SPAN)
    seeds = np.vstack([_shore(60, -22.9), [[-23.5, 3.5]]])
    x, _, out, log = _run(_config(tmp_path, "never", seeds, {}, elem_search=search, **_beaching(),
                                  **_kh(50.0)), capsys)
    end = out["status"][:60, -1]
    assert 15 < (end == BEACHED).sum() < 55 and np.isin(end, (ALIVE, BEACHED)).all()
    assert (x[:60] > SHORE).all()
    assert out["status"][60, 0] == OUTSIDE and out["failure_reason"][60, 0] == OUT_OF_BOUNDS
    assert "    outside: 1 started in a land cell of the mesh\n" in log
    x, _, out, _ = _run(_config(tmp_path, "auto", seeds, {}, elem_search=search,
                                **_beaching(resuspension="auto"), **_kh(50.0)))
    assert (out["status"][:60] == ALIVE).all() and (x[:60] > SHORE).all()


def test_mixing_alone_strands_nobody_in_3d(tmp_path):
    """A kick onto land is not done there."""
    _write(tmp_path, REST, dt_file=SPAN, three_d=True)
    x, _, out, _ = _run(_config(tmp_path, "mix", _surface(_shore(60, -22.9), True), {},
                                three_d=True, **_beaching(), **_kh(50.0)))
    assert (out["status"] == ALIVE).all() and (x > SHORE).all()
    assert (x[:, 1:] != x[:, :-1]).mean() > 0.8


def test_a_surfaced_particle_strands(tmp_path):
    """Grains that rise to the surface and stay there as SURFACED, under a wind onto the shore:
    BEACHED without a reason, at the last wet position.  Mutant: the reason kept -> red."""
    _write(tmp_path, REST, dt_file=2 * SPAN, three_d=True)
    more = _wind(tmp_path, -10.0, 0.0, n=3)
    more["modules"]["buoyancy"] = {"w_sink": {"source": "constant", "value": -0.01},
                                   "surface_outcome": "to_surfaced", "bed_outcome": "clamp_alive"}
    seeds = [[-22.0 - 1e-6, 5.5, 0.0], [5.5, 5.5, 3.0]]
    x, _, out, _ = _run(_config(tmp_path, "slick", seeds, more, n_steps=8, three_d=True,
                                **_beaching()))
    surfaced = int(ParticleStatus.SURFACED)
    step = _first(out["status"], BEACHED)
    assert step.tolist() == [5, 0]
    assert (out["status"][0, :4] == surfaced).all() and (out["status"][0, 4:] == BEACHED).all()
    assert (out["failure_reason"][0, :4] == int(FailureReason.SURFACE_HIT)).all()
    assert not out["failure_reason"][0, 4:].any()
    assert (x[0, 5:] == x[0, 4]).all() and out["status"][1, -1] == surfaced


# ---------------------------------------------------------------------------
# land at the border of the arrays
# ---------------------------------------------------------------------------

def _raster(folder, model, levels, seeds, wind, *, three_d, n=6, span=SPAN, beach=True,
            rotation=None):
    """A run of still water with wind drag, seeds in degrees; ``levels`` (rows, columns),
    ``span`` the seconds between the two records of the wind."""
    folder.mkdir(parents=True, exist_ok=True)
    grid = {c: np.linspace(-1.0, 2.0, 7) for c in ("lon", "lat")}
    sd.wind_file(folder / "wind.nc", T0 + span * np.arange(2), *wind, **grid)
    if model == "nemo":
        zero = np.zeros((K, NY, NX))
        _write_case(folder, levels, np.full((NY, NX), DZ), zero, zero, n_time=n + 1)
        mesh, data = {"meshpath": "mesh_mask.nc", "nemo_grid": "cgrid"}, "E_grid_T.nc"
    else:
        box = _mitgcm_box()
        box.levels[:] = levels
        _mitgcm_files.write(folder, "xmitgcm", _mitgcm_files.uniform(0.0, 0.0), box, dt_file=SPAN)
        mesh, data = {"meshpath": "grid.nc"}, "data.nc"
    np.savetxt(folder / "s.dat", _surface(seeds, three_d), fmt="%.17g")
    raw = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d, "track_failure_reason": True},
           "numerics": {"dt": DT, "integrator": "rk4", "temporal_interp": True,
                        **(_beaching() if beach else {})},
           "mesh": {"type": model, **mesh},
           "data": {"ncinput": data, "inicloud": "s.dat", "output_path": "out.zarr",
                    "time_averaging": "instant",
                    "aux_streams": {"atmos": sd.stream("wind.nc", sd.WIND_ROLES)}},
           "modules": {"windage": {"stream": "atmos", "wind_factor": FACTOR}},
           "time": {"start_time_idx": 0, "n_steps": n}}
    if rotation:
        raw["mesh"]["rotation"] = rotation
    (folder / "run.yaml").write_text(yaml.safe_dump(raw))
    return _run(folder / "run.yaml")


def _mitgcm_box():
    return _mitgcm_files.box(0.0, 0.1, 12, 0.0, 1.0, 10)


def _basin(model, closed):
    """Wet levels, and the west, east, south and north end (deg) of the wet cells of the mesh."""
    if model == "mitgcm":
        levels = np.full((10, 12), 4)
        if closed:
            levels[-1] = levels[:, -1] = 0
        return levels, (0.0, 1.1, 0.0, _mitgcm_box().edges[-2])
    levels = np.full((NY, NX), K)
    if closed:
        levels[[0, -1]] = levels[:, [0, -1]] = 0
    return levels, (0.0, (NX - 1 - closed) * D, 0.0, (NY - 1 - closed) * D)


@pytest.mark.parametrize("three_d", [False, True], ids=["2d", "3d"])
@pytest.mark.parametrize("closed", [True, False], ids=["box", "crop"])
@pytest.mark.parametrize("model", ["nemo", "mitgcm"])
def test_over_land_at_the_raster_border(tmp_path, model, closed, three_d):
    """A wind that blows outward from the middle, 10 m/s at the walls: the particle 0.2 cells
    from each wall leaves the wet cells in the third step.  In a box closed all round it strands,
    with or without a dry cell behind the wall; in a crop wet to its border it leaves the mesh.
    Mutant: the edge of the mesh as the coast -> the crop strands them, red."""
    levels, (w, e, s, n) = _basin(model, closed)
    cx, cy, rx, ry, d = (w + e) / 2, (s + n) / 2, (e - w) / 2, (n - s) / 2, 0.02
    seeds = [[w + d, cy], [e - d, cy], [cx, s + d], [cx, n - d], [cx, cy]]
    wind = (lambda t, lon, lat: 10.0 * (lon - cx) / rx, lambda t, lon, lat: 10.0 * (lat - cy) / ry)
    x, y, out, _ = _raster(tmp_path, model, levels, seeds, wind, three_d=three_d)
    want = BEACHED if closed else OUTSIDE
    assert _first(out["status"], want).tolist() == [3, 3, 3, 3, 0]
    assert (out["status"][:, :2] == ALIVE).all() and (out["status"][4] == ALIVE).all()
    assert (out["status"][:4, 2:] == want).all()
    assert ((out["failure_reason"][:4, 2:] == 0) == closed).all()
    for a in (x[:4], y[:4]):
        np.testing.assert_array_equal(a[:, 3:], np.repeat(a[:, 2:3], 4, axis=1))
    assert (np.hypot(x - x[:, :1], y - y[:, :1])[:4, 2] > 0.4).all()


def test_a_cell_between_land_and_the_open_edge(tmp_path):
    """The west border is land, the southern edge is open: the cell in the corner has one side of
    each, and which of them a step comes to first decides.  Mutants: no regard to the open sides
    of a cell -> red; every step that leaves this cell counted as gone -> red."""
    levels, _ = _basin("nemo", True)
    levels[0] = K
    seeds = np.array([[0.2, 0.5], [0.5, 0.2], [0.2, 1.5], [1.5, 0.2]]) * D
    *_, out, _ = _raster(tmp_path, "nemo", levels, seeds, (-10.0, -10.0), three_d=False)
    assert out["status"][:, -1].tolist() == [BEACHED, OUTSIDE, BEACHED, OUTSIDE]


# ---------------------------------------------------------------------------
# resuspension and the criteria
# ---------------------------------------------------------------------------

def _stranding(folder, tag, seeds, wind, **beaching):
    return _run(_config(folder, tag, seeds, wind, n_steps=10, **_beaching(**beaching)))


def test_resuspension(tmp_path):
    """The seed strands in step 3 and is back at the last wet position, from where the wind
    strands it again: with ``auto`` and one step it never shows as BEACHED, with three steps it
    does at two records of three.  The file has no depths, so the depth of the mesh is 0.
    Mutant: the depth of the nearest node as the water depth -> nobody returns, red."""
    _write(tmp_path, REST, dt_file=2 * SPAN)
    wind = _wind(tmp_path, -10.0, 0.0, n=3)
    x, _, out, _ = _stranding(tmp_path, "one", [[-22.5, 5.5]], wind, resuspension="auto")
    assert (out["status"] == ALIVE).all()
    assert (x[0, 2:] == x[0, 2]).all() and SHORE < x[0, 2] < -22.98
    x3, _, out, _ = _stranding(tmp_path, "three", [[-22.5, 5.5]], wind, resuspension="auto",
                               min_wet_steps=3)
    B, A = BEACHED, ALIVE
    assert out["status"][0].tolist() == [A, A, B, B, A, B, B, A, B, B]
    np.testing.assert_array_equal(x3, x)
    *_, out, _ = _stranding(tmp_path, "never", [[-22.5, 5.5]], wind)
    assert out["status"][0].tolist() == [A, A] + 8 * [B]


@pytest.mark.parametrize("how", ["stochastic", "auto_or_stochastic"])
def test_stochastic_resuspension(tmp_path, how):
    """Released in a step whose draw is below ``1 - exp(-dt / t_resuspend)``, stranded again by
    the wind in the next: the status of every step from its own draw."""
    P, seed = 40, 7
    _write(tmp_path, REST, dt_file=2 * SPAN)
    *_, out, _ = _stranding(tmp_path, how, _shore(P), _wind(tmp_path, -10.0, 0.0, n=3),
                            resuspension=how, t_resuspend=2 * DT, min_wet_steps=99, seed=seed)
    p = 1.0 - np.exp(-0.5)
    back = np.array([[_u01(seed, 0, i, g, COMP_RESUSP) < p for g in range(2, 10)]
                     for i in range(P)])
    assert (out["status"][:, :2] == ALIVE).all() and 0.2 < back.mean() < 0.6
    np.testing.assert_array_equal(out["status"][:, 2:], np.where(back, ALIVE, BEACHED))


@pytest.mark.parametrize("three_d", [False, True], ids=["2d", "3d"])
def test_coastal_element_and_stochastic(tmp_path, three_d):
    """Still water, no push.  ``coastal_element`` takes the cell with a closed side at any depth
    of the particle, not the second one from the shore, not the one at the open edge.
    ``stochastic`` strands in those cells with ``1 - exp(-dt / t_beach)`` per step: the number
    after ``t_beach``, and the step of each particle from its draws."""
    _write(tmp_path, REST, dt_file=SPAN, three_d=three_d)
    seeds = np.array([[-22.5, 5.5], [-21.5, 5.5], [5.5, -23.5], [5.5, 5.5]])
    if three_d:
        seeds = np.column_stack([seeds, np.full(4, 25.0)])
    *_, out, _ = _run(_config(tmp_path, "coastal", seeds, {}, n_steps=2, three_d=three_d,
                              **_beaching("coastal_element")))
    assert out["status"].tolist() == [2 * [BEACHED]] + 3 * [2 * [ALIVE]]

    P, seed = 400, 3
    seeds = np.vstack([_surface(_shore(P), three_d),
                       _surface([[-21.5, 5.5], [5.5, -23.5]], three_d)])
    *_, out, _ = _run(_config(tmp_path, "chance", seeds, {}, three_d=three_d,
                              **_beaching("stochastic", t_beach=SPAN, seed=seed)))
    p = 1.0 - np.exp(-DT / SPAN)
    hit = np.array([[_u01(seed, 0, i, g, COMP_BEACH) < p for g in range(6)] for i in range(P)])
    np.testing.assert_array_equal(out["status"][:P] == BEACHED, np.logical_or.accumulate(hit, 1))
    assert (out["status"][P:] == ALIVE).all()
    share = 1.0 - np.exp(-1.0)
    beached = (out["status"][:, -1] == BEACHED).sum()
    assert abs(beached - P * share) < 4.0 * np.sqrt(P * share * (1.0 - share)), beached


@pytest.mark.parametrize("model,three_d", [("nemo", False), ("nemo", True), ("mitgcm", False)],
                         ids=["nemo-2d", "nemo-3d", "mitgcm-2d"])
def test_a_trial_point_beyond_the_raster(tmp_path, model, three_d):
    """A wind outward from the middle that turns round within the one step: the end point of RK4
    is the start, the second stage lies 0.3 cells beyond the wall.  Where the mesh has no cell
    there the step fails: over a closed side the particle is BEACHED where the step began, over
    an open edge OUTSIDE.  A wall with dry cells behind it keeps the particle in the water.
    Mutants, each red: no remap of a failed step; the edge of the mesh as the coast."""
    for closed in (True, False):
        levels, (w, e, s, n) = _basin(model, closed)
        cx, cy, rx, ry, d = (w + e) / 2, (s + n) / 2, (e - w) / 2, (n - s) / 2, 0.002
        seeds = np.array([[w + d, cy], [e - d, cy], [cx, s + d], [cx, n - d]])
        turn = _ramp(1.0, -1.0, DT)
        wind = (lambda t, lon, lat: 10.0 * (lon - cx) / rx * turn(t, lon, lat),
                lambda t, lon, lat: 10.0 * (lat - cy) / ry * turn(t, lon, lat))
        kw = {"three_d": three_d, "n": 1, "span": DT}
        folder = tmp_path / ("box" if closed else "crop")
        _, _, bare, _ = _raster(folder / "bare", model, levels, seeds, wind, beach=False, **kw)
        x, y, out, _ = _raster(folder / "beach", model, levels, seeds, wind, **kw)
        # NEMO's arrays end at the west and south walls: the east and north ones have dry cells
        fails = np.array([True, not closed or model == "mitgcm"] * 2)
        np.testing.assert_array_equal(bare["status"][:, 0], np.where(fails, OUTSIDE, ALIVE))
        assert (bare["failure_reason"][fails, 0]
                == int(FailureReason.INTERPOLATION_FAILED)).all()
        ended = BEACHED if closed else OUTSIDE
        np.testing.assert_array_equal(out["status"][:, 0], np.where(fails, ended, ALIVE))
        reason = 0 if closed else int(FailureReason.INTERPOLATION_FAILED)
        assert (out["failure_reason"][fails, 0] == reason).all()
        np.testing.assert_allclose(x[fails, 1] * H, seeds[fails, 0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(y[fails, 1] * H, seeds[fails, 1], rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# configured runs
# ---------------------------------------------------------------------------

def test_cut_and_split(tmp_path):
    """Wind, ``Kh``, stochastic stranding and both ways of resuspension: a run resumed after
    every fourth step, two shards, one and 8 threads and the background reading write the bytes
    of the whole run.  Mutant: the count of wet steps not restored from the checkpoint -> red."""
    _write(tmp_path, REST, dt_file=2 * SPAN)
    more = _wind(tmp_path, -10.0, 0.0, n=3)
    seeds = _shore(40)
    keys = _beaching("stochastic", resuspension="auto_or_stochastic", min_wet_steps=3,
                     t_beach=SPAN, t_resuspend=4 * DT, seed=5)
    names = ("lon", "lat", "status", "failure_reason", "vel_u", "vel_v")

    def run(tag, threads=1, rows=seeds, header="", **numerics):
        path = _config(tmp_path, tag, rows, more, n_steps=9, **keys, **_kh(20.0), **numerics)
        if header:
            seed_file = tmp_path / f"{tag}.dat"
            seed_file.write_text(header + seed_file.read_text())
        before = numba.get_num_threads()
        numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
        try:
            return _run(path)[2]
        finally:
            numba.set_num_threads(before)
    whole = run("whole", prefetch_background=0)
    status = whole["status"]
    back = (status[:, :-1] == BEACHED) & (status[:, 1:] == ALIVE)
    assert (status == BEACHED).any(axis=1).sum() > 20 and back.any(axis=1).sum() > 10
    for tag, kw in (("cut", {"resume": "auto", "stop_every": 4}),
                    ("threads", {"threads": 8, "prefetch_background": 2})):
        _bytes_equal(run(tag, **kw), whole, names)
    parts = [run("first", rows=seeds[:17], header="# kelp particle_offset 0\n"),
             run("second", rows=seeds[17:], header="# kelp particle_offset 17\n")]
    _bytes_equal({k: np.concatenate([p[k] for p in parts]) for k in names}, whole, names)


def test_statistics_see_the_strandings(tmp_path):
    """The transitions of ``failures``, the counts of ``budget`` by status and the end record are
    those of the trajectories: strandings, returns, the open edge and a seed on land.
    Mutant: the statistics given the state before the beaching hook -> red."""
    _write(tmp_path, REST, dt_file=2 * SPAN)
    more = _wind(tmp_path, -10.0, -1.0, n=3)
    more["statistics"] = {
        "end_record": True, "windows": {"hour": {"every_days": 1.0 / 24.0}},
        "grids": {"map": {"lonlat": {"lon": [-1.0, 1.0, 0.25], "lat": [-1.0, 1.0, 0.25]}}},
        "items": [{"name": "f", "type": "failures", "grid": "map", "by": ["cell"]},
                  {"name": "b", "type": "budget", "by": ["window"], "window": "hour"}]}
    seeds = [[-22.5, 5.5], [-22.5, -5.5], [5.5, -23.99], [5.5, 5.5], [-23.5, 3.5]]
    x, _, out, _ = _run(_config(tmp_path, "stat", seeds, more, n_steps=10,
                                **_beaching(resuspension="auto", min_wet_steps=3)))
    status = out["status"]
    before = np.column_stack([np.full(len(seeds), ALIVE), status[:, :-1]])
    res = open_statistics(str(tmp_path / "stat_stats.zarr"))
    f = res.items["f"]
    got = {name: int(f["count"].sel(transition=name).sum())
           for name in ("alive_to_beached", "alive_to_outside", "beached_to_alive")}
    want = {name: int(((before == a) & (status == b)).sum()) for name, a, b in (
        ("alive_to_beached", ALIVE, BEACHED), ("alive_to_outside", ALIVE, OUTSIDE),
        ("beached_to_alive", BEACHED, ALIVE))}
    assert got == want == {"alive_to_beached": 6, "alive_to_outside": 2, "beached_to_alive": 4}

    b = res.items["b"]["count"]
    of = {"alive": ALIVE, "beached": BEACHED, "outside": OUTSIDE}
    for name, code in of.items():
        np.testing.assert_array_equal(b.sel(status=name).values[:10], (status == code).sum(axis=0),
                                      err_msg=name)

    t = res.table("_set")
    np.testing.assert_array_equal(t["end_status"], [1, 1, 2, 0, 2])
    np.testing.assert_array_equal(t["resuspensions"],
                                  ((before == BEACHED) & (status == ALIVE)).sum(axis=1))
    np.testing.assert_array_equal(t["end_n"][:2], [9, 9])       # the step of the last stranding
    np.testing.assert_allclose(t["end_lon"][:2], x[:2, -1] * H, rtol=0, atol=1e-12)


def test_with_modules_in_3d(tmp_path):
    """Sinking grains with a decaying weight under a wind onto the shore: while BEACHED they
    neither sink nor lose weight, and go on doing both once they are back.  A step that begins
    in the water takes its share of the weight also when it strands.
    Mutants, each red: the column step, or the weight, also for BEACHED particles."""
    _write(tmp_path, REST, dt_file=2 * SPAN, three_d=True)
    more = _wind(tmp_path, -10.0, 0.0, n=3)
    more["modules"]["windage"]["depth"] = 10.0
    w, m0 = 1e-4, 1e-5
    more["modules"]["buoyancy"] = {"w_sink": {"source": "constant", "value": w},
                                   "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}
    more["modules"]["bgc_traits"] = {"m0": m0}
    seeds = [[-22.7, 5.5, 1.0], [5.5, 5.5, 1.0]]
    x, _, out, _ = _run(_config(tmp_path, "grain", seeds, more, n_steps=8, three_d=True,
                                **_beaching(resuspension="auto", min_wet_steps=3)))
    status = out["status"]
    before = np.column_stack([[ALIVE, ALIVE], status[:, :-1]])
    moves = (before == ALIVE) & (status == ALIVE)
    assert (status[0] == BEACHED).sum() >= 3 and ((before == BEACHED) & (status == ALIVE))[0].any()
    assert (status[1] == ALIVE).all()
    z = np.column_stack([[1.0, 1.0], out["z"]])
    np.testing.assert_allclose(np.diff(z, axis=1), np.where(moves, w * DT, 0.0), rtol=0, atol=1e-9)
    n = np.column_stack([[1.0, 1.0], out["bgc_n"]])
    np.testing.assert_allclose(n[:, 1:] / n[:, :-1],
                               np.where(before == ALIVE, np.exp(-m0 * DT), 1.0), rtol=1e-12)


def test_backward(tmp_path):
    """Back in time with the wind reversed: the strandings, returns and positions of the run
    forward.  Mutant: the coast rule only forward in time -> red."""
    _write(tmp_path, REST, dt_file=2 * SPAN)
    seeds = [[-22.5, 5.5], [-20.7, -21.4], [5.5, -23.99], [5.5, 5.5]]
    keys = _beaching(resuspension="auto", min_wet_steps=3)
    x0, y0, fwd, _ = _run(_config(tmp_path, "forward", seeds, _wind(tmp_path, -10.0, -1.0, n=3),
                                  n_steps=10, **keys))
    back = {**_wind(tmp_path, 10.0, 1.0, n=3),
            "mode": {"track_failure_reason": True, "time_dir": -1.0},
            "time": {"start_date": "2020-01-01T12:00", "n_steps": 10}}
    x, y, out, _ = _run(_config(tmp_path, "backward", seeds, back, **keys))
    assert (fwd["status"] == BEACHED).sum() >= 8
    np.testing.assert_array_equal(out["status"], fwd["status"])
    np.testing.assert_array_equal(out["failure_reason"], fwd["failure_reason"])
    np.testing.assert_allclose([x, y], [x0, y0], rtol=0, atol=1e-9)


@pytest.mark.parametrize("rotation", [None, "fesom2"])
def test_frames(tmp_path, rotation):
    """A closed box under an outward wind, in the geographic and in a rotated frame: the same
    strandings, at the positions where a wind of constant speed per place leaves them.
    Mutant: a failed step remapped only without ``mesh.rotation`` -> red."""
    levels, (w, e, s, n) = _basin("nemo", True)
    cx, cy, rx, ry, d = (w + e) / 2, (s + n) / 2, (e - w) / 2, (n - s) / 2, 0.02
    seeds = [[w + d, cy], [e - d, cy], [cx, s + d], [cx, n - d], [cx, cy]]
    wind = (lambda t, lon, lat: 10.0 * (lon - cx) / rx, lambda t, lon, lat: 10.0 * (lat - cy) / ry)
    x, y, out, _ = _raster(tmp_path, "nemo", levels, seeds, wind, three_d=False, rotation=rotation)
    assert _first(out["status"], BEACHED).tolist() == [3, 3, 3, 3, 0]
    assert (out["failure_reason"] == 0).all() and (out["status"][4] == ALIVE).all()
    np.testing.assert_array_equal(x[:4, 3:], np.repeat(x[:4, 2:3], 4, axis=1))
    # the speed grows with the distance from the middle: two RK4 steps of dr/dt = a r / dt
    half = np.array([rx, rx, ry, ry])
    a = FACTOR * 10.0 * DT / 111120.0 / half
    left = half - (half - d) * (1 + a + a**2 / 2 + a**3 / 6 + a**4 / 24) ** 2
    np.testing.assert_allclose([x[0, -1] * H - w, e - x[1, -1] * H, y[2, -1] * H - s,
                                n - y[3, -1] * H], left, rtol=0, atol=2e-5)


def test_strands_beside_the_seam_and_the_fold(tmp_path):
    """A global NEMO grid with a land cell just south of the seam and one just south of the fold
    (y = 0 is both): a southward wind takes particles from the north across into land, which
    strands them on their own side; beside each, one crosses into water and goes on.
    Mutant: the end point kept as the position of a stranded particle -> red."""
    _orca_case(tmp_path, "F", True, vy=0.0)
    lay = canon_layout("F")
    tmask = _orca_fields("F", True, 0.0)[3].copy()
    for j, i in ((4, 1), (lay.J, 6)):
        tmask[j, i] = 0.0
    from kelp.readers.nemo._layout import nemo_cgrid_to_canonical
    tmask = strip(nemo_cgrid_to_canonical(tmask, lay, "T"), True)
    with xr.open_dataset(tmp_path / "mesh_mask.nc") as ds:
        ds = ds.load()
    ds["tmask"] = ds.tmask.dims, tmask[None]
    (tmp_path / "mesh_mask.nc").unlink()
    ds.to_netcdf(tmp_path / "mesh_mask.nc")
    for g in "TUV":
        ds = xr.load_dataset(tmp_path / f"EXP_grid_{g}.nc")
        later = ds.assign_coords(time_counter=ds.time_counter + np.timedelta64(1, "D"))
        (tmp_path / f"EXP_grid_{g}.nc").unlink()
        xr.concat([ds, later], "time_counter").to_netcdf(tmp_path / f"EXP_grid_{g}.nc")
    assert NC == 24
    # beside the seam (x < -1) and beside the fold (-1 < x < 1); the 2nd and 4th cross into water
    seeds = np.array([[-1.226, 0.012], [-1.131, 0.012], [-0.131, 0.012], [0.384, 0.012]])
    np.savetxt(tmp_path / "s.dat", seeds, fmt="%.17g")
    more = _wind(tmp_path, 0.0, -10.0, n=3)
    raw = {"mode": {"Fdrift2D": True, "Fdrift3D": False, "track_failure_reason": True},
           "numerics": {"dt": DT, "integrator": "rk4", "temporal_interp": True, **_beaching()},
           "mesh": {"type": "nemo", "nemo_grid": "cgrid", "meshpath": "mesh_mask.nc"},
           "data": {"ncinput": "EXP_grid_T.nc", "inicloud": "s.dat", "time_averaging": "instant",
                    "output_path": "seam.zarr", **more["data"]},
           "modules": more["modules"], "time": {"start_time_idx": 0, "n_steps": 5}}
    (tmp_path / "seam.yaml").write_text(yaml.safe_dump(raw))
    x, y, out, _ = _run(tmp_path / "seam.yaml")
    assert _first(out["status"], BEACHED).tolist() == [2, 0, 2, 0]
    assert (out["status"][[1, 3]] == ALIVE).all() and (y[[1, 3], -1] * H < -0.03).all()
    np.testing.assert_allclose(x[:, -1] * H, seeds[:, 0], rtol=0, atol=2e-3)
    np.testing.assert_allclose(y[[0, 2], -1] * H, 0.012 - 0.3 * DT / 111120.0, rtol=0, atol=1e-6)
    assert (out["failure_reason"] == 0).all()
