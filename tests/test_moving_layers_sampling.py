"""Moving layers on C-grids: averages over a depth, sampled scalars, the velocity of the statistics
and of ``FlowSampler``, the seeds against the floor.  The place of a point among the layers comes from
the stretch ``J`` of its cell at the instant of the sample, and every speed is in m/s of the model:
the transports and ``J`` are blended between two records first, then divided once.

Each test names in its docstring the change of the source (mutant) that turns it red."""
import importlib.util
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp import seedcheck
from kelp.cli.main import main as kelp
from kelp.core.config import load_config
from kelp.core.io import LazyLerpField, VelocityField
from kelp.core.particles import ParticleStatus, make_state
from kelp.engine import capabilities, registry
from kelp.engine.velocity_terms import (ColumnSource, _stage_columns, column_payload,
                                        column_stretch, column_table_of, sample_columns)
from kelp.statistics import FlowSampler, open_statistics
from kelp.writers import load_trajectories
from tests._info_refusal import refusal
from tests import _physics_column_probe as draft
from tests import _primary_probe as primary
from tests._moving_layers import D, DZ, K, NX, NY, ZW, _box, nemo_files
from tests.test_nemo_cgrid import _field

HOUR = 3600.0
#: J of the western cells at the three records of a run, and the seconds between two of them
TIDE, SPAN = (0.8, 1.3, 0.9), 3 * HOUR
FINE = {"quantum": 1e-14, "max": 8.0}


@pytest.fixture(autouse=True)
def _probes(monkeypatch, tmp_path_factory):
    """The modules of the tests, their drivers compiled once in one folder."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(draft.DraftProbe)
    registry.register_module(primary.PrimaryProbe)
    monkeypatch.setattr(capabilities, "ROWS",
                        tuple(r for r in capabilities.ROWS if r.row_id != "side_3d"))
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.getbasetemp() / "drivers"))


def _files(folder, **kw):
    """:func:`nemo_files` with the number of the layer as ``temp`` too, in degC."""
    folder.mkdir(parents=True, exist_ok=True)
    files = nemo_files(folder, **{"stretch": TIDE, "seconds": SPAN, **kw})
    ds = xr.load_dataset(files.data)
    ds["temp"] = ds["thetao"].dims, ds["thetao"].values, {"units": "degC"}
    ds.to_netcdf(files.data)
    return files


def _yaml(files, tag, seeds, *, dt=600.0, n_steps=1, start="2020-01-01T00:00", mesh=(), **more):
    """The configuration of a 3-D run on ``files``; ``more``: keys of its sections."""
    folder = Path(files.data).parent
    np.savetxt(folder / f"{tag}.dat", np.atleast_2d(seeds), fmt="%.17g")
    raw = {"mode": {"Fdrift2D": False, "Fdrift3D": True},
           "numerics": {"dt": dt, "integrator": "rk4", "temporal_interp": True},
           "mesh": {"type": "nemo", "nemo_grid": "cgrid", "meshpath": files.mesh, **dict(mesh)},
           "data": {"ncinput": files.data, "inicloud": str(folder / f"{tag}.dat"),
                    "time_averaging": "instant", "output_path": str(folder / f"{tag}.zarr")},
           "time": {"start_date": start, "n_steps": n_steps}}
    for key, value in more.items():
        raw[key] = {**raw.get(key, {}), **value}
    path = folder / f"{tag}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def _run(path):
    assert kelp(["run", str(path)]) == 0
    return load_trajectories(load_config(str(path)).data.output_path)


def _west(t, tide=TIDE):
    """J of the western cells ``t`` seconds after the first record."""
    return np.interp(t, SPAN * np.arange(len(tide)), tide)


# ---------------------------------------------------------------------------
# averages over a depth
# ---------------------------------------------------------------------------

PROFILE = np.array([0.3, 0.2, 0.1, -0.1, 0.05])
JS = (0.7, 0.9, 1.3)                              # of the records a, b, t
#: two points in two cells away from the walls, and depths above, in and below the bed
LON = np.repeat([2.5 * D, 5.3 * D], 5)
LAT = np.full(10, 2.5 * D)
DEPTH = np.tile([4.0, 21.0, 30.0, 44.0, 90.0], 2)


def _records(mesh, speeds=PROFILE):
    """Three records of a uniform flow to the east, in m/s of the model ``(1, 2, -1) speeds``: the
    record holds it times J, the thickness of the layers over that at rest.  The temperature is the
    number of the layer."""
    out = []
    for by, j in zip((1.0, 2.0, -1.0), JS):
        u = np.broadcast_to((by * j * speeds)[:, None, None], (K, NY, NX)).copy()
        vel = _field(mesh, u, np.zeros_like(u), temp=np.broadcast_to(
            np.arange(float(K))[:, None, None], (K, NY, NX)).copy())
        out.append(VelocityField(u=vel.u, v=vel.v, eta=vel.eta, w=np.zeros((K + 1, mesh.n_elements)),
                                 uv_layout="side", scalars=vel.scalars,
                                 stretch=np.full(mesh.n_elements, j)))
    return out


def _by_hand(x, j, depth):
    """The mean of the layer values ``x`` over ``[0, depth]`` where the layers are ``j DZ`` thick;
    what lies below the bed is at rest."""
    share = np.clip(depth[:, None] - j * ZW[:-1], 0.0, j * DZ)
    return share @ x / depth


def _state(depth, status=1):
    n = len(depth)
    return make_state(LON[:n].copy(), LAT[:n].copy()).replace(
        status=np.full(n, status, np.int32), extras={"d": np.asarray(depth, float)})


def _ask(evaluator, role, **kw):
    return registry.ColumnField(**{
        "module": "m", "module_id": 1, "kind": "passive_step", "evaluator": evaluator, "role": role,
        "north": None, "source_var": None, "depth_from": "d", "params": None, "offset_const": None,
        **kw})


def test_mean_over_a_draught():
    """At the start of a step between two records: the mean over a draught, the layer at a depth and the
    top layer in m/s, the mean of the layers in degC.  Mutants: a speed not divided by J; the
    depth not divided by it; the scalar divided too; J of one record."""
    mesh = _box()[0]
    a, b, _ = _records(mesh)
    j = 0.6 * JS[0] + 0.4 * JS[1]
    blend = (0.6 * JS[0] * 1.0 + 0.4 * JS[1] * 2.0) / j            # transports, then one division

    def sample(vel, *fields, state=_state(DEPTH)):
        got = sample_columns(fields, vel, mesh, state, tables={}, constants={}, sample_interp="leastsq")
        return [got[("primary", 1, f.role)][0] for f in fields]
    vel = LazyLerpField(a, b, 0.4)
    um, uk, ut, tm = sample(
        vel, _ask("column_mean", "u", north="v"), _ask("column_at", "k", north="l"),
        _ask("column_top", "a", north="b", depth_from=None), _ask("column_mean", "t", source_var="temp"))
    speeds = blend * PROFILE
    layer = np.minimum((DEPTH / (j * DZ)).astype(int), K - 1)
    np.testing.assert_allclose(ut, speeds[0], rtol=1e-5)            # the width of a cell on a sphere
    np.testing.assert_allclose(um, _by_hand(speeds, j, DEPTH), rtol=1e-5)
    np.testing.assert_allclose(uk, speeds[layer], rtol=1e-5)
    alone, = sample(vel, _ask("column_top", "a", north="b", depth_from=None))
    np.testing.assert_array_equal(alone, ut)
    below = np.maximum(DEPTH - j * ZW[-1], 0.0) / DEPTH             # the lowest layer goes on there
    np.testing.assert_allclose(tm, _by_hand(np.arange(5.0), j, DEPTH) + 4.0 * below, rtol=1e-12)
    # a uniform column of 35 m: exactly the top layer, down to the bed
    um, ut = sample(_records(mesh, np.full(K, 0.3))[0], _ask("column_mean", "u", north="v"),
                    _ask("column_top", "a", north="b", depth_from=None),
                    state=_state([0.0, 12.0, 34.9]))
    np.testing.assert_array_equal(um, ut)
    np.testing.assert_allclose(um, 0.3, rtol=1e-5)


def test_far_below_the_bed_is_the_lowest_layer():
    """The layer at a depth of 100 km is the lowest wet one of the cell, for a particle that lies on
    the bed as well, whatever J is, and ``column_bottom`` gives the same without a depth.
    Mutants: 0 below the bed, as in the mean; the top layer for a field without a depth."""
    nlev = np.full((NY, NX), K)
    nlev[:, 5:8] = 3
    mesh = _box(nlev)[0]
    a, b, _ = _records(mesh)
    rest = VelocityField(u=a.u / JS[0], v=a.v, eta=a.eta, w=a.w, uv_layout="side")
    for vel in (rest, a, LazyLerpField(a, b, 0.0)):
        for status in (ParticleStatus.ALIVE, ParticleStatus.SETTLED):
            state = _state(np.full(10, 1e5), int(status))
            got = sample_columns([_ask("column_at", "k", north="l")], vel, mesh, state, tables={},
                                 constants={}, sample_interp="leastsq")[("primary", 1, "k")]
            assert (got[1] == 1.0).all()
            np.testing.assert_allclose(got[0], np.repeat(PROFILE[[4, 2]], 5), rtol=1e-5)
            lowest = sample_columns([_ask("column_bottom", "k", north="l", depth_from=None)], vel,
                                    mesh, state, tables={}, constants={}, sample_interp="leastsq")
            np.testing.assert_array_equal(lowest[("primary", 1, "k")], got)


def test_anomaly_at_a_stage():
    """The mean minus the top layer at a stage has the J of the stage.  Mutants: that of the start of
    the step; the anomaly not divided."""
    mesh = _box()[0]
    a, b, t = _records(mesh)
    vel = LazyLerpField(a, b, 0.4)
    arrays, alpha0, ahead = column_payload(vel, t, 1000.0)
    source = ColumnSource(mesh=mesh, layout="side", table=column_table_of({}, mesh, "side", K),
                          arrays=arrays, alpha0=alpha0, dt_to_next=ahead,
                          fields=((1, "u", "v", "d"),), stretch=column_stretch(vel, t, mesh))
    terms = SimpleNamespace(columns=source, c=(0.0, 0.5, 1.0), properties={"d": DEPTH})
    for k, c in enumerate(terms.c):
        by = c * 1000.0 / 1000.0
        ja, ju = 0.6 * JS[0] + 0.4 * JS[1], 0.6 * JS[0] + 0.4 * 2.0 * JS[1]
        j, transport = (1 - by) * ja + by * JS[2], (1 - by) * ju - by * JS[2]
        speeds = transport / j * PROFILE
        got, ok = _stage_columns(terms, k, 1000.0, LON, LAT, np.ones(10, bool), None)[(1, "u")]
        assert (ok == 1).all()
        np.testing.assert_allclose(got, _by_hand(speeds, j, DEPTH) - speeds[0], rtol=1e-5, atol=1e-15)


def test_a_draught_in_a_run(tmp_path):
    """Floats in 60 m of water where the mesh at rest has 50 m.  The speed at the start of a step is that
    of the top layer plus the anomaly, which is nothing down to the bed; a deeper draught has the
    share in the water of it.  Mutants: the averages of a run without J (each of the three)."""
    files = _files(tmp_path, stretch=[1.2, 1.2, 1.2])
    seeds = [(2.5 * D, 2.3 * D, 0.0, 0.0, 1.0, 0, d) for d in (30.0, 55.0, 80.0)]
    path = _yaml(files, "berg", seeds, n_steps=3, dt=900.0, modules={
        "draft_probe": {"sample": ["mean", "top", "temp"]}}, start="2020-01-01T00:20")
    out = draft.run(path)
    assert (out["status"] == int(ParticleStatus.SURFACED)).all()
    share = np.array([1.0, 1.0, 60.0 / 80.0])[:, None]
    assert (np.abs(out["probe_ut"]) > 0.01).all()
    np.testing.assert_allclose(out["probe_um"], share * out["probe_ut"], rtol=1e-12)
    np.testing.assert_allclose(out["probe_u0"], out["probe_um"], rtol=1e-12)
    np.testing.assert_allclose(out["probe_v0"], out["probe_vm"], rtol=1e-12)
    # 12 m to a layer: 0, 1, 2 (6 m) / 0 .. 4 (7 m) / 0 .. 4 and what is below the bed
    want = [(12 * 1 + 6 * 2) / 30, (12 * 6 + 7 * 4) / 55, (12 * 10 + 20 * 4) / 80]
    np.testing.assert_allclose(out["probe_tmean"], np.tile(want, (3, 1)).T, rtol=1e-12)
    np.testing.assert_array_equal(out["probe_tkeel"], np.tile([2.0, 4.0, 4.0], (3, 1)).T)


# ---------------------------------------------------------------------------
# statistics and FlowSampler
# ---------------------------------------------------------------------------

def test_statistics_speed_is_the_step_speed(tmp_path):
    """Between two records of different J the first stage of the step, ``FlowSampler`` and the ``sums``
    of a run read one velocity.  Mutant: the speed of each record divided by its own J."""
    files = _files(tmp_path, side=None)
    x, y = np.meshgrid([1.5 * D, 2.6 * D, 5.3 * D], [1.4 * D, 2.7 * D])
    seeds = np.column_stack([x.ravel(), y.ravel(), np.linspace(1.0, 30.0, 6)])
    path = _yaml(files, "flow", seeds, dt=400.0, n_steps=2, start="2020-01-01T01:00", statistics={
        "quantities": {"u": FINE, "v": FINE},
        "items": [{"name": "flow", "type": "sums", "by": [], "quantities": ["u", "v"]}]})
    out = _run(path)
    sums = open_statistics(str(path.with_suffix("")) + "_stats.zarr").items["flow"]
    points = [seeds.T, (out["lon"][:, 0], out["lat"][:, 0], out["z"][:, 0]),
              (out["lon"][:, 1], out["lat"][:, 1], out["z"][:, 1])]
    with FlowSampler(str(path)) as sampler:
        read = [sampler.velocity(*p, release_sec=400.0 * i) for i, p in enumerate(points)]
    for c, name in enumerate(("u", "v")):
        assert np.abs(read[0][c]).max() > 0.05
        for i in range(2):
            np.testing.assert_allclose(out[f"vel_{name}"][:, i], read[i][c], rtol=0, atol=1e-13)
        total = sums[f"sum_{name}"].values.sum() * FINE["quantum"]
        assert int(sums["n"].values.sum()) == 12
        np.testing.assert_allclose(total, read[1][c].sum() + read[2][c].sum(), rtol=0, atol=1e-12)
    # by hand in the middle of a cell, an hour after the first record: the mean of its two sides
    sides = (2 * files.u[0, 0, 2, 1:3] + files.u[1, 0, 2, 1:3]) / 3
    np.testing.assert_allclose(read[0][0][0], sides.mean() / _west(HOUR), rtol=1e-5)


def _tool(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "utils" / "seed_by_transport.py"
    spec = importlib.util.spec_from_file_location("seed_by_transport_moving", path)
    tool = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, tool)
    spec.loader.exec_module(tool)
    return tool


def test_bed_depth_and_transport(tmp_path, monkeypatch):
    """The floor of the release instant, and seeds that carry the water the record moves through the
    sides between two columns.  Mutants: the floor at rest; that of the start of the run."""
    files = _files(tmp_path)
    path = _yaml(files, "bed", [[0.2, 0.2, 5.0]], n_steps=40)
    lon, lat = np.array([0.5, 1.5, 3.4]) * D, np.array([0.5, 2.5, 3.5]) * D
    with FlowSampler(str(path)) as sampler:
        for t in (0.0, HOUR, SPAN, 5 * HOUR):
            np.testing.assert_allclose(sampler.bed_depth(lon, lat, release_sec=t),
                                       _west(t) * ZW[-1], rtol=1e-12)
    with FlowSampler(str(_yaml(files, "off", [[0.2, 0.2, 5.0]], mesh={"moving_layers": "off"}))) as s:
        np.testing.assert_array_equal(s.bed_depth(lon, lat, release_sec=HOUR), ZW[-1])

    job = tmp_path / "job.yaml"
    job.write_text(yaml.safe_dump({
        "config": "bed.yaml", "depth_edges": [0.0, 20.0, 45.0, 100.0], "release_sec": [SPAN],
        "section": {"inline": [{"name": "line", "coords": [[2 * D, 0.0], [2 * D, 4 * D]]}]},
        "max_piece_km": 5.6, "max_transport": 2.0e3, "direction": "both", "output": "rows.dat"}))
    assert _tool(monkeypatch).main([str(job)]) == 0
    rows = np.loadtxt(tmp_path / "rows.dat")
    assert 52.0 < rows[:, 2].max() < 65.0                           # deeper than the mesh at rest
    width = D * 111120.0
    through = np.abs(files.u[1, :, 1:NY - 1, 2]) * width * DZ        # u' times the thickness at rest
    np.testing.assert_allclose(rows[:, 4].sum(), through.sum(), rtol=1e-6)


W_SUM = {"statistics": {"quantities": {"w": {"quantum": 1e-9, "max": 0.1}},
                        "items": [{"name": "up", "type": "sums", "by": [], "quantities": ["w"]}]}}


def test_w_is_refused(tmp_path, capsys):
    """The vertical velocity of a run with moving layers is a flux through them: refused by the run and
    by ``kelp info`` before any output; with the layers at rest it is taken as before."""
    files = _files(tmp_path)
    seed = [[0.25, 0.25, 12.0]]
    path = _yaml(files, "up", seed, **W_SUM)
    text = "w is refused where the layers move with the sea surface"
    with refusal(ValueError, match=text):
        kelp(["run", str(path)])
    capsys.readouterr()
    assert kelp(["info", str(path)]) == 1 and text in capsys.readouterr().err
    assert not list(tmp_path.glob("up*.zarr"))
    path = _yaml(files, "rest", seed, mesh={"moving_layers": "off"}, **W_SUM)
    assert kelp(["info", str(path)]) == 0
    _run(path)
    assert (tmp_path / "rest_stats.zarr").exists()


# ---------------------------------------------------------------------------
# sampled scalars
# ---------------------------------------------------------------------------

#: levels a little above and below an interface, and the middle of the lowest layer
LEVELS = np.array([0.02, 0.98, 1.03, 2.95, 3.02, 4.5])


def _near_interfaces(tide):
    return np.column_stack([np.full(6, 2.3 * D), np.full(6, 1.7 * D), LEVELS * DZ * tide[0]])


@pytest.mark.parametrize("temporal", [True, False], ids=["between", "discrete"])
def test_sampled_value_rides_with_the_layer(tmp_path, temporal):
    """The tide lifts the layers evenly: a particle stays at its place among the layers, so what it
    samples of the number of the layer, for its records and for the statistics, never changes: the
    line between the centres of the stretched layers.  Red with the value of the layer (1.5.0); with
    the axis at rest; with J of the start of the step."""
    tide, dt, n = (TIDE, 1200.0, 12) if temporal else ((0.9, 1.0, 0.93), HOUR, 2)
    files = _files(tmp_path, stretch=tide, **({} if temporal else {"seconds": HOUR}))
    path = _yaml(files, "ride", _near_interfaces(tide), dt=dt, n_steps=n,
                 mode={"Fdrift2D": False, "Fdrift3D": True, "sample_vars": ["thetao"]},
                 numerics={"dt": dt, "integrator": "rk4" if temporal else "euler",
                           "temporal_interp": temporal},
                 statistics={"variables": ["thetao"],
                             "quantities": {"thetao": {"quantum": 0.01, "max": 10.0}},
                             "items": [{"name": "layer", "type": "sums", "by": [],
                                        "quantities": ["thetao"], "products": [["thetao", "thetao"]]}]})
    out = _run(path)
    level = np.clip(LEVELS - 0.5, 0.0, K - 1.0)
    assert (out["status"] == int(ParticleStatus.ALIVE)).all()
    np.testing.assert_allclose(out["z"][:, -1], LEVELS * DZ * (_west(dt * n) if temporal else tide[2]),
                               rtol=1e-9)
    np.testing.assert_allclose(out["thetao"], np.repeat(level[:, None], n, axis=1), rtol=0, atol=1e-12)
    sums = open_statistics(str(path.with_suffix("")) + "_stats.zarr").items["layer"]
    assert int(sums["n"].values.sum()) == 6 * n
    np.testing.assert_allclose(0.01 * sums["sum_thetao"].values.sum(), n * level.sum(), rtol=1e-12)
    np.testing.assert_allclose(1e-4 * sums["sum_thetao__thetao"].values.sum(), n * (level ** 2).sum(), rtol=1e-12)


def test_module_input_at_the_start(tmp_path):
    """A module reads the temperature at the place among the layers at the START of the step, on the
    line between their centres.  Red with the value of the layer (1.5.0); with the axis at rest; with
    J of the end of the step."""
    files = _files(tmp_path)
    path = _yaml(files, "read", _near_interfaces(TIDE), dt=1200.0, n_steps=12,
                 modules={"primary_probe": {"source_var": "temp"}})
    out = _run(path)
    np.testing.assert_array_equal(out["pp_ok"], 1.0)
    np.testing.assert_allclose(out["pp_value"], np.repeat(np.clip(LEVELS - 0.5, 0.0, 4.0)[:, None], 12, axis=1),
                               rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# seeds and particles against the floor
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("command", ["info", "run"])
def test_seed_line(tmp_path, capsys, command):
    """The seeds are compared with the floor in the first record of the run, where the surface is low:
    who is released below it stays below it when the surface rises.  A seed 5 mm below the floor at rest
    counts as one written at that depth.
    Mutants: the floor at rest; the first record of the file; the floor at rest without a tolerance."""
    files = _files(tmp_path)
    seeds = [[0.25, 0.25, 12.0], [0.25, 0.25, 45.0], [0.25, 0.25, 52.0], [0.25, 0.25, 50.005]]
    end = "(floor of the layers in the first record)"
    for tag, how, start, below, lowered in (("low", "auto", "2020-01-01T00:00", 3, True),
                                            ("high", "auto", "2020-01-01T03:00", 0, False),
                                            ("rest", "off", "2020-01-01T00:00", 2, False)):
        path = _yaml(files, tag, seeds, n_steps=12, start=start, mesh={"moving_layers": how})
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            assert kelp([command, str(path)]) == 0
        out = capsys.readouterr()
        line, = (x for x in out.out.splitlines() if "Seeds:" in x)
        assert f"{below} on land or below the floor" in line and line.endswith(end) == (how == "auto")
        text = out.err + " ".join(str(w.message) for w in told)
        assert ("never move" in text) == (below > 0)
        assert ("2 of them lie at the floor at rest or above it" in text) == lowered
    if command == "run":
        lon = load_trajectories(str(tmp_path / "low.zarr"))["lon"]
        assert (np.ptp(lon, axis=1) > 0).tolist() == [True, False, False, False]


def test_at_rest_at_the_end(tmp_path, capsys):
    """Which particles lie below the floor is asked with the J of the end.  Mutant: the floor at rest."""
    mesh = _box()[0]
    J = np.where(mesh.elem_center_lon < 0.4, 1.3, 0.7)
    state = make_state([0.25, 0.25, 0.65, 0.65], np.full(4, 0.25), [62.0, 66.0, 34.0, 45.0])
    from kelp.core.mesh import find_nearest_nodes
    state = state.replace(nearest_node=find_nearest_nodes(mesh, state.lon, state.lat))
    assert seedcheck.count_at_rest(mesh, state, three_d=True) == 2
    for i, below in enumerate((0, 1, 0, 1)):
        one = state.replace(status=np.where(np.arange(4) == i, 1, 2).astype(np.int32))
        assert seedcheck.count_at_rest(mesh, one, three_d=True, stretch=J) == below
    # in a run: 61 m deep at the end, in 65 m of water
    files = _files(tmp_path)
    _run(_yaml(files, "deep", [[0.25, 0.25, 0.94 * ZW[-1] * TIDE[0]]], dt=1200.0, n_steps=9))
    assert "below the floor of their cell, where" not in capsys.readouterr().out


# ---------------------------------------------------------------------------
# mode.uv_vertical: linear
# ---------------------------------------------------------------------------
def _by_numpy(files, shear, seeds, dt, n_steps):
    """Places after each step: RK4 in plain numpy on the flat box of ``K`` equal layers, from the
    rasters of the files alone.  ``shear``: the factor of every layer, 1 in the mean."""
    m, lat_n = 111120.0, np.arange(NY) * D                       # lat of the north side of T(j, i)
    e2u, e1v = D * m, D * m * np.cos(np.deg2rad(lat_n))
    area, deep = e2u * e1v[:, None], K * DZ
    u, v = (np.pad(a * shear[:, None, None], ((0, 0), (0, 0), (1, 0), (1, 0))) for a in (files.u, files.v))
    # index (j + 1, i + 1) is the east / north side of T(j, i): out of the cell E - W + N - S
    out = ((u[:, :, 1:, 1:] - u[:, :, 1:, :-1]) * e2u
           + v[:, :, 1:, 1:] * e1v[:, None] - v[:, :, :-1, 1:] * np.r_[e1v[0], e1v[:-1]][:, None]) * DZ / area
    w = np.concatenate([np.cumsum(out[:, ::-1], axis=1)[:, ::-1], 0 * out[:, :1]], axis=1)
    w -= (1 - ZW / deep)[:, None, None] * w[:, :1]                # the motion of the surface taken out

    def line(q, r, k, z, j, i):
        c = [q[r, np.clip(k + n, 0, K - 1), j, i] for n in (-1, 0, 1)]
        top, low = 0.5 * (c[0] + c[1]), 0.5 * (c[1] + c[2])        # layers of one thickness
        return np.where(z < 0.5, top + (c[1] - top) * 2 * z, c[1] + (low - c[1]) * (2 * z - 1))

    def rates(t, x):
        lon, lat, s = x
        r, i, j, k = int(t // SPAN), *(np.floor(q).astype(int) for q in (lon / D + 1, lat / D + 1, s))
        by, a, b, z = t / SPAN - r, lon / D + 1 - i, lat / D + 1 - j, s - k
        det = (D * m) ** 2 * np.cos(np.deg2rad(lat))

        def one(r):
            along = (1 - a) * line(u, r, k, z, j + 1, i) + a * line(u, r, k, z, j + 1, i + 1)
            across = ((1 - b) * line(v, r, k, z, j, i + 1) * e1v[j - 1]
                      + b * line(v, r, k, z, j + 1, i + 1) * e1v[j])
            up = ((1 - z) * w[r, k, j, i] + z * w[r, k + 1, j, i]) * area[j, 0] / DZ
            return np.stack([D * along * e2u, D * across, up]) / det
        J = (1 - by) * files.stretch[r, j, i] + by * files.stretch[min(r + 1, 2), j, i]
        return ((1 - by) * one(r) + by * one(min(r + 1, 2))) / J, J
    x = np.array(seeds, float)[:, :3].T
    x[2] /= DZ * rates(0.0, [x[0], x[1], 0 * x[2]])[1]
    places = []
    for n in range(n_steps):
        t = n * dt
        k1 = rates(t, x)[0]
        k2 = rates(t + dt / 2, x + dt / 2 * k1)[0]
        k3 = rates(t + dt / 2, x + dt / 2 * k2)[0]
        k4 = rates(t + dt, x + dt * k3)[0]
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        J = rates(t + dt, [x[0], x[1], 0 * x[2]])[1]
        places.append(np.stack([x[0], x[1], x[2] * DZ * J]))
    return np.stack(places, axis=-1)


def test_a_run_with_lines_in_depth(tmp_path):
    """RK4 between records of a tide, with a flow that differs from layer to layer, against plain
    numpy; the output names the rule, and the velocity sampler of the statistics reads the same
    lines.  Red without the option (1.5.0 refuses it), with J of one record, and with a blend of
    two records that loses the mark of the lines."""
    files = _files(tmp_path)
    shear = np.array([2.0, 1.4, 0.9, 0.5, 0.2])
    for g, name in (("U", "uo"), ("V", "vo")):
        path = tmp_path / f"E_grid_{g}.nc"
        with xr.open_dataset(path) as ds:
            ds = ds.load()
        ds[name] = ds[name] * shear[:, None, None]
        ds.to_netcdf(path)
    x, y = np.meshgrid([1.3 * D, 2.6 * D, 5.4 * D], [1.4 * D, 2.7 * D])
    seeds = np.column_stack([x.ravel(), y.ravel(), [1.0, 9.0, 14.0, 22.0, 26.0, 36.0]])
    dt, n = 1200.0, 15
    want = _by_numpy(files, shear, seeds, dt, n)
    ways = {}
    for rule in ("linear", "layer"):
        path = _yaml(files, rule, seeds, dt=dt, n_steps=n,
                     mode={"Fdrift2D": False, "Fdrift3D": True, "uv_vertical": rule})
        assert kelp(["info", str(path)]) == 0
        ways[rule] = out = _run(path)
        attrs = xr.open_zarr(path.with_suffix(".zarr"), consolidated=False).attrs
        assert attrs.get("uv_vertical") == (None if rule == "layer" else "linear")
    got = np.stack([ways["linear"][q] for q in ("lon", "lat", "z")])
    assert np.abs(got[:2, :, -1] - seeds[:, :2].T).max() > D       # more than one cell
    np.testing.assert_allclose(got[:2], want[:2], rtol=0, atol=1e-11)
    np.testing.assert_allclose(got[2], want[2], rtol=0, atol=1e-6)
    sampler = FlowSampler(str(tmp_path / "linear.yaml"))
    np.testing.assert_array_equal(sampler.velocity(*seeds.T, release_sec=0)[0], ways["linear"]["vel_u"][:, 0])
    sampler.close()
    apart = np.hypot(*(ways["layer"][q][:, -1] - w for q, w in zip(("lon", "lat"), want[:2, :, -1])))
    assert np.median(apart) * 111120.0 > 100.0
