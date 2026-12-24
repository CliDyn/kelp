"""The edge walk (``numerics.elem_search: walk``) in 3-D runs with velocities on the cell sides.

The walk looks for the cell of a point from the last cell known, ``local`` from the nearest node.
Every variable of the output is the same to the bit.  The ocean is that of
``tests/test_side_drift_3d.py``: four tiles whose axes turn round at their joints, one to four
layers with a partial lowest one, so the bed has steps, a shore, islands and open edges; the seam
and the folds are those of the tripolar grid of ``tests/test_nemo_cgrid.py``.
"""
import dataclasses

import numpy as np
import pytest
import yaml

from kelp.cli.main import main as kelp
from kelp.core.mesh import find_containing_elements, find_nearest_nodes
from kelp.core.particles import ParticleStatus, make_state
from kelp.numerics.integrators import euler_step, rk2_step, rk4_step
from kelp.statistics import FlowSampler, open_statistics
from tests.test_side_beaching import _beaching, _kh, _shore, _surface
from tests.test_side_diffusion import _args, _mesh
from tests.test_side_drift import (ALIVE, OUTSIDE, SPAN, _config, _ramp, _run, _wind,
                                   the_reader)  # noqa: F401  (registers the reader)
from tests.test_side_drift_3d import REST, _orca_3d, _waves, _with
from tests.test_side_modules import _sinking
from tests.test_side_reader_contract import Flow, N, _write

STEPS = 12
KICKS = {"diffusion": {"enabled": True, "scheme": "uniform", "kh_zonal": 30.0,
                       "kh_meridional": 30.0, "az_enabled": True, "az_const": 1e-3, "seed": 4}}
STATISTICS = {"statistics": {"items": [{"name": "flow", "type": "sums", "by": [],
                                        "quantities": ["u", "v"]}]}}


def _seeds(rng, n):
    """``n`` points over the whole sea and ``n`` on the sides between two cells, a few of them
    corners, from the surface to below some of the beds."""
    free = rng.uniform(-23.9, 23.9, (n, 2))
    on = rng.uniform(-22.0, 22.0, (n, 2))
    line = np.arange(n) % 2
    on[np.arange(n), line] = np.rint(on[np.arange(n), line])
    on[: n // 10] = np.rint(on[: n // 10])
    return np.column_stack([np.vstack([free, on]), rng.uniform(0.0, 60.0, 2 * n)])


@pytest.fixture(scope="module")
def sea(tmp_path_factory):
    """The folder of an ocean with another speed on every side, 0.3 m/s, over the uneven bed, and
    the sections of a run with ``buoyancy``, wind and waves."""
    folder = tmp_path_factory.mktemp("sea")
    _write(folder, Flow.noise(np.random.default_rng(6), 0.3), three_d=True, dt_file=2 * SPAN)
    np.save(folder / "seeds.npy", _seeds(np.random.default_rng(7), 300))
    drift = _with(_wind(folder, _ramp(9.0, 3.0, 2 * SPAN), _ramp(-4.0, 8.0, 2 * SPAN), n=3),
                  _waves(folder, 0.1, 0.05, 2.0, 6.0, "phillips", n=3), {"modules": _sinking(1e-3)})
    drift["modules"]["windage"]["stokes_attribution"] = "fitted_without_stokes"
    return folder, drift


def _both(folder, tag, seeds, more, **kw):
    """The run with ``local`` and with ``walk``; every variable is the same."""
    runs = [_run(_config(folder, f"{tag}_{how}", seeds, more, three_d=True, elem_search=how, **kw))
            for how in ("local", "walk")]
    _same(runs[1][2], runs[0][2])
    return runs[0]


def _same(got, want):
    assert sorted(got) == sorted(want)
    for name in want:
        np.testing.assert_array_equal(got[name], want[name], err_msg=name)


@pytest.mark.parametrize("scheme", ["euler", "rk2", "rk4"])
@pytest.mark.parametrize("what", ["flow", "kicks", "modules"])
def test_the_same_run(sea, scheme, what):
    """The flow alone, with both kicks, and with sinking, wind and waves as well.
    Mutant: no tie band in the walk (``_WALK_TIE = 0``) -> red, from the seeds on the sides."""
    folder, drift = sea
    x, y, out, _ = _both(folder, f"{what}_{scheme}", np.load(folder / "seeds.npy"),
                         drift if what == "modules" else {}, n_steps=STEPS, integrator=scheme,
                         **({} if what == "flow" else KICKS))
    crossed = (np.diff(np.floor(x), axis=1) != 0) | (np.diff(np.floor(y), axis=1) != 0)
    assert crossed.any(axis=1).mean() > 0.3
    assert (out["status"][:, -1] == ALIVE).mean() > 0.5
    assert (out["status"][:, -1] == OUTSIDE).any()


@pytest.mark.parametrize("fold", ["T", "F"])
def test_seam_and_fold(tmp_path, fold):
    """Particles go north over the seam and the fold, with kicks and wind."""
    dt, n = 1800.0, 40
    _orca_3d(tmp_path, n, dt, fold)
    rng = np.random.default_rng(2)
    seeds = np.column_stack([rng.uniform(-3.0, 3.0, 200), rng.uniform(-0.6, -0.05, 200),
                             rng.uniform(0.0, 20.0, 200)])
    np.savetxt(tmp_path / "s.dat", seeds, fmt="%.17g")
    more, runs = _wind(tmp_path, 5.0, 10.0, n=5), []
    for how in ("local", "walk"):
        raw = {"mode": {"Fdrift2D": False, "Fdrift3D": True},
               "numerics": {"dt": dt, "integrator": "rk4", "temporal_interp": True,
                            "elem_search": how, **KICKS},
               "mesh": {"type": "nemo", "nemo_grid": "cgrid", "meshpath": "mesh_mask.nc"},
               "data": {"ncinput": "EXP_grid_T.nc", "inicloud": "s.dat",
                        "time_averaging": "instant", "output_path": f"{how}.zarr", **more["data"]},
               "modules": more["modules"], "time": {"start_time_idx": 0, "n_steps": n}}
        (tmp_path / f"{how}.yaml").write_text(yaml.safe_dump(raw))
        runs.append(_run(tmp_path / f"{how}.yaml")[2])
    _same(*runs)
    assert ((runs[0]["lat"][:, -1] > 0.05) & (runs[0]["status"][:, -1] == ALIVE)).sum() > 30


@pytest.mark.parametrize("resuspension", ["never", "auto"])
def test_beaching(tmp_path, resuspension):
    """Wind and kicks strand particles at the shore, or with ``auto`` set them afloat again in
    the same step."""
    _write(tmp_path, REST, three_d=True, dt_file=2 * SPAN)
    more = _wind(tmp_path, _ramp(-8.0, 8.0, 2 * SPAN), 2.0, n=3)
    _, _, out, _ = _both(tmp_path, "beach", _surface(_shore(100, -22.7), True), more,
                         n_steps=STEPS, **_beaching(resuspension=resuspension), **_kh(50.0))
    ashore = (out["status"][:, -1] == int(ParticleStatus.BEACHED)).mean()
    assert ashore > 0.2 if resuspension == "never" else ashore == 0.0


def test_cut_and_resumed_statistics_and_sampler(sea):
    """A run cut after five steps goes on with the cells of its restart.  The sums of the
    velocity a run collects and the velocities of the flow sampler are the same as well."""
    folder, _ = sea
    seeds, more = np.load(folder / "seeds.npy"), {"modules": _sinking(1e-3), **STATISTICS}
    paths = [_config(folder, f"cut_{how}", seeds, more, three_d=True, n_steps=STEPS,
                     elem_search=how, **KICKS) for how in ("local", "walk")]
    assert kelp(["run", str(paths[0])]) == 0
    codes = [kelp(["run", str(paths[1]), "--resume", "--stop-every", "5"]) for _ in range(3)]
    assert codes == [75, 75, 0]
    _same(_read(paths[1]), _read(paths[0]))
    sums = [open_statistics(str(p.with_suffix("")) + "_stats.zarr").items["flow"] for p in paths]
    assert sorted(sums[0]) == sorted(sums[1])
    for name in sums[0]:
        np.testing.assert_array_equal(sums[1][name], sums[0][name], err_msg=name)
    speeds = []
    for p in paths:
        with FlowSampler(str(p)) as sampler:
            speeds.append(sampler.velocity(*(np.loadtxt(p.with_suffix(".dat")).T[:3])))
    np.testing.assert_array_equal(speeds[0], speeds[1])


def _read(path):
    from kelp.core.config import load_config
    from kelp.writers import load_trajectories
    return load_trajectories(load_config(str(path)).data.output_path)


@pytest.mark.parametrize("step", [euler_step, rk2_step, rk4_step])
def test_the_cell_of_every_particle(tmp_path, monkeypatch, step):
    """After every step ``elem`` is the cell that holds the particle: after a kick that was made,
    one onto land that was not, a step out of the mesh, and for a particle that ended before.
    Mutant: a kick not made keeps the cell it led to -> red."""
    rng = np.random.default_rng(5)
    levels = rng.integers(0, 4, (2 * N, 2 * N)).clip(0, 2)
    mesh, vel, lev, _ = _mesh(tmp_path, monkeypatch, Flow.noise(rng, 0.3), levels=levels,
                              bottom=np.full(levels.shape, 8.0))
    state = make_state(*rng.uniform(-0.959, 0.959, (2, 4000)), rng.uniform(0.0, 15.0, 4000))
    where = lambda s: find_containing_elements(mesh, s.lon, s.lat,
                                               find_nearest_nodes(mesh, s.lon, s.lat))[0]
    local = state = state.replace(elem=where(state))
    local = dataclasses.replace(local, elem=None)
    stayed = 0
    for g in range(4):
        args = dict(diffusion=_args(400.0, step_i=g))
        was, state = state, step(state, vel, mesh, 3600.0, 1.0, **args)
        local = step(local, vel, mesh, 3600.0, 1.0, **args)
        assert local.elem is None
        for name in ("lon", "lat", "z", "status", "nearest_node"):
            np.testing.assert_array_equal(getattr(state, name), getattr(local, name), err_msg=name)
        np.testing.assert_array_equal(state.elem, where(state))
        stayed += int(((state.elem == was.elem) & state.alive_mask).sum())
    assert stayed > 100 and (state.status == OUTSIDE).sum() > 20
