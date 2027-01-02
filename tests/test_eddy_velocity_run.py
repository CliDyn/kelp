"""Whole runs with ``data.eddy_velocity``: every consumer of the velocity gets current plus eddy
part, however the run is made, and the run says what it added.

Most tests hold a run against another one whose files of the currents hold the sum already, or
against the displacement counted by hand.  The numbers in the files are multiples of a power of two,
so that the sum of two files is exact and the two runs must agree to the last bit.  Reading the
records and their place in time are in ``test_eddy_velocity_fesom2.py`` and
``test_eddy_velocity_time.py``.  Only synthetic data.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.engine.preflight import CORE_ATTRIBUTES
from kelp.writers import load_trajectories
from tests._info_refusal import refusal
from tests import _cavity_case as cavity
from tests import _shelf_case as shelf_case
from tests._eddy_case import add_eddy, eddy
from tests._resume_helpers import (assert_runs_equal, assert_stores_bitwise, jobs, move_outputs,
                                   read_store, uncut)
from tests.test_statistics_format2_chain import assert_content_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from concat_trajectories import concat_trajectories  # noqa: E402
from split_seeds import split_seeds  # noqa: E402

DAY = 86400.0
METRES = 111120.0 * np.cos(np.radians(60.2))        # of one degree of longitude: 55223.7
SEED = [[0.4, 60.2, 30.0]]
SEEDS = [[0.52, 60.17, 3.0], [0.71, 60.21, 30.0], [0.93, 60.13, 47.0], [1.12, 60.26, 90.0],
         [1.31, 60.19, 170.0], [1.48, 60.23, 290.0]]
LEVELS = shelf_case.LEVELS
N_LAYERS, N_NODES, N_ELEMENTS = LEVELS.size - 1, 105, 160
#: what the output of a run with the block says and one without it does not
OWN = ("eddy_velocity", "eddy_velocity_time")
#: means of four days with the middles 3 and 7 January 00:00
FOUR_DAYS = np.array(["2010-01-05", "2010-01-09"], dtype="datetime64[ns]")
#: a record of the output every 6 steps
EVERY_6 = {"output_freq": 6}
GRID = {"g": {"lonlat": {"lon": [0.0, 2.0, 0.1], "lat": [60.0, 60.4, 0.1]}}}
STATISTICS = {"grids": GRID, "items": [
    {"name": "n", "type": "counts", "by": ["cell"], "grid": "g"},
    {"name": "flow", "type": "sums", "by": ["cell"], "grid": "g", "quantities": ["u", "v", "w"]}]}


@pytest.fixture(scope="module", autouse=True)
def _drivers(tmp_path_factory):
    """One folder of generated drivers for the module."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        yield


# ---------------------------------------------------------------------------
# files and runs
# ---------------------------------------------------------------------------

def _currents(folder, u=0.0, v=0.0, w=0.0, *, place="nodes", **scalars) -> shelf_case.Shelf:
    """The shelf with 8 daily means of numbers or arrays (records, layers or interfaces, nodes);
    ``w`` positive up.  ``place="elements"``: u and v there, under these names."""
    shelf = shelf_case.build(folder, extra=dict.fromkeys(scalars, 0.0))
    for name, value in {"unod": u, "vnod": v, "w": w, **scalars}.items():
        path = shelf.data / f"{name}.fesom.2010.nc"
        ds = xr.load_dataset(path)
        dims, shape = ds[name].dims, ds[name].shape
        if place == "elements" and name in ("unod", "vnod"):
            ds, name = ds.drop_vars(name), name[0]
            dims, shape = (*dims[:2], "elem"), (*shape[:2], N_ELEMENTS)
        ds[name] = dims, np.broadcast_to(value, shape).copy()
        path.unlink()
        ds.to_netcdf(shelf.data / f"{name}.fesom.2010.nc",
                     encoding={"time": {"units": "seconds since 2010-01-01"}})
    return shelf


def _yaml(shelf, folder, block=None, seeds=SEED, *, out="out.nc", **sections) -> Path:
    data = {"output_path": out, **sections.pop("data", {}),
            **({} if block is None else {"eddy_velocity": block})}
    return shelf_case.config(shelf, folder, seeds, data=data, **sections)


def _run(*args, **kw) -> SimpleNamespace:
    """The run of :func:`_yaml`: the output ``store``, its ``folder`` and what was ``said``."""
    path = _yaml(*args, **kw)
    ran = shelf_case.kelp("run", path)
    assert ran.code == 0, ran.err
    return SimpleNamespace(folder=path.parent, store=path.parent / kw.get("out", "out.nc"),
                           said=ran.out)


def _tracks(store) -> SimpleNamespace:
    return SimpleNamespace(**load_trajectories(str(store)))


def _same_values(got, want):
    a, b = (load_trajectories(str(p)) for p in (got, want))
    assert sorted(a) == sorted(b)
    for name in b:
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)


class Pair(NamedTuple):
    """The same flow in two ways: ``apart`` with ``block``, and ``one`` with the sum in the files
    of the currents."""
    apart: shelf_case.Shelf
    block: dict
    one: shelf_case.Shelf


@pytest.fixture(scope="module")
def pair(tmp_path_factory) -> Pair:
    """Another number at every node, level and record, on both sides on the nodes and at the same
    stamps; ``thetao`` rises by 2 degrees per degree of longitude."""
    folder = tmp_path_factory.mktemp("pair")
    warm = xr.load_dataset(shelf_case.build(folder / "grid").mesh)["lon"].values * 2.0
    return _pair(folder, thetao=warm)


def _pair(folder, place="nodes", **scalars) -> Pair:
    rng = np.random.default_rng(7)
    n = {"nodes": N_NODES, "elements": N_ELEMENTS}[place]

    def flow(most):
        u, v = (rng.integers(-most, most + 1, (8, N_LAYERS, n)) * 2.0 ** -10 for _ in range(2))
        w = rng.integers(-most, most + 1, (8, N_LAYERS + 1, N_NODES)) * 2.0 ** -20
        w[:, [0, -1]] = 0.0
        return u, v, w
    current, part = flow(60), flow(30)
    apart = _currents(folder / "apart", *current, place=place, **scalars)
    files = add_eddy(apart, *part, layout={"nodes": "node", "elements": "element"}[place],
                     folder=folder / "eddy")
    return Pair(apart, eddy(path=str(files)),
                _currents(folder / "one", *(a + b for a, b in zip(current, part)), place=place,
                          **scalars))


def _agree(pair, folder, seeds=SEEDS, *, n_steps=60, **sections):
    """Both runs of the pair: every variable and attribute byte for byte, but for what names the
    block.  Returns both, the one with the block first."""
    runs = [_run(shelf, folder / name, block, seeds, n_steps=n_steps, **sections)
            for name, shelf, block in (("apart", pair.apart, pair.block), ("one", pair.one, None))]
    assert_stores_bitwise(runs[0].store, runs[1].store, skip_attrs=(*OWN, "kelp_run_record"))
    assert np.isfinite(_tracks(runs[0].store).lon).all()
    return runs


# ---------------------------------------------------------------------------
# the steps: one file or two
# ---------------------------------------------------------------------------

def _rule(**numerics):
    return {"numerics": {"integrator": "rk2", **numerics}}


def test_the_current_alone_goes_elsewhere(pair, tmp_path):
    """What the comparisons below stand on: without the block the same files give other paths."""
    alone, both = (_tracks(_run(pair.apart, tmp_path / str(k), block, SEEDS, n_steps=60).store)
                   for k, block in enumerate((None, pair.block)))
    assert (np.hypot((alone.lon - both.lon) * METRES, (alone.lat - both.lat) * 111120.0)[:, -1]
            > 200.0).all()
    assert (np.abs(alone.z - both.z)[:, -1] > 0.02).all()


def test_the_compiled_step(pair, tmp_path):
    """rk2 with barycentric weights in one kernel, linear in time.
    Mutants, for all the steps below: the eddy part not added to ``u``; to ``v``; to ``w``."""
    _agree(pair, tmp_path)


def test_the_compiled_step_linear_in_depth(pair, tmp_path):
    _agree(pair, tmp_path, mode={"uv_vertical": "linear"})


def test_the_compiled_step_through_four_records(pair, tmp_path):
    """``temporal_reconstruction: pchip`` takes the records before and behind the step too."""
    _agree(pair, tmp_path, **_rule(temporal_reconstruction="pchip"))


def test_the_compiled_euler_step(tmp_path):
    """Current and eddy part on the elements, by least squares."""
    _agree(_pair(tmp_path, "elements"), tmp_path / "runs", mode={"var_u": "u", "var_v": "v"},
           **_rule(integrator="euler", uv_interp="leastsq", w_interp="leastsq"))


@pytest.mark.parametrize("integrator", ["rk4", "euler"])
def test_the_separate_steps(pair, tmp_path, integrator):
    """These read u, v and w in passes of their own, linear in depth and between four records too."""
    _agree(pair, tmp_path / "a", **_rule(integrator=integrator))
    more = {"temporal_reconstruction": "pchip"} if integrator == "rk4" else {}
    _agree(pair, tmp_path / "b", **_rule(integrator=integrator, **more),
           mode={"uv_vertical": "linear"})


def test_a_record_a_step(pair, tmp_path):
    """``temporal_interp: false``: step ``i`` takes the record ``i``."""
    _agree(pair, tmp_path, n_steps=6, **_rule(temporal_interp=False, dt=DAY, integrator="euler"))


def test_single_precision_and_fewer_levels(pair, tmp_path):
    """``velocity_float32`` and ``max_levels``."""
    _agree(pair, tmp_path, seeds=SEEDS[:4], mode={"max_levels": 8}, **_rule(velocity_float32=True))


# ---------------------------------------------------------------------------
# modules, samples, statistics
# ---------------------------------------------------------------------------

def test_with_a_sinking_speed(tmp_path):
    """Grains that sink at 1e-4 m/s in an eddy part that rises at 2**-12 m/s: the column step adds
    the one, the advection the other.
    Mutant: the eddy ``w`` left out."""
    up = 2.0 ** -12
    sinking = {"buoyancy": {"w_sink": {"source": "constant", "value": 1e-4},
                            "surface_outcome": "clamp_alive", "bed_outcome": "to_settled"}}
    apart = _currents(tmp_path / "a", 0.125)
    w = np.zeros((8, N_LAYERS + 1, N_NODES))
    w[:, 1:-1] = up
    one = _currents(tmp_path / "b", 0.125, 0.0, w)
    pair = Pair(apart, eddy(path=str(add_eddy(apart, w=up, folder=tmp_path / "eddy"))), one)
    run, _ = _agree(pair, tmp_path / "runs", SEED, n_steps=24, modules=sinking)
    assert _tracks(run.store).z[0, -1] == pytest.approx(30.0 + 24 * 3600.0 * (1e-4 - up), abs=1e-6)


def test_with_a_wind_drift(pair, tmp_path):
    """The generic step, in which a module adds a velocity to that of the water."""
    time = np.array(["2009-12-31", "2010-01-12"], dtype="datetime64[ns]")
    lat, lon = np.arange(59.0, 62.5, 0.5), np.arange(-1.0, 3.5, 0.5)
    xr.Dataset({n: (("time", "lat", "lon"), np.full((2, lat.size, lon.size), value),
                    {"units": "m s-1"}) for n, value in (("u10", 4.0), ("v10", 1.0))},
               {"time": time, "lat": ("lat", lat, {"units": "degrees_north"}),
                "lon": ("lon", lon, {"units": "degrees_east"})}).to_netcdf(tmp_path / "wind.nc")
    _agree(pair, tmp_path / "runs", modules={"windage": {
        "stream": "atmos", "wind_factor": 0.01}},
           data={"aux_streams": {"atmos": {
               "reader": "cf_latlon", "path": str(tmp_path / "wind.nc"),
               "variables": {"u10": "u10", "v10": "v10"}, "time_averaging": "instant"}}})


def test_with_a_tide(pair, tmp_path):
    """The current, the eddy velocity and the tide of an atlas add up."""
    from tests._tides_files import write_fes
    write_fes(tmp_path / "atlas", ("m2",), lambda c, x, y: 0.2 + 0.1j, lambda c, x, y: 0.1j)
    _agree(pair, tmp_path / "runs", modules={"tides": {
        "atlas": "fes2014", "path": str(tmp_path / "atlas"), "constituents": ["m2"]}})


def test_samples_are_those_of_the_place(pair, tmp_path):
    """The temperature along the way is that of the file at the particle, to which nothing is added;
    the speeds of the output are the sum.
    Mutant: something added to the scalars."""
    run, _ = _agree(pair, tmp_path, mode={"sample_vars": ["thetao"]},
                    numerics={"sample_interp": "barycentric"})
    got = _tracks(run.store)
    assert np.abs(got.thetao - 2.0 * got.lon).max() < 1e-3
    assert np.abs(got.vel_u).max() > 0.0


def test_statistics_and_the_sampler_see_the_sum(pair, tmp_path):
    """Counts and sums of u, v, w of the run are those of the one-file run; ``FlowSampler`` gives
    current plus eddy part.
    Mutant: the sampler opens the currents alone, 0.0625."""
    from kelp.statistics.velocity import FlowSampler
    runs = _agree(pair, tmp_path, statistics=STATISTICS)
    assert_content_equal(*(r.folder / "out_stats.zarr" for r in runs))
    shelf = _currents(tmp_path / "even", 2.0 ** -4)
    files = add_eddy(shelf, 2.0 ** -6, folder=tmp_path / "eddy")
    path = _yaml(shelf, tmp_path / "run", eddy(path=str(files)), n_steps=24,
                 time={"start_date": "2010-01-02T00:00:00", "start_time_idx": None})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with FlowSampler(str(path)) as flow:
            u, v = flow.velocity([0.4, 1.23], [60.2, 60.17], [30.0, 170.0])
    assert u == pytest.approx([0.078125] * 2, abs=1e-15) and v == pytest.approx([0.0] * 2)


# ---------------------------------------------------------------------------
# displacements by hand
# ---------------------------------------------------------------------------

def _slow(folder, factor=1.0, **kw):
    """A resting current and two eddy records, four days each: 2**-4 and 2**-3 m/s to the east, and
    up at 2**-14 of that."""
    shelf = shelf_case.build(folder, u=0.0)
    u = factor * np.array([2.0 ** -4, 2.0 ** -3])
    return shelf, eddy(path=str(add_eddy(shelf, u, w=u * 2.0 ** -14, stamps=FOUR_DAYS,
                                         folder=folder / "eddy")))


def test_slow_eddy_with_daily_currents(tmp_path):
    """At the eight middles of the days the weight of the second record is 0, 0, .125, .375, .625,
    .875, 1, 1: 17887.5 m after 3 days, 0.65625 m/s x 1 d = 56700 m after 7, and 2**-14 of that
    upward.
    Mutants: the nearest record, 0.693352 E after 3 days; the eddy records at their stamps, 1.237276 E
    at the end; the weight of the step in place of that of the record."""
    shelf, block = _slow(tmp_path)
    got = _tracks(_run(shelf, tmp_path / "run", block, n_steps=168).store)
    assert got.lon[0, [71, 167]] == pytest.approx([0.4 + 17887.5 / METRES, 0.4 + 56700.0 / METRES],
                                                  abs=1e-6)
    assert got.lon[0, [71, 167]] == pytest.approx([0.723910, 1.426732], abs=1e-6)
    assert got.z[0, [71, 167]] == pytest.approx([30.0 - 17887.5 / 2 ** 14, 30.0 - 56700.0 / 2 ** 14],
                                                abs=1e-6)
    assert np.abs(got.lat - 60.2).max() < 1e-9


def test_repeating_currents(tmp_path):
    """Sixteen days on eight days of currents: the eddy part of a record comes back with it, 32400 m
    in each pass.
    Mutant: the position by the running time: nothing beyond day 9, or the last record held."""
    shelf, block = _slow(tmp_path, 0.5)
    got = _tracks(_run(shelf, tmp_path / "run", block, n_steps=384,
                       time={"on_exhausted": "cycle"}).store)
    assert got.lon[0, [191, 383]] == pytest.approx(0.4 + np.array([32400.0, 64800.0]) / METRES,
                                                   abs=1e-5)
    assert got.lon[0, -1] == pytest.approx(1.573408, abs=1e-5)


def test_backward_comes_back(tmp_path):
    """Seven days forward, and from there seven days backward.
    Mutant: the sign of the eddy part turned with the direction of the run."""
    shelf, block = _slow(tmp_path)
    end = _tracks(_run(shelf, tmp_path / "to", block, n_steps=168).store)
    folder = tmp_path / "back"
    path = _yaml(shelf, folder, block, n_steps=168, mode={"time_dir": -1.0},
                 time={"start_time_idx": 7})
    (folder / "seeds.dat").write_text(" ".join(repr(float(a[0, -1]))
                                               for a in (end.lon, end.lat, end.z)) + "\n")
    assert shelf_case.kelp("run", path).code == 0
    back = _tracks(folder / "out.nc")
    assert (back.lon[0, -1], back.lat[0, -1], back.z[0, -1]) == pytest.approx(SEED[0], abs=1e-9)
    assert back.lon[0, 0] < end.lon[0, -1]


P, DEPTH = 20.0, 400.0                              # m2/s, m


def _psi(lon, z):
    """An overturning between 0.2 and 1.8 E, m2/s: 0 at the surface, the bed and both sides."""
    return P * np.sin(np.pi * np.clip((lon - 0.2) / 1.6, 0.0, 1.0)) * np.sin(np.pi * z / DEPTH)


def test_stays_between_stream_lines(tmp_path):
    """The overturning on the nodes, one record for all days, on a resting and repeating current:
    a particle keeps its value of ``psi`` for a hundred days.
    Mutants: ``w`` left out; ``w`` with the other sign."""
    shelf = shelf_case.build(tmp_path, u=0.0)
    lon = xr.load_dataset(shelf.mesh)["lon"].values
    psi = _psi(lon[None, :], LEVELS[:, None])
    d = 1e-4                                         # degrees
    up = -(_psi(lon + d, LEVELS[:, None]) - _psi(lon - d, LEVELS[:, None])) / (2 * d * METRES)
    up[[0, -1]] = 0.0
    files = add_eddy(shelf, (-np.diff(psi, axis=0) / np.diff(LEVELS)[:, None])[None], 0.0, up[None],
                     layout="node", stamps=FOUR_DAYS[:1], folder=tmp_path / "eddy")
    seeds = np.array([[0.6, 60.2, 120.0], [1.0, 60.2, 80.0], [1.3, 60.2, 150.0]])
    run = _run(shelf, tmp_path / "run", eddy(path=str(files)), seeds, n_steps=2400,
               time={"on_exhausted": "cycle"})
    got = _tracks(run.store)
    away = np.abs(_psi(got.lon, got.z) - _psi(seeds[:, :1], seeds[:, 2:])).max(axis=1)
    assert (away < 0.10 * P).all(), away / P
    assert (np.ptp(got.lon, axis=1) > 0.3).all() and (np.ptp(got.z, axis=1) > 80.0).all()
    assert "one record 2010-01-05, constant" in run.said


# ---------------------------------------------------------------------------
# one run, made in other ways
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def slow(pair, tmp_path_factory):
    """The changing currents with an eddy part of two records on the elements and the axes of the
    model, another number in every layer; the run of it in one go."""
    folder, rng = tmp_path_factory.mktemp("slow"), np.random.default_rng(3)
    files = add_eddy(pair.apart, rng.uniform(-0.05, 0.05, (2, N_LAYERS, N_ELEMENTS)),
                     rng.uniform(-0.05, 0.05, (2, N_LAYERS, N_ELEMENTS)),
                     rng.uniform(-5e-5, 5e-5, (2, N_LAYERS + 1, N_NODES)), stamps=FOUR_DAYS,
                     folder=folder / "eddy")
    block = eddy("fesom2", path=str(files))
    path = _yaml(pair.apart, folder, block, SEEDS, n_steps=144, numerics=EVERY_6)
    uncut(path)
    move_outputs(folder, folder / "whole")
    return SimpleNamespace(shelf=pair.apart, block=block, path=path, folder=folder / "whole")


def _again(slow, folder, *, numerics, n_steps=144):
    """The run of ``slow`` in another way."""
    return _run(slow.shelf, folder, slow.block, SEEDS, n_steps=n_steps,
                numerics={**EVERY_6, **numerics})


def _as_whole(run, slow):
    _same_values(run.store, slow.folder / "out.nc")


def test_windows_of_records(slow, tmp_path):
    """Three records of the currents in memory at a time.
    Mutant: the place of the eddy part taken from the index within the window."""
    _as_whole(_again(slow, tmp_path, numerics={"prefetch_size": 3}), slow)


def test_read_ahead(slow, tmp_path):
    """Records and windows read by the helper thread.
    Mutant: the helper reads a dataset without the coordinate."""
    _as_whole(_again(slow, tmp_path / "a", numerics={"prefetch_background": True}), slow)
    _as_whole(_again(slow, tmp_path / "b", numerics={"prefetch_size": 3,
                                                     "prefetch_background": 2}), slow)


def test_shared_fields(slow, tmp_path):
    """The run that fills the cache, one that takes every record from it without a read, and one on
    other axes, which must not take them.
    Mutant: one name of the cache for both blocks."""
    from kelp.readers.fesom2 import Fesom2Reader
    cache = {"n_steps": 48, "numerics": {"shared_fields_dir": str(tmp_path / "cache"),
                                         "shared_fields_generation": "one"}}
    alone = {"n_steps": 48, "numerics": {}}
    want = _again(slow, tmp_path / "want", **alone).store
    _same_values(_again(slow, tmp_path / "fills", **cache).store, want)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Fesom2Reader, "read_velocities", staticmethod(lambda *a, **k: 1 / 0))
        _same_values(_again(slow, tmp_path / "takes", **cache).store, want)
    other = SimpleNamespace(shelf=slow.shelf, block={**slow.block, "axes": "geographic"})
    _same_values(_again(other, tmp_path / "other", **cache).store,
                 _again(other, tmp_path / "alone", **alone).store)


@pytest.mark.chain
def test_cut_and_resumed(slow):
    """Cut between two records and on the middle of an eddy record, gone on from the restart file:
    tracks and last restart of the run in one go, bit for bit.
    Mutant: the place of the eddy part counted from the start of the job."""
    folder = slow.path.parent
    assert jobs(slow.path, (59, 100)) == [75, 75, 0]
    assert_runs_equal(folder, slow.folder)
    move_outputs(folder, folder / "cut")


@pytest.mark.chain
def test_shards(slow, tmp_path):
    """Two halves of the seeds with the eddy files in another folder, joined: the values of the run
    in one go, and the attributes of the block, which name no folder.
    Mutant: the folder left in the attribute."""
    np.savetxt(tmp_path / "seeds.dat", SEEDS)
    copy = tmp_path / "copy"
    copy.mkdir()
    for file in Path(slow.block["path"]).iterdir():
        (copy / file.name).write_bytes(file.read_bytes())
    parts = []
    for k, seeds in enumerate(split_seeds(tmp_path / "seeds.dat", 2, outdir=tmp_path / "halves")):
        block = {**slow.block, "path": str((copy if k else Path(slow.block["path"]))
                                           / "bolus_*.fesom.2010.nc")}
        path = _yaml(slow.shelf, tmp_path / f"part_{k}", block, SEEDS, n_steps=144,
                     out="out.zarr", numerics=EVERY_6, data={"inicloud": str(seeds)})
        assert shelf_case.kelp("run", path).code == 0
        parts.append(path.parent / "out.zarr")
    concat_trajectories(parts, tmp_path / "joined.zarr")
    _same_values(tmp_path / "joined.zarr", slow.folder / "out.nc")
    attrs, whole = (read_store(p)[0] for p in (tmp_path / "joined.zarr", slow.folder / "out.nc"))
    assert json.loads(attrs["eddy_velocity"])["path"] == ["bolus_*.fesom.2010.nc"]
    assert attrs["eddy_velocity_time"] == whole["eddy_velocity_time"]


def test_two_realizations(slow, tmp_path):
    """The second starts a record later: the eddy part is that of its own records.
    Mutant: the records counted in the order in which the run reads them."""
    both = _run(slow.shelf, tmp_path / "both", slow.block, SEEDS, n_steps=48,
                time={"num_runs": 2, "run_interval": 1})
    for k in range(2):
        alone = _run(slow.shelf, tmp_path / f"r{k}", slow.block, SEEDS, n_steps=48,
                     time={"start_time_idx": k})
        _same_values(both.folder / f"out_r{k}.nc", alone.store)


def test_resume_refuses_another_eddy_velocity(slow, tmp_path):
    """A run is not continued on other axes, nor without the block.
    Mutant: the block left out of the record of the run."""
    path = _yaml(slow.shelf, tmp_path, slow.block, SEEDS, n_steps=12)

    def write(block):                   # the seeds stay as they are
        doc = yaml.safe_load(path.read_text())
        doc["data"]["eddy_velocity"] = block
        path.write_text(yaml.safe_dump(doc))
        return path
    assert shelf_case.kelp("run", write(slow.block), "--resume", "--stop-every", "6").code == 75
    for block, key in (({**slow.block, "axes": "geographic"}, r"eddy_velocity\.axes"),
                       (None, "eddy_velocity")):
        with refusal(ValueError, match=rf"run\.data\.{key}"):
            shelf_case.kelp("run", write(block), "--resume")
    assert shelf_case.kelp("run", write(slow.block), "--resume").code == 0


def test_writes_wait_for_eddy_netcdf(slow, tmp_path):
    """Currents in a Zarr store, the eddy part in NetCDF: the helper thread reads NetCDF, so the
    writes of the run wait for it.  Without the block they need not.
    Old source: only the currents and the streams are asked."""
    data = slow.shelf.data
    xr.merge([xr.load_dataset(p) for p in sorted(data.glob("*.fesom.2010.nc"))]).to_zarr(
        tmp_path / "currents.zarr", zarr_format=2)
    shelf = shelf_case.Shelf(slow.shelf.mesh, tmp_path / "currents.zarr")
    ahead = {"n_steps": 48, "numerics": {"prefetch_background": True}}
    text = "NetCDF writes wait for input reads"
    run = _run(shelf, tmp_path / "with", slow.block, SEEDS, **ahead)
    assert text in run.said
    got, want = _tracks(run.store), _tracks(slow.folder / "out.nc")
    np.testing.assert_array_equal(got.lon[:, 5::6], want.lon[:, :8])
    alone = _run(shelf, tmp_path / "without", None, SEEDS, **ahead)
    assert "read ahead" in alone.said and text not in alone.said


# ---------------------------------------------------------------------------
# what is told
# ---------------------------------------------------------------------------

def _line(text):
    return shelf_case.line(text, "Eddy velocity:")


def test_line_and_attributes(tmp_path):
    """The line, the same in the run and in ``kelp info``, and the attributes without a folder; none
    of them without the block.  The water has 4 of the 10 layers; those in the ground do not count.
    Mutants: the speed over all layers; the values as written, before a missing one is 0; the folder
    left in the attribute."""
    shelf = shelf_case.build(tmp_path, depth=lambda lon, lat: np.full_like(lon, 40.0))
    files = add_eddy(shelf, 0.03, 0.04, missing=np.nan, folder=tmp_path / "eddy",
                     stamps=np.array(["2009-01-01", "2010-01-01", "2011-01-01"], "datetime64[s]"))
    path = _yaml(shelf, tmp_path / "with", eddy([0, 0, 0], path=str(files)), n_steps=2)
    ran, info = (shelf_case.kelp(command, path) for command in ("run", "info"))
    assert ran.code == info.code == 0
    assert _line(ran.out) == _line(info.out) == (
        "Eddy velocity: added to the current: bolus_u, bolus_v (elements, mean to the nodes), "
        "bolus_w; axes [0, 0, 0] turned to geographic; time_averaging: mean, 3 records 2008-07-02 "
        ".. 2010-07-02; first record: median 5.00, largest 5.00 cm/s")
    attrs = read_store(tmp_path / "with" / "out.nc")[0]
    assert json.loads(attrs["eddy_velocity"]) == {
        "path": ["eddy"], "var_u": "bolus_u", "var_v": "bolus_v", "var_w": "bolus_w",
        "axes": [0.0, 0.0, 0.0], "time_averaging": "mean", "time_stamp": None, "time_window": None,
        "time_offset": None}
    assert attrs["eddy_velocity_time"] == (
        "time_averaging: mean; 2008-07-02T12:00:00 .. 2010-07-02T12:00:00; "
        "3.1536e+07 s")
    assert not any("/" in attrs[name] for name in OWN)
    assert CORE_ATTRIBUTES.issuperset(OWN)          # no module may take these names
    path = _yaml(shelf, tmp_path / "without", n_steps=2)
    for command in ("run", "info"):
        assert "Eddy velocity" not in shelf_case.kelp(command, path).out
    assert not any("eddy" in name for name in read_store(tmp_path / "without" / "out.nc")[0])


def test_the_line_of_other_blocks(tmp_path):
    """On the nodes, on geographic axes, by stamp and window, two values; one record alone.
    Mutant: the mean said also where none is made."""
    shelf = shelf_case.build(tmp_path)
    u = np.where(np.arange(N_NODES) < 100, 0.01, 0.041)[None, None, :]
    files = add_eddy(shelf, np.broadcast_to(u, (1, N_LAYERS, N_NODES)), layout="node",
                     folder=tmp_path / "eddy", stamps=np.array(["2010-02-01"], "datetime64[s]"))
    block = eddy(path=str(files), time_stamp="end", time_window="calendar_month")
    info = shelf_case.kelp("info", _yaml(shelf, tmp_path / "run", block, n_steps=2))
    assert _line(info.out) == (
        "Eddy velocity: added to the current: bolus_u, bolus_v (nodes), bolus_w; axes geographic; "
        "time_stamp: end, time_window: calendar_month, one record 2010-01-16, constant; first record: "
        "median 1.00, largest 4.10 cm/s")


def test_an_empty_first_record_is_refused_alike(tmp_path):
    """Before any output, by the run and by ``kelp info``.
    Mutant: the refusal not caught in ``kelp info``."""
    shelf = shelf_case.build(tmp_path)
    files = add_eddy(shelf, np.full((1, N_LAYERS, N_ELEMENTS), np.nan), stamps=FOUR_DAYS[:1],
                     folder=tmp_path / "eddy")
    path = _yaml(shelf, tmp_path / "run", eddy(path=str(files)), n_steps=2)
    with refusal(ValueError, match="^data.eddy_velocity: 'bolus_u' has no value") as said:
        shelf_case.kelp("run", path)
    info = shelf_case.kelp("info", path)
    assert info.code == 1 and info.err.splitlines()[-1] == f"error: {said.value}"
    assert sorted(p.name for p in path.parent.iterdir()) == ["run.yaml", "seeds.dat"]


# ---------------------------------------------------------------------------
# under an ice shelf
# ---------------------------------------------------------------------------

def test_under_ice(tmp_path):
    """The current and an eddy part toward the ice, which begins at 1 E with 100 m at once: the
    tracks and the counts at the end are those of the one-file run, and nothing comes above the
    base, although the eddy files hold nothing there.
    Mutant: the sum made after the layers in the ice were filled."""
    current, part = 2.0 ** -5, 2.0 ** -4
    case = cavity.build(tmp_path / "apart", cavity.FRONT, u=current, w=2.0 ** -14)
    files = add_eddy(case.shelf, part, w=2.0 ** -13, layout="node", missing=np.nan,
                     folder=tmp_path / "eddy")
    one = cavity.build(tmp_path / "one", cavity.FRONT, u=current + part, w=3 * 2.0 ** -14)
    pair = Pair(case.shelf, eddy(path=str(files)), one.shelf)
    seeds = [[0.9, 60.23, z] for z in (15.0, 40.0, 115.0, 130.0, 250.0)]
    runs = _agree(pair, tmp_path / "runs", seeds, n_steps=100, mode={"uv_vertical": "linear"})
    ice = [shelf_case.line(run.said, "ice shelf: ") for run in runs if "ice shelf: " in run.said]
    assert len(ice) == 2 and ice[0] == ice[1]
    got = _tracks(runs[0].store)
    assert (got.z >= case.top_at(got.lon, got.lat) - 1e-9).all()
    assert (got.lon[2:, -1] > 1.05).all() and (got.lon[:2] <= 1.0).all()
