"""Whole configured runs of super-individuals (``modules.bgc_traits``) whose weight feeds the
in-run statistics (``statistics.weights: {property: bgc_n}``), and what such a run leaves alone.

Every run goes through ``kelp run`` on the 3 x 3 node patch around (5, 5), 3600 s per step.  The
main case has 1000 particles of 2e5 to 1e6 individuals at rest, released over 50 steps, each with
a mortality rate drawn once; its totals, first draws and end weights are those of the published
rules' reference model (no KELP code), as whole numbers of individuals.  In that model no weight
comes closer than 1e-7 individuals to a rounding threshold or, relatively, to the retirement
threshold, so the last bit of ``exp`` cannot move a total.  The other expected values follow by
hand from ``N exp(-m dt)``.  Each test names the change of the source that turns it red;
``test_mutant_table`` lists them all.
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import re
import shutil
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason as R
from tests._info_refusal import refusal
from tests import _primary_probe as pp
from tests import _resume_helpers as rh
from tests._bitwise import assert_bitwise
from tests._sea_ice_meshes import lonlat_mesh
from tests._sea_ice_synth import sea_ice_yaml, write_fesom2_mesh

DAY = 86400.0
HOUR = 3600.0
SEED = 20261214
ALIVE, WAITING, BEACHED, RETIRED = (int(s) for s in (S.ALIVE, S.NOT_RELEASED, S.BEACHED,
                                                     S.RETIRED))

# the main case
P, STEPS, TOTAL = 1000, 240, 599_600_000
PID = np.arange(P)
WEIGHTS = 1e5 * (2.0 + PID % 9)
RELEASE = PID % 50
DRAWN = {"m0_median": 0.1 / DAY, "m0_sigma_ln": 0.5}
RETIRING = {**DRAWN, "retire_below": 1.5e5}
INDIVIDUALS = {"property": "bgc_n", "quantum": 1, "max": 1e6, "units": "individuals"}
#: windows of one step, so that every step end has its own row, and one window over the run
WINDOWS = {"step": {"every_days": 1.0 / 24.0}, "run": {"every_days": 100.0}}
GRID = {"g": {"lonlat": {"lon": [4.0, 6.0, 0.5], "lat": [4.0, 6.0, 0.5]}}}
ROWS = {"name": "rows", "type": "budget", "window": "step", "by": ["window"], "every_steps": 1,
        "weighted": True}
WHOLE = {**ROWS, "name": "whole", "window": "run"}
COUNTS = {"name": "counts", "type": "counts", "grid": "g", "window": "step",
          "by": ["window", "cell"], "weighted": True}
STATISTICS = {"weights": INDIVIDUALS, "grids": GRID, "windows": WINDOWS,
              "items": [ROWS, WHOLE, COUNTS]}

#: a particle that meets the edge of the patch strands (all of it counts as near the shore)
CLOSED = {"enabled": True, "criteria": ["on_failure"], "zone_depth": 1e5, "resuspension": "never"}


# ---------------------------------------------------------------------------
# files, configurations, runs
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module", autouse=True)
def _drivers(tmp_path_factory):
    """One folder of generated drivers for the file: equal kernels are compiled once."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("drivers")))
        mp.delenv("KELP_SHARED_FIELDS_GENERATION", raising=False)
        yield


def _write(path, fields, *, n_records=12, units=None) -> Path:
    """Node fields (a number, nine numbers, or a function of the record) on daily records in
    float64: a float32 file would move the expected values in the seventh digit."""
    data = {}
    for name, value in fields.items():
        rows = [np.broadcast_to(np.asarray(value(k) if callable(value) else value, dtype=float),
                                (9,)) for k in range(n_records)]
        data[name] = (("time", "nod2"), np.stack(rows),
                      {"units": units[name]} if units and name in units else {})
    time = ("time", np.arange(n_records) * DAY,
            {"units": "seconds since 2005-01-01 00:00:00", "calendar": "standard"})
    xr.Dataset(data, coords={"time": time}).to_netcdf(path)
    return Path(path)


def _case(tmp, module, seeds, *, fields=None, units=None, u=0.0, v=0.0, n_steps=STEPS,
          statistics=None, modules=None, files=None, **sections) -> Path:
    """The YAML of a 2-D run in the folder ``tmp``: ``module`` the ``bgc_traits`` section (None:
    no such module), ``seeds`` the rows of the seed file or its path, ``files`` the folder of
    another case whose mesh and data the run reads."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    if files is None:
        files = tmp
        write_fesom2_mesh(tmp / "mesh", lonlat_mesh(4.0, 6.0, 4.0, 6.0, 1.0))
        _write(tmp / "data.nc", {"u": u, "v": v, **(fields or {})}, units=units)
    mesh, data = Path(files) / "mesh" / "fesom.mesh.diag.nc", Path(files) / "data.nc"
    if not isinstance(seeds, (str, Path)):
        path = tmp / "seeds.dat"
        path.write_text("".join(" ".join(repr(float(x)) for x in row) + "\n" for row in seeds))
        seeds = path
    every = dict(modules or {})
    if module is not None:
        every["bgc_traits"] = module
    extra = {} if statistics is None else {"statistics": statistics}
    return sea_ice_yaml(
        tmp, modules=every, mesh={"type": "fesom2", "meshpath": str(mesh)},
        data={"ncinput": str(data), "inicloud": str(seeds), "output_path": str(tmp / "out.zarr"),
              "time_averaging": "instant", **sections.get("data", {})},
        mode={"var_u": "u", "var_v": "v", **sections.get("mode", {})},
        numerics={"dt": HOUR, "diffusion": {"seed": SEED}, **sections.get("numerics", {})},
        time={"n_steps": n_steps, **sections.get("time", {})}, **extra)


def _kelp(*args) -> tuple:
    """``kelp <args>``: the exit code and the printed text."""
    from kelp.cli.main import main
    out = io.StringIO()
    with contextlib.redirect_stdout(out), warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rc = int(main([str(a) for a in args]) or 0)
    return rc, out.getvalue()


def _run(cfg, *extra) -> str:
    rc, text = _kelp("run", cfg, *extra)
    assert rc == 0, text
    return text


def _outputs(folder, stem="out") -> SimpleNamespace:
    """The arrays and attributes of a run's trajectory store, its restart's arrays and its
    statistics items; what the run did not write is None."""
    from kelp.statistics.read import open_statistics
    folder = Path(folder)
    restart, stats = folder / f"{stem}_stats_restart.nc", folder / f"{stem}_stats.zarr"
    attrs, arrays = rh.read_store(folder / f"{stem}.zarr")
    return SimpleNamespace(
        folder=folder, attrs=attrs, traj={k: a for k, (_at, a, _d) in arrays.items()},
        restart=({k: a for k, (_at, a, _d) in rh.read_store(restart)[1].items()}
                 if restart.exists() else None),
        items=open_statistics(str(stats)).items if stats.exists() else None)


def _thousand_seeds():
    """1000 particles inside the patch: position, 0 m, release time, weight."""
    xy = np.random.default_rng(83).uniform(4.3, 5.7, (P, 2))
    return [(*xy[p], 0.0, RELEASE[p] * HOUR, WEIGHTS[p]) for p in range(P)]


def _rows(out, name="weight", item="rows"):
    """``{status: one value per step end}`` of a budget with one window per step."""
    a = out.items[item][name]
    assert a.dims == ("window", "status")
    return {str(s): a.sel(status=s).values for s in a["status"].values}


def _quanta(n):
    """The weights in whole individuals, half to even."""
    return np.rint(n).astype(np.int64)


def _weights_record(folder) -> str:
    """The text of the ``weights`` section of a statistics store's compatibility record."""
    from kelp.statistics.store import read_generation
    attrs = read_generation(str(Path(folder) / "out_stats.zarr"))["root_attrs"]
    return attrs["compat"]["weights"]["text"]


@pytest.fixture(scope="module")
def decaying(tmp_path_factory):
    """The main case without retirement."""
    folder = tmp_path_factory.mktemp("decaying")
    _run(_case(folder, DRAWN, _thousand_seeds(), statistics=STATISTICS), "--resume")
    return _outputs(folder)


def _retiring_case(folder, seeds=None, **kw):
    return _case(folder, RETIRING, _thousand_seeds() if seeds is None else seeds,
                 statistics={**STATISTICS, "headroom": {"particles": P, "steps": STEPS}}, **kw)


@pytest.fixture(scope="module")
def retiring(tmp_path_factory):
    """The main case with retirement below 1.5e5 individuals."""
    folder = tmp_path_factory.mktemp("retiring")
    _run(_retiring_case(folder), "--resume")
    return _outputs(folder)


def _assert_rows(out, item, want):
    """``want``: ``{step end: {status: (individuals, particles)}}``; every other status 0."""
    weight, count = _rows(out, item=item), _rows(out, "count", item=item)
    for g, row in want.items():
        got = {s: (int(weight[s][g]), int(count[s][g])) for s in weight}
        assert got == {s: row.get(s, (0, 0)) for s in weight}, g


# ---------------------------------------------------------------------------
# the thousand particles
# ---------------------------------------------------------------------------

def _assert_every_row(out):
    """At every step end: all particles in the budget; its individuals and the removed ones make
    the start total (the removed ones from the records of ``bgc_n``, NaN before the release); the
    one-window budget is the sum of the rows; the weighted counts are the ``ALIVE`` ones."""
    weight, count = _rows(out), _rows(out, "count")
    n = out.traj["bgc_n"]
    n = np.where(out.traj["status"] == WAITING, WEIGHTS[:, None], n)
    removed = (_quanta(WEIGHTS)[:, None] - _quanta(n)).sum(axis=0)
    np.testing.assert_array_equal(sum(count.values()), np.full(STEPS, P))
    np.testing.assert_array_equal(sum(weight.values()) + removed, np.full(STEPS, TOTAL))
    for s in weight:
        assert _rows(out, item="whole")[s].tolist() == [weight[s].sum()]
        assert _rows(out, "count", item="whole")[s].tolist() == [count[s].sum()]
    counts = out.items["counts"]
    np.testing.assert_array_equal(counts["weight"].sum("cell").values, weight["alive"])
    np.testing.assert_array_equal(counts["count"].sum("cell").values, count["alive"])
    return removed


def test_w1_drawn_budget(decaying):
    """The budget of the thousand particles in whole individuals, the first draws, the end weights
    and the text of the compatibility record.
    Mutants: the seed column ignored, or read for the first particle only -> red; the statistics
    take the weight of the step's start, or the one of the run's start -> red; the first-order
    decay ``1 - m dt`` -> red; the draw keyed by another module id -> red; the weights rounded
    down -> red."""
    out = decaying
    _assert_rows(out, "rows", {
        0: {"alive": (11_651_875, 20), "not_released": (587_900_000, 980)},
        49: {"alive": (535_124_069, 1000)},
        119: {"alive": (394_005_107, 1000)},
        239: {"alive": (244_735_648, 1000)}})
    removed = _assert_every_row(out)
    assert removed[[0, 49, 119, 239]].tolist() == [48_125, 64_475_931, 205_594_893, 354_864_352]
    np.testing.assert_allclose(out.traj["bgc_n"][[0, 999], -1],
                               [35863.38974803493, 109332.05298700604], rtol=1e-13)
    np.testing.assert_allclose(out.restart["restart_extra_bgc_m0"][:3],
                               [1.9891208050518097e-06, 6.953590653484733e-07,
                                1.285517251816939e-06], rtol=1e-14)
    assert _weights_record(out.folder) == (
        '{"max":1000000.0,"particles":1000,"property":"bgc_n","quantum":1.0,'
        '"units":"individuals"}')


def test_w2_retirement(retiring):
    """The same with ``retire_below``: the retired particles, their individuals and the step of
    the first one; a retired weight keeps its value.
    Mutant: retired weights go on decaying -> red."""
    out = retiring
    _assert_rows(out, "rows", {
        49: {"alive": (533_849_756, 991), "retired": (1_344_180, 9)},
        119: {"alive": (382_324_762, 903), "retired": (14_499_672, 97)},
        239: {"alive": (213_389_072, 666), "retired": (49_938_044, 334)}})
    assert np.flatnonzero(_rows(out, "count")["retired"])[0] == 30
    assert _assert_every_row(out)[-1] == 336_272_884
    assert out.items["rows"]["status"].values.tolist() == [
        "not_released", "alive", "beached", "outside", "retired"]
    n, status, reason = (out.traj[k][0] for k in ("bgc_n", "status", "failure_reason"))
    k = int(np.flatnonzero(status == RETIRED)[0])
    assert (status[k:] == RETIRED).all() and (reason[k:] == int(R.MORTALITY)).all()
    assert (status[:k] == ALIVE).all() and n[k - 1] >= 1.5e5
    np.testing.assert_allclose(n[k], 149115.7926065118, rtol=1e-13)
    np.testing.assert_array_equal(n[k:], n[k])


def test_w2b_same_step_stranding(tmp_path):
    """Particle 0 reaches the closed boundary in the step in which its weight falls below the
    threshold: retirement wins, at the position where it stranded.  Without the module it is
    ``BEACHED`` in that very step.
    Mutant: the retirement tests the status after the boundary step -> red."""
    m0, n0, n_min = 0.1 / DAY, 1e6, 5e5
    step = math.ceil(math.log(2.0) / (m0 * HOUR)) - 1
    assert step == 166
    after = n0 * np.exp(-m0 * HOUR * np.arange(1, step + 2))    # the weight after steps 0 .. 166
    assert after[-2] > 1.001 * n_min and after[-1] < 0.999 * n_min
    # particle 0 starts step 166 a quarter of a step before the boundary at 6 degrees
    u = 0.05
    stride = u * HOUR / (111_120.0 * math.cos(math.radians(5.0)))
    seeds = [(6.0 - (step + 0.25) * stride, 5.0, 0.0, 0.0, n0), (4.5, 5.0, 0.0, 0.0, n0)]
    kw = dict(u=u, n_steps=step + 4,
              mode={"track_failure_reason": True}, numerics={"beaching": CLOSED})
    _run(_case(tmp_path / "plain", None, seeds, **kw))
    plain = _outputs(tmp_path / "plain")
    status = plain.traj["status"]
    assert status[0].tolist() == [ALIVE] * step + [BEACHED] * 4
    assert (status[1] == ALIVE).all()

    _run(_case(tmp_path / "traits", {"m0": m0, "n0": 7.0, "retire_below": n_min}, seeds, **kw))
    out = _outputs(tmp_path / "traits")
    for p in (0, 1):
        assert out.traj["status"][p].tolist() == [ALIVE] * step + [RETIRED] * 4, p
        assert out.traj["failure_reason"][p].tolist() == [0] * step + [int(R.MORTALITY)] * 4, p
    for name in ("lon", "lat"):
        assert_bitwise(out.traj[name][0], plain.traj[name][0], name)
        assert_bitwise(out.traj[name][1, :step + 1], plain.traj[name][1, :step + 1], name)
        np.testing.assert_array_equal(out.traj[name][1, step:], out.traj[name][1, step])


# ---------------------------------------------------------------------------
# the same run in pieces
# ---------------------------------------------------------------------------

def _utils():
    folder = str(Path(__file__).resolve().parents[1] / "utils")
    sys.path.insert(0, folder)
    try:
        from concat_trajectories import concat_trajectories
        from split_seeds import split_seeds
    finally:
        sys.path.remove(folder)
    return split_seeds, concat_trajectories


def test_w3_shards(retiring, tmp_path):
    """The run in three shards of 123, 488 and 389 particles, merged: every trajectory array and
    every statistics array bit for bit, one weights record for the 1000 particles.  The tool cuts
    evenly, so each uneven block passes through it on its own.
    Mutant: the draw keyed by the particle's place in its shard -> red."""
    from kelp.statistics.merge import concat_statistics
    from tests._gen_golden_stores import _shards_record_diffs
    from tests.test_modules_statuses_run import _stats_diff
    split_seeds, concat_trajectories = _utils()
    lines = (retiring.folder / "seeds.dat").read_text().splitlines(keepends=True)
    shards, start = [], 0
    for k, size in enumerate((123, 488, 389)):
        block = tmp_path / f"block{k}.dat"
        block.write_text(f"# kelp particle_offset {start}\n"
                         + "".join(lines[start:start + size]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            (cut,) = split_seeds(block, 1, outdir=tmp_path / f"cut{k}")
        # away from the tool's manifest, which counts the particles of this block alone
        seeds = cut.replace(tmp_path / f"seeds{k}.dat")
        shards.append(tmp_path / f"shard{k}")
        _run(_retiring_case(shards[-1], seeds, files=retiring.folder))
        assert json.loads(_weights_record(shards[-1]))["particles"] == size
        start += size
    assert start == P

    concat_trajectories([s / "out.zarr" for s in shards], tmp_path / "out.zarr")
    got, want = (rh.read_store(f / "out.zarr")[1] for f in (tmp_path, retiring.folder))
    names = sorted(k for k in want if not k.startswith("restart_"))
    assert names == sorted(k for k in got if not k.startswith("restart_"))
    assert {"bgc_n", "status", "failure_reason"} <= set(names)
    for name in names:
        assert got[name][0] == want[name][0] and got[name][2] == want[name][2], name
        assert_bitwise(got[name][1], want[name][1], name)

    concat_statistics([str(s / "out_stats.zarr") for s in shards[::-1]],
                      str(tmp_path / "out_stats.zarr"), kind="shards", expected_particles=P)
    diff = {}
    _stats_diff(retiring.folder / "out_stats.zarr", tmp_path / "out_stats.zarr", diff)
    assert _shards_record_diffs(diff) == {}
    assert json.loads(_weights_record(tmp_path)) == {
        "max": 1e6, "particles": P, "property": "bgc_n", "quantum": 1.0, "units": "individuals"}


def test_w4_resume(retiring):
    """The run cut after step 120 and resumed: every array of the trajectory, the statistics and
    the last restart bit for bit; a ``legs`` merge of the resumed store keeps the arrays.
    Mutants: a resumed run takes the seed column again -> red; the compatibility record holds the
    sum of the weights at its writing -> red (the second job is refused)."""
    from kelp.statistics.merge import concat_statistics
    folder = retiring.folder
    whole = folder / "whole"
    rh.move_outputs(folder, whole)
    try:
        args = ("run", folder / "config.yaml", "--resume", "--stop-every", "120")
        assert _kelp(*args)[0] == 75
        first = _outputs(folder)
        assert first.traj["bgc_n"].shape == (P, 121)
        assert _kelp(*args)[0] == 0
        rh.assert_runs_equal(folder, whole)
        concat_statistics([str(folder / "out_stats.zarr")], str(folder / "legs.zarr"),
                          kind="legs")
        from kelp.statistics.read import open_statistics
        legs, want = (open_statistics(str(p)).items
                      for p in (folder / "legs.zarr", whole / "out_stats.zarr"))
        for item in want:
            xr.testing.assert_equal(legs[item], want[item])
    finally:
        for name in ("out.zarr", "out_stats.zarr", "out_stats_restart.nc"):
            shutil.rmtree(folder / name, ignore_errors=True)
            (folder / name).unlink(missing_ok=True)
        rh.move_outputs(whole, folder)


def test_w5_three_d(retiring, tmp_path):
    """The run in 3-D on z-levels at mid-depth, the water at rest: the same weights, statuses and
    budgets bit for bit (no position enters them).
    Mutant: the first-order decay ``1 - m dt`` -> red (the reference numbers)."""
    from tests import _column_runs as cr
    mesh, data = cr.zlevel_case(tmp_path / "case", n_time=2)
    with xr.open_dataset(data, decode_times=False) as ds:
        ds = ds.load().isel(time=[0] * 12) * 0.0
    ds = ds.assign_coords(time=("time", np.arange(12) * DAY, {
        "units": "seconds since 2005-01-01 00:00:00", "calendar": "standard"}))
    ds.to_netcdf(tmp_path / "rest.nc")
    seeds = tmp_path / "seeds.dat"
    seeds.write_text("".join(f"{lon!r} {lat!r} 45.0 {t!r} {w!r}\n" for lon, lat, _z, t, w in
                             np.array(_thousand_seeds()).tolist()))
    cfg = cr.config(tmp_path / "run", mesh, tmp_path / "rest.nc", seeds=seeds, n_steps=STEPS,
                    numerics={"dt": HOUR}, diffusion={"seed": SEED},
                    modules={"bgc_traits": RETIRING}, statistics=STATISTICS, output="out.zarr")
    _run(cfg)
    out = _outputs(tmp_path / "run")
    alive = out.traj["status"] == ALIVE
    assert (out.traj["z"][alive] == 45.0).all()
    for name in ("bgc_n", "status", "failure_reason"):
        assert_bitwise(out.traj[name], retiring.traj[name], name)
    for item in ("rows", "whole"):
        xr.testing.assert_equal(out.items[item], retiring.items[item])
    assert _rows(out)["retired"][-1] == 49_938_044


# ---------------------------------------------------------------------------
# the sampled temperature and the rate field
# ---------------------------------------------------------------------------

WARM = {"m0": 0.1 / DAY, "q10": 2.0, "t_ref": 10.0}
ONE = [(4.9, 5.1, 0.0, 0.0, 1e6)]


def _temperature_run(folder, temp, units="degC", name="temp"):
    module = {**WARM, **({} if name == "temp" else {"temp_var": name})}
    _run(_case(folder, module, ONE, fields={name: temp}, units={name: units}))
    out = _outputs(folder)
    assert out.traj["bgc_invalid_rate_steps"].tolist() == [0]
    return out


@pytest.fixture(scope="module")
def warm(tmp_path_factory):
    """One particle in water of 15 degC."""
    return _temperature_run(tmp_path_factory.mktemp("warm"), 15.0)


def test_t1_trait_from_primary(warm, tmp_path):
    """The rate ``m0 * 2 ** ((15 - 10) / 10)`` for 240 steps; then a temperature that rises by
    2 degrees a day: each step decays at the temperature of its start.
    Mutants: the temperature of the next record -> red; the first-order decay -> red."""
    np.testing.assert_allclose(warm.traj["bgc_n"][0, -1], 243116.73443421698, rtol=1e-12)
    out = _temperature_run(tmp_path, lambda k: 4.0 + 2.0 * k)
    at_start = 4.0 + 2.0 * np.arange(STEPS) / 24.0
    want = 1e6 * np.exp(-np.cumsum(0.1 / DAY * 2.0 ** ((at_start - 10.0) / 10.0) * HOUR))
    np.testing.assert_allclose(out.traj["bgc_n"][0], want, rtol=1e-12)


def test_trait_temperature_kelvin_equals_celsius(warm, tmp_path):
    """``T`` in K and ``temp`` in degC give the same mortality; the file names the offset.
    Mutant: 273.15 not subtracted -> red."""
    out = _temperature_run(tmp_path, 288.15, "K", "T")
    np.testing.assert_allclose(out.traj["bgc_n"], warm.traj["bgc_n"], rtol=1e-12)
    np.testing.assert_allclose(out.traj["bgc_n"][0, -1], 243116.73443421698, rtol=1e-12)
    assert out.attrs["bgc_traits_temp_offset"] == 273.15 and out.attrs["bgc_traits_temp_var"] == "T"
    assert warm.attrs["bgc_traits_temp_offset"] == 0.0


def test_f1_rate_field(tmp_path):
    """A rate of 0.2 per day, missing at record 2: no mortality in the 47 steps that start
    strictly between records 1 and 3, all counted; the same from an auxiliary stream.
    Mutants: valid samples counted -> red; a missing rate taken as valid -> red."""
    seeds = [(4.6 + 0.2 * p, 5.1, 0.0, 0.0, 1e6) for p in range(3)]

    def rate(k):
        return np.nan if k == 2 else 0.2

    line = f"bgc_traits: {47 * 3} particle-steps with an invalid rate sample so far"
    text = _run(_case(tmp_path / "own", {"rate_var": "mort", "rate_units": "d-1"}, seeds,
                      fields={"mort": rate}))
    own = _outputs(tmp_path / "own")
    assert line in text
    np.testing.assert_allclose(own.traj["bgc_n"][:, -1], 200221.0378745883, rtol=1e-12)
    assert own.traj["bgc_invalid_rate_steps"].tolist() == [47, 47, 47]
    unchanged = np.flatnonzero(np.diff(own.traj["bgc_n"][0]) == 0.0) + 1
    assert unchanged.tolist() == list(range(25, 72))

    field = _write(tmp_path / "mort.nc", {"mort": rate}, units={"mort": "d-1"})
    stream = {"reader": "fesom2", "path": str(field), "variables": {"rate": "mort"},
              "time_averaging": "instant"}
    text = _run(_case(tmp_path / "aux", {"rate_stream": "bgc", "rate_units": "d-1"}, seeds,
                      data={"aux_streams": {"bgc": stream}}))
    aux = _outputs(tmp_path / "aux")
    assert line in text and aux.attrs["bgc_traits_rate_stream"] == "bgc"
    for name in ("bgc_n", "bgc_invalid_rate_steps"):
        assert_bitwise(aux.traj[name], own.traj[name], name)


@pytest.mark.parametrize("source", ["primary", "stream"])
def test_rate_units_warning_in_run_and_info(tmp_path, source):
    """A rate of 0.2 per day declared as such, configured as s-1: ``kelp run`` and ``kelp info``
    each warn once (the run by a warning, ``kelp info`` by a line), and the masses are those of the same rate without a units attribute."""
    from kelp.cli.main import main
    seeds = [(4.6, 5.1, 0.0, 0.0, 1e6)]
    masses = {}
    for name, units in (("declared", "d-1"), ("silent", None)):
        folder = tmp_path / name
        attr = {} if units is None else {"mort": units}
        if source == "primary":
            cfg = _case(folder, {"rate_var": "mort", "rate_units": "s-1"}, seeds, n_steps=2,
                        fields={"mort": 1e-6}, units=attr)
        else:
            folder.mkdir()
            field = _write(folder / "mort.nc", {"mort": 1e-6}, units=attr)
            stream = {"reader": "fesom2", "path": str(field), "variables": {"rate": "mort"},
                      "time_averaging": "instant"}
            cfg = _case(folder, {"rate_stream": "bgc", "rate_units": "s-1"}, seeds, n_steps=2,
                        data={"aux_streams": {"bgc": stream}})
        for command in ("info", "run"):
            with contextlib.redirect_stdout(io.StringIO()) as text, \
                    warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                assert not main([command, str(cfg)])
            found = [str(w.message) for w in caught if "rate_units" in str(w.message)]
            found += [x for x in text.getvalue().splitlines()
                      if x.startswith("  warning: ") and "rate_units" in x]
            assert len(found) == (1 if units else 0), (command, found)
        masses[name] = _outputs(folder).traj["bgc_n"]
    assert_bitwise(masses["declared"], masses["silent"], "bgc_n")
    np.testing.assert_allclose(masses["declared"][0, -1], 1e6 * np.exp(-2e-6 * HOUR), rtol=1e-12)


# ---------------------------------------------------------------------------
# what the module leaves alone
# ---------------------------------------------------------------------------

def _swirl():
    """Node velocities (m/s) without symmetry, that carry some particles out of the patch."""
    rng = np.random.default_rng(11)
    return {"u": rng.uniform(-0.25, 0.25, 9), "v": rng.uniform(-0.25, 0.25, 9)}


#: the arrays of a store that belong to the module
MINE = ("bgc_n", "bgc_m0", "bgc_invalid_rate_steps")


def _assert_same_tracks(out, plain):
    """Every array of ``plain`` bit for bit in ``out``, which adds only the module's own."""
    assert set(out.traj) - set(plain.traj) == {"bgc_n"}
    for name, want in plain.traj.items():
        assert_bitwise(out.traj[name], want, name)
    moved = np.nanmax(np.abs(plain.traj["lon"] - plain.traj["release_lon"][:, None]))
    assert moved > 0.1, moved


def test_b1_backward(tmp_path):
    """Backward the weights keep their setup values at every record and the budget its total; the
    positions are those of a run without the module; retirement is refused.
    Mutant: the decay runs in backward runs too -> red."""
    seeds = _thousand_seeds()
    back = dict(mode={"time_dir": -1.0}, time={"start_time_idx": 11}, **_swirl())
    text = _run(_case(tmp_path / "with", DRAWN, seeds, statistics=STATISTICS, **back))
    out = _outputs(tmp_path / "with")
    assert "backward: frozen" in text
    assert out.attrs["backward_frozen_modules"] == "bgc_traits"
    released = np.arange(STEPS)[None, :] >= RELEASE[:, None]
    np.testing.assert_array_equal(np.isfinite(out.traj["bgc_n"]), released)
    np.testing.assert_array_equal(out.traj["bgc_n"][released],
                                  np.broadcast_to(WEIGHTS[:, None], released.shape)[released])
    np.testing.assert_array_equal(sum(_rows(out).values()), np.full(STEPS, TOTAL))

    _run(_case(tmp_path / "without", None, seeds, **back))
    _assert_same_tracks(out, _outputs(tmp_path / "without"))

    cfg = _case(tmp_path / "refused", RETIRING, seeds, **back)
    with refusal(ValueError, match="modules.bgc_traits: the status proposals "
                                         "retired/mortality cannot run backward"):
        _run(cfg)
    assert not (tmp_path / "refused" / "out.zarr").exists()


def test_identity_m0_zero(tmp_path, monkeypatch):
    """``m0 = 0`` beside another module, with random kicks and strandings: positions, statuses,
    reasons and the other module's properties bit for bit those of the run without it, and
    ``bgc_n`` its setup value at every record.
    Mutants: the random kicks keyed by the number of modules -> red; the factor of a rate of zero
    one bit off 1 -> red."""
    from kelp.engine import registry
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(pp.PrimaryProbe)
    seeds = _thousand_seeds()[:200]
    kw = dict(modules={"primary_probe": {}}, n_steps=120, **_swirl(),
              fields={"temp": lambda k: 10.0 + np.random.default_rng(k).uniform(-3.0, 3.0, 9)},
              mode={"track_failure_reason": True},
              numerics={"diffusion": {"enabled": True, "kh_zonal": 50.0, "kh_meridional": 50.0,
                                      "seed": SEED},
                        "beaching": CLOSED})
    _run(_case(tmp_path / "without", None, seeds, **kw))
    _run(_case(tmp_path / "with", {"m0": 0.0}, seeds, **kw))
    out, plain = _outputs(tmp_path / "with"), _outputs(tmp_path / "without")
    last = plain.traj["status"][:, -1]
    assert {ALIVE, BEACHED} <= set(last.tolist()), np.unique(last, return_counts=True)
    assert {"pp_value", "pp_ok", "failure_reason"} <= set(plain.traj)
    _assert_same_tracks(out, plain)
    n = out.traj["bgc_n"]
    held = np.isfinite(n)
    assert held[plain.traj["status"] != WAITING].all()
    np.testing.assert_array_equal(n[held], np.broadcast_to(WEIGHTS[:200, None], n.shape)[held])


# ---------------------------------------------------------------------------
# releases and weights at the edges
# ---------------------------------------------------------------------------

def test_pulsed_dynamic_budget_closes(tmp_path):
    """Three pulses of ten particles: every pulse starts at the seed file's weights, and the
    individuals still to come are the undecayed column.
    Mutants: ``NOT_RELEASED`` particles decay -> red (with a drawn rate they would not: it is 0
    until the release); only the first particle filled at the setup -> red; each weight repeated in
    place of the column -> red."""
    column = 1e5 * (0.5 + np.arange(10)) + 0.25
    seeds = [(4.4 + 0.1 * p, 5.1, 0.0, 0.0, column[p]) for p in range(10)]
    m0, every, steps = 1.0 / DAY, 10, 40
    _run(_case(tmp_path, {"m0": m0}, seeds, n_steps=steps, statistics=STATISTICS,
               time={"n_pulses": 3, "pulse_interval": every * HOUR}))
    out = _outputs(tmp_path)
    weight, count = _rows(out), _rows(out, "count")
    start, removed = int(3 * _quanta(column).sum()), np.zeros(steps, dtype=np.int64)
    for g in range(steps):
        age = np.array([g + 1 - every * k for k in range(3)])      # steps each pulse has decayed
        n = column * np.exp(-m0 * HOUR * np.maximum(age, 0))[:, None]
        assert np.abs(np.abs(n - np.rint(n)) - 0.5).min() > 1e-6
        assert int(weight["alive"][g]) == int(_quanta(n[age > 0]).sum()), g
        assert int(weight["not_released"][g]) == int(_quanta(column).sum()) * int((age <= 0).sum())
        assert int(count["alive"][g]) == 10 * int((age > 0).sum())
        got = out.traj["bgc_n"][:, g].reshape(3, 10)
        np.testing.assert_allclose(got[age > 0], n[age > 0], rtol=1e-12)
        removed[g] = start - int(_quanta(np.where((age > 0)[:, None], got, column)).sum())
    np.testing.assert_array_equal(sum(weight.values()) + removed, np.full(steps, start))


def _few(folder, module, weights, *, n_steps=3, weights_section=INDIVIDUALS):
    """Particles released at once; an unweighted ``counts`` beside the weighted one."""
    seeds = [(lon, 5.1, 0.0, 0.0, w)
             for lon, w in zip(np.linspace(4.3, 5.7, len(weights)), weights)]
    return _case(folder, module, seeds, n_steps=n_steps, statistics={
        **STATISTICS, "weights": weights_section,
        "items": [COUNTS, {**COUNTS, "name": "plain", "weighted": False}]})


def test_zero_quanta_accepted_in_run(tmp_path):
    """Weights of 0.4 and 2 individuals at a quantum of 1: with the weight from the property the
    first counts 0, with a static weight the file is refused.
    Mutant: the refusal of a weight that rounds to 0 applied to the property -> red."""
    _run(_few(tmp_path / "a", {"m0": 0.0}, [0.4, 2.0]))
    out = _outputs(tmp_path / "a")
    counts = out.items["counts"].isel(window=0)
    held = np.flatnonzero(counts["count"].values)
    assert counts["cell_lon"].values[held].tolist() == [4.25, 5.75]
    assert counts["count"].values[held].tolist() == [1, 1]
    assert counts["weight"].values[held].tolist() == [0, 2] and counts["weight"].sum() == 2
    static = {"quantum": 1, "units": "individuals"}
    with refusal(ValueError, match="rounds to 0"):
        _run(_few(tmp_path / "b", {"m0": 0.0}, [0.4, 2.0], weights_section=static))


def test_inrun_underflow_counts_zero(tmp_path):
    """A rate of 1 per second for 3600 s: after the first step the weight is +0.0, the particle
    ``ALIVE``, counted with weight 0 where weighted and as one particle where not.
    Mutant: the refusal of a weight that rounds to 0 applied to the property -> red."""
    _run(_few(tmp_path, {"m0": 1.0}, [1e6] * 10))
    out = _outputs(tmp_path)
    assert (out.traj["bgc_n"] == 0.0).all() and not np.signbit(out.traj["bgc_n"]).any()
    assert (out.traj["status"] == ALIVE).all()
    for item, name, want in (("counts", "weight", 0), ("counts", "count", 10),
                             ("plain", "count", 10)):
        assert out.items[item][name].sum("cell").values.tolist() == [want] * 3, (item, name)
    assert "weight" not in out.items["plain"]


def test_multi_realization_drawn_and_dynamic_weights(retiring, tmp_path):
    """Two realizations: the same start weights, other mortality rates; the first is the single
    run bit for bit, the second has the reference model's draws and totals for realization 1; the
    statistics of each follow its own weights.
    Mutant: the draw without the realization -> red."""
    _run(_retiring_case(tmp_path, time={"num_runs": 2}))
    first, second = (_outputs(tmp_path, f"out_r{k}") for k in (0, 1))
    for name in ("bgc_n", "status", "failure_reason", "lon", "lat"):
        assert_bitwise(first.traj[name], retiring.traj[name], name)
    for item in retiring.items:
        xr.testing.assert_equal(first.items[item], retiring.items[item])
    rates = []
    for out in (first, second):
        # the rate from the first step after the release: w exp(-m0 dt)
        rates.append(-np.log(out.traj["bgc_n"][PID, RELEASE] / WEIGHTS) / HOUR)
        _assert_every_row(out)
    assert (rates[0] != rates[1]).all()
    np.testing.assert_allclose(rates[1][:3], [1.9002216347713975e-06, 1.0067369888660452e-06,
                                              3.599533031725821e-06], rtol=1e-12)
    _assert_rows(second, "rows", {
        0: {"alive": (11_656_129, 20), "not_released": (587_900_000, 980)},
        49: {"alive": (535_011_480, 992), "retired": (1_194_169, 8)},
        119: {"alive": (385_234_428, 897), "retired": (15_396_542, 103)},
        239: {"alive": (218_273_830, 674), "retired": (48_743_531, 326)}})


# ---------------------------------------------------------------------------
# which change of the source turns which test red
# ---------------------------------------------------------------------------

def test_mutant_table():
    """Each deliberate change of the source, and the tests that it turns red (a test without a
    file is one of this file; ``a``: ``test_bgc_traits``, ``b``: ``test_statistics_dynamic_weights``,
    ``c``: ``test_primary_passive``, ``d``: ``test_property_initial_from``).  Every test named here
    exists.

    The module:
    - the decay ``1 - m dt``: a::test_exact_decay, test_w1_drawn_budget, test_w5_three_d, test_t1_trait_from_primary
    - retirement at the threshold itself: a::test_retire_threshold
    - retirement whatever the status at the step's start: a::test_retire_threshold
    - retirement by the status after the boundary step: a::test_retire_beats_same_step_stranding, test_w2b_same_step_stranding
    - particles still to be released decay: a::test_only_alive_decays, test_pulsed_dynamic_budget_closes
    - stranded particles decay: a::test_only_alive_decays
    - retired particles decay: a::test_only_alive_decays, test_w2_retirement
    - the draw keyed by the step: a::test_draw
    - the draw with another module id: a::test_draw, test_w1_drawn_budget
    - the draw without the realization: test_multi_realization_drawn_and_dynamic_weights
    - a missing temperature decays at the unscaled rate: a::test_trait_q10
    - a negative rate accepted: a::test_rate_field_invalid
    - valid samples counted as invalid: a::test_rate_field_invalid, test_f1_rate_field
    - a missing rate taken as valid: a::test_rate_field_invalid, test_f1_rate_field
    - 273.15 not subtracted: a::test_kelvin_offset, test_trait_temperature_kelvin_equals_celsius
    - an auxiliary rate stream not counted as a source: a::test_parse_accepted, test_f1_rate_field
    - the variable's name written beside the stream: a::test_attributes
    - a start weight of 0 accepted: a::test_preflight_refusals
    - the decay runs in backward runs: a::test_backward_counter_zero, test_b1_backward
    - the factor of a rate of zero one bit off 1: test_identity_m0_zero
    - no warning for units that contradict ``rate_units``: a::test_rate_units_contradiction_warns, test_rate_units_warning_in_run_and_info
    - a warning whatever unit the field declares: a::test_rate_units_no_warning
    - the factor taken from the field's units: a::test_rate_units_contradiction_warns, test_rate_units_warning_in_run_and_info

    The start weights:
    - only the first particle filled from the seed file: d::test_setup_fills_every_slot, test_w1_drawn_budget, test_pulsed_dynamic_budget_closes
    - the seed file's weights ignored: d::test_setup_fills_every_slot, test_w1_drawn_budget
    - a resumed run takes the seed file's weights: d::test_resumed_call_keeps_restart_values, test_w4_resume
    - the start check compares ``n0`` in place of the column: a::test_weight_bound
    - each weight repeated in place of the column: d::test_pulses_tile_the_column, test_pulsed_dynamic_budget_closes

    The weights of the statistics:
    - rounded down: b::test_quantise_ties_to_even, test_w1_drawn_budget
    - halves rounded up: b::test_quantise_ties_to_even
    - taken at the step's start: b::test_weight_from_post_step_state, test_w1_drawn_budget
    - taken once, at the run's start: b::test_weight_from_post_step_state, test_w1_drawn_budget
    - the overflow bound from the start values: b::test_headroom_terms
    - the bound of a weighted sum without the quantity: b::test_headroom_terms
    - the bound of ``outside_weight`` limited to a window: b::test_headroom_terms
    - no floor of 1 under the bound's weight: b::test_term_floor
    - the compatibility record with a live sum: b::test_record_and_resume, test_w4_resume
    - the merge without ``property`` and ``max``: b::test_merge_rules
    - no check of the values at each step: b::test_value_check_stops_the_run
    - a weight that rounds to 0 refused: test_zero_quanta_accepted_in_run, test_inrun_underflow_counts_zero
    - ``regions`` accepted: b::test_interval_items_refused
    - 2**53 quanta accepted: b::test_parse_rules
    - ``max`` equal to the quantum refused: b::test_parse_rules
    - ``kelp info`` takes the bound from the seed file: b::test_info_dynamic_weights
    - the value check in the preflight of the set: b::test_no_value_check_in_preflight
    - the last failing particle named: b::test_smallest_failing_particle
    - stores of two properties compared as equal: b::test_compare_statistics_property

    The samples of the run's own output:
    - the sample of the next record: c::test_record_instant_equals_sample_vars, test_t1_trait_from_primary
    - a blend in discrete mode: c::test_discrete_mode_reads_the_steps_record
    - the names opened like an ice concentration: c::test_folder_without_yearly_names
    - the kernel input named by the variable: c::test_role_not_source_name
    - the comparison key without the sample: c::test_trajectory_key_with_primary_sample
    - the presence probe after the modules' preflight: c::test_missing_variable_refused_before_preflight
    - one units attribute for all modules: c::test_field_units_bound_per_module
    - the shared-fields tag without the names: c::test_shared_fields_tag
    - the shared-fields tag with an empty list: c::test_shared_fields_tag

    The run around the module:
    - the draw keyed by the place in the shard: test_w3_shards
    - the random kicks keyed by the number of modules: test_identity_m0_zero
    """
    files = {"": Path(__file__).name, "a::": "test_bgc_traits.py",
             "b::": "test_statistics_dynamic_weights.py", "c::": "test_primary_passive.py",
             "d::": "test_property_initial_from.py"}
    known = {}
    for prefix, name in files.items():
        tree = ast.parse(Path(__file__).with_name(name).read_text(encoding="utf-8"))
        known[prefix] = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    lines = [ln.strip() for ln in test_mutant_table.__doc__.splitlines()]
    rows = [re.fullmatch(r"- (.+?): ((?:[a-d]::)?test_.+)", ln).groups()
            for ln in lines if ln.startswith("- ")]
    assert len(rows) == len({change for change, _tests in rows}) > 50
    own = set()
    for change, tests in rows:
        for test in tests.split(", "):
            prefix = test[:3] if test[1:3] == "::" else ""
            assert test[len(prefix):] in known[prefix], (change, test)
            own |= {test} if not prefix else set()
    assert own == {n for n in known[""] if n.startswith("test_")} - {"test_mutant_table"}
