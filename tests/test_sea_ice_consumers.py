"""The consumers of a pure-ice run (``modules.sea_ice``): the ``failures``
statistics with tracked reasons, the concentration listed in
``statistics.variables``, the per-trajectory summaries in NetCDF and Zarr and
in thinned files, three shards merged by ``utils/concat_trajectories.py``,
the Numba thread count and the background read-ahead, and a run cut into
``kelp run --resume --stop-every`` legs.

The runs use the LANDFAST strip of ``tests/test_sea_ice_v2_runs.py``: node
columns every 25 km on the equator (``x = lon * 111 120`` m), three element
rows between -0.03 and +0.03 degrees whose middle row ends 2e-5 degrees north
of the equator, the coast at node column 0 (ice velocity 0 there), ice
``-0.03`` m/s on days 0-5 and ``-0.004`` after (with the break-out ``+0.03``
from day 20), concentration 0.95 to day 26 and 0.10 from day 27, daily
instantaneous float64 records from 2005-09-01 00:00, daily RK4 steps,
``landfast: true`` with the coastal gate and ``year_class: true``.  The
particle released at 40 km on the equator enters LANDFAST at step 14 at
22 899.873 m (the coastal element), is released at step 20 in the break-out
case and ends ``RETIRED`` / ``ICE_ABSENT`` at step 27 (threshold end, the
concentration 0.10) in both cases; a particle at 100 km on the equator stays
in the interior and ends at step 27.  Step 14 ends at 15 September 00:00, so
every particle north of the equator that is still in the ice then is in its
second ice year; south of it the class stays 0.

Only synthetic files in ``tmp_path``; the generated drivers go beside each
run.
"""
from __future__ import annotations

import copy
import io
import sys
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.core.geometry import METERS_PER_DEG_LAT as M
from kelp.core.particles import ParticleStatus, StatusReason
from tests import _resume_helpers as rh
from tests._bitwise import assert_bitwise
from tests.test_sea_ice_v2_runs import (END_STEP, END_X, ENTRY_STEP, ENTRY_X, LANDFAST_ROWS,
                                        RELEASE_STEP, _case, _landfast_u, _strip)

REPO = Path(__file__).resolve().parents[1]
ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
RETIRED = int(ParticleStatus.RETIRED)
NONE = int(StatusReason.NONE)
ICE_ABSENT = int(StatusReason.ICE_ABSENT)
LANDFAST = int(StatusReason.LANDFAST)
#: the reason coordinate of a pure-ice run with LANDFAST
ICE_REASONS = (0, 1, 2, 3, 4, 5, 9)
X_NODES = np.arange(0.0, 200001.0, 25000.0)
EPOCH = "2005-09-01 00:00:00"
N_STEPS = 35
#: (x in m, latitude) of the scene's seeds: the LANDFAST particle first
SCENE = ((40000.0, 0.0), (60000.0, 0.01), (100000.0, -0.01), (150000.0, 0.0),
         (41000.0, 0.005), (120000.0, 0.02))
#: the scene particles in the ice at step 14 north of the equator (class 1) and south (0)
NORTH_ALIVE_AT_14, SOUTH_ALIVE_AT_14 = (1, 3, 4), (2,)
#: (name, dtype, initial value) of the written summaries
SUMMARIES = (("ice_end_n", "int32", -1), ("ice_end_conc", "float64", np.nan),
             ("ice_end_kind", "uint8", 0), ("landfast_entries", "int32", 0),
             ("landfast_first_n", "int32", -1), ("landfast_first_lon", "float64", np.nan),
             ("landfast_first_lat", "float64", np.nan), ("year_class", "int8", 0))
STEP_COMMENT = ("step-boundary index on the run's global step grid; the time is that of record "
                "boundary n (same convention as end_record end_n)")
#: one statistics cell over the whole strip
ONE_CELL = {"g": {"lonlat": {"lon": [-1, 3, 4], "lat": [-1, 1, 2]}}}
COUNTS = {"grids": ONE_CELL, "items": [{"name": "n", "type": "counts", "by": ["cell"],
                                        "grid": "g"}]}


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _lattice():
    """64 seeds: x = 30 ... 180 km every 10 km on four latitudes."""
    return tuple((x, y) for y in (-0.025, -0.01, 0.005, 0.02)
                 for x in np.arange(30000.0, 180001.0, 10000.0))


def _scene(tmp, *, seeds=SCENE, break_out=False, workdirs=(".",), output="out.nc",
           statistics=None, numerics=None, **sections):
    """The LANDFAST strip with ``seeds`` (``(x m, lat)``), 40 daily records,
    35 steps, failure reasons tracked; one configuration per work folder
    (output ``<folder>/<output>``).  Returns the configuration path(s)."""
    mesh = _strip(X_NODES, LANDFAST_ROWS)
    col = np.arange(mesh.n_nodes) % X_NODES.shape[0]
    u = _landfast_u(break_out)
    secs = dict(sections)
    secs.setdefault("time", {"start_time_idx": 0, "n_steps": N_STEPS})
    secs["mode"] = {"track_failure_reason": True, **secs.get("mode", {})}
    if numerics:
        secs["numerics"] = dict(numerics)
    if statistics is not None:
        secs["statistics"] = copy.deepcopy(statistics)
    paths = _case(Path(tmp), mesh, 40, lambda k: np.where(col == 0, 0.0, u(k)),
                  lambda k: 0.95 if k <= 26 else 0.10, [(x / M, y) for x, y in seeds],
                  epoch=EPOCH, workdirs=workdirs,
                  modules={"sea_ice": {"conc_var": "a_ice", "landfast": True,
                                       "year_class": True}}, **secs)
    paths = [paths] if isinstance(paths, Path) else list(paths)
    out = []
    for p in paths:
        doc = yaml.safe_load(p.read_text(encoding="utf-8"))
        doc["data"]["output_path"] = str(p.parent / output)
        p.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        out.append(p)
    return out[0] if len(out) == 1 else out


def _edit(cfg, **sections):
    """Update sections of a configuration file key by key (in place)."""
    doc = yaml.safe_load(Path(cfg).read_text(encoding="utf-8"))
    for key, value in sections.items():
        if isinstance(value, dict) and isinstance(doc.get(key), dict):
            doc[key].update(copy.deepcopy(value))
        else:
            doc[key] = copy.deepcopy(value)
    Path(cfg).write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return cfg


def _run(cfg):
    """``run_tracking`` of a configuration, quiet."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            run_tracking(load_config(str(cfg)))


def _store(cfg):
    """The trajectory store of a configuration."""
    doc = yaml.safe_load(Path(cfg).read_text(encoding="utf-8"))
    return Path(doc["data"]["output_path"])


def _summaries(path):
    """``{name: (attrs, values, dims)}`` of the ``(trajectory,)`` variables of
    a store but ``trajectory`` and ``release_*``; ``flag_values`` as a list of
    ints (a NetCDF array checked to be of the variable's dtype)."""
    _g, v = rh.read_store(path)
    out = {}
    for name, (attrs, arr, dims) in v.items():
        if dims != ("trajectory",) or name == "trajectory" or name.startswith(
                ("release_", "restart_")):
            continue
        attrs = dict(attrs)
        fv = attrs.get("flag_values")
        if isinstance(fv, tuple) and fv[0] == "arr":
            assert np.dtype(fv[1]) == arr.dtype, (name, fv[1])
            attrs["flag_values"] = [int(x) for x in np.frombuffer(bytes.fromhex(fv[2]),
                                                                  dtype=fv[1])]
        elif fv is not None:
            attrs["flag_values"] = [int(x) for x in fv]
        out[name] = (attrs, arr, dims)
    return out


def _ids(path):
    _g, v = rh.read_store(path)
    return np.asarray(v["trajectory"][1], dtype=np.int64)


def _x(path):
    """Positions along the strip (m), ``(trajectory, record)``."""
    _g, v = rh.read_store(path)
    return np.asarray(v["lon"][1], dtype=np.float64) * M


def _status_reason(path):
    _g, v = rh.read_store(path)
    return np.asarray(v["status"][1]), np.asarray(v["failure_reason"][1])


# ---------------------------------------------------------------------------
# 1. the failures item
# ---------------------------------------------------------------------------

def test_failures_item_in_pure_ice_run(tmp_path):
    """A ``failures`` item (one cell over the strip) with tracked reasons in
    the LANDFAST case without break-out: the particle at 40 km enters at step
    14 (``alive_to_beached`` at the index of code 9, 6, in the coordinate
    ``(0, 1, 2, 3, 4, 5, 9)``) and the ice melts under the anchor at step 27
    (``beached_to_retired`` at the index of code 5); the particle at 100 km
    ends at step 27 in the interior (``alive_to_retired`` at code 5).
    Nothing else is counted; the trajectory store shows the same events.

    Mutants: the reason map indexed by code -> red (the LANDFAST entry lost,
    the coordinate ``0 ... 4``); ``beached_to_retired`` not appended -> red
    (the melt under the anchor not counted)."""
    from kelp.statistics.read import open_statistics
    section = {"grids": ONE_CELL,
               "items": [{"name": "f", "type": "failures", "by": ["cell"], "grid": "g"}]}
    cfg = _scene(tmp_path, seeds=((40000.0, 0.0), (100000.0, 0.0)), statistics=section)
    _run(cfg)
    st, rs = _status_reason(_store(cfg))
    assert (st[0, ENTRY_STEP - 1], rs[0, ENTRY_STEP - 1]) == (BEACHED, LANDFAST)
    assert (st[0, :ENTRY_STEP - 1] == ALIVE).all()
    assert (st[0, ENTRY_STEP - 1:END_STEP - 1] == BEACHED).all()
    np.testing.assert_allclose(_x(_store(cfg))[0, END_STEP - 1], ENTRY_X, rtol=0, atol=1e-6)
    for p in (0, 1):
        assert (st[p, END_STEP - 1:] == RETIRED).all() and (rs[p, END_STEP - 1:] == ICE_ABSENT).all()
    assert (st[1, :END_STEP - 1] == ALIVE).all()

    res = open_statistics(str(tmp_path / "out_stats.zarr"))
    item = res.items["f"]
    assert item["reason"].values.tolist() == list(ICE_REASONS)
    names = item["transition"].values.tolist()
    assert names[-2:] == ["alive_to_retired", "beached_to_retired"]
    count = item["count"].transpose("cell", "transition", "reason").values
    want = np.zeros_like(count)
    want[0, names.index("alive_to_beached"), ICE_REASONS.index(LANDFAST)] = 1
    want[0, names.index("beached_to_retired"), ICE_REASONS.index(ICE_ABSENT)] = 1
    want[0, names.index("alive_to_retired"), ICE_REASONS.index(ICE_ABSENT)] = 1
    assert np.array_equal(count, want), count[0]


# ---------------------------------------------------------------------------
# 2. the concentration in statistics.variables
# ---------------------------------------------------------------------------

def test_conc_in_statistics_variables_only(tmp_path):
    """``a_ice`` (the run's concentration) in ``statistics.variables`` and a
    ``sums`` item of it, not in ``mode.sample_vars``: the trajectory store
    equals the run without the statistics section bit for bit (values,
    dims, attributes), and the item summed the concentration at every step
    end of a particle ``ALIVE`` after the step: 0.95 (950 quanta of 0.001)
    each time, as many samples as ``ALIVE`` records in the trajectory store
    (the step ends at 0.10 end the particles, which are then not ``ALIVE``).

    Mutant: the concentration stripped from the step's fields as a
    statistics-only variable -> red (the ice kernel has no concentration)."""
    from kelp.statistics.read import open_statistics
    plain, with_stats = _scene(tmp_path, workdirs=("plain", "stats"))
    section = {"variables": ["a_ice"], "quantities": {"a_ice": {"quantum": 0.001, "max": 2.0}},
               "grids": ONE_CELL,
               "items": [{"name": "s", "type": "sums", "by": ["cell"], "grid": "g",
                          "quantities": ["a_ice"]}]}
    _edit(with_stats, statistics=section)
    _run(plain)
    _run(with_stats)
    _g, va = rh.read_store(_store(with_stats))
    assert "a_ice" not in va
    rh.assert_stores_bitwise(_store(with_stats), _store(plain), label="statistics")
    res = open_statistics(str(tmp_path / "stats" / "out_stats.zarr"))
    ds = res.items["s"]
    n_alive = int((np.asarray(va["status"][1]) == ALIVE).sum())
    assert n_alive > 0
    assert int(ds["n"].values.sum()) == n_alive
    assert int(ds["sum_a_ice"].values.sum()) == 950 * n_alive


# ---------------------------------------------------------------------------
# 3. the summaries in the output
# ---------------------------------------------------------------------------

def _assert_summary_layout(got):
    assert sorted(got) == sorted(name for name, _d, _i in SUMMARIES)
    for name, dtype, _initial in SUMMARIES:
        attrs, vals, dims = got[name]
        assert dims == ("trajectory",), name
        assert vals.dtype == np.dtype(dtype), (name, vals.dtype)
        assert "coordinates" not in attrs, name
        assert "long_name" in attrs, name
    assert got["ice_end_kind"][0]["flag_values"] == [0, 1, 2]
    assert got["ice_end_kind"][0]["flag_meanings"] == "none threshold all_masked"
    assert got["ice_end_n"][0]["comment"] == STEP_COMMENT
    assert got["landfast_first_n"][0]["comment"] == STEP_COMMENT
    assert got["ice_end_conc"][0]["units"] == "1"
    assert got["landfast_first_lon"][0]["units"] == "degrees_east"
    assert got["landfast_first_lat"][0]["units"] == "degrees_north"


@pytest.mark.parametrize("case", ["netcdf", "zarr_float32", "every_nth", "sample"])
def test_summaries_in_output(case, tmp_path):
    """The 1-D summaries of the six-particle scene (no break-out): in NetCDF
    every one of them a ``(trajectory,)`` variable in its own dtype (int32,
    float64, uint8 with the flags ``0 none, 1 threshold, 2 all_masked``,
    int8), with the step comment on ``ice_end_n`` and ``landfast_first_n``,
    units, no ``coordinates``, no streaks; the LANDFAST particle: one entry
    at step 14 at the written position of that record (22 899.873 m), end at
    step 27, threshold, 0.10; the particles in the ice at step 14: class 1
    north, 0 south.  In Zarr with ``numerics.output_float32: true`` the same
    variables, dtypes, attributes and values bit for bit (the float64
    summaries stay float64).  Thinned NetCDF files
    (``statistics.trajectories: {every_nth: 2}``, ``{sample: 0.5, seed:
    2}``) hold the summaries of their rows, equal to the full run's rows.

    Mutants: the summaries written without the selection -> red (thinned
    cases); the float64 summaries cast with ``output_float32`` -> red
    (``ice_end_conc`` float32)."""
    full = _scene(tmp_path / "full")
    _run(full)
    want = _summaries(_store(full))
    _assert_summary_layout(want)
    v = {name: want[name][1] for name in want}
    assert v["landfast_entries"][0] == 1 and v["landfast_first_n"][0] == ENTRY_STEP
    _g, raw = rh.read_store(_store(full))
    assert v["landfast_first_lon"][0] == raw["lon"][1][0, ENTRY_STEP - 1]
    assert v["landfast_first_lat"][0] == raw["lat"][1][0, ENTRY_STEP - 1]
    np.testing.assert_allclose(v["landfast_first_lon"][0] * M, ENTRY_X, rtol=0, atol=1e-6)
    assert (v["ice_end_n"][0], v["ice_end_kind"][0], v["ice_end_conc"][0]) == (END_STEP, 1, 0.10)
    st, _rs = _status_reason(_store(full))
    for p in NORTH_ALIVE_AT_14 + SOUTH_ALIVE_AT_14:
        assert st[p, ENTRY_STEP - 1] == ALIVE, p
    assert [int(v["year_class"][p]) for p in NORTH_ALIVE_AT_14] == [1, 1, 1]
    assert [int(v["year_class"][p]) for p in SOUTH_ALIVE_AT_14] == [0]
    if case == "netcdf":
        return
    if case == "zarr_float32":
        other = _scene(tmp_path / "zarr", output="out.zarr", numerics={"output_float32": True})
        rows = np.arange(len(SCENE))
    else:
        selection = {"every_nth": 2} if case == "every_nth" else {"sample": 0.5, "seed": 2}
        other = _scene(tmp_path / "thin", statistics={"trajectories": selection, **COUNTS})
    _run(other)
    got = _summaries(_store(other))
    if case != "zarr_float32":
        rows = _ids(_store(other))
        if case == "every_nth":
            np.testing.assert_array_equal(rows, np.arange(0, len(SCENE), 2))
        else:
            assert 0 < rows.size < len(SCENE) and (np.diff(rows) > 0).all(), rows
    else:
        _g, zraw = rh.read_store(_store(other))
        assert zraw["lon"][1].dtype == np.float32
    assert sorted(got) == sorted(want)
    for name in want:
        assert got[name][0] == want[name][0], name
        assert got[name][2] == want[name][2], name
        assert_bitwise(got[name][1], want[name][1][rows], f"{case} {name}")


# ---------------------------------------------------------------------------
# 4. three shards
# ---------------------------------------------------------------------------

def test_sharded_equals_unsharded(tmp_path):
    """The 64-seed lattice on the strip (break-out case, Zarr), split in three
    by ``utils/split_seeds.py``, each shard run on its own and merged by
    ``utils/concat_trajectories.py``: the merged store equals the unsharded
    run bit for bit (positions, statuses, reasons, the 1-D summaries, every
    attribute but the run record and ``sharded_from``).

    Mutant: ``concat_trajectories`` taking every 1-D summary from the first
    shard only -> red (the merged summaries differ from the unsharded run's)."""
    if str(REPO / "utils") not in sys.path:
        sys.path.insert(0, str(REPO / "utils"))
    import concat_trajectories
    import split_seeds
    whole = _scene(tmp_path / "whole", seeds=_lattice(), break_out=True, output="out.zarr")
    _run(whole)
    shards = tmp_path / "shards"
    shards.mkdir()
    split_seeds.main([str(tmp_path / "whole" / "seeds.dat"), "--shards", "3",
                      "--outdir", str(shards)])
    files = sorted(shards.glob("seeds_shard*.dat"))
    assert len(files) == 3, files
    base = yaml.safe_load(whole.read_text(encoding="utf-8"))
    parts = []
    for k, sfile in enumerate(files):
        sdir = tmp_path / f"shard_{k}"
        sdir.mkdir()
        doc = copy.deepcopy(base)
        doc["data"]["inicloud"] = str(sfile)
        doc["data"]["output_path"] = str(sdir / "out.zarr")
        scfg = sdir / "config.yaml"
        scfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        _run(scfg)
        parts.append(sdir / "out.zarr")
    merged = tmp_path / "merged.zarr"
    concat_trajectories.main([str(merged), *map(str, parts)])
    want = _summaries(_store(whole))
    assert sorted(want) == sorted(name for name, _d, _i in SUMMARIES)
    vals = want["landfast_entries"][1]
    assert 0 < int((vals > 0).sum()) < len(_lattice())
    rh.assert_stores_bitwise(merged, _store(whole), skip_attrs=("kelp_run_record", "sharded_from"),
                             label="merged")


# ---------------------------------------------------------------------------
# 5. threads and the background read-ahead
# ---------------------------------------------------------------------------

def test_thread_counts_and_prefetch(tmp_path):
    """The 64-seed lattice (break-out case): one Numba thread, eight (or as
    many as the process has), and ``numerics.prefetch_background`` 0 and 2
    give the same trajectory store and restart file bit for bit."""
    import numba
    seeds = _lattice()
    stores = {}
    cases = (("t1", 1, 0), ("t8", 8, 0), ("p2", 8, 2))
    cfgs = _scene(tmp_path, seeds=seeds, break_out=True, workdirs=[c[0] for c in cases])
    for cfg, (name, threads, prefetch) in zip(cfgs, cases):
        _edit(cfg, numerics={"prefetch_background": prefetch, "checkpoint_freq": 10})
        before = numba.get_num_threads()
        numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
        try:
            _run(cfg)
        finally:
            numba.set_num_threads(before)
        stores[name] = _store(cfg)
    for name in ("t8", "p2"):
        rh.assert_stores_bitwise(stores[name], stores["t1"], label=name)
    _g, v = rh.read_store(stores["t1"])
    assert int((v["landfast_entries"][1] > 0).sum()) > 0


# ---------------------------------------------------------------------------
# 6. a run cut into legs
# ---------------------------------------------------------------------------

def test_resume_mid_run_bitwise(tmp_path):
    """The six-particle scene with the break-out, cut by ``kelp run --resume
    --stop-every 10`` and finished by ``--resume``: after the leg that
    passes step 14 the file holds the LANDFAST entry of the particle at 40
    km in its summaries (one entry, ``landfast_first_n`` 14, no ice end
    yet); at the end the LANDFAST particle is released at step 20 and ends at
    step 27 at 40 946.604 m, and the store equals the uncut run bit for bit,
    summaries included.

    Mutant: the summaries not written at a resume-mode checkpoint -> red
    (the file after the second leg holds the initial values)."""
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    whole, legs = _scene(tmp_path, break_out=True, workdirs=("whole", "legs"))
    _run(whole)
    seen = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            for _leg in range(6):
                rc = main(["run", str(legs), "--resume", "--stop-every", "10"])
                traj = _store(legs)
                seen.append((rc, _summaries(traj), rh.read_store(traj)[1]["status"][1].shape))
                if rc == 0:
                    break
                assert rc == EXIT_BUDGET, rc
    assert [s[0] for s in seen] == [EXIT_BUDGET] * 3 + [0], [s[0] for s in seen]
    after = next(s for s in seen if s[2][1] > ENTRY_STEP and s[2][1] < END_STEP)
    vals = {name: after[1][name][1] for name in after[1]}
    assert (vals["landfast_entries"][0], vals["landfast_first_n"][0]) == (1, ENTRY_STEP)
    assert vals["ice_end_n"][0] == -1 and np.isnan(vals["ice_end_conc"][0])
    st, rs = _status_reason(_store(legs))
    x = _x(_store(legs))
    assert (st[0, ENTRY_STEP - 1:RELEASE_STEP - 1] == BEACHED).all()
    assert (st[0, RELEASE_STEP - 1:END_STEP - 1] == ALIVE).all()
    assert (st[0, END_STEP - 1:] == RETIRED).all() and (rs[0, END_STEP - 1:] == ICE_ABSENT).all()
    np.testing.assert_allclose(x[0, END_STEP - 1], END_X, rtol=0, atol=1e-6)
    rh.assert_stores_bitwise(_store(legs), _store(whole), skip_attrs=("kelp_run_record",),
                             label="resumed")
