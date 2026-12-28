"""The diel vertical migration module (``dvm``) in every consumer of a configured run.

The module adds no per-particle state, no checkpointed value and no draw: its
band velocity depends only on the depth, the run clock of each sub-step
(through the solar time argument ``n_j2000``), the geographic position and
the run constants.  So a run cut by ``--stop-every`` across a day/night
switch, a run split into particle shards and merged, a run on one Numba
thread and a run in a rotated frame all reproduce the plain uncut run, and
two realizations differ only by the diffusion kick.  The solar time follows
the run clock on every calendar of the time axis, under ``data.time_stamp``
and under ``time.on_exhausted: cycle``; a run without the module, a buoyancy
run and a run of a test module keep the generated drivers they had before the
solar inputs existed; ``kelp info`` and the configured entries refuse what the
module refuses.

Every run is configured (a YAML config written into ``tmp_path``, run by
``kelp run`` or ``run_tracking``) on the flat one-column case of
``tests/_column_mesh.py`` (no flow, so only the column step moves a
particle), placed at 60° N, 5° E, where the sun rises above the horizon at
03:45:40 UT and sets at 19:30:08 UT on 2009-05-01 (the low-precision solar
formulas of the Astronomical Almanac, Michalsky 1988).  Only synthetic data;
``KELP_GENERATED_DIR`` is unset, so the drivers go beside each run.  Each test
names in its docstring the mutant of the source that turns it red; the thread
test needs the compiled kernels and is skipped under ``NUMBA_DISABLE_JIT=1``.
"""
from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

from kelp.core.config import load_config
from kelp.engine import registry
from kelp.engine.solar_time import days_since_j2000
from tests._info_refusal import refusal
from tests import _column_mesh as cm
from tests import _column_runs as cr
from tests import _resume_helpers as rh

REPO = Path(__file__).resolve().parents[1]
LEVELS = (0.0, 10.0, 20.0, 50.0, 100.0, 200.0, 300.0)
#: the grid centre that puts the seeds of ``tests._column_mesh.seed_rows`` at 5° E, 60° N
CENTER = (4.95, 60.05)
EPOCH = "2009-05-01 00:00:00"
UNITS = "seconds since " + EPOCH
DT = 60.0
SOLAR = {"rule": "solar_switch", "w_down": 0.01, "night_band": [0.0, 30.0],
         "day_band": [100.0, 150.0]}
ISOLUME = {"rule": "isolume", "w_down": 0.01, "i_pref": 5.0e-3,
           "light": {"source": "solar", "i_zen": 1.0}}
FIXED = {"rule": "fixed_band", "w_down": 0.01, "band": [50.0, 80.0]}
NO_KICK = {"az_enabled": False}
#: the sunrise and the sunset at 5° E, 60° N on 2009-05-01, s after 00:00 UT
SUNRISE = 3 * 3600.0 + 45 * 60.0 + 40.0
SUNSET = 19 * 3600.0 + 30 * 60.0 + 8.0
#: seeds in transit at 03:40 and at 04:20 (towards the night band before the
#: sunrise, towards the day band after it)
TRANSIT = (60.0, 80.0, 200.0, 250.0)


def _jit_disabled() -> bool:
    from numba.core import config
    return bool(config.DISABLE_JIT)


#: the thread count matters only to the compiled kernels
needs_jit = pytest.mark.skipif(_jit_disabled(), reason="thread counts: needs the compiled kernels")


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(monkeypatch):
    """No ``KELP_GENERATED_DIR``: each run writes its drivers into its own folder."""
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)


@pytest.fixture
def sandbox(monkeypatch):
    """The probe of the solar inputs and the test sinker registered in an otherwise empty
    runtime registry (the built-in modules stay)."""
    from tests._module_column import Sinker
    from tests._module_solar import SolarProbe
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(SolarProbe)
    registry.register_module(Sinker)
    return monkeypatch


def _case(tmp_path: Path, name: str = "data", *, levels=LEVELS, n_time: int = 8,
          center=CENTER, t0=EPOCH, calendar: str = "proleptic_gregorian", time_units=None):
    """``(mesh, data)`` of the column case: hourly records from ``t0`` in ``calendar``."""
    return cm.column_files(tmp_path / name, levels, n_time=n_time, center=center, t0=t0,
                           calendar=calendar, time_units=time_units)


def _config(workdir: Path, case, depths=TRANSIT, *, dt: float = DT, n_steps: int = 120,
            start: int = 3, modules=None, diffusion=None, output: str = "out.nc",
            time_=None, mode=None, seeds=None, center=CENTER, output_freq: int = 1) -> Path:
    """A run of ``case`` from the record ``start``, ``dvm`` with :data:`SOLAR` unless
    ``modules`` is given, float64 output every ``output_freq`` steps."""
    mesh, data = case
    rows = seeds if seeds is not None else cm.seed_rows(depths, center=center)
    return cm.column_config(Path(workdir), mesh, data, rows, dt=dt, n_steps=n_steps,
                            modules={"dvm": SOLAR} if modules is None else modules,
                            diffusion=NO_KICK if diffusion is None else diffusion,
                            numerics={"output_float32": False, "output_freq": int(output_freq)},
                            time_={"start_time_idx": start, **(time_ or {})}, output=output,
                            mode=mode)


def _edit(cfg: Path, edit) -> Path:
    doc = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    edit(doc)
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return cfg


def _run(cfg: Path) -> None:
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(load_config(str(cfg)))


def _info(cfg: Path, capsys):
    from kelp.cli.main import main
    capsys.readouterr()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # the warnings are lines of the output too
        rc = main(["info", str(cfg)])
    out = capsys.readouterr()
    return rc, out.out, out.err


def _depths(path: Path) -> np.ndarray:
    """``z (particle, record)``: record ``g`` is the state after the run's step ``g``."""
    import xarray as xr
    with xr.open_dataset(str(path), decode_times=False) as ds:
        return np.asarray(ds["z"].values, dtype=np.float64)


def _attrs(path: Path) -> dict:
    from tests.test_modules_run import _global_attrs
    return _global_attrs(path)


def _module_attrs(attrs: dict) -> dict:
    return {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in attrs.items()
            if k.startswith(("dvm_", "column_"))}


def _driver_files(root: Path):
    from kelp.backends.numba.driver_gen import FILE_PREFIX
    return sorted(Path(root).rglob(f"{FILE_PREFIX}*.py"))


def _first_move(z: np.ndarray, t_end: np.ndarray, z_rest: float, speed: float, after: float):
    """The instant a particle resting at ``z_rest`` starts to move at ``speed`` (m/s), from
    the first record ending after ``after`` (s) whose depth left ``z_rest``: ``t_end − |z −
    z_rest| / speed``."""
    for zi, ti in zip(z, t_end):
        if ti > after and zi != z_rest:
            return float(ti - abs(zi - z_rest) / speed)
    raise AssertionError(f"the particle never left {z_rest} m after {after} s")


# ---------------------------------------------------------------------------
# 1. a run cut across the sunrise
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("output", ["out.nc", "out.zarr"])
def test_stop_every_across_a_switch(tmp_path, output):
    """``kelp run --resume --stop-every 40`` from 03:00 at ``dt = 60`` s cuts at 03:40
    (before the sunrise at 03:45:40) and at 04:20 (after it), with every particle in transit
    at both cuts: the trajectory store and the final restart equal the uncut run bit for bit;
    the restart holds no ``dvm`` entry; a resumed leg with another ``day_band`` is refused
    through the run record before any output.

    Mutants: ``t_n`` of a resumed leg counted from the leg's first step (the column step
    given ``_step_start() − start_step_i·direction·dt``) -> red (the second and third legs
    switch 40 and 80 minutes late); ``day_band`` left out of ``canonical_config`` -> red
    (the changed leg resumes).  The Zarr run writes every tenth step (the cuts fall on
    records; a Zarr record costs one file write per array)."""
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    from kelp.writers import load_restart
    case = _case(tmp_path)
    every = 1 if output == "out.nc" else 10
    whole = cr.run(_config(tmp_path / "whole", case, output=output, output_freq=every))
    z = _depths(whole["traj"])
    assert z.shape == (len(TRANSIT), 120 // every)
    if every == 1:
        # in transit across both cuts (between the records 39 and 40, 79 and 80)
        for cut in (40, 80):
            near = z[:, cut - 2:cut + 2]
            assert (np.diff(near, axis=1) != 0.0).all(), (cut, near)
        # the two shallow seeds rise before the sunrise and sink after it
        assert (z[:2, 39] < z[:2, 38]).all() and (z[:2, 80] > z[:2, 79]).all(), z[:2, 38:81]

    cfg = _config(tmp_path / "legs", case, output=output, output_freq=every)
    rcs = []
    for _ in range(5):
        rcs.append(main(["run", str(cfg), "--resume", "--stop-every", "40"]))
        if rcs[-1] != EXIT_BUDGET:
            break
    assert rcs == [EXIT_BUDGET, EXIT_BUDGET, 0], rcs
    traj, _stats, restart = rh._discover_outputs(tmp_path / "legs")
    rh.assert_stores_bitwise(traj, whole["traj"], skip_attrs=("kelp_run_record",),
                             label="stop-every.trajectory")
    cr.assert_same(cr.restart_arrays(restart), cr.restart_arrays(whole["restart"]),
                   "stop-every.restart")
    _gattrs, variables = rh.read_store(restart)
    assert not [name for name in variables if "dvm" in name.lower()], sorted(variables)
    assert not dict(load_restart(str(restart))["state"].extras or {}), "restart extras"

    if output != "out.nc":
        return
    changed = _config(tmp_path / "changed", case, output=output)
    assert main(["run", str(changed), "--resume", "--stop-every", "40"]) == EXIT_BUDGET
    outs = [p for p in rh._discover_outputs(tmp_path / "changed") if p is not None]
    before = {str(p): p.stat().st_mtime_ns for p in outs}
    _edit(changed, lambda doc: doc["modules"]["dvm"].update(day_band=[90.0, 150.0]))
    with refusal(ValueError, match=r"modules\.dvm\.config\.day_band"):
        main(["run", str(changed), "--resume", "--stop-every", "40"])
    assert {str(p): p.stat().st_mtime_ns for p in outs} == before


# ---------------------------------------------------------------------------
# 2. shards of shallow and deep seeds
# ---------------------------------------------------------------------------

#: interfaces with thin top layers
THIN_TOP = (0.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 300.0)
#: four seeds in the thin top layers, then four in the thick deep ones
SHALLOW_DEEP = (1.0, 1.5, 2.5, 3.0, 150.0, 180.0, 220.0, 250.0)


def _utils():
    utils_dir = str(REPO / "utils")
    if utils_dir not in sys.path:
        sys.path.insert(0, utils_dir)


def test_shards_with_shallow_and_deep_seeds(tmp_path, capsys):
    """Two shards of a seed file (``utils/split_seeds.py``) with the seeds of the 2 m and 3 m
    top layers in the first and the seeds of the 100 m layers in the second: ``N_sub``
    comes from the thinnest full layer of the whole wet column, ``ceil(300 s / (0.5·2 m /
    0.01 m/s)) = 3``, so the unsharded run and both shards print the same ``Column step:``
    line and write the same ``dvm_*`` and ``column_*`` attributes, and the merged store
    (``utils/concat_trajectories.py``) equals the unsharded run bit for bit.

    Mutant: ``Δz_min`` over the depth range of the run's seeds (``context.seed_column(3)``)
    -> red (``N_sub`` 2 unsharded, 1 in each shard)."""
    _utils()
    import concat_trajectories
    import split_seeds
    line = "  Column step:       N_sub 3, dt_sub 100 s, 1 vertical velocity term"
    case = _case(tmp_path, levels=THIN_TOP)
    cfg = _config(tmp_path / "whole", case, SHALLOW_DEEP, dt=300.0, n_steps=24,
                  output="out.zarr")
    rc, out, err = _info(cfg, capsys)
    assert rc == 0 and line in out.splitlines(), (line, out, err)
    whole = cr.run(cfg)
    whole_attrs = _module_attrs(_attrs(whole["traj"]))
    assert whole_attrs["column_n_sub"] == 3 and whole_attrs["dvm_n_sub"] == 3, whole_attrs

    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    split_seeds.main([str(tmp_path / "whole" / "seeds.dat"), "--shards", "2",
                      "--outdir", str(shards_dir)])
    files = sorted(shards_dir.glob("seeds_shard*.dat"))
    assert len(files) == 2, files
    base = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    parts = []
    for k, sfile in enumerate(files):
        depths = np.loadtxt(sfile, comments="#", ndmin=2)[:, 2]
        assert (depths < 5.0).all() if k == 0 else (depths > 100.0).all(), (k, depths)
        sdir = tmp_path / f"shard_{k}"
        sdir.mkdir()
        doc = copy.deepcopy(base)
        doc["data"]["inicloud"] = str(sfile)
        doc["data"]["output_path"] = str(sdir / "out.zarr")
        scfg = sdir / "config.yaml"
        scfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        rc, out, err = _info(scfg, capsys)
        assert rc == 0 and line in out.splitlines(), (k, out, err)
        paths = cr.run(scfg)
        assert _module_attrs(_attrs(paths["traj"])) == whole_attrs, k
        parts.append(paths["traj"])
    merged = tmp_path / "merged.zarr"
    concat_trajectories.main([str(merged), *map(str, parts)])
    rh.assert_stores_bitwise(merged, whole["traj"], skip_attrs=("kelp_run_record", "sharded_from"),
                             label="shards")
    z = _depths(whole["traj"])
    assert (np.abs(z[:, -1] - z[:, 0]) > 1.0).all(), z[:, [0, -1]]


# ---------------------------------------------------------------------------
# 3. a rotated frame
# ---------------------------------------------------------------------------

#: offsets of the 4 x 4 seeds from 5° E, 60° N, degrees (inside the triangles, off their edges)
_GRID_LON = (-0.63, -0.21, 0.17, 0.59)
_GRID_LAT = (-0.57, -0.19, 0.23, 0.61)


def test_rotated_frame_depths(tmp_path):
    """The same 16 seeds (4 x 4 around 60° N, 5° E, depths 5 to 280 m) for 48 h from
    2009-09-01 at ``dt = 600`` s with ``dt_switch: 60`` (``N_sub = 10``), with
    ``mesh.rotation`` unset and with ``fesom2``: the depths agree to 1e-6 m at every record
    (the kernel reads the geographic position, un-rotated from the mesh frame).

    Mutant: ``lon_geo``, ``lat_geo`` taken from the rotated frame (``ColumnStep._geo_position``
    without ``unrotate_lonlat``) -> red (the switches move by hours, the depths by tens of
    metres)."""
    center = (5.0, 60.0)
    case = _case(tmp_path, n_time=49, center=center, t0="2009-09-01 00:00:00")
    depths = np.linspace(5.0, 280.0, 16)
    seeds = [(5.0 + dx, 60.0 + dy, float(depths[4 * i + j]))
             for i, dx in enumerate(_GRID_LON) for j, dy in enumerate(_GRID_LAT)]
    modules = {"dvm": {**SOLAR, "dt_switch": 60.0}}
    plain = _config(tmp_path / "plain", case, dt=600.0, n_steps=288, start=0, modules=modules,
                    seeds=seeds)
    rotated = _edit(_config(tmp_path / "rotated", case, dt=600.0, n_steps=288, start=0,
                            modules=modules, seeds=seeds),
                    lambda doc: doc["mesh"].update(rotation="fesom2"))
    _run(plain)
    _run(rotated)
    zp, zr = _depths(tmp_path / "plain" / "out.nc"), _depths(tmp_path / "rotated" / "out.nc")
    assert zp.shape == (16, 288)
    assert _attrs(tmp_path / "rotated" / "out.nc")["dvm_n_sub"] == 10
    assert list(_attrs(tmp_path / "rotated" / "out.nc")["rotation_angles"]) == [50.0, 15.0, -90.0]
    assert (zp.max(axis=1) - zp.min(axis=1) > 20.0).all(), zp.max(axis=1) - zp.min(axis=1)
    np.testing.assert_allclose(zr, zp, rtol=0.0, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. threads and realizations
# ---------------------------------------------------------------------------

KICK = {"enabled": True, "az_enabled": True, "az_const": 1.0e-4, "seed": 7}


@needs_jit
def test_one_thread_equals_four(tmp_path):
    """64 particles across the column with the ``A_z`` kick: the run on one Numba thread
    equals the run on ``min(4, NUMBA_NUM_THREADS)`` threads byte for byte (trajectory store
    and restart): the band velocity reads no other particle and keeps no state.

    An invariance pin: no mutant of a configured run's code makes the column driver depend
    on the thread count without editing the generated source."""
    import numba
    case = _case(tmp_path)
    depths = np.linspace(1.0, 290.0, 64)
    before = numba.get_num_threads()
    out = {}
    try:
        for name, threads in (("t4", 4), ("t1", 1)):
            numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
            out[name] = cr.run(_config(tmp_path / name, case, depths, diffusion=KICK,
                                       n_steps=60))
    finally:
        numba.set_num_threads(before)
    rh.assert_stores_bitwise(out["t1"]["traj"], out["t4"]["traj"],
                             skip_attrs=("kelp_run_record",), label="threads.trajectory")
    cr.assert_same(cr.restart_arrays(out["t1"]["restart"]),
                   cr.restart_arrays(out["t4"]["restart"]), "threads.restart")


def test_realizations(tmp_path):
    """``time.num_runs: 2`` (``run_interval: 0``): without the kick the two realizations
    write equal depths (the module draws nothing); with ``az_const = 1e-4`` the depths
    differ, the ``dvm_*`` attributes are equal, and both stores use the drivers of the one
    ``kelp_generated/`` beside them.

    Mutant: the realization not passed to the kick (``ColumnStep.step`` calls the driver
    with ``real_id=0``) -> red (the kicked realizations write equal depths)."""
    case = _case(tmp_path)
    got = {}
    for name, diffusion in (("plain", NO_KICK), ("kick", KICK)):
        cfg = _config(tmp_path / name, case, diffusion=diffusion, n_steps=60,
                      time_={"num_runs": 2, "run_interval": 0})
        _run(cfg)
        run = tmp_path / name
        stores = [run / f"out_r{r}.nc" for r in (0, 1)]
        assert all(p.is_file() for p in stores), sorted(p.name for p in run.iterdir())
        got[name] = [_depths(p) for p in stores]
        attrs = [_module_attrs(_attrs(p)) for p in stores]
        assert attrs[0] == attrs[1] and attrs[0]["dvm_rule"] == "solar_switch", attrs
        files = _driver_files(tmp_path / name)
        assert files and {p.parent for p in files} == {(run / "kelp_generated").resolve()}, \
            files
    np.testing.assert_array_equal(got["plain"][0], got["plain"][1])
    assert (got["kick"][0] != got["kick"][1]).any()
    assert (np.abs(got["kick"][0] - got["plain"][0]).max() > 1e-3)


# ---------------------------------------------------------------------------
# 5. calendars, data.time_stamp and on_exhausted: cycle
# ---------------------------------------------------------------------------

def _n_utc(hour: int, minute: int = 0) -> float:
    """The days since 2000-01-01 12:00 UT of 2009-05-01 ``hour:minute`` UT."""
    instant = _dt.datetime(2009, 5, 1, hour, minute)
    return (instant - _dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400.0


def _probe(c: float, n0: float, n_sub: int) -> dict:
    return {"solar_probe": {"read": "n", "c": c, "n0": n0, "n_sub": n_sub}}


def _replay(z0, t0: float, *, dt: float, n_steps: int, n_sub: int, c: float, n0: float,
            calendar: str = "proleptic_gregorian") -> np.ndarray:
    """The probe's depths: ``z <- z + (c·(n_k − n0))·dt_sub`` with ``n_k`` the solar time
    argument of the run clock ``t0 + g·dt + k·dt_sub`` (never wrapped)."""
    dt_sub = dt / n_sub
    z = np.array(z0, dtype=np.float64)
    out = []
    for g in range(n_steps):
        t_n = t0 + g * dt
        n_k = days_since_j2000(t_n + (np.arange(n_sub, dtype=np.float64) * dt_sub) * 1.0,
                               UNITS, calendar)
        for k in range(n_sub):
            z = z + (c * (n_k[k] - n0)) * dt_sub
        out.append(z.copy())
    return np.stack(out, axis=1)


def _strip_averaging(doc, **data):
    doc["data"].pop("time_averaging", None)
    doc["data"].update(data)


@pytest.mark.parametrize("calendar,mapping", [("standard", "exact"), ("noleap", "labels"),
                                              ("360_day", "day_of_year")])
def test_calendars(sandbox, tmp_path, calendar, mapping):
    """The column file on a ``calendar`` axis ``seconds since 2009-05-01``: a ``dvm`` run
    writes ``dvm_calendar_mapping = mapping``; the probe of the solar time argument
    (``N_sub = 3``, from the record at 03:00) writes, bit for bit, the depths of the replay
    with the solar time of each sub-step on that calendar.

    Mutant: the calendar of the time axis replaced by ``proleptic_gregorian`` in the column
    step's epoch -> red on ``360_day`` (2009-05-01 is day 121, mapped to 3 May)."""
    case = _case(tmp_path, calendar=calendar)
    _run(_config(tmp_path / "dvm", case, n_steps=2))
    assert _attrs(tmp_path / "dvm" / "out.nc")["dvm_calendar_mapping"] == mapping
    c, t0 = 1e-3, 3 * 3600.0
    n0 = float(days_since_j2000(t0, UNITS, calendar))
    _run(_config(tmp_path / "probe", case, (10.0, 30.0), dt=3600.0, n_steps=4,
                 modules=_probe(c, n0, 3)))
    want = _replay([10.0, 30.0], t0, dt=3600.0, n_steps=4, n_sub=3, c=c, n0=n0,
                   calendar=calendar)
    np.testing.assert_array_equal(_depths(tmp_path / "probe" / "out.nc"), want)


def test_time_stamp_start(sandbox, tmp_path):
    """Hourly means stamped at the window start (``data.time_stamp: start``, ``time_window:
    1 h``, no ``time_averaging``): record 0 sits at 00:30, the run clock and the output time
    axis count from there, and the probe's solar time at step 0 is that of 00:30 (bit for
    bit the replay of the instants 00:30 + g·dt); a ``dvm`` run from the record at 03:30
    still starts to sink at the sunrise, 03:45:40 UT, within one ``dt_sub``.

    Mutant: the column step's epoch taken from the raw stamps (00:00, the window starts)
    while the run clock counts from 00:30 -> red (the probe's ``n`` half an hour early, the
    sunrise half an hour late)."""
    case = _case(tmp_path)
    c = 1e-3
    n0 = _n_utc(0, 30)
    assert float(days_since_j2000(1800.0, UNITS, "proleptic_gregorian")) == n0
    probe = _edit(_config(tmp_path / "probe", case, (10.0, 30.0), dt=3600.0, n_steps=4,
                          start=0, modules=_probe(c, n0, 3)),
                  lambda doc: _strip_averaging(doc, time_stamp="start", time_window="1 h"))
    _run(probe)
    from tests._resume_helpers import read_store
    _g, variables = read_store(tmp_path / "probe" / "out.nc")
    assert variables["time"][0]["units"] == "seconds since 2009-05-01 00:30:00"
    z = _depths(tmp_path / "probe" / "out.nc")
    np.testing.assert_array_equal(z, _replay([10.0, 30.0], 1800.0, dt=3600.0, n_steps=4,
                                             n_sub=3, c=c, n0=n0))
    # the first sub-step reads n of 00:30 exactly: n_0 − n0 = 0
    first = _replay([10.0, 30.0], 1800.0, dt=3600.0, n_steps=1, n_sub=1, c=c, n0=n0)
    np.testing.assert_array_equal(first[:, 0], [10.0, 30.0])

    dvm = _edit(_config(tmp_path / "dvm", case, (15.0,), n_steps=60, start=3),
                lambda doc: _strip_averaging(doc, time_stamp="start", time_window="1 h"))
    _run(dvm)
    zd = _depths(tmp_path / "dvm" / "out.nc")[0]
    t_end = 3 * 3600.0 + 1800.0 + DT * np.arange(1, 61)
    start = _first_move(zd, t_end, 15.0, 0.01, after=3 * 3600.0 + 1800.0)
    assert SUNRISE <= start <= SUNRISE + DT, (start, SUNRISE)


def test_on_exhausted_cycle(sandbox, tmp_path):
    """A 6-record file (hourly from 2009-05-01 00:00) run for 24 h with ``time.on_exhausted:
    cycle``: the probe's solar time keeps increasing past every seam (bit for bit the replay
    with the unwrapped run clock), and a ``dvm`` particle resting in the day band starts to
    rise at the sunset, 19:30:08 UT, within one ``dt_sub`` (``dt = 600`` s, ``dt_switch:
    60``).

    Mutant: ``n_j2000`` from the wrapped record time (the run clock modulo the 6 h period)
    -> red (the probe's depths, and the particle switches at every seam)."""
    case = _case(tmp_path, n_time=6)
    c, n0 = 1e-4, _n_utc(0)
    _run(_config(tmp_path / "probe", case, (100.0, 150.0), dt=3600.0, n_steps=24, start=0,
                 modules=_probe(c, n0, 1), time_={"on_exhausted": "cycle"}))
    z = _depths(tmp_path / "probe" / "out.nc")
    want = _replay([100.0, 150.0], 0.0, dt=3600.0, n_steps=24, n_sub=1, c=c, n0=n0)
    np.testing.assert_array_equal(z, want)
    assert (np.diff(z, axis=1) > 0.0).all()

    dt = 600.0
    _run(_config(tmp_path / "dvm", case, (125.0,), dt=dt, n_steps=144, start=0,
                 modules={"dvm": {**SOLAR, "dt_switch": 60.0}},
                 time_={"on_exhausted": "cycle"}))
    assert _attrs(tmp_path / "dvm" / "out.nc")["dvm_n_sub"] == 10
    zd = _depths(tmp_path / "dvm" / "out.nc")[0]
    t_end = dt * np.arange(1, 145)
    # in the day band by noon, at its top edge
    noon = int(12 * 3600 / dt) - 1
    assert zd[noon] == 100.0 and (zd[noon:int(19 * 3600 / dt)] == 100.0).all(), zd
    start = _first_move(zd, t_end, 100.0, 0.01, after=12 * 3600.0)
    assert SUNSET <= start <= SUNSET + 60.0, (start, SUNSET)


# ---------------------------------------------------------------------------
# 6. the generated drivers of runs that read no solar input
# ---------------------------------------------------------------------------

#: sha256 of the column and init drivers of the test sinker (``tests/_module_column.py``,
#: default settings), rendered before the solar inputs existed
SINKER_SHA256 = ("a6caa4db336b1455ed486913435d960b949ce0ba273491331364be312bdbd969",
                 "e7e09bed1d8c5ea93be7d77280759509c72e9ae5899ca653dd3e93eebe1bf005")
REENTRAIN = {"w_sink": {"source": "lognormal", "median": 1e-3, "sigma_ln": 0.5},
             "surface_outcome": "to_surfaced", "bed_outcome": "to_settled",
             "reentrain": {"tau": 3600.0, "depth": [2.0, 3.2]}}


def _expected_drivers(module, hooks):
    """``{file name: text sha256}`` of the drivers of ``module`` for ``hooks``, rendered in
    memory as the preflight renders them."""
    from kelp.backends.numba.driver_gen import FILE_PREFIX, bind_kernel
    from kelp.engine.preflight import _render
    kinds = {"vertical_velocity": "column", "init_particles": "init", "post_step": "post"}
    out = {}
    for hook in hooks:
        kernels = tuple(bind_kernel(k, module.module_id) for k in module.kernels()
                        if k.hook == hook)
        source, fp, _layout, _ = _render(kernels, hook, kinds[hook])
        out[f"{FILE_PREFIX}{fp}.py"] = hashlib.sha256(source.encode("utf-8")).hexdigest()
    return out


def _folder(run: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in _driver_files(run / "kelp_generated")}


def test_generated_folder_without_new_inputs(sandbox, tmp_path):
    """A buoyancy run with ``reentrain`` and a run of the test sinker hold in
    ``kelp_generated/`` exactly the drivers they had before the solar inputs existed (the
    texts' sha256 pinned there, the file names the fingerprints of those texts), no other
    file; a ``fixed_band`` run's column driver takes neither ``n_j`` nor a geographic
    position array, a ``solar_switch`` run's takes both.

    Mutant: ``n_j`` rendered for every column term -> red (other texts, other file names,
    and ``n_j`` in the ``fixed_band`` driver)."""
    from kelp.modules.buoyancy import Buoyancy
    from tests._module_column import Sinker
    from tests.test_column_solar_inputs import TEXT_SHA256
    case = _case(tmp_path)

    _run(_config(tmp_path / "buoy", case, (10.0, 30.0), n_steps=4,
                 modules={"buoyancy": REENTRAIN}))
    want = _expected_drivers(Buoyancy.parse_config(copy.deepcopy(REENTRAIN)),
                             ("vertical_velocity", "init_particles", "post_step"))
    assert _folder(tmp_path / "buoy") == want
    assert sorted(want.values()) == sorted(TEXT_SHA256[k] for k in (
        "buoyancy column", "buoyancy reentrain init", "buoyancy reentrain post"))

    _run(_config(tmp_path / "sink", case, (10.0, 30.0), n_steps=4, modules={"sinker": {}}))
    want = _expected_drivers(Sinker.parse_config({}), ("vertical_velocity", "init_particles"))
    assert _folder(tmp_path / "sink") == want
    assert tuple(want.values()) == SINKER_SHA256

    from kelp.backends.numba.driver_gen import bind_kernel
    from kelp.engine.preflight import _render
    from kelp.modules.dvm import DielMigration
    for rule, settings, reads in (("fixed_band", FIXED, False), ("solar_switch", SOLAR, True)):
        _run(_config(tmp_path / rule, case, (10.0, 30.0), n_steps=2,
                     modules={"dvm": settings}))
        module = DielMigration.parse_config(copy.deepcopy(settings))
        assert _folder(tmp_path / rule) == _expected_drivers(module, ("vertical_velocity",))
        text = _driver_files(tmp_path / rule / "kelp_generated")[0].read_text(encoding="utf-8")
        signature = text.split("def drive(", 1)[1].split(")", 1)[0].split(", ")
        assert ("n_j" in signature) is reads and ("n_j[k]" in text) is reads, (rule, signature)
        kernels = tuple(bind_kernel(k, module.module_id) for k in module.kernels())
        layout = _render(kernels, "vertical_velocity", "column")[2]
        assert tuple(layout.particle) == (("lon_geo", "lat_geo") if reads else ()), layout


# ---------------------------------------------------------------------------
# 7. kelp info and the refusals from the configured entries
# ---------------------------------------------------------------------------

def _untouched(run: Path) -> None:
    assert sorted(p.name for p in run.iterdir()) == ["config.yaml", "seeds.dat"]


def test_info_and_refusals_from_the_entry(tmp_path, capsys):
    """``kelp info`` of a configured run of each rule exits 0 with the module block, the
    ``Column step:`` line, the ``Solar time:`` line (the two solar rules only) and the
    ``Attributes:`` line; a backward config and a 2-D config are refused by ``load_config``,
    ``kelp info`` and ``kelp run`` (``ValueError``); a ``solar_switch`` run on a ``julian``
    axis is refused by ``kelp info`` (exit 1, ``error: modules.dvm:`` on stderr) and by
    ``run_tracking``; nothing is written into a refused run's folder.

    Mutants: ``BackwardPolicy.ALLOW`` -> red (the backward config loads); the row
    ``dvm_2d`` dropped -> red (the 2-D config loads)."""
    from kelp.cli.main import main
    case = _case(tmp_path)
    for rule, settings in (("solar_switch", SOLAR), ("isolume", ISOLUME), ("fixed_band", FIXED)):
        rc, out, err = _info(_config(tmp_path / rule, case, modules={"dvm": settings}), capsys)
        assert rc == 0, err
        lines = out.splitlines()
        for line in ("    dvm 1 (id 33)", "      properties:    none",
                     "      writes:        velocity.vertical", "      backward:      refuse",
                     "      capability:    allowed (row default)",
                     "  Column step:       N_sub 1, dt_sub 60 s, 1 vertical velocity term"):
            assert line in lines, (rule, line, out)
        solar = "  Solar time:        calendar proleptic_gregorian, mapping exact"
        assert (solar in lines) is (rule != "fixed_band"), (rule, out)
        attr_line = next(line for line in lines if line.startswith("  Attributes:"))
        assert f"dvm_rule = '{rule}'" in attr_line and "dvm_n_sub = 1" in attr_line, attr_line
        _untouched(tmp_path / rule)

    refusals = (
        ("backward", {"time_dir": -1.0},
         "modules.dvm: backward tracking refused by the module (backward policy refuse)"),
        ("two_d", {"Fdrift2D": True, "Fdrift3D": False},
         "row 'dvm_2d': diel migration needs a 3-D run (mode.Fdrift3D: true)"),
    )
    from tests._info_refusal import info_error
    for name, mode, want in refusals:
        cfg = _config(tmp_path / name, case, mode=mode)
        with pytest.raises(ValueError) as exc:
            load_config(str(cfg))
        with refusal() as run:
            main(["run", str(cfg)])
        for error in (exc, run):
            assert str(error.value).endswith(want), (name, str(error.value))
        assert info_error(cfg).endswith(want), name
        _untouched(tmp_path / name)

    julian = _case(tmp_path, "julian", calendar="julian")
    cfg = _config(tmp_path / "julian_run", julian)
    want = ("modules.dvm: rule solar_switch: time axis calendar 'julian' has no mapping to the "
            "solar time; valid: a time axis in standard, gregorian, proleptic_gregorian, "
            "noleap, 365_day, 360_day, all_leap, 366_day, or rule: fixed_band")
    rc, out, err = _info(cfg, capsys)
    assert rc == 1 and err.strip() == f"error: {want}", (out, err)
    with pytest.raises(ValueError) as exc:
        _run(cfg)
    assert str(exc.value) == want
    _untouched(tmp_path / "julian_run")
