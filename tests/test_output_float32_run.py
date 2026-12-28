"""The key ``numerics.output_float32``: the config check, ``run_tracking``
(every realization, thinned statistics selections, resumed jobs), the run
record and the statistics compatibility record, ``kelp info`` and the chain
driver of the campaign templates.

Every case runs on the synthetic 2-D FESOM2 case of
``tests/_stats_synth.py`` in ``tmp_path``.  Each test names the mutant (or
the old-source failure) it is red on.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import io
import json
import re
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import yaml

from tests._info_refusal import refusal
from tests import _resume_helpers as rh
from tests import _stats_synth as synth
from tests._bitwise import assert_bitwise

RECORD_FLOATS = ("lon", "lat", "z", "vel_u", "vel_v")
SAME = ("time", "status", "trajectory", "release_lon", "release_lat",
        "release_z", "release_time", "failure_reason")
GRID = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}
INFO_LINE = ("  Trajectory output: float32 (lon, lat, z, velocities, sampled "
             "fields; time, release and restart in float64)")


def _run(cfg, **kw):
    from kelp.tracking import run_tracking
    return run_tracking(copy.deepcopy(cfg), **kw)


def _with(cfg, section, **kw):
    out = copy.deepcopy(cfg)
    setattr(out, section, dataclasses.replace(getattr(out, section), **kw))
    return out


def _read(path):
    """(global attributes, {name: raw array})."""
    g, v = rh.read_store(path)
    return g, {k: x[1] for k, x in v.items()}


def _hashes(paths):
    out = {}
    for p in map(Path, paths):
        files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
        for f in files:
            out[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def _assert_is_cast(f32, f64, name):
    """``f32`` equals ``f64.astype(float32)`` bit for bit (NaN masks equal)."""
    assert f32.dtype == np.float32, f"{name}: {f32.dtype}"
    assert f64.dtype == np.float64, f"{name}: {f64.dtype}"
    want = f64.astype(np.float32)
    assert np.array_equal(np.isnan(f32), np.isnan(want)), name
    ok = ~np.isnan(want)
    assert np.array_equal(f32[ok].view(np.uint32), want[ok].view(np.uint32)), name


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

def test_config_key(tmp_path):
    """Default ``False``; ``true`` accepted (also from YAML, ``yes`` too);
    a string or an int refused with the key named.  Red on the old source:
    ``TypeError`` (no field)."""
    from kelp.core.config import NumericsConfig, load_config
    assert NumericsConfig().output_float32 is False
    assert NumericsConfig(output_float32=True).output_float32 is True
    for bad in ("yes", 1, 0, "true", None):
        with pytest.raises(ValueError,
                           match="numerics.output_float32 must be true or false"):
            NumericsConfig(output_float32=bad)
    y = synth.case_2d_yaml(tmp_path, n_steps=2)
    doc = yaml.safe_load(y.read_text())
    doc["numerics"]["output_float32"] = True
    y.write_text(yaml.safe_dump(doc, sort_keys=False))
    assert load_config(str(y)).numerics.output_float32 is True
    y.write_text(y.read_text().replace("output_float32: true", "output_float32: yes"))
    assert load_config(str(y)).numerics.output_float32 is True


# ---------------------------------------------------------------------------
# run_tracking
# ---------------------------------------------------------------------------

def _case(tmp_path, ext, **kw):
    """Diffusion with a fixed seed, ``output_freq: 2``, two sampled
    scalars, two pulses (dormant NaN rows of the second pulse)."""
    from kelp.core.config import DiffusionConfig
    diff = DiffusionConfig(enabled=True, kh_zonal=30.0, kh_meridional=30.0, seed=3)
    return synth.case_2d_config(tmp_path, ext=ext, n_steps=8, scalars=True,
                                sample_vars=["thetao", "so"], diffusion=diff,
                                output_freq=2, n_pulses=2, pulse_interval=7200.0,
                                **kw)


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_run_float32_equals_cast(tmp_path, ext):
    """One configuration run with and without the key: the float32 store's
    lon/lat/z/vel_*/sampled values equal the float64 run's
    ``.astype(float32)`` bit for bit; time, status, trajectory, release_*,
    failure_reason bit for bit equal; the global attributes equal except
    ``output_float32 = 1``.  Mutant: ``run_tracking`` not passing
    ``float32=`` -> red (float64 store)."""
    cfg64 = _case(tmp_path, ext)
    cfg32 = _with(cfg64, "numerics", output_float32=True)
    cfg32 = _with(cfg32, "data", output_path=str(tmp_path / f"out32{ext}"))
    _run(cfg64)
    _run(cfg32)
    g64, v64 = _read(cfg64.data.output_path)
    g32, v32 = _read(cfg32.data.output_path)
    flag = g32.pop("output_float32")
    assert flag in (1, ("scalar", "int32", np.int32(1).tobytes().hex())), flag
    assert "output_float32" not in g64
    assert g32 == g64
    assert sorted(v32) == sorted(v64)
    for name in RECORD_FLOATS + ("thetao", "so"):
        _assert_is_cast(v32[name], v64[name], name)
    assert np.isnan(v64["lon"]).any()            # dormant rows exist
    for name in SAME:
        if name in v64:
            assert_bitwise(v32[name], v64[name], name)


def test_multi_realization_float32(tmp_path):
    """``time.num_runs: 2``: both ``_rN`` stores are float32.  Mutant:
    ``run_tracking`` not passing ``float32=`` -> red."""
    cfg = synth.case_2d_config(tmp_path, ext=".zarr", n_steps=3, num_runs=2,
                               run_interval=2, output_float32=True)
    _run(cfg)
    out = Path(cfg.data.output_path)
    paths = [out.with_name(f"{out.stem}_r{i}.zarr") for i in range(2)]
    for p in paths:
        g, v = _read(p)
        assert int(g["output_float32"]) == 1, p
        for name in RECORD_FLOATS:
            assert v[name].dtype == np.float32, (p, name)
        assert v["time"].dtype == np.float64


def _stats_path(cfg):
    out = Path(cfg.data.output_path)
    return out.with_name(f"{out.stem}_stats.zarr")


def test_thinned_selection_float32(tmp_path):
    """``statistics.trajectories: every_nth: 2`` with the key: the thinned
    store is float32; the statistics store's compatibility record (the
    ``compat`` root attribute) equals the one of the run without the key.
    Mutant: ``output_float32`` missing from ``_COMPAT_SKIP`` -> red."""
    import zarr
    stats = {"grids": GRID, "trajectories": {"every_nth": 2},
             "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
    cfg64 = synth.case_2d_config(tmp_path, ext=".zarr", n_steps=4, statistics=stats)
    cfg32 = _with(cfg64, "numerics", output_float32=True)
    cfg32 = _with(cfg32, "data", output_path=str(tmp_path / "out32.zarr"))
    _run(cfg64)
    _run(cfg32)
    g32, v32 = _read(cfg32.data.output_path)
    g64, v64 = _read(cfg64.data.output_path)
    assert v32["lon"].shape[0] == 3
    for name in RECORD_FLOATS:
        _assert_is_cast(v32[name], v64[name], name)
    c64 = zarr.open_group(str(_stats_path(cfg64)), mode="r").attrs["compat"]
    c32 = zarr.open_group(str(_stats_path(cfg32)), mode="r").attrs["compat"]
    assert json.dumps(c32, sort_keys=True) == json.dumps(c64, sort_keys=True)


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_statistics_store_unchanged_by_key(tmp_path, ext):
    """The statistics store of a run with the key holds what the run
    without it holds (``rh.assert_content_equal``: every array of every
    generation, the end record, the fixed-point sums and the float64
    per-particle ``path_m`` included); the statistics read the float64 state,
    never the written records.  Mutant: the statistics fed the stored
    precision (``stats.update`` in ``run_single_realization`` given
    ``lon`` / ``lat`` rounded through float32 when the key is set) -> red
    (``path_m`` differs)."""
    stats = {"grids": GRID, "end_record": True,
             "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"},
                       {"name": "s", "type": "sums", "by": ["cell"], "grid": "g",
                        "quantities": ["u", "v"]},
                       {"name": "path", "type": "along_path", "path_length": True}]}
    from kelp.core.config import DiffusionConfig
    diff = DiffusionConfig(enabled=True, kh_zonal=10.0, kh_meridional=10.0, seed=3)
    cfg64 = synth.case_2d_config(tmp_path, ext=ext, n_steps=6, statistics=stats,
                                 integrator="rk2", temporal_interp=True,
                                 diffusion=diff, output_flush_every=2)
    cfg32 = _with(cfg64, "numerics", output_float32=True)
    cfg32 = _with(cfg32, "data", output_path=str(tmp_path / f"out32{ext}"))
    _run(cfg64)
    _run(cfg32)
    _, v32 = _read(cfg32.data.output_path)
    assert v32["lon"].dtype == np.float32
    rh.assert_content_equal(_stats_path(cfg32), _stats_path(cfg64),
                            label="statistics-float32")


# ---------------------------------------------------------------------------
# resume
# ---------------------------------------------------------------------------

def _yaml32(tmp_path, *, key=True, ext=".zarr", **kw):
    if key:
        kw["output_float32"] = True
    return synth.case_2d_yaml(tmp_path, ext=ext, n_steps=8, integrator="rk2",
                              temporal_interp=True, **kw)


@pytest.mark.parametrize("ext,flush_every",
                         [(".zarr", 0), (".nc", 0), (".nc", 2)])
def test_resume_float32_equals_uncut(tmp_path, ext, flush_every):
    """``kelp run --resume --max-wall`` cut after steps 2 and 5 and resumed,
    on Zarr and on NetCDF (streaming and buffered): the float32 store
    equals the uncut float32 run's bit for bit; the standalone restart's
    ``restart_lon`` is float64 and equals the uncut run's.  Mutant:
    ``run_tracking`` not passing ``float32=`` -> red (float64 store);
    mutant: the reopened writer built with ``float32=False`` -> red on
    every backend (the resumed job is refused: ``lon is stored as
    float32``)."""
    kw = {"output_flush_every": flush_every} if flush_every else {}
    cfg = _yaml32(tmp_path, ext=ext, **kw)
    store = tmp_path / f"out{ext}"
    rh.uncut(cfg)
    ref = tmp_path / "ref"
    rh.move_outputs(tmp_path, ref, [store, tmp_path / "out_restart.nc"])
    assert rh.jobs(cfg, (2, 5)) == [75, 75, 0]
    rh.assert_stores_bitwise(store, ref / store.name, label="traj")
    _, v = _read(store)
    assert v["lon"].dtype == np.float32
    rh.assert_stores_bitwise(tmp_path / "out_restart.nc", ref / "out_restart.nc",
                             label="restart")
    _, r = _read(tmp_path / "out_restart.nc")
    assert r["restart_lon"].dtype == np.float64


@pytest.mark.parametrize("cut_with_key", [True, False])
def test_resume_flipped_key_refused(tmp_path, cut_with_key):
    """A cut run resumed with the key flipped is refused naming
    ``outputs.trajectory_dtype``; the store and the restart keep every
    byte.  Mutant: ``outputs_section`` without the entry -> red (the
    writer's backstop refuses with another message, or the float64 run
    continues the store)."""
    import kelp.resume
    from kelp.cli.main import main
    cfg = _yaml32(tmp_path, key=cut_with_key)
    orig = kelp.resume.WallBudget.should_stop
    kelp.resume.WallBudget.should_stop = lambda self, g: int(g) == 2
    try:
        assert main(["run", str(cfg), "--resume", "--max-wall", "600m"]) == 75
    finally:
        kelp.resume.WallBudget.should_stop = orig
    doc = yaml.safe_load(cfg.read_text())
    if cut_with_key:
        doc["numerics"].pop("output_float32")
    else:
        doc["numerics"]["output_float32"] = True
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    paths = [tmp_path / "out.zarr", tmp_path / "out_restart.nc"]
    before = _hashes(paths)
    with refusal(ValueError, match=r"outputs\.trajectory_dtype"):
        main(["run", str(cfg), "--resume"])
    assert _hashes(paths) == before


def test_stop_every_float32_legs_and_shards(tmp_path):
    """``kelp run --resume --stop-every 4`` legs of a float32 run (with a
    statistics section) equal the uncut float32 run bit for bit; two shards
    run in such legs merge with ``utils/concat_trajectories.py`` to the
    uncut float32 store; ``kelp info --resume`` of a cut leg is resumable
    with the key and names ``outputs.trajectory_dtype`` once the key is
    removed.  Mutant: the reopened writer built with ``float32=False`` ->
    red (leg 2 is refused: ``lon is stored as float32``); mutant:
    ``trajectory_dtype`` missing from ``outputs_section`` -> red (the
    ``kelp info`` state does not name the key)."""
    import sys
    utils_dir = str(Path(__file__).resolve().parents[1] / "utils")
    if utils_dir not in sys.path:
        sys.path.insert(0, utils_dir)
    import concat_trajectories
    import split_seeds
    from kelp.cli.main import main
    from kelp.core.config import DiffusionConfig
    from kelp.resume import EXIT_BUDGET

    n_steps = 11
    diff = DiffusionConfig(enabled=True, kh_zonal=25.0, kh_meridional=25.0, seed=7)
    stats = {"grids": GRID, "end_record": True,
             "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
    ref_dir = tmp_path / "ref"
    ref_cfg = synth.case_2d_yaml(ref_dir, ext=".zarr", n_particles=8, n_steps=n_steps,
                                 integrator="rk2", temporal_interp=True, diffusion=diff,
                                 statistics=stats, output_float32=True)
    rh.uncut(ref_cfg)
    base = yaml.safe_load(ref_cfg.read_text())

    def legs(cfg_yaml, info_check=False):
        rcs = []
        for _ in range(5):
            rcs.append(main(["run", str(cfg_yaml), "--resume", "--stop-every", "4"]))
            if rcs[-1] != EXIT_BUDGET:
                break
            if info_check and len(rcs) == 1:
                ok = [ln for ln in _info_args(cfg_yaml, "--resume") if "state:" in ln]
                assert len(ok) == 1 and ok[0].split("state:")[1].strip() == "resumable", ok
                doc = yaml.safe_load(cfg_yaml.read_text())
                doc["numerics"].pop("output_float32")
                flipped = cfg_yaml.with_name("flipped.yaml")
                flipped.write_text(yaml.safe_dump(doc, sort_keys=False))
                bad = [ln for ln in _info_args(flipped, "--resume") if "state:" in ln]
                assert len(bad) == 1 and "not resumable" in bad[0], bad
                assert "outputs.trajectory_dtype" in bad[0], bad
        return rcs

    single = tmp_path / "single"
    single.mkdir()
    doc = copy.deepcopy(base)
    doc["data"]["output_path"] = str(single / "out.zarr")
    y = single / "config.yaml"
    y.write_text(yaml.safe_dump(doc, sort_keys=False))
    assert legs(y, info_check=True) == [EXIT_BUDGET, EXIT_BUDGET, 0]
    rh.assert_runs_equal(single, ref_dir, label="float32-stop-every")
    _, v = _read(single / "out.zarr")
    assert v["lon"].dtype == np.float32 and v["time"].dtype == np.float64

    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    split_seeds.main([str(ref_dir / "seeds.dat"), "--shards", "2",
                      "--outdir", str(shards_dir)])
    parts = []
    for i, sfile in enumerate(sorted(shards_dir.glob("seeds_shard*.dat"))):
        sdir = tmp_path / f"shard_{i}"
        sdir.mkdir()
        doc = copy.deepcopy(base)
        doc["data"]["inicloud"] = str(sfile)
        doc["data"]["output_path"] = str(sdir / f"out_s{i}.zarr")
        sy = sdir / "config.yaml"
        sy.write_text(yaml.safe_dump(doc, sort_keys=False))
        assert legs(sy) == [EXIT_BUDGET, EXIT_BUDGET, 0]
        parts.append(sdir / f"out_s{i}.zarr")
    merged = tmp_path / "merged.zarr"
    concat_trajectories.main([str(merged), *map(str, parts)])
    rh.assert_stores_bitwise(merged, ref_dir / "out.zarr",
                             skip_attrs=("kelp_run_record", "sharded_from"),
                             label="float32-shards")
    g, v = _read(merged)
    assert v["lon"].dtype == np.float32 and int(g["output_float32"]) == 1


def _healpix_3d_backward_yaml(tmp_path, ext, flush_every, *, key=True):
    """A synthetic 3-D HEALPix run (u, w and a mid-layer theta), backward
    from the last of three daily records, 3-hour RK2 steps, theta sampled."""
    pytest.importorskip("healpy")
    from tests.test_healpix_3d import _store_3d
    from tests.test_healpix_reader import LEVELS_M

    tmp_path.mkdir(parents=True, exist_ok=True)
    store = tmp_path / "hp3d.nc"
    if not store.exists():
        _store_3d(tmp_path, name="hp3d.nc", u_value=0.35, w_value=2e-4,
                  with_theta=True)
    seeds = tmp_path / "seeds.dat"
    seeds.write_text("10.0 10.0 5.0\n20.0 -15.0 5.0\n45.0 20.0 5.0\n"
                     "10.0 10.0 20.0\n20.0 -15.0 20.0\n45.0 20.0 20.0\n")
    numerics = {"dt": 10800.0, "integrator": "rk2", "temporal_interp": True,
                "uv_interp": "barycentric"}
    if flush_every:
        numerics["output_flush_every"] = flush_every
    if key:
        numerics["output_float32"] = True
    doc = {
        "mode": {"Fdrift2D": False, "Fdrift3D": True, "time_dir": -1.0,
                 "sample_vars": ["avg_thetao"]},
        "numerics": numerics,
        "mesh": {"type": "healpix", "meshpath": str(store), "levels": list(LEVELS_M)},
        "data": {"ncinput": str(store), "inicloud": str(seeds),
                 "output_path": str(tmp_path / f"out{ext}"),
                 "time_averaging": "instant"},
        "time": {"start_time_idx": 2, "n_steps": 14, "on_exhausted": "stop"},
    }
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    return cfg


@pytest.mark.parametrize("ext,flush_every",
                         [(".zarr", 0), (".nc", 0), (".nc", 2)])
def test_stop_every_3d_backward_sampled(tmp_path, ext, flush_every):
    """A 3-D backward run with a sampled field, cut by ``kelp run --resume
    --stop-every 5`` into three legs on Zarr and NetCDF (streaming and
    buffered): the float32 store equals the uncut float32 run bit for bit,
    and the uncut float32 store is the cast of the float64 run's (``z``,
    ``vel_w`` and ``avg_thetao`` included); the restart stays float64.
    Mutants: ``vel_w`` created as ``"f8"`` (NetCDF ``_create_vel_var`` /
    Zarr ``_ensure_w_var``) -> red (``vel_w`` dtype float64); the sampled
    fields created as ``"f8"`` (``_ensure_sampled_vars``) -> red
    (``avg_thetao`` dtype float64); the reopened writer built with
    ``float32=False`` -> red (leg 2 refused: ``lon is stored as
    float32``)."""
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET

    store = f"out{ext}"
    f64 = _healpix_3d_backward_yaml(tmp_path / "f64", ext, flush_every, key=False)
    rh.uncut(f64)
    run = tmp_path / "run"
    cut = _healpix_3d_backward_yaml(run, ext, flush_every)
    rh.uncut(cut)
    rh.move_outputs(run, run / "ref", [run / store, run / "out_restart.nc"])
    _, v64 = _read(tmp_path / "f64" / store)
    _, vref = _read(run / "ref" / store)
    for name in ("lon", "lat", "z", "vel_u", "vel_v", "vel_w", "avg_thetao"):
        _assert_is_cast(vref[name], v64[name], name)
    assert sorted(vref) == sorted(v64)
    for name in SAME:
        if name in v64:
            assert_bitwise(vref[name], v64[name], name)
    assert np.isfinite(vref["vel_w"]).any() and np.isfinite(vref["avg_thetao"]).any()
    # backward: the record clock runs down
    assert (np.diff(vref["time"]) < 0).all()

    rcs = []
    for _ in range(5):
        rcs.append(main(["run", str(cut), "--resume", "--stop-every", "5"]))
        if rcs[-1] != EXIT_BUDGET:
            break
    assert rcs == [EXIT_BUDGET, EXIT_BUDGET, 0]
    rh.assert_stores_bitwise(run / store, run / "ref" / store,
                             label="3d-backward-traj")
    rh.assert_stores_bitwise(run / "out_restart.nc", run / "ref" / "out_restart.nc",
                             label="3d-backward-restart")
    _, r = _read(run / "out_restart.nc")
    assert r["restart_lon"].dtype == np.float64
    assert r["restart_z"].dtype == np.float64


def _info_args(cfg_yaml, *extra):
    from kelp.cli.main import main
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["info", str(cfg_yaml), *extra])
    assert rc == 0
    return buf.getvalue().splitlines()


def test_run_record_unchanged_without_key(tmp_path, monkeypatch):
    """The run record of a config without the key equals the record built
    with the field removed from the configuration dict (the record of a
    source without the field), and with the key the ``run`` section is the
    same too: the key lives in ``outputs`` only, as ``trajectory_dtype``,
    and only when a trajectory store is written.  Mutant: ``output_float32``
    missing from ``RUN_RECORD_SKIP`` -> red."""
    import kelp.resume as R
    cfg = synth.case_2d_config(tmp_path, n_steps=4)
    cfg32 = _with(cfg, "numerics", output_float32=True)

    def record(c, out_path=str(tmp_path / "out.nc"), stats=None):
        if stats is not None:
            c = copy.deepcopy(c)
            from kelp.statistics.config import parse_statistics
            c.statistics = parse_statistics(stats, tmp_path)
        outputs = R.outputs_section(c, output_path=out_path, particle_offset=0,
                                    temporal_interp=True)
        return R.run_record(c, None, selection={"n_particles": 6}, outputs=outputs), outputs

    text, outputs = record(cfg)
    assert "trajectory_dtype" not in outputs
    assert "output_float32" not in text

    real = R.dataclasses.asdict

    def asdict_without(obj):
        d = real(obj)
        d.pop("output_float32", None)
        return d

    monkeypatch.setattr(R.dataclasses, "asdict", asdict_without)
    base_text, _ = record(cfg)
    monkeypatch.undo()
    assert text == base_text

    text32, out32 = record(cfg32)
    assert out32["trajectory_dtype"] == "float32"
    assert R.first_difference(text, text32) == (
        "outputs.trajectory_dtype", R.ABSENT, "float32")
    # a statistics-only run (trajectories: none) writes no trajectory store
    none = {"grids": GRID, "trajectories": "none",
            "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
    _, out_none = record(cfg32, stats=none)
    assert out_none["trajectory_format"] is None
    assert "trajectory_dtype" not in out_none
    _, out_nopath = record(cfg32, out_path=None)
    assert "trajectory_dtype" not in out_nopath


# ---------------------------------------------------------------------------
# kelp info
# ---------------------------------------------------------------------------

def _info(cfg_yaml):
    from kelp.cli.main import main
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["info", str(cfg_yaml)])
    assert rc == 0
    return buf.getvalue().splitlines()


def test_info_line(tmp_path):
    """``kelp info`` prints the float32 line with the key, after the
    release lines; without the key the output has no new line (the
    lines with the key minus the float32 line).  Red on the old source:
    the line is missing."""
    y = synth.case_2d_yaml(tmp_path, n_steps=4)
    plain = _info(y)
    doc = yaml.safe_load(y.read_text())
    doc["numerics"]["output_float32"] = True
    y.write_text(yaml.safe_dump(doc, sort_keys=False))
    flagged = _info(y)
    assert INFO_LINE in flagged
    assert not any("Trajectory output" in ln for ln in plain)
    # timings ("ready  (0.1s)") vary between the two calls
    timed = re.compile(r"\(\d+\.\d+s\)")
    assert [timed.sub("(t)", ln) for ln in flagged if ln != INFO_LINE] == \
        [timed.sub("(t)", ln) for ln in plain]


def test_info_line_without_trajectory_store(tmp_path):
    """With ``statistics.trajectories: none`` no trajectory store is
    written, so ``kelp info`` prints no float32 line even with the key
    (the statistics lines are printed).  Mutant: the line printed whenever
    the key is set -> red."""
    stats = {"grids": GRID, "trajectories": "none",
             "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
    y = synth.case_2d_yaml(tmp_path, n_steps=4, statistics=stats,
                           output_float32=True)
    lines = _info(y)
    assert not any("Trajectory output" in ln for ln in lines), lines
    assert any("trajectories" in ln for ln in lines), lines


# ---------------------------------------------------------------------------
# chain driver of the campaign templates
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key", [True, False])
def test_chain_driver_float32(tmp_path, key):
    """``tests/_stats_chain.exec_driver`` (the template's driver block) with
    a YAML that sets the key writes float32 ``part_*`` segments; without it
    float64.  Mutant: the template's ``TrajectoryWriter`` call without
    ``float32=`` -> red."""
    from tests import _stats_chain as chain
    kw = {"output_float32": True} if key else {}
    y = synth.case_2d_yaml(tmp_path, ext=".zarr", n_steps=8, **kw)
    seg, rdir = tmp_path / "seg", tmp_path / "rst"
    chain.exec_driver(y, seg, rdir, every=4)
    parts = sorted(p for p in seg.iterdir() if p.name.startswith("part_")
                   and p.name.endswith(".zarr"))
    assert len(parts) == 2
    want = np.float32 if key else np.float64
    for p in parts:
        g, v = _read(p)
        assert v["lon"].dtype == want, p
        assert v["time"].dtype == np.float64
        assert ("output_float32" in g) is key
