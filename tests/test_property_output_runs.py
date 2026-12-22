"""Module properties written to the trajectory output by configured runs.

Every float property of a run's modules with ``to_write`` (``PropertySpec``)
becomes a ``(trajectory, time)`` record variable, declared NaN-filled when the
writer is set up and written at every record exactly where the record's
position is finite: for a particle that is ALIVE, SURFACED, SETTLED, RETIRED,
BEACHED or OUTSIDE, at the first record of an EXPIRED particle, never for a
particle not yet released nor at the later records of an EXPIRED one.  The
first such property is ``w_sink`` of ``modules.buoyancy``; the test modules of
``tests/_module_column.py`` and ``tests/_module_probe.py`` write none.

The runs use the synthetic z-level case of ``tests/test_post_step_runs.py``
(a 5 x 5 node grid around (5, 5), interfaces 0, 5, 10, 20, 40 m, beds per
node, a uniform eastward flow) and the flat column of
``tests/_column_mesh.py``, written into ``tmp_path``; ``w_sink`` comes from
seed column 7, so every particle's value is known.  ``KELP_GENERATED_DIR`` is
unset (the drivers go beside the run) or points into ``tmp_path``.  Each test
names in its docstring the mutant of the source that turns it red.
"""
from __future__ import annotations

import io
import re
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import yaml

from kelp.core.particles import ParticleStatus as S
from kelp.engine import registry
from tests import _column_mesh as cm
from tests import _column_runs as cr
from tests import _resume_helpers as rh
from tests._bitwise import assert_bitwise
from tests.test_post_step_runs import DT, _case

ALIVE, BEACHED, OUTSIDE = int(S.ALIVE), int(S.BEACHED), int(S.OUTSIDE)
NOT_RELEASED, EXPIRED = int(S.NOT_RELEASED), int(S.EXPIRED)
SURFACED, SETTLED, RETIRED = int(S.SURFACED), int(S.SETTLED), int(S.RETIRED)
EXTS = [".nc", ".zarr"]
#: the attributes of buoyancy's ``w_sink`` variable (besides the NaN fill)
W_SINK_ATTRS = {"units": "m s-1", "long_name": "settling velocity, positive down",
                "comment": "per-particle module property", "coordinates": "lat lon z"}


@pytest.fixture
def sandbox(monkeypatch):
    """A registry without runtime modules, restored after the test; no
    ``KELP_GENERATED_DIR`` (the drivers go beside the run)."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    return monkeypatch


def _buoyancy(surface="to_surfaced", bed="to_settled") -> dict:
    return {"buoyancy": {"w_sink": {"source": "seed_column", "column": 7},
                         "surface_outcome": surface, "bed_outcome": bed}}


def _rows(seeds):
    """Seed rows ``(lon, lat, z, release s, w_sink)`` as the seven columns of the seed file."""
    return [(lon, lat, z, rel, 1.0, 0.0, w) for lon, lat, z, rel, w in seeds]


def _w_of(seeds) -> np.ndarray:
    return np.array([row[-1] for row in seeds], dtype=np.float64)


def _run(cfg: Path):
    """Run ``cfg`` through ``run_tracking``; the records it returns."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_tracking(load_config(str(cfg)))


def _load(path: Path) -> dict:
    from kelp.writers import load_trajectories
    return {k: (np.asarray(v) if v is not None else None)
            for k, v in load_trajectories(str(path)).items()}


def _attrs(path: Path, name: str) -> dict:
    """The attributes of variable ``name`` of a store; ``None`` when it has none."""
    _, va = rh.read_store(path)
    if name not in va:
        return None
    return va[name][0]


def _fill_value(path: Path, name: str):
    """The fill value of variable ``name`` of a NetCDF or Zarr store."""
    if str(path).endswith(".zarr"):
        import zarr
        return zarr.open_group(str(path), mode="r")[name].fill_value
    import netCDF4
    with netCDF4.Dataset(str(path)) as ds:
        return ds[name].getncattr("_FillValue")


def _var_names(path: Path) -> list:
    """The variable names of a store, in the store's order."""
    return list(rh.read_store(path)[1])


def _assert_record_rule(t: dict, w: np.ndarray, label: str) -> None:
    """``w_sink`` NaN exactly where ``lon`` is NaN, and the seed value bit for bit elsewhere."""
    assert "w_sink" in t and t["w_sink"] is not None, f"{label}: no w_sink"
    got = t["w_sink"]
    assert got.shape == t["lon"].shape, (label, got.shape, t["lon"].shape)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(t["lon"]), err_msg=label)
    fin = np.isfinite(got)
    want = np.broadcast_to(w[:, None], got.shape)
    assert_bitwise(got[fin], np.asarray(want[fin], dtype=got.dtype), f"{label}.w_sink")


# ---------------------------------------------------------------------------
# 1. the record rule: written where the position is finite, for every status
# ---------------------------------------------------------------------------

def _north_east_shallow(lon, lat):
    """1 m under the nodes of the east edge north of lat 5.5, 40 m elsewhere."""
    return np.where((lon >= 6.0) & (lat >= 5.5), 1.0, 40.0)


#: ``(lon, lat, z, release s, w_sink)``: a particle that stays ALIVE until it expires; a
#: riser that surfaces in step 0; a sinker that settles in step 0; a particle that drifts
#: onto the 1 m nodes and strands in step 1; one that leaves through the east edge in step 0;
#: one released at step 2
_STATUS_SEEDS = [(4.6, 4.6, 20.0, 0.0, 1.0e-5), (4.6, 5.0, 1.0, 0.0, -1.0e-2),
                 (4.6, 5.4, 30.0, 0.0, 5.0e-2), (5.7492, 5.75, 0.5, 0.0, 2.0e-6),
                 (5.9997, 4.6, 20.0, 0.0, 3.0e-6), (4.6, 4.8, 20.0, 2 * DT, 4.0e-6)]
#: the steps of the run and the maximum age in steps
_STATUS_STEPS, _AGE_STEPS = 6, 4
#: ``(lon, lat, z, release s, w_sink)`` of the second run: a sinker that retires at the bed,
#: and a particle that stays ALIVE
_RETIRE_SEEDS = [(4.6, 5.4, 30.0, 0.0, 5.0e-2), (4.6, 4.6, 20.0, 0.0, 1.0e-5)]


def _status_configs(tmp_path: Path, ext: str, *, output=True):
    """The two configs of the record-rule test: ``(run with every status but RETIRED, run with RETIRED)``."""
    from tests.test_post_step_runs import _config
    mesh, data = _case(tmp_path / "data", depth=_north_east_shallow, u=0.1)
    beach = {"enabled": True, "criteria": ["depth"], "depth_min": 2.0, "use_eta": False,
             "resuspension": "never"}
    a = _config(tmp_path / "a", mesh, data, _rows(_STATUS_SEEDS), n_steps=_STATUS_STEPS,
                modules=_buoyancy(), numerics={"beaching": beach},
                time_={"max_age_days": _AGE_STEPS * DT / 86400.0}, output=f"out{ext}")
    b = _config(tmp_path / "b", mesh, data, _rows(_RETIRE_SEEDS), n_steps=3,
                modules=_buoyancy("clamp_alive", "to_retired"), output=f"out{ext}")
    if not output:
        for cfg in (a, b):
            doc = yaml.safe_load(cfg.read_text())
            doc["data"].pop("output_path")
            cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    return a, b


def _check_statuses(ta: dict, tb: dict) -> None:
    """The two runs hold every status 1-8, and the EXPIRED particle 0 has a finite record at
    its retirement (record 4) and NaN after."""
    seen = set(np.unique(ta["status"]).tolist()) | set(np.unique(tb["status"]).tolist())
    assert seen >= set(range(1, 9)), sorted(seen)
    e = _AGE_STEPS
    assert ta["status"][0, e - 1] == ALIVE and ta["status"][0, e] == EXPIRED, ta["status"][0]
    assert np.isfinite(ta["lon"][0, e]) and np.isnan(ta["lon"][0, e + 1]), ta["lon"][0]
    assert list(ta["status"][5, :2]) == [NOT_RELEASED, NOT_RELEASED], ta["status"][5]
    assert ta["status"][3, -1] == BEACHED and ta["status"][4, -1] == OUTSIDE, ta["status"]
    assert ta["status"][1, 0] == SURFACED and ta["status"][2, 0] == SETTLED, ta["status"]
    assert tb["status"][0, -1] == RETIRED and tb["status"][1, -1] == ALIVE, tb["status"]


@pytest.mark.parametrize("ext", EXTS)
def test_written_where_the_position_is_finite(ext, sandbox, tmp_path):
    """A run on the z-level case with an eastward flow of 0.1 m/s, 1 m beds in the
    north-east (stranding by depth, ``resuspension: never``), ``to_surfaced`` /
    ``to_settled``, a release at step 2 and a maximum age of 4 steps in 6; a second run with
    ``to_retired``.  Together the records hold every status 1-8; in every record of every
    particle ``w_sink`` is NaN exactly where ``lon`` is, and the seed value bit for bit
    elsewhere.

    Mutants: the join after ``mask_dormant_for_record`` -> red (finite values at the
    NOT_RELEASED records and the later EXPIRED ones); the values masked to the mobile set as
    the sampled fields are -> red (NaN at BEACHED, SETTLED, RETIRED, OUTSIDE); the join
    before the internal-variable filter -> red (``w_sink`` all NaN)."""
    a, b = _status_configs(tmp_path, ext)
    _run(a)
    _run(b)
    ta, tb = _load(tmp_path / "a" / f"out{ext}"), _load(tmp_path / "b" / f"out{ext}")
    _check_statuses(ta, tb)
    assert ta["w_sink"].dtype == np.float64
    _assert_record_rule(ta, _w_of(_STATUS_SEEDS), f"{ext} statuses")
    _assert_record_rule(tb, _w_of(_RETIRE_SEEDS), f"{ext} retired")


# ---------------------------------------------------------------------------
# 2. a sampled field and a property in one run
# ---------------------------------------------------------------------------

def _with_temp(data: Path) -> Path:
    """A copy of the data file with a mid-layer ``temp`` of 10 + node index (degC)."""
    import xarray as xr
    with xr.open_dataset(str(data)) as ds:
        ds = ds.load()
    n_time, k, n = ds["unod"].shape
    temp = np.broadcast_to(10.0 + np.arange(n, dtype=np.float64), (n_time, k, n))
    ds["temp"] = (("time", "nz1", "nod2"), np.ascontiguousarray(temp))
    ds["temp"].attrs["units"] = "degC"
    out = data.with_name("data_temp.nc")
    ds.to_netcdf(out)
    return out


@pytest.mark.parametrize("ext", EXTS)
def test_sampled_field_and_property_in_one_record(ext, sandbox, tmp_path):
    """``modules.buoyancy`` and ``mode.sample_vars: [temp]`` in one run, with particles that
    stay ALIVE and particles that settle: ``temp`` keeps the sampled comment and its rule
    (finite at ALIVE records, NaN at SETTLED ones); ``w_sink`` has the property comment and is
    finite wherever ``lon`` is.

    Mutant: the join replaces the sampled dict by the property values -> red (no ``temp``)."""
    from tests.test_post_step_runs import _config
    from kelp.writers import _SAMPLED_COMMENT
    mesh, data = _case(tmp_path / "data")
    data = _with_temp(data)
    seeds = [(4.6, 4.6, 20.0, 0.0, 1.0e-5), (4.6, 5.4, 30.0, 0.0, 5.0e-2),
             (5.2, 4.8, 10.0, 0.0, -2.0e-6)]
    cfg = _config(tmp_path / "run", mesh, data, _rows(seeds), n_steps=3,
                  modules=_buoyancy("clamp_alive", "to_settled"), output=f"out{ext}")
    doc = yaml.safe_load(cfg.read_text())
    doc["mode"]["sample_vars"] = ["temp"]
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    _run(cfg)
    out = tmp_path / "run" / f"out{ext}"
    t = _load(out)
    assert "temp" in t, sorted(t)
    st = t["status"]
    assert (st[0] == ALIVE).all() and (st[1] == SETTLED).all() and (st[2] == ALIVE).all(), st
    assert np.isfinite(t["temp"][st == ALIVE]).all() and np.isnan(t["temp"][st == SETTLED]).all()
    assert _attrs(out, "temp")["comment"] == _SAMPLED_COMMENT
    assert _attrs(out, "w_sink")["comment"] == "per-particle module property"
    _assert_record_rule(t, _w_of(seeds), f"{ext} sampled + property")


# ---------------------------------------------------------------------------
# 3. a buoyancy run gains the variable w_sink and nothing else
# ---------------------------------------------------------------------------

def _unwritten_w_sink(monkeypatch):
    """``Buoyancy.properties`` returning ``w_sink`` with ``to_write=False``."""
    import dataclasses

    from kelp.modules import buoyancy as bu
    real = bu.Buoyancy.properties

    def properties(self):
        return tuple(dataclasses.replace(s, to_write=False) for s in real(self))
    monkeypatch.setattr(bu.Buoyancy, "properties", properties)


def _info(cfg: Path) -> list:
    """The lines of ``kelp info`` without their elapsed times."""
    from kelp.cli.main import main
    buf = io.StringIO()
    with redirect_stdout(buf), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rc = main(["info", str(cfg)])
    assert rc == 0
    return [re.sub(r"\(\d+\.\d+s\)", "(s)", ln) for ln in buf.getvalue().splitlines()]


@pytest.mark.parametrize("ext", EXTS)
def test_buoyancy_run_gains_only_w_sink(ext, sandbox, tmp_path):
    """The same buoyancy config (the flat column, sinkers and risers, ``to_surfaced`` /
    ``to_settled``) run through ``kelp run --resume`` twice in one folder: as is, and with
    ``Buoyancy.properties`` giving ``w_sink`` ``to_write=False``.  The first store holds every
    variable of the second plus ``w_sink`` (in the same order before and after it for
    NetCDF), every common variable and attribute equal bit for bit, the global attributes
    equal, the restarts equal; ``w_sink`` carries exactly its four attributes and the NaN
    fill; the two ``kelp info`` texts differ by the one ``output:`` line.

    Mutants: ``declare_properties`` given every module property -> red (``w_sink`` in the
    second store); the join without the ``to_write`` filter -> red (the same)."""
    mesh, data = cm.column_files(tmp_path / "data", (0.0, 5.0, 10.0, 20.0, 40.0))
    seeds = [(cm.SEED_LON, cm.SEED_LAT, z, 0.0, w) for z, w in
             ((1.0, -1.0e-2), (30.0, 5.0e-2), (15.0, 1.0e-4), (8.0, -1.0e-4))]
    cfg = cm.column_config(tmp_path / "run", mesh, data, _rows(seeds), dt=DT, n_steps=4,
                           modules=_buoyancy(), output=f"out{ext}")
    written_info = _info(cfg)
    cr.run(cfg)
    rh.move_outputs(tmp_path / "run", tmp_path / "written")
    with pytest.MonkeyPatch.context() as mp:
        _unwritten_w_sink(mp)
        quiet_info = _info(cfg)
        cr.run(cfg)
    rh.move_outputs(tmp_path / "run", tmp_path / "quiet")

    traj_w = tmp_path / "written" / f"out{ext}"
    traj_q = tmp_path / "quiet" / f"out{ext}"
    ga, va = rh.read_store(traj_w)
    gb, vb = rh.read_store(traj_q)
    assert ga == gb, "global attributes differ"
    assert "w_sink" not in vb, sorted(vb)
    if ext == ".nc":
        names = list(va)
        assert names.index("w_sink") >= 0
        assert [n for n in names if n != "w_sink"] == list(vb), (names, list(vb))
    assert set(va) == set(vb) | {"w_sink"}, (sorted(va), sorted(vb))
    # the long name of vel_w says where the particle's own speed stands: in w_sink, if written
    named = {k: v["vel_w"][0].pop("long_name") for k, v in (("written", va), ("quiet", vb))}
    assert named["written"].endswith("(w_sink)") and "w_sink" not in named["quiet"], named
    for name in vb:
        assert va[name][0] == vb[name][0], f"attributes of {name} differ"
        assert va[name][2] == vb[name][2], f"dimensions of {name} differ"
        assert_bitwise(va[name][1], vb[name][1], name)
    attrs = dict(va["w_sink"][0])
    attrs.pop("_FillValue", None)
    assert attrs == W_SINK_ATTRS, attrs
    assert np.isnan(_fill_value(traj_w, "w_sink")), _fill_value(traj_w, "w_sink")
    assert va["w_sink"][2] == va["lon"][2], va["w_sink"][2]
    t = _load(traj_w)
    _assert_record_rule(t, _w_of(seeds), f"{ext} written")

    restart_w = sorted((tmp_path / "written").glob("*_restart.nc"))
    restart_q = sorted((tmp_path / "quiet").glob("*_restart.nc"))
    assert len(restart_w) == len(restart_q) == 1, (restart_w, restart_q)
    rh.assert_stores_bitwise(restart_w[0], restart_q[0], label="restart")
    assert restart_w[0].read_bytes() == restart_q[0].read_bytes()

    diff = [ln for ln in written_info if ln not in quiet_info]
    assert diff == ["      output:        w_sink"], diff
    assert [ln for ln in written_info if ln != diff[0]] == quiet_info


# ---------------------------------------------------------------------------
# 4. the committed test modules write no property
# ---------------------------------------------------------------------------

def test_test_modules_write_no_property(sandbox, tmp_path):
    """A configured 3-D run with ``tests._module_column.Sinker`` and a 2-D run with
    ``tests._module_probe.Probe``: their stores hold exactly the variables of the same runs
    without modules (no ``w_col``, no ``probe_*``).

    Mutant: ``to_write=False`` dropped from ``Sinker``'s ``w_col`` -> red (``w_col`` in the
    store)."""
    from tests import _stats_synth as synth
    from tests._module_column import Sinker
    from tests._module_probe import Probe, with_modules
    registry.register_module(Sinker)
    registry.register_module(Probe)

    mesh_p, data_p = cr.zlevel_case(tmp_path / "z")
    sink = cr.run(cr.config(tmp_path / "sink", mesh_p, data_p, modules={"sinker": {}},
                            n_steps=3))
    bare = cr.run(cr.config(tmp_path / "bare", mesh_p, data_p, n_steps=3))
    assert _var_names(sink["traj"]) == _var_names(bare["traj"])

    for name, modules in (("probe", {"probe": {}}), ("plain", None)):
        folder = tmp_path / name
        folder.mkdir()
        cfg = synth.case_2d_yaml(folder, ext=".nc", n_steps=3, integrator="rk2",
                                 temporal_interp=True)
        if modules is not None:
            with_modules(cfg, modules)
        rh.uncut(cfg)
    assert _var_names(tmp_path / "probe" / "out.nc") == _var_names(tmp_path / "plain" / "out.nc")


# ---------------------------------------------------------------------------
# 5. a backward run
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ext", EXTS)
def test_backward_run_writes_w_sink(ext, sandbox, tmp_path):
    """A backward buoyancy run (``clamp_alive`` at both boundaries, ``mode.time_dir: -1``):
    ``w_sink`` is finite wherever ``lon`` is and equals the seed values (the flip of the
    velocities to the flow direction leaves it alone).

    Mutant: the property flipped with the velocities in a backward run -> red."""
    mesh, data = cm.column_files(tmp_path / "data", (0.0, 5.0, 10.0, 20.0, 40.0), n_time=3)
    seeds = [(cm.SEED_LON, cm.SEED_LAT, z, 0.0, w) for z, w in
             ((1.0, -1.0e-3), (30.0, 5.0e-3), (15.0, 1.0e-4))]
    cfg = cm.column_config(tmp_path / "run", mesh, data, _rows(seeds), dt=DT, n_steps=4,
                           modules=_buoyancy("clamp_alive", "clamp_alive"),
                           mode={"time_dir": -1.0}, time_={"start_time_idx": 2},
                           output=f"out{ext}")
    _run(cfg)
    t = _load(tmp_path / "run" / f"out{ext}")
    assert t["time"][0] > t["time"][-1]
    assert np.isfinite(t["lon"]).all()
    _assert_record_rule(t, _w_of(seeds), f"{ext} backward")


# ---------------------------------------------------------------------------
# 6. the direct call: a property and a sampled field of one name
# ---------------------------------------------------------------------------

def test_direct_call_name_clash_refused(sandbox, tmp_path):
    """``run_single_realization`` with preflighted buoyancy modules (resolved from facts
    without ``mode.sample_vars``) and ``output_sample_vars=["w_sink"]`` is refused before any
    output (the writer holds no record and no ``w_sink``); ``properties=`` without modules
    writes no variable.

    Mutants: the guard dropped -> red (the call runs); the written set taken from
    ``properties`` when there are no modules -> red (``p_out`` in the store)."""
    from kelp.core.properties import PropertySpec
    from kelp.tracking import extract_time_info, run_single_realization
    from kelp.writers import TrajectoryWriter
    from tests.test_column_step_runs import _direct_inputs, _sigma_plan
    section = {"buoyancy": {"w_sink": {"source": "constant", "value": 1.0e-4},
                            "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}}
    plan = _sigma_plan(sandbox, tmp_path / "plan", DT, modules=section, diffusion=None)
    assert [s.name for s in plan.properties] == ["w_sink"]
    cfg, mesh, ds, reader, state = _direct_inputs(tmp_path / "d", {"modules": section})
    times, file_dt = extract_time_info(ds)
    kw = dict(mesh=mesh, ds=ds, reader=reader, init_state=state, mode=cfg.mode,
              numerics=cfg.numerics, start_time_idx=0, n_steps=2,
              n_time_total=ds.sizes["time"], temporal_interp=True, file_times=times,
              file_dt=file_dt)
    out = tmp_path / "clash.nc"
    message = ("run_single_realization: the module properties w_sink are written to the "
               "trajectory output, and the sampled fields of this call write variables of the "
               "same names; valid: sampled fields of other names, or properties with "
               "to_write=False")
    with TrajectoryWriter(str(out), state.n_particles) as writer:
        with pytest.raises(ValueError, match=re.escape(message)):
            run_single_realization(writer=writer, modules=plan, output_sample_vars=["w_sink"],
                                   **kw)
    t = _load(out)
    assert t["lon"].shape[1] == 0 and "w_sink" not in t, sorted(t)

    out2 = tmp_path / "properties.nc"
    with TrajectoryWriter(str(out2), state.n_particles) as writer:
        run_single_realization(writer=writer,
                               properties=(PropertySpec("p_out", "float64", initial=0.5),), **kw)
    t2 = _load(out2)
    assert t2["lon"].shape[1] == 2 and "p_out" not in t2, sorted(t2)


# ---------------------------------------------------------------------------
# 7. a run without a store: the in-memory records
# ---------------------------------------------------------------------------

def test_in_memory_record_carries_the_property(sandbox, tmp_path):
    """The two runs of the record-rule test without ``data.output_path``: the records ``run_tracking``
    returns hold ``w_sink`` with the same rule.

    Mutant: the join only when the call has a writer -> red (no ``w_sink`` in the records)."""
    sandbox.setenv("KELP_GENERATED_DIR", str(tmp_path / "generated"))
    a, b = _status_configs(tmp_path, ".nc", output=False)
    got = []
    for cfg in (a, b):
        records = _run(cfg)
        assert len(records) == 1
        arr = records[0].to_arrays()
        got.append({k: (np.asarray(v).T if np.ndim(v) == 2 else np.asarray(v))
                    for k, v in arr.items()})
    written = [p for d in ("a", "b") for p in (tmp_path / d).glob("out*")]
    assert not written, written
    ta, tb = got
    _check_statuses(ta, tb)
    _assert_record_rule(ta, _w_of(_STATUS_SEEDS), "in memory, statuses")
    _assert_record_rule(tb, _w_of(_RETIRE_SEEDS), "in memory, retired")


# ---------------------------------------------------------------------------
# 8. a run cut into chain segments
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ext", EXTS)
def test_chain_segments_equal_the_uncut_run(ext, sandbox, tmp_path):
    """The call ``run_tracking`` makes to ``run_single_realization`` for a six-step buoyancy
    run (one particle released at the start, one two steps later), repeated as two chain
    segments of two and four steps, each into its own store; the second starts at global
    step 2 from the first segment's checkpoint, without a run record.  The joined records of
    the segments (``time``, positions, ``status``, ``w_sink``) equal the uncut run's bit for
    bit; the late particle's ``w_sink`` is NaN before its release.

    Mutant: the written properties dropped in a later segment (``start_step_i > 0`` and no
    ``run_record``) -> red (no ``w_sink`` in the second segment's store)."""
    from unittest.mock import patch

    from kelp import tracking
    from kelp.writers import TrajectoryWriter, load_restart
    mesh, data = cm.column_files(tmp_path / "data", (0.0, 5.0, 10.0, 20.0, 40.0))
    seeds = [(cm.SEED_LON, cm.SEED_LAT, 15.0, 0.0, 1.0e-4),
             (cm.SEED_LON, cm.SEED_LAT, 15.0, 2 * DT, -2.0e-4)]
    cfg = cm.column_config(tmp_path / "run", mesh, data, _rows(seeds), dt=DT, n_steps=6,
                           modules=_buoyancy("clamp_alive", "clamp_alive"),
                           output=f"out{ext}")
    single = tracking.run_single_realization
    call = {}

    def capture(**kwargs):
        call.update(kwargs)
        return single(**kwargs)

    with patch.object(tracking, "run_single_realization", capture):
        _run(cfg)
    whole = _load(tmp_path / "run" / f"out{ext}")
    assert_bitwise(whole["w_sink"], np.array([[1.0e-4] * 6, [np.nan] * 2 + [-2.0e-4] * 4]),
                   "uncut w_sink")
    assert call.get("run_record") is None
    t0 = float(call["sim_time_start"] if call["sim_time_start"] is not None
               else call["file_times"][call["start_time_idx"]])
    parts = []
    for step, count in ((0, 2), (2, 4)):
        path = tmp_path / f"part_{step}{ext}"
        kwargs = dict(call, n_steps=count, checkpoint_freq=count, start_step_i=step,
                      sim_time_start=t0 + step * DT)
        if step:
            kwargs["init_state"] = load_restart(str(tmp_path / f"part_0{ext}"))["state"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with TrajectoryWriter(str(path), len(seeds)) as writer:
                single(**dict(kwargs, writer=writer))
        parts.append(_load(path))
    assert [p["time"].shape[0] for p in parts] == [2, 4]
    for name in ("time", "lon", "lat", "z", "status", "w_sink"):
        assert all(p.get(name) is not None for p in parts), (name, [p.get(name) is not None
                                                                    for p in parts])
        assert_bitwise(np.concatenate([p[name] for p in parts], axis=-1), whole[name], name)
