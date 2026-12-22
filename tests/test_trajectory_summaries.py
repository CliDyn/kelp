"""Per-trajectory properties: ``PropertySpec(scope="trajectory")``, NaN initial values and the
1-D ``(trajectory,)`` variables of the trajectory store.

A module property of scope ``"trajectory"`` (``to_write=True``, any dtype of
``PROPERTY_DTYPES``) is one value per trajectory: the writer declares it as a
``(trajectory,)`` variable in its own dtype when the store is opened, filled with the
initial value, with ``units``, ``standard_name``, ``long_name``, ``comment`` and the CF
flags of the spec and no ``coordinates``.  The run writes the live values of the
particles the file holds (the ``statistics.trajectories`` selection, as ``release_*``)
at every embedded checkpoint, at every resume-mode checkpoint, at the end of the loop,
and, in a call that starts from a restart, right after the store is reopened.
``utils/concat_trajectories.py`` joins the variables of shards and refuses shards whose
attributes differ.

The runs use the synthetic z-level case of ``tests/test_post_step_runs.py`` (a 5 x 5
node grid around (5, 5), interfaces 0, 5, 10, 20, 40 m, a bed of 40 m, no flow; steps of
600 s) and the test module ``summary`` of ``tests/_module_summary.py``: its
``init_particles`` kernel sets ``first_z`` (float64, initial NaN) to the particle's depth
at release; the other properties keep their initial values.  Seeds are released at
steps 0, 2, 3, 5 and 8 (seed column 4), so ``first_z`` of a late particle is NaN in a
checkpoint taken before its release.  Only synthetic data in ``tmp_path``; the drivers
go beside each run.  Each test names in its docstring the mutant that turns it red.
"""
from __future__ import annotations

import copy
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

from kelp.api import PropertySpec
from kelp.core.properties import check_property_specs, written_properties
from kelp.engine import registry
from kelp.engine.capabilities import RunFacts
from tests import _column_mesh as cm
from tests import _column_runs as cr
from tests import _resume_helpers as rh
from tests._bitwise import assert_bitwise
from tests._module_probe import make_module

REPO = Path(__file__).resolve().parents[1]
DT = 600.0
NAN = float("nan")
DEFAULT_COMMENT = "per-particle module property"
FLAGS = ((0, "none"), (1, "threshold"), (2, "all_masked"))
#: ``(lon, lat, depth m, release step)`` of the seeds
SEEDS = [(4.6, 4.6, 3.0, 0), (4.8, 4.7, 7.5, 0), (5.0, 4.8, 12.0, 3), (5.2, 4.9, 18.0, 0),
         (5.4, 5.0, 22.5, 5), (4.6, 5.2, 27.0, 0), (4.8, 5.3, 31.5, 8), (5.0, 5.4, 35.0, 0),
         (5.2, 5.1, 38.0, 2)]
DEPTHS = np.array([s[2] for s in SEEDS], dtype=np.float64)
RELEASE = np.array([s[3] for s in SEEDS], dtype=np.int64)
STEPS = 10
#: the summaries of ``summary`` and their dtypes
SUMMARY_DTYPES = {"first_z": "float64", "sum_f32": "float32", "sum_i64": "int64",
                  "sum_i32": "int32", "sum_i8": "int8", "sum_u8": "uint8"}
GRID = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with the module ``summary`` only, restored after the test; no
    ``KELP_GENERATED_DIR`` (the drivers go beside the run)."""
    from tests._module_summary import Summary
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    registry.register_module(Summary)
    return monkeypatch


def _facts(sample_vars=()):
    return RunFacts(backend="numba", mesh="fesom2", vertical="z_level", integrator="euler",
                    diffusion="off", composition=None, time_dir=1.0, sample_vars=tuple(sample_vars))


def _case(tmp_path: Path):
    from tests.test_post_step_runs import _case as post_case
    return post_case(tmp_path / "data", n_time=4)


def _config(workdir: Path, case, *, seeds=SEEDS, n_steps: int = STEPS, output: str = "out.nc",
            numerics=None, statistics=None, summaries: bool = True) -> Path:
    mesh, data = case
    rows = [(lon, lat, z, float(r) * DT) for lon, lat, z, r in seeds]
    return cm.column_config(workdir, mesh, data, rows, dt=DT, n_steps=n_steps,
                            modules={"summary": {"summaries": summaries}}, numerics=numerics,
                            statistics=statistics, output=output)


def _run(cfg: Path) -> None:
    """Run ``cfg`` through ``run_tracking`` (not in resume mode)."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(load_config(str(cfg)))


def _summaries(path: Path) -> dict:
    """``{name: (attrs, values, dims)}`` of every 1-D variable of a store but ``trajectory``
    and ``release_*`` and the restart block; attributes as the backend returns them."""
    out = {}
    if str(path).endswith(".zarr"):
        import zarr
        g = zarr.open_group(str(path), mode="r")
        for name in g.array_keys():
            a = g[name]
            dims = tuple(getattr(a.metadata, "dimension_names", None) or ())
            if dims == ("trajectory",) and name != "trajectory" and not name.startswith(
                    ("release_", "restart_")):
                out[name] = (dict(a.attrs), np.asarray(a[...]), dims)
        return out
    import netCDF4
    with netCDF4.Dataset(str(path)) as ds:
        for name, var in ds.variables.items():
            if var.dimensions == ("trajectory",) and name != "trajectory" and not name.startswith(
                    ("release_", "restart_")):
                var.set_auto_maskandscale(False)
                out[name] = ({k: var.getncattr(k) for k in var.ncattrs()}, np.array(var[...]),
                             var.dimensions)
    return out


def _values(path: Path) -> dict:
    return {k: v[1] for k, v in _summaries(path).items()}


def _expected_first_z(step: int) -> np.ndarray:
    """``first_z`` after global step ``step``: the depth of every particle released at a step
    ``<= step``, NaN for the others."""
    return np.where(RELEASE <= step, DEPTHS, np.nan)


def _assert_constants(vals: dict, label: str, rows=None) -> None:
    from tests._module_summary import CONSTANTS
    n = len(SEEDS) if rows is None else len(rows)
    for name, dtype, initial in CONSTANTS:
        assert_bitwise(vals[name], np.full(n, initial, dtype=dtype), f"{label}.{name}")


# ---------------------------------------------------------------------------
# 1. the rules of PropertySpec
# ---------------------------------------------------------------------------

def _refusal(spec) -> str:
    with pytest.raises(ValueError) as exc:
        check_property_specs([spec])
    return str(exc.value)


def test_property_spec_scope_flags_rules():
    """``scope`` is ``"record"`` (default) or ``"trajectory"``; ``"trajectory"`` needs
    ``to_write=True`` and takes every dtype; ``flags`` only on an integer property of scope
    ``"trajectory"``, a non-empty tuple of ``(int, str)`` pairs with unique values inside the
    dtype and meanings matching ``[a-z0-9_]+``; ``comment`` a str or None; a NaN initial value
    only for a float property not written per record (``to_write=False`` or scope
    ``"trajectory"``), infinity never.

    Mutants: the scope check dropped -> red (``'global'`` accepted); NaN accepted for every
    float property -> red (the written record property); the range check of the flag
    values dropped -> red (256 for uint8 accepted)."""
    p = PropertySpec("p", "float64")
    assert (p.scope, p.flags, p.comment) == ("record", None, None)
    assert _refusal(PropertySpec("p", "float64", scope="global")) == (
        "property 'p': scope 'global'; valid: record, trajectory")
    assert _refusal(PropertySpec("p", "float64", scope="trajectory", to_write=False)) == (
        "property 'p': scope 'trajectory' needs to_write=True (one value per trajectory "
        "written to the output)")
    for dtype in ("float64", "float32", "int64", "int32", "int8", "uint8"):
        spec = PropertySpec("p", dtype, scope="trajectory")
        assert check_property_specs([spec]) == (spec,)
    flagged = PropertySpec("p", "uint8", scope="trajectory", flags=FLAGS)
    assert check_property_specs([flagged]) == (flagged,)
    only = "property 'p': flags are allowed only on an integer property of scope 'trajectory'"
    assert _refusal(PropertySpec("p", "float64", scope="trajectory", flags=FLAGS)) == only
    assert _refusal(PropertySpec("p", "int32", to_write=False, flags=FLAGS)) == only
    for bad in ((), ((0, "none", 1),), ((True, "yes"),), (("0", "none"),), ((0, 1),)):
        assert _refusal(PropertySpec("p", "int8", scope="trajectory", flags=bad)) == (
            f"property 'p': flags {bad!r}; valid: a non-empty tuple of (int value, str "
            "meaning) pairs")
    assert _refusal(PropertySpec("p", "int8", scope="trajectory",
                                 flags=((1, "a"), (1, "b")))) == (
        "property 'p': flag value 1 is given twice")
    assert _refusal(PropertySpec("p", "uint8", scope="trajectory", flags=((256, "big"),))) == (
        "property 'p': flag value 256 is outside [0, 255] of uint8")
    assert _refusal(PropertySpec("p", "int8", scope="trajectory", flags=((-129, "low"),))) == (
        "property 'p': flag value -129 is outside [-128, 127] of int8")
    assert _refusal(PropertySpec("p", "int8", scope="trajectory",
                                 flags=((0, "All masked"),))) == (
        "property 'p': flag meaning 'All masked' must match [a-z0-9_]+")
    assert _refusal(PropertySpec("p", "int8", scope="trajectory", comment=3)) == (
        "property 'p': comment 3; valid: a str or None")
    # NaN initial values
    for spec in (PropertySpec("p", "float64", initial=NAN, to_write=False),
                 PropertySpec("p", "float32", initial=NAN, to_write=False),
                 PropertySpec("p", "float64", initial=NAN, scope="trajectory")):
        assert check_property_specs([spec]) == (spec,)
    assert _refusal(PropertySpec("p", "float64", initial=NAN)) == (
        "property 'p': initial nan does not fit the dtype float64: a float dtype takes a "
        "finite number; NaN only for a property not written per record (to_write=False or "
        "scope='trajectory')")
    for inf in (float("inf"), float("-inf")):
        assert _refusal(PropertySpec("p", "float64", initial=inf, scope="trajectory")) == (
            f"property 'p': initial {inf!r} does not fit the dtype float64: a float dtype "
            "takes a finite number")
    assert _refusal(PropertySpec("p", "int32", initial=NAN, scope="trajectory")) == (
        "property 'p': initial nan does not fit the dtype int32: an integer dtype takes a "
        "finite whole number")


# ---------------------------------------------------------------------------
# 2. written and trajectory properties; the registry
# ---------------------------------------------------------------------------

def test_written_properties_record_scope_only(monkeypatch):
    """``written_properties`` gives the written record-scope specs and
    ``trajectory_properties`` the trajectory-scope ones, each in the given order; the
    registry accepts a written ``int32`` trajectory property (``kelp info`` lists it on a
    ``per trajectory:`` line after ``output:``) and still refuses a written ``int32``
    record property with the message of before; a trajectory property named like a
    ``mode.sample_vars`` field is refused as a record property is.

    Mutants: ``written_properties`` keeping trajectory scope -> red (the int32 summary is
    refused as a written integer); the sample-vars check over record scope only -> red."""
    from kelp.core.properties import trajectory_properties
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    r1 = PropertySpec("r1", "float64")
    t1 = PropertySpec("t1", "int32", initial=-1, scope="trajectory")
    h = PropertySpec("h", "float64", to_write=False)
    r2 = PropertySpec("r2", "float32")
    t2 = PropertySpec("t2", "float64", initial=NAN, scope="trajectory")
    assert written_properties([r1, t1, h, r2, t2]) == (r1, r2)
    assert trajectory_properties([r1, t1, h, r2, t2]) == (t1, t2)
    assert trajectory_properties([r1, h]) == ()

    registry.register_module(make_module("ends", 60, props=(t1, t2, r1)))
    lines = registry.info_lines(registry.resolve_modules({"ends": {}}, _facts()))
    at = lines.index("      output:        r1")
    assert lines[at + 1] == "      per trajectory: t1, t2"
    registry.register_module(make_module("only", 61, props=(
        PropertySpec("n_end", "uint8", scope="trajectory", flags=FLAGS),)))
    lines = registry.info_lines(registry.resolve_modules({"only": {}}, _facts()))
    at = lines.index("      properties:    n_end uint8 initial 0")
    assert lines[at + 1] == "      per trajectory: n_end"
    assert not any(line.startswith("      output:") for line in lines)
    # without a trajectory property: no such line
    registry.register_module(make_module("plain", 62, props=(r1,)))
    lines = registry.info_lines(registry.resolve_modules({"plain": {}}, _facts()))
    assert not any("per trajectory" in line for line in lines)

    registry.register_module(make_module("counts", 63, props=(
        PropertySpec("n_hits", "int32", initial=0),)))
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"counts": {}}, _facts())
    assert str(exc.value) == (
        "modules.counts: property 'n_hits' (int32) is written to the trajectory output, "
        "which this version of KELP does for float properties only; valid: "
        "PropertySpec(..., to_write=False), or the dtype float64 or float32")
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"ends": {}}, _facts(sample_vars=("t2",)))
    assert str(exc.value) == (
        "modules.ends: property 't2' is written to the trajectory output, and "
        "mode.sample_vars writes a sampled field of the same name; valid: a property name "
        "not in mode.sample_vars, or PropertySpec(..., to_write=False)")


# ---------------------------------------------------------------------------
# 3. the writer
# ---------------------------------------------------------------------------

WRITER_SPECS = (
    PropertySpec("s_f64", "float64", initial=NAN, units="m", long_name="a float",
                 comment="custom comment", scope="trajectory"),
    PropertySpec("s_f32", "float32", initial=0.5, scope="trajectory"),
    PropertySpec("s_i32", "int32", initial=-1, standard_name="sea_ice_area_fraction",
                 scope="trajectory"),
    PropertySpec("s_i8", "int8", initial=-3, scope="trajectory"),
    PropertySpec("s_u8", "uint8", initial=0, scope="trajectory", flags=FLAGS),
)
WRITER_VALUES = {"s_f64": np.array([1.5, NAN, -2.25]),
                 "s_f32": np.array([0.25, -1.0, 3.0], dtype=np.float32),
                 "s_i32": np.array([4, -1, 2_000_000], dtype=np.int32),
                 "s_i8": np.array([-128, 0, 127], dtype=np.int8),
                 "s_u8": np.array([2, 0, 1], dtype=np.uint8)}
WRITER_ATTRS = {"s_f64": {"units": "m", "long_name": "a float", "comment": "custom comment"},
                "s_f32": {"comment": DEFAULT_COMMENT},
                "s_i32": {"standard_name": "sea_ice_area_fraction", "comment": DEFAULT_COMMENT},
                "s_i8": {"comment": DEFAULT_COMMENT},
                "s_u8": {"comment": DEFAULT_COMMENT, "flag_values": [0, 1, 2],
                         "flag_meanings": "none threshold all_masked"}}


def _plain_attrs(attrs: dict, dtype) -> dict:
    """The attributes with ``flag_values`` as a list (checked to be of the variable's dtype
    when the backend stores an array)."""
    out = dict(attrs)
    if "flag_values" in out:
        fv = out["flag_values"]
        if isinstance(fv, np.ndarray):
            assert fv.dtype == np.dtype(dtype), (fv.dtype, dtype)
        out["flag_values"] = [int(x) for x in np.atleast_1d(fv)]
    return out


WRITER_CASES = [(".nc", 0), (".nc", 3), (".zarr", 0)]


@pytest.mark.parametrize("float32", [False, True], ids=["f8", "f4"])
@pytest.mark.parametrize("ext, flush", WRITER_CASES, ids=["nc", "nc-buffered", "zarr"])
def test_summaries_netcdf_and_zarr_every_dtype(ext, flush, float32, tmp_path):
    """``declare_summaries`` creates one ``(trajectory,)`` variable per spec in the spec's
    dtype (the float64 one stays float64 with ``float32=True``), holding the initial values,
    with the spec's attributes, the default comment where the spec gives none, the CF flags
    of ``s_u8`` and no ``coordinates`` or ``_FillValue``; ``write_summaries`` writes the
    values bit for bit; on a reopened store ``declare_summaries`` keeps the variables and
    their values; unknown names and wrong lengths are refused.

    Mutants: the summaries created in the record dtype -> red (``s_f64`` float32 under
    ``float32=True``); ``_property_attrs`` used for the summaries -> red (``coordinates``);
    ``declare_summaries`` refilling existing variables -> red (the values after the
    reopen)."""
    from kelp.writers import TrajectoryWriter
    path = tmp_path / f"out{ext}"
    w = TrajectoryWriter(str(path), 3, metadata={"kelp_run_record": "rec"}, flush_every=flush,
                         float32=float32)
    w.open()
    w.declare_summaries(WRITER_SPECS)
    w.close()
    got = _summaries(path)
    assert sorted(got) == sorted(WRITER_ATTRS)
    for spec in WRITER_SPECS:
        attrs, vals, dims = got[spec.name]
        assert dims == ("trajectory",), spec.name
        assert_bitwise(vals, np.full(3, spec.initial, dtype=spec.dtype), f"initial {spec.name}")
        assert _plain_attrs(attrs, spec.dtype) == WRITER_ATTRS[spec.name], spec.name

    w = TrajectoryWriter(str(path), 3, metadata={"kelp_run_record": "rec"}, flush_every=flush,
                         float32=float32)
    w.reopen(0, run_record="rec", last_time=None)
    w.declare_summaries(WRITER_SPECS)
    w.write_summaries(WRITER_VALUES)
    w.close()
    w = TrajectoryWriter(str(path), 3, metadata={"kelp_run_record": "rec"}, flush_every=flush,
                         float32=float32)
    w.reopen(0, run_record="rec", last_time=None)
    w.declare_summaries(WRITER_SPECS)
    with pytest.raises(ValueError, match="write_summaries: 'nope' is not a declared summary"):
        w.write_summaries({"nope": np.zeros(3)})
    with pytest.raises(ValueError, match=r"write_summaries: s_i8 has the shape \(2,\)"):
        w.write_summaries({"s_i8": np.zeros(2, dtype=np.int8)})
    w.close()
    got = _summaries(path)
    for spec in WRITER_SPECS:
        attrs, vals, _dims = got[spec.name]
        assert_bitwise(vals, WRITER_VALUES[spec.name], f"written {spec.name}")
        assert _plain_attrs(attrs, spec.dtype) == WRITER_ATTRS[spec.name], spec.name


def test_declare_summaries_refusals(tmp_path):
    """``declare_summaries`` refuses a spec that is not of scope ``"trajectory"``, a
    reserved name, and a writer that is not open.

    Mutant: the scope check dropped -> red (a record spec becomes a 1-D variable)."""
    from kelp.writers import TrajectoryWriter
    w = TrajectoryWriter(str(tmp_path / "out.nc"), 2)
    with pytest.raises(RuntimeError, match="not open"):
        w.declare_summaries(WRITER_SPECS)
    w.open()
    with pytest.raises(ValueError, match="declare_summaries: property 'r' has the scope "
                                         "'record'"):
        w.declare_summaries([PropertySpec("r", "float64")])
    with pytest.raises(ValueError, match="reserved"):
        w.declare_summaries([PropertySpec("release_lon", "float64", scope="trajectory")])
    w.close()


# ---------------------------------------------------------------------------
# 4-5. configured runs: the selection, and the finish without checkpoints
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("selection", [{"every_nth": 3}, {"sample": 0.5, "seed": 7}],
                         ids=["every_nth", "sample"])
def test_summaries_follow_trajectory_selection(selection, sandbox, tmp_path):
    """A thinned run (``statistics.trajectories`` with a ``counts`` item, NetCDF output, no
    checkpoints in the thinned file): ``first_z`` holds the seed depths of the selected
    rows in the order of ``release_z`` (equal to it bit for bit), the constants their
    initial values for the selected rows only.

    Mutant: the summaries written without the selection -> red (``write_summaries``
    refuses values of the full particle count)."""
    section = {"trajectories": selection, "grids": GRID,
               "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
    cfg = _config(tmp_path / "thin", _case(tmp_path), statistics=section)
    _run(cfg)
    path = tmp_path / "thin" / "out.nc"
    _gattrs, v = rh.read_store(path)
    ids = np.asarray(v["trajectory"][1], dtype=np.int64)
    if "every_nth" in selection:
        np.testing.assert_array_equal(ids, np.arange(0, len(SEEDS), 3))
    else:
        assert 0 < ids.size < len(SEEDS) and (np.diff(ids) > 0).all(), ids
    vals = _values(path)
    assert_bitwise(vals["first_z"], DEPTHS[ids], "first_z")
    assert_bitwise(vals["first_z"], np.asarray(v["release_z"][1]), "first_z vs release_z")
    _assert_constants(vals, "thin", rows=ids)


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_summaries_written_at_finish_without_checkpoints(ext, sandbox, tmp_path):
    """``numerics.checkpoint_freq: 0`` (no checkpoint at all): after the run the store holds
    ``first_z`` = every seed depth (every particle released by step 8 of 10), the constants,
    each in its dtype, and ``first_z`` with its comment and long name.

    Mutant: no write at the end of the loop -> red (``first_z`` all NaN, the initial
    value)."""
    cfg = _config(tmp_path / "run", _case(tmp_path), output=f"out{ext}",
                  numerics={"checkpoint_freq": 0})
    _run(cfg)
    got = _summaries(tmp_path / "run" / f"out{ext}")
    assert {k: v[1].dtype.name for k, v in got.items()} == SUMMARY_DTYPES
    assert_bitwise(got["first_z"][1], DEPTHS, "first_z")
    _assert_constants({k: v[1] for k, v in got.items()}, "finish")
    from tests._module_summary import FIRST_Z_COMMENT
    assert got["first_z"][0] == {"units": "m", "long_name": "depth at release",
                                 "comment": FIRST_Z_COMMENT}


def test_summaries_at_embedded_checkpoints(sandbox, tmp_path):
    """``numerics.checkpoint_freq: 3``, a NetCDF store (embedded checkpoints after global
    steps 2 and 5), the run broken by an exception at the start of step 6: the store holds
    the summaries of the checkpoint after step 5 (``first_z`` of the particles released at
    steps <= 5, NaN for the one released at step 8), equal to the store's restart block.

    Mutant: no write at the embedded checkpoints -> red (``first_z`` all NaN)."""
    from unittest.mock import patch

    from kelp.writers import load_restart
    import kelp.tracking as tr

    class Killed(Exception):
        pass

    cfg = _config(tmp_path / "run", _case(tmp_path), numerics={"checkpoint_freq": 3})
    real = tr._activate_and_init

    def activate(state, global_step_i, *a, **kw):
        if int(global_step_i) == 6:
            raise Killed
        return real(state, global_step_i, *a, **kw)

    with patch.object(tr, "_activate_and_init", activate):
        with pytest.raises(Killed):
            _run(cfg)
    path = tmp_path / "run" / "out.nc"
    vals = _values(path)
    rs = load_restart(str(path))
    assert int(rs["step_i"]) == 5
    assert_bitwise(vals["first_z"], _expected_first_z(5), "first_z")
    assert_bitwise(vals["first_z"], np.asarray(rs["state"].extras["first_z"]), "vs restart")


# ---------------------------------------------------------------------------
# 6. resume mode
# ---------------------------------------------------------------------------

def _restart_first_z(restart: Path) -> np.ndarray:
    return cr.restart_arrays(restart)["extra_first_z"]


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_summaries_restored_at_reopen(ext, sandbox, tmp_path):
    """A resumable run stopped by ``--stop-every 4`` (checkpoint after step 4), then finished
    by a second leg, so the store holds 10 records and the final summaries; the step-4
    checkpoint is put back and a third leg resumes from it and is killed at its next
    checkpoint: the reopened store, truncated to 5 records, holds the summaries of the
    step-4 checkpoint (``first_z`` NaN for the particles released at steps 5 and 8), not
    the final ones.  A fourth leg finishes: the store equals the uncut run byte for byte.

    Mutant: no write at the start of a resumed call -> red (the final summaries stay,
    paired with the truncated records)."""
    from unittest.mock import patch

    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    import kelp.tracking as tr

    class Killed(Exception):
        pass

    case = _case(tmp_path)
    whole = cr.run(_config(tmp_path / "whole", case, output=f"out{ext}"))
    cfg = _config(tmp_path / "legs", case, output=f"out{ext}")
    assert main(["run", str(cfg), "--resume", "--stop-every", "4"]) == EXIT_BUDGET
    traj, _stats, restart = rh._discover_outputs(tmp_path / "legs")
    saved = tmp_path / "restart_at_4.nc"
    shutil.copy2(restart, saved)
    assert main(["run", str(cfg), "--resume"]) == 0
    assert_bitwise(_values(traj)["first_z"], DEPTHS, "finished")
    shutil.copy2(saved, restart)
    with patch.object(tr, "_resume_checkpoint", side_effect=Killed):
        with pytest.raises(Killed):
            main(["run", str(cfg), "--resume"])
    vals = _values(traj)
    assert_bitwise(vals["first_z"], _expected_first_z(4), "after reopen")
    assert_bitwise(vals["first_z"], _restart_first_z(saved), "after reopen vs checkpoint")
    _assert_constants(vals, "after reopen")
    assert main(["run", str(cfg), "--resume"]) == 0
    rh.assert_stores_bitwise(traj, whole["traj"], skip_attrs=("kelp_run_record",),
                             label="reopened")


@pytest.mark.parametrize("thinned", [False, True], ids=["all", "every_nth"])
@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_summaries_in_resume_mode_checkpoints(ext, thinned, sandbox, tmp_path):
    """``kelp run --resume --stop-every 4`` on the 10-step run: after each stopped leg
    (exit 75; a leg stops after the first global step divisible by 4, so the
    checkpoints are those after steps 4 and 8) the store holds the summaries of that leg's
    checkpoint state, equal to the standalone restart; after the last leg those of the
    uncut run.  With ``statistics.trajectories: {every_nth: 2}`` the same for the file's
    rows.

    Mutant: the summaries written on the path without resume mode only -> red (the
    initial values, ``first_z`` NaN, after every leg)."""
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    section = None
    rows = np.arange(len(SEEDS))
    if thinned:
        section = {"trajectories": {"every_nth": 2}, "grids": GRID,
                   "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
        rows = np.arange(0, len(SEEDS), 2)
    case = _case(tmp_path)
    whole = cr.run(_config(tmp_path / "whole", case, output=f"out{ext}", statistics=section))
    cfg = _config(tmp_path / "legs", case, output=f"out{ext}", statistics=section)
    for step in (4, 8):
        assert main(["run", str(cfg), "--resume", "--stop-every", "4"]) == EXIT_BUDGET
        traj, _stats, restart = rh._discover_outputs(tmp_path / "legs")
        vals = _values(traj)
        assert_bitwise(vals["first_z"], _expected_first_z(step)[rows], f"leg to {step}")
        assert_bitwise(vals["first_z"], _restart_first_z(restart)[rows], f"restart {step}")
        _assert_constants(vals, f"leg to {step}", rows=rows)
    assert main(["run", str(cfg), "--resume", "--stop-every", "4"]) == 0
    traj = rh._discover_outputs(tmp_path / "legs")[0]
    want = _values(whole["traj"])
    got = _values(traj)
    assert sorted(got) == sorted(want) == sorted(SUMMARY_DTYPES)
    for name in want:
        assert_bitwise(got[name], want[name], f"final {name}")
    assert_bitwise(got["first_z"], DEPTHS[rows], "final first_z")


# ---------------------------------------------------------------------------
# 7. shards merged by concat_trajectories
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("thinned", [False, True], ids=["all", "every_nth"])
def test_concat_joins_summaries_of_thinned_shards(thinned, sandbox, tmp_path):
    """Three shards from ``utils/split_seeds.py``, each run on its own (Zarr) and merged by
    ``utils/concat_trajectories.py``: every summary of every dtype equals the unsharded
    run's (values, dtype, attributes), also with ``statistics.trajectories: {every_nth: 2}``;
    a shard whose ``first_z`` has another ``long_name`` is refused, naming the variable and
    the shard.

    Mutant: no attribute comparison of the 1-D variables -> red (the changed shard merged
    with the first shard's attributes)."""
    if str(REPO / "utils") not in sys.path:
        sys.path.insert(0, str(REPO / "utils"))
    import concat_trajectories
    import split_seeds
    import zarr
    section = None
    if thinned:
        section = {"trajectories": {"every_nth": 2}, "grids": GRID,
                   "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
    case = _case(tmp_path)
    whole_cfg = _config(tmp_path / "whole", case, output="out.zarr", statistics=section)
    _run(whole_cfg)
    shards = tmp_path / "shards"
    shards.mkdir()
    split_seeds.main([str(tmp_path / "whole" / "seeds.dat"), "--shards", "3",
                      "--outdir", str(shards)])
    files = sorted(shards.glob("seeds_shard*.dat"))
    assert len(files) == 3, files
    base = yaml.safe_load((tmp_path / "whole" / "config.yaml").read_text(encoding="utf-8"))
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
    want, got = _summaries(tmp_path / "whole" / "out.zarr"), _summaries(merged)
    assert sorted(got) == sorted(want) == sorted(SUMMARY_DTYPES)
    for name in want:
        assert got[name][0] == want[name][0], name
        assert_bitwise(got[name][1], want[name][1], f"merged {name}")
    rh.assert_stores_bitwise(merged, tmp_path / "whole" / "out.zarr",
                             skip_attrs=("kelp_run_record", "sharded_from"), label="merged")

    g = zarr.open_group(str(parts[1]), mode="r+")
    g["first_z"].attrs["long_name"] = "another name"
    with pytest.raises(ValueError) as exc:
        concat_trajectories.main([str(tmp_path / "merged2.zarr"), *map(str, parts)])
    assert str(exc.value) == (
        f"shard {parts[1]}: the attributes of variable 'first_z' differ from the first "
        "shard's — shards must come from identical configurations")


# ---------------------------------------------------------------------------
# 8. a run without trajectory properties
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_no_summary_run_unchanged(ext, sandbox, tmp_path):
    """``summary`` with ``summaries: false`` declares the same properties with scope
    ``"record"`` and ``to_write=False``: the store holds no 1-D variable besides
    ``trajectory`` and ``release_*`` (the byte identity of runs without modules is pinned by
    ``tests/test_golden_stores.py`` and ``tests/test_output_format.py``), and the properties
    still reach the restart (``first_z`` the seed depths).

    Mutant: ``trajectory_properties`` ignoring the scope -> red (the record-scope
    properties reach ``declare_summaries``, which refuses them)."""
    cfg = _config(tmp_path / "run", _case(tmp_path), output=f"out{ext}", summaries=False)
    paths = cr.run(cfg)
    assert _summaries(paths["traj"]) == {}
    assert_bitwise(_restart_first_z(paths["restart"]), DEPTHS, "restart first_z")


# ---------------------------------------------------------------------------
# 9. restart round trip
# ---------------------------------------------------------------------------

def test_restart_round_trip_int_and_nan_properties(tmp_path):
    """``restart_extra_<name>`` keeps int8, uint8, int32 and a float64 with NaN bit for bit
    through ``write_restart_file`` / ``load_restart``, in their dtypes.

    Mutant: the restart variables created as float64 -> red (the dtypes)."""
    from kelp.core.particles import make_state
    from kelp.core.properties import Extras
    from kelp.writers import load_restart, write_restart_file
    extras = {"e_i8": np.array([-128, 0, 127], dtype=np.int8),
              "e_u8": np.array([0, 2, 255], dtype=np.uint8),
              "e_i32": np.array([-1, 0, 2_147_483_647], dtype=np.int32),
              "e_f64": np.array([NAN, -0.0, 1.0e300])}
    state = make_state(np.array([1.0, 1.5, 2.0]), np.array([3.0, 3.5, 4.0]))
    state = state.replace(extras=Extras(extras))
    path = tmp_path / "restart.nc"
    write_restart_file(str(path), state, 4, 0)
    got = load_restart(str(path))["state"].extras
    assert sorted(got) == sorted(extras)
    for name, want in extras.items():
        assert_bitwise(np.asarray(got[name]), want, name)
