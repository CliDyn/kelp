"""Golden stores: every case of ``tests/_gen_golden_stores.py`` built again
and its files compared with the description stored on 1.3.0.

A run without particle properties must write what 1.3.0 wrote: the
trajectory store (NetCDF variable order included), its embedded restart
block (``restart_optional`` included), the standalone restart and the
statistics store.  The comparison and its normalisation are described in the
generator's docstring.  Two modes per golden directory, chosen by its
``ENV.json`` (``tests/_bitwise.golden_env_matches``): in the generating
environment every byte is compared; elsewhere float arrays are compared to
``rtol = atol = 1e-9`` and everything else exactly.

The ``golden_stores`` set runs with the JIT on (skipped under
``NUMBA_DISABLE_JIT=1``); the ``golden_stores_nojit`` set only under
``NUMBA_DISABLE_JIT=1`` (skipped otherwise).  The same holds for the 3-D
sets ``golden_stores_3d`` and ``golden_stores_3d_nojit``, frozen on 1.3.1
(:func:`test_golden_store_3d`), and for the status sets
``golden_stores_status`` and ``golden_stores_status_nojit``, frozen before
the module statuses reach the statistics (:func:`test_golden_store_status`).

Also here: the raw checks of the generator fire on tampered files
(:func:`test_raw_checks_fire`), the two restart files written by 1.3.0 still
load (:func:`test_old_restarts_load`), and the committed reference stays
within its size caps (:func:`test_committed_sizes`,
:func:`test_committed_sizes_3d`, :func:`test_committed_sizes_status`).
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from tests._bitwise import _numba_disable_jit, golden_env_matches
from tests._gen_golden_stores import (
    CASES, CASES_3D, CASES_STATUS, NOJIT_CASES, NOJIT_CASES_3D,
    NOJIT_CASES_STATUS, check_raw, compare, load_golden, run_case)

_DATA = Path(__file__).resolve().parent / "data"
GOLDEN_DIR = _DATA / "golden_stores"
GOLDEN_NOJIT_DIR = _DATA / "golden_stores_nojit"
RESTART_DIR = _DATA / "restart_1_3_0"
GOLDEN_3D_DIR = _DATA / "golden_stores_3d"
GOLDEN_3D_NOJIT_DIR = _DATA / "golden_stores_3d_nojit"
GOLDEN_STATUS_DIR = _DATA / "golden_stores_status"
GOLDEN_STATUS_NOJIT_DIR = _DATA / "golden_stores_status_nojit"
NOJIT = _numba_disable_jit()

#: size caps of the committed reference (bytes)
CAP_CASE = 20_000
CAP_STANDALONE = 64_000
CAP_EMBEDDED = 80_000
CAP_TOTAL = 400_000
#: size caps of the 3-D reference: per case, and both directories together
CAP_CASE_3D = 40_000
CAP_TOTAL_3D = 400_000
#: size caps of the status reference: per case, and both directories together
CAP_CASE_STATUS = 45_000
CAP_TOTAL_STATUS = 200_000


@pytest.mark.skipif(NOJIT, reason="the JIT set; NUMBA_DISABLE_JIT is set")
@pytest.mark.parametrize("name", sorted(CASES))
def test_golden_store(name, tmp_path):
    """Mutants that turn this red (each checked once on the 1.3.0 source):
    the wet streak not reset on a dry step (``beach_auto_nc``);
    ``restart_wet_streak`` listed first in ``restart_optional``
    (``beach_auto_nc``, ``resume_stats_auto``); ``write_restart_file``
    without ``restart_wet_streak`` (``beach_aos_zarr_bwd``); the beaching
    draws keyed by the shard-local index (``beach_stochastic_shard``); the
    ``on_failure`` remap after the criteria (``beach_on_failure_flicker``);
    the statistics compatibility record left unnormalised
    (``resume_stats_auto``); the stranding draws never firing
    (``beach_aos_zarr_bwd``, ``beach_stochastic_shard``); the resuspension
    draws never firing (``beach_aos_zarr_bwd``, ``beach_stochastic_shard``);
    the stranding draws assigned over the depth decisions instead of ORed
    into them (``beach_aos_zarr_bwd``, ``beach_stochastic_shard``); the
    resuspension draws assigned over the automatic releases
    (``beach_aos_zarr_bwd``); the stranding and resuspension component ids
    swapped (``beach_aos_zarr_bwd``, ``beach_stochastic_shard``); the
    same-step release of a particle the ``on_failure`` remap stranded
    suppressed (``beach_on_failure_flicker``)."""
    compare(run_case(name, tmp_path / name), load_golden(GOLDEN_DIR / f"{name}.npz"),
            golden_env_matches(GOLDEN_DIR))


@pytest.mark.skipif(not NOJIT, reason="the numba-off set; run with NUMBA_DISABLE_JIT=1")
@pytest.mark.parametrize("name", NOJIT_CASES)
def test_golden_store_nojit(name, tmp_path):
    compare(run_case(name, tmp_path / name),
            load_golden(GOLDEN_NOJIT_DIR / f"{name}.npz"),
            golden_env_matches(GOLDEN_NOJIT_DIR))


@pytest.mark.skipif(NOJIT, reason="the JIT set; NUMBA_DISABLE_JIT is set")
@pytest.mark.parametrize("name", sorted(CASES_3D))
def test_golden_store_3d(name, tmp_path):
    """The 3-D cases: vertical diffusion through configured runs, each run
    also with ``modules: {}`` (the builder asserts that the two write the
    same), and a run with a module that declares only properties.

    Mutants that turn this red (each checked once on the source the set was
    generated on): another component id of the vertical draws (every
    ``az_*`` case); no accept step in the kick of the Az field
    (``az_var_field_rk4_bwd``); the particle offset left out of the key of
    the vertical draws (``az_shard_concat``); the sigma kick taken in the
    column at the step start (``az_sigma_fesomc``); a resumed leg that
    restarts the draw counter (``az_healpix_resume``); stranded particles
    never expiring (``az_zlevel_beach_maxage``); the run record without its
    ``modules`` section (``probe_module_zlevel``); an empty ``modules``
    attribute written for an empty section (every twin case)."""
    compare(run_case(name, tmp_path / name),
            load_golden(GOLDEN_3D_DIR / f"{name}.npz"),
            golden_env_matches(GOLDEN_3D_DIR))


@pytest.mark.skipif(not NOJIT, reason="the numba-off set; run with NUMBA_DISABLE_JIT=1")
@pytest.mark.parametrize("name", NOJIT_CASES_3D)
def test_golden_store_3d_nojit(name, tmp_path):
    compare(run_case(name, tmp_path / name),
            load_golden(GOLDEN_3D_NOJIT_DIR / f"{name}.npz"),
            golden_env_matches(GOLDEN_3D_NOJIT_DIR))


@pytest.mark.skipif(NOJIT, reason="the JIT set; NUMBA_DISABLE_JIT is set")
@pytest.mark.parametrize("name", sorted(CASES_STATUS))
def test_golden_store_status(name, tmp_path):
    """The statistics items that read the particle status (``budget``,
    ``counts`` and ``snapshots`` with both values of ``status``,
    ``failures``, the per-particle snapshot codes, the end record with the
    reasons and the maximum age, ``crossings`` with ``first_of_set``,
    ``horizon_crossings``, ``face_transports``, ``sums`` with a ``delta_``
    quantity) and the ``kelp info`` lines of their section, through a
    configured run (also with ``modules: {}``), two resumed jobs and two
    merged particle shards.

    Mutants that turn this red (each checked once on the source the set was
    generated on): a beached particle left out of a ``counts`` item with
    ``status: alive_and_beached`` and of a ``snapshots`` item with that
    status (``status_items_zlevel``); the per-particle snapshot code of an
    expired particle written as 0 (``status_items_zlevel``); no end written
    for a stranded particle that expires (``status_items_zlevel``); a
    ``delta_`` quantity summed over a step that begins stranded
    (``status_items_zlevel``); a crossing step that ends stranded not
    counted (``status_items_zlevel``); the sign of a face crossing flipped
    (``status_items_zlevel``); the ``expired`` status left out of a
    ``budget`` item (``status_items_zlevel``); an extra ``kelp info`` line
    (``status_items_zlevel``); one shard run without its particle offset
    (``status_items_zlevel_split``)."""
    compare(run_case(name, tmp_path / name),
            load_golden(GOLDEN_STATUS_DIR / f"{name}.npz"),
            golden_env_matches(GOLDEN_STATUS_DIR))


@pytest.mark.skipif(NOJIT, reason="the JIT set; NUMBA_DISABLE_JIT is set")
def test_golden_status_list_spellings(tmp_path):
    """The case ``status_items_zlevel`` with the status sets of its
    ``counts`` and ``snapshots`` items written as lists (``wet``:
    ``[beached, alive]``, ``cells``: ``[alive]``, ``at_age_ab``: ``[alive,
    beached]``) writes the golden stores, the restart, the trajectory file
    and the ``kelp info`` lines of the strings ``alive`` and
    ``alive_and_beached`` byte for byte.

    Mutant: the tuple of names stored for the two sets of earlier versions
    (the canonical text and the item attribute ``status`` differ): red."""
    import copy

    from tests import _gen_golden_stores as gen
    spelled = copy.deepcopy(gen._STATS_STATUS)
    lists = {"wet": ["beached", "alive"], "cells": ["alive"], "at_age_ab": ["alive", "beached"]}
    for item in spelled["items"]:
        if item["name"] in lists:
            item["status"] = lists.pop(item["name"])
    assert not lists
    compare(run_case("status_items_zlevel", tmp_path / "spelled", stats=spelled),
            load_golden(GOLDEN_STATUS_DIR / "status_items_zlevel.npz"),
            golden_env_matches(GOLDEN_STATUS_DIR))


@pytest.mark.skipif(not NOJIT, reason="the numba-off set; run with NUMBA_DISABLE_JIT=1")
@pytest.mark.parametrize("name", NOJIT_CASES_STATUS)
def test_golden_store_status_nojit(name, tmp_path):
    compare(run_case(name, tmp_path / name),
            load_golden(GOLDEN_STATUS_NOJIT_DIR / f"{name}.npz"),
            golden_env_matches(GOLDEN_STATUS_NOJIT_DIR))


# ---------------------------------------------------------------------------
# the raw checks
# ---------------------------------------------------------------------------

def _copy_case(paths, src: Path, dst: Path):
    out = {}
    dst.mkdir(parents=True)
    for role, p in paths.items():
        target = dst / Path(p).relative_to(src)
        if Path(p).is_dir():
            shutil.copytree(p, target)
        else:
            shutil.copy2(p, target)
        out[role] = target
    return out


def _nc_attr(path, name, fn):
    import netCDF4
    with netCDF4.Dataset(str(path), "a") as ds:
        ds.setncattr(name, fn(ds.getncattr(name)))


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _tamper_run_record(text):
    rec = json.loads(text)
    rec["resolved"]["kelp_version"] = "0.0.0"
    return _canonical(rec)


def _flip(text):
    """One character of a JSON text changed (a digit in place of another)."""
    i = next(k for k, c in enumerate(text) if c.isdigit())
    return text[:i] + ("1" if text[i] != "1" else "2") + text[i + 1:]


def _tamper_restart_compat(text):
    meta = json.loads(text)
    meta["compat"]["run"]["text"] = _flip(meta["compat"]["run"]["text"])
    return json.dumps(meta)


def _tamper_store(store, fn):
    import zarr
    g = zarr.open_group(str(store), mode="r+")
    attrs = dict(g.attrs)
    fn(attrs)
    g.attrs.update(attrs)


def _store_version(attrs):
    attrs["kelp_version"] = "0.0.0"


def _store_compat(attrs):
    compat = dict(attrs["compat"])
    run = dict(compat["run"])
    run["text"] = _flip(run["text"])
    compat["run"] = run
    attrs["compat"] = compat


def test_raw_checks_fire(tmp_path):
    """``check_raw`` sees each mismatch between a file as written and its
    reference value: the case with every record kind (``resume_stats_auto``)
    is built once, copied, and one thing per copy tampered with."""
    from tests._gen_golden_stores import _resume_stats_auto
    src = tmp_path / "case"
    paths = _resume_stats_auto(src)
    check_raw(paths)                                      # untouched: passes
    tampers = {
        "global attribute kelp_version": lambda p: _nc_attr(p["traj"], "kelp_version",
                                           lambda v: "0.0.0"),
        "kelp_run_record resolved.kelp_version": lambda p: _nc_attr(
            p["traj"], "kelp_run_record", _tamper_run_record),
        "statistics root attribute kelp_version": lambda p: _tamper_store(
            p["stats"], _store_version),
        "statistics root attribute compat: compat.run.sha256": lambda p: _tamper_store(
            p["stats"], _store_compat),
        "restart_statistics compat: compat.run.sha256": lambda p: _nc_attr(
            p["restart"], "restart_statistics", _tamper_restart_compat),
    }
    for k, (field, tamper) in enumerate(tampers.items()):
        copy = _copy_case(paths, src, tmp_path / f"t{k}")
        tamper(copy)
        with pytest.raises(AssertionError) as err:
            check_raw(copy)
        assert field in str(err.value), (field, str(err.value))


# ---------------------------------------------------------------------------
# restarts written by 1.3.0
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["standalone_beach.nc", "embedded_beach.nc"])
def test_old_restarts_load(name):
    """A restart written by 1.3.0 (``write_restart_file`` with the beaching
    streak, the release step and the failure reason; a trajectory file with
    its embedded checkpoint) loads with every value it was written with."""
    import netCDF4
    from kelp.writers import load_restart
    exp = json.loads((RESTART_DIR / "expected.json").read_text())[name]
    r = load_restart(str(RESTART_DIR / name))
    st = r["state"]
    for key in ("lon", "lat", "z"):
        np.testing.assert_array_equal(getattr(st, key),
                                      np.asarray(exp[key], dtype=np.float64), err_msg=key)
    assert st.status.tolist() == exp["status"]
    if exp["failure_reason"] is None:
        assert st.failure_reason is None
    else:
        assert st.failure_reason.tolist() == exp["failure_reason"]
    if exp["release_step"] is None:
        assert r["release_step"] is None
    else:
        assert np.asarray(r["release_step"]).tolist() == exp["release_step"]
    assert np.asarray(r["wet_streak"]).dtype == np.int32
    assert np.asarray(r["wet_streak"]).tolist() == exp["wet_streak"]
    assert int(r["step_i"]) == exp["step_i"]
    assert int(r["file_idx"]) == exp["file_idx"]
    with netCDF4.Dataset(str(RESTART_DIR / name)) as nc:
        assert str(nc.getncattr("restart_optional")).split() == exp["restart_optional"]


def test_committed_sizes():
    """The committed reference stays small (it is in the public repository)."""
    total = 0
    for d in (GOLDEN_DIR, GOLDEN_NOJIT_DIR, RESTART_DIR):
        for p in sorted(d.iterdir()):
            size = p.stat().st_size
            total += size
            if p.suffix == ".npz":
                assert size <= CAP_CASE, (p.name, size)
    assert (RESTART_DIR / "standalone_beach.nc").stat().st_size <= CAP_STANDALONE
    assert (RESTART_DIR / "embedded_beach.nc").stat().st_size <= CAP_EMBEDDED
    assert total <= CAP_TOTAL, total
    assert sorted(p.stem for p in GOLDEN_DIR.glob("*.npz")) == sorted(CASES)
    assert sorted(p.stem for p in GOLDEN_NOJIT_DIR.glob("*.npz")) == sorted(NOJIT_CASES)


def test_committed_sizes_3d():
    """The committed 3-D reference stays small, and each directory holds
    exactly its cases."""
    total = 0
    for d in (GOLDEN_3D_DIR, GOLDEN_3D_NOJIT_DIR):
        for p in sorted(d.iterdir()):
            size = p.stat().st_size
            total += size
            if p.suffix == ".npz":
                assert size <= CAP_CASE_3D, (p.name, size)
    assert total <= CAP_TOTAL_3D, total
    assert sorted(p.stem for p in GOLDEN_3D_DIR.glob("*.npz")) == sorted(CASES_3D)
    assert sorted(p.stem for p in GOLDEN_3D_NOJIT_DIR.glob("*.npz")) == sorted(NOJIT_CASES_3D)


def test_committed_sizes_status():
    """The committed status reference stays small, and each directory holds
    exactly its cases."""
    total = 0
    for d in (GOLDEN_STATUS_DIR, GOLDEN_STATUS_NOJIT_DIR):
        for p in sorted(d.iterdir()):
            size = p.stat().st_size
            total += size
            if p.suffix == ".npz":
                assert size <= CAP_CASE_STATUS, (p.name, size)
    assert total <= CAP_TOTAL_STATUS, total
    assert sorted(p.stem for p in GOLDEN_STATUS_DIR.glob("*.npz")) == sorted(CASES_STATUS)
    assert (sorted(p.stem for p in GOLDEN_STATUS_NOJIT_DIR.glob("*.npz"))
            == sorted(NOJIT_CASES_STATUS))
