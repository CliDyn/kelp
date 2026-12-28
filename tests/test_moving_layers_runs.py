"""Whole runs on NEMO files whose layers move: from the configuration to the output, cut and
resumed, in shards, read ahead and from the shared cache, backward and over the seam of a cycle;
and what the output, the run record and the merge say about the layers.

The basin and its tide are those of ``tests/_moving_layers.py``.  Each test names in its docstring
the change of the source (mutant) that turns it red."""
import json
import sys
from pathlib import Path

import netCDF4
import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.core.config import load_config
from kelp.core.particles import ParticleStatus
from kelp.numerics.side_velocity import BED_GAP
from kelp.statistics import open_statistics
from kelp.statistics.merge import concat_statistics
from kelp.tracking import run_tracking
from kelp.writers import load_trajectories
from tests._info_refusal import refusal
from tests._moving_layers import D, DZ, K, nemo_files
from tests._resume_helpers import (assert_runs_equal, assert_stores_bitwise, jobs, move_outputs,
                                   read_store, uncut)
from tests._shelf_case import kelp
from tests.test_az_source import _change
from tests.test_moving_layers_column import _files
from tests.test_moving_layers_core import _uneven
from tests.test_side_modules import _sinking
from tests.test_statistics_format2_chain import assert_content_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from concat_trajectories import concat_trajectories  # noqa: E402
from split_seeds import split_seeds  # noqa: E402

ALIVE, SETTLED = int(ParticleStatus.ALIVE), int(ParticleStatus.SETTLED)
HOUR, DT, STEPS = 3600.0, 900.0, 12
#: J of the western half at the four hourly records
TIDE = (1.0, 1.08, 0.94, 1.02)
#: both kicks, with A_z as a field of the files
MIXING = {"enabled": True, "scheme": "uniform", "kh_zonal": 5.0, "kh_meridional": 5.0, "seed": 3,
          "az_enabled": True, "var_az": "avt", "az_dt_sub_max": 300.0}
STATISTICS = {
    "variables": ["thetao"], "quantities": {"thetao": {"quantum": 0.001, "max": 50.0}},
    "depth_bins": {"layers": [0.0, 10.0, 25.0, 70.0]},
    "grids": {"cells": {"lonlat": {"lon": [0.0, 0.8, D], "lat": [0.0, 0.4, D]}}},
    "items": [{"name": "flow", "type": "sums", "by": ["cell", "depth"], "grid": "cells",
               "depth_bins": "layers", "quantities": ["u", "v", "thetao"], "products": [["u", "v"]]}]}
#: a run with everything that reads the thickness of a layer
FULL = {"numerics": {"diffusion": MIXING}, "mode": {"sample_vars": ["thetao"]},
        "modules": _sinking(3e-3, "to_settled"), "statistics": STATISTICS}
Z_COMMENT = "metres below the moving surface"


@pytest.fixture(scope="module", autouse=True)
def _drivers(tmp_path_factory):
    """One folder of generated drivers for the module."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        yield


def _seeds(n=60, depth=0.9):
    """Points of the basin, from the surface to ``depth`` of the shallowest column."""
    rng = np.random.default_rng(4)
    return np.column_stack([rng.uniform(0.02, 0.78, n), rng.uniform(0.02, 0.38, n),
                            rng.uniform(0.0, depth * 3 * DZ, n)])


def _yaml(folder, files, tag="run", *, steps=STEPS, start=0, seeds=None, ext="zarr", **sections):
    """The configuration ``<tag>.yaml`` in ``folder``; ``sections`` are merged into its own."""
    folder.mkdir(exist_ok=True)
    np.savetxt(folder / f"{tag}.dat", _seeds() if seeds is None else seeds, fmt="%.17g")
    doc = {"mode": {"Fdrift2D": False, "Fdrift3D": True, "track_failure_reason": True},
           "numerics": {"dt": DT, "integrator": "rk4", "temporal_interp": True},
           "mesh": {"type": "nemo", "meshpath": files.mesh, "nemo_grid": "cgrid"},
           "data": {"ncinput": files.data, "inicloud": f"{tag}.dat", "time_averaging": "instant",
                    "output_path": f"{tag}.{ext}"},
           "time": {"start_time_idx": start, "n_steps": steps}}
    for name, block in sections.items():
        doc[name] = {**doc.get(name, {}), **block}
    path = folder / f"{tag}.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def _record(store):
    return json.loads(read_store(store)[0]["kelp_run_record"])


def _same_values(got, want):
    a, b = (dict(load_trajectories(str(p))) for p in (got, want))
    assert sorted(a) == sorted(b)
    for name in b:
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)


@pytest.fixture(scope="module")
def tide(tmp_path_factory):
    """Files of three hours of tide over partial cells, with ``avt``; no ``e3u``, ``e3v``."""
    nl, e3b = _uneven()
    k = np.array([0.0, 6e-3, 2e-2, 1e-2, 4e-3])[:, None, None]
    folder = tmp_path_factory.mktemp("tide")
    files = nemo_files(folder, stretch=TIDE, records=len(TIDE), side=None, nlev=nl, e3b=e3b)
    ds = xr.load_dataset(files.data)
    ds["avt"] = ("time_counter", "depthw", "y", "x"), np.broadcast_to(
        k, ds["thetao"].shape).copy(), {"units": "m2/s"}
    ds.to_netcdf(files.data)
    return files


@pytest.fixture(scope="module")
def whole(tide, tmp_path_factory):
    """The full run in one go; the configuration stays beside the folder ``whole`` of its output."""
    folder = tmp_path_factory.mktemp("full")
    path = _yaml(folder, tide, "out", **FULL)
    uncut(path)
    move_outputs(folder, folder / "whole")
    return path


# ---------------------------------------------------------------------------
# what a run says about its layers
# ---------------------------------------------------------------------------

def test_the_output_says_that_the_layers_move(whole):
    """The attributes of the store, the comment of ``z``, and both records; and the run meets what
    the other tests need: water of another depth, grains on the bed and in the water.
    Mutants: the attributes, the comment or the entry of the record not written."""
    store = whole.parent / "whole" / "out.zarr"
    attrs, variables = read_store(store)
    assert attrs["moving_layers"] == "yes" and attrs["side_thickness"] == "layer"
    assert Z_COMMENT in variables["z"][0]["comment"]
    record = _record(store)
    assert record["resolved"]["moving_layers"] == "layer"
    assert not {"moving_layers", "nemo_side_thickness"} & set(record["run"]["mesh"])
    text = open_statistics(str(store.with_name("out_stats.zarr"))).attrs["compat"]["resolved"]["text"]
    assert json.loads(text)["moving_layers"] == "layer"
    status = variables["status"][1]
    assert 5 < (status[:, -1] == SETTLED).sum() < 55 and set(np.unique(status)) == {ALIVE, SETTLED}


@pytest.mark.parametrize("case", ["off", "rest"])
def test_off_and_rest_are_1_5_0(tmp_path, case):
    """``moving_layers: off`` on files whose layers move, and ``auto`` on files with an ``e3t``
    that stands still, against files without any thickness: all numbers, flags, attributes and
    statistics, and the run record, which names the option only where it is set.
    Mutants: the option in every record; layers at rest taken as moving with J = 1."""
    stretch = TIDE if case == "off" else [1.0] * len(TIDE)
    nl, e3b = _uneven()
    paths = []
    for name in ("with", "without"):
        folder = tmp_path / name
        folder.mkdir()
        files = _files(folder, stretch=stretch, nlev=nl, e3b=e3b, avt=5e-3)
        assert "e3t" in xr.open_dataset(files.data)
        if name == "without":
            for g, e3 in (("T", "e3t"), ("U", "e3u"), ("V", "e3v")):
                file = files.data.replace("grid_T", f"grid_{g}")
                xr.load_dataset(file).drop_vars(e3).to_netcdf(file)
        more = {"mesh": {"moving_layers": "off"}} if (case, name) == ("off", "with") else {}
        paths.append(_yaml(folder, files, **FULL, **more))
        uncut(paths[-1])
    got, want = (p.with_name("run.zarr") for p in paths)
    assert_stores_bitwise(got, want, skip_attrs=("kelp_run_record",))
    assert_content_equal(got.with_name("run_stats.zarr"), want.with_name("run_stats.zarr"))
    records = []
    for store in (got, want):
        record = _record(store)
        assert record.pop("data_stat")
        records.append(json.loads(json.dumps(record).replace(str(store.parent), "")))
    if case == "off":
        assert records[0]["run"]["mesh"].pop("moving_layers") == "off"
    assert records[0] == records[1]
    assert not {"moving_layers", "nemo_side_thickness"} & set(records[1]["run"]["mesh"])
    assert not any("moving" in name or name == "side_thickness" for name in read_store(got)[0])


# ---------------------------------------------------------------------------
# one run, made in other ways
# ---------------------------------------------------------------------------

def test_cut_and_resumed(whole):
    """Cut between two records (after steps 2 and 7 of four an hour) and gone on from the restart
    file: trajectories, statistics and the last restart are those of the uncut run, bit for bit.
    Mutant: at the last step of a job the J of its start is used for the end."""
    assert jobs(whole, (2, 7)) == [75, 75, 0]
    assert_runs_equal(whole.parent, whole.parent / "whole")
    move_outputs(whole.parent, whole.parent / "cut")


def test_shards(tide, whole):
    """Two halves of the seeds, joined by the tools of the package: the numbers, the statistics and
    what the store says about its layers."""
    folder, full = whole.parent, whole.parent / "whole"
    parts = []
    for k, seeds in enumerate(split_seeds(whole.with_suffix(".dat"), 2, outdir=folder / "seeds")):
        path = _yaml(folder / "parts", tide, f"part_{k}", **FULL)
        _change(path, data={"inicloud": str(seeds)})
        assert kelp("run", path).code == 0
        parts.append(path.with_suffix(".zarr"))
    joined = folder / "parts" / "joined.zarr"
    concat_trajectories(parts, joined)
    _same_values(joined, full / "out.zarr")
    attrs, variables = read_store(joined)
    assert (attrs["moving_layers"], attrs["side_thickness"]) == ("yes", "layer")
    assert Z_COMMENT in variables["z"][0]["comment"]
    stats = folder / "parts" / "joined_stats.zarr"
    concat_statistics([str(p.with_name(f"{p.stem}_stats.zarr")) for p in parts], str(stats),
                      kind="shards")
    assert_content_equal(stats, full / "out_stats.zarr")


def test_shards_with_other_layers_are_not_joined(tide, tmp_path):
    """One shard with moving layers and one with the layers at rest, and one with another rule
    for the sides.  Mutant: either attribute not written."""
    parts = []
    for k, mesh in enumerate(({}, {"moving_layers": "off"}, {"nemo_side_thickness": "column"})):
        path = _yaml(tmp_path, tide, f"part_{k}", steps=2, mesh=mesh)
        assert kelp("run", path).code == 0
        parts.append(path.with_suffix(".zarr"))
    for other, name in ((parts[1], "moving_layers"), (parts[2], "side_thickness")):
        with pytest.raises(ValueError, match=f"attr '{name}'"):
            concat_trajectories([parts[0], other], tmp_path / "joined.zarr", check_order=False)


def test_read_ahead_and_shared_fields(tide, whole):
    """Three records ahead in the background; and from the shared cache, by the run that fills it
    and by one that takes every record from it.
    Mutants: ``stretch`` not among the shared fields, or not put back when they are read."""
    folder, want = whole.parent, whole.parent / "whole" / "out.zarr"
    ahead = {"prefetch_size": 3, "prefetch_background": True}
    cache = {"shared_fields_dir": str(folder / "cache"), "shared_fields_generation": "one"}
    for tag, more in (("ahead", ahead), ("fills", {**ahead, **cache}), ("takes", {**ahead, **cache})):
        path = _yaml(folder / "ahead", tide, tag, ext="nc", **{
            **FULL, "numerics": {**FULL["numerics"], **more}})
        assert kelp("run", path).code == 0
        _same_values(path.with_suffix(".nc"), want)
        assert_content_equal(path.with_name(f"{tag}_stats.zarr"), want.with_name("out_stats.zarr"))
    assert list((folder / "cache").rglob("*stretch*"))


# ---------------------------------------------------------------------------
# backward, and over the seam of a cycle
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("way", ["backward", "cycle"])
def test_backward_and_cycle(tmp_path, way):
    """The water comes in evenly over the depth, so a particle keeps its place among the layers:
    ``z / J`` is the seed's at every record, with the J of the files at that time, blended between
    the last and the first record at the seam.  Backward from the last record to the first; forward
    and backward over the seam, in one go and cut inside it.  The thickness of the sides comes from
    the files here, the output is NetCDF.
    Mutants: at the end of a step the J of its start, or of the record ahead; the time of the end not
    wrapped at the seam, or taken against the direction."""
    files = nemo_files(tmp_path, stretch=TIDE, records=len(TIDE), side="files")
    seeds = _seeds(depth=1.1)
    runs = {"backward": [(-1, 3, {})],
            "cycle": [(1, 2, {"on_exhausted": "cycle"}), (-1, 1, {"on_exhausted": "cycle"})]}[way]
    for sign, start, more in runs:
        path = _yaml(tmp_path / f"to{sign}", files, "out", start=start, seeds=seeds, ext="nc",
                     mode={"time_dir": float(sign)}, time=more)
        uncut(path)
        store = path.with_suffix(".nc")
        attrs, variables = read_store(store)
        assert (attrs["moving_layers"], attrs["side_thickness"]) == ("yes", "files")
        assert Z_COMMENT in variables["z"][0]["comment"]
        out = load_trajectories(str(store))
        assert (out["status"] == ALIVE).all() and out["z"].shape == (len(seeds), STEPS)

        def J(hours, lon, lat):
            j, i = np.floor(lat / D).astype(int) + 1, np.floor(lon / D).astype(int) + 1
            k = np.floor(hours).astype(int)
            a, b = (files.stretch[(k + n) % len(TIDE), j, i] for n in (0, 1))
            return a + (b - a) * (hours - k)
        hours = start + sign * np.arange(1, STEPS + 1) * DT / HOUR
        now = J(hours, out["lon"], out["lat"])
        assert np.ptp(now, axis=1).min() > 0.05
        level = seeds[:, 2] / J(np.array(float(start)), seeds[:, 0], seeds[:, 1])
        np.testing.assert_allclose(out["z"] / now, np.repeat(level[:, None], STEPS, 1),
                                   rtol=0, atol=1e-9)
        assert (out["z"] <= now * K * DZ - BED_GAP).all()
        if way == "cycle":
            move_outputs(path.parent, path.parent / "whole")
            assert jobs(path, (6,)) == [75, 0]                      # the seam: steps 5 to 8
            assert_runs_equal(path.parent, path.parent / "whole")


# ---------------------------------------------------------------------------
# another run
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("option,value", [("moving_layers", "off"), ("nemo_side_thickness", "column")])
def test_resume_refuses_a_change(tide, tmp_path, option, value):
    """A checkpoint of a run with moving layers is not continued with the layers at rest, nor
    with another rule for the sides, and a completed run is not taken for the changed one.
    Mutant: the option left out of the record also where it is set."""
    path = _yaml(tmp_path, tide, steps=4, ext="nc")
    said = rf"run\.mesh\.{option}: .*absent.*'{value}'|run\.mesh\.{option}: .*'{value}' now"
    for codes in ([75], [0]):
        ran = kelp("run", path, "--resume", *(["--stop-every", "2"] if codes == [75] else []))
        assert [ran.code] == codes
        _change(path, mesh={option: value})
        with refusal(ValueError, match=said):
            kelp("run", path, "--resume")
        _change(path, mesh={option: None})
    ran = kelp("run", path, "--resume")
    assert ran.code == 0 and "nothing to do" in ran.out


@pytest.mark.parametrize("interp,rule", [("leastsq", "linear in depth"), ("nearest", "cell and layer value")])
def test_the_run_tells_how_it_samples(tide, tmp_path, interp, rule):
    """The printed line, the attribute and the record name the rule in depth, and a checkpoint of
    1.5.0, whose record has the bare option, is not continued.  Red on 1.5.0 (no attribute); with
    the record as it was the checkpoint is continued under the other rule."""
    path = _yaml(tmp_path, tide, steps=4, ext="nc", mode={"sample_vars": ["thetao"], "uv_vertical": "linear"},
                 numerics={"sample_interp": interp})
    ran = kelp("run", path, "--resume", "--stop-every", "2")
    assert ran.code == 75 and f"(method={rule})" in ran.out
    attrs = read_store(path.with_suffix(".nc"))[0]
    assert (attrs["sample_interp"], attrs["uv_vertical"]) == (rule, "linear")
    for file, name in (("run_restart.nc", "restart_run_record"), ("run.nc", "kelp_run_record")):
        with netCDF4.Dataset(path.with_name(file), "a") as ds:
            record = json.loads(ds.getncattr(name))
            assert record["resolved"]["sample_interp"] == rule
            record["resolved"]["sample_interp"] = interp
            ds.setncattr(name, json.dumps(record, sort_keys=True, separators=(",", ":")))
    with refusal(ValueError, match=rf"resolved\.sample_interp: '{interp}' in the checkpoint, '{rule}' now"):
        kelp("run", path, "--resume")


# ---------------------------------------------------------------------------
# beaching
# ---------------------------------------------------------------------------

def test_a_stranded_particle_keeps_its_share_of_the_column(tmp_path):
    """Nothing flows through the layers of a flat basin, so every particle keeps ``z / (J H0)``:
    one that strands at high water and returns at low water too.
    Mutant: the depth of a stranded particle kept in metres -> some return below the floor."""
    files = nemo_files(tmp_path, stretch=[1.0, 1.15, 1.0, 0.8, 0.9], records=5, current=0.05)
    path = _yaml(tmp_path, files, steps=24, seeds=_seeds(500, 1.3), numerics={
        "dt": 600.0, "output_freq": 6, "beaching": {
            "enabled": True, "criteria": ["on_failure", "stochastic"], "t_beach": 1800.0,
            "resuspension": "stochastic", "t_resuspend": 3600.0}})
    run_tracking(load_config(str(path)))
    out = dict(load_trajectories(str(tmp_path / "run.zarr")))
    lon, lat, z, status = (np.asarray(out[k]) for k in ("lon", "lat", "z", "status"))
    i, j = (np.floor(a / 0.1).astype(int) + 1 for a in (lon, lat))
    share = z / files.stretch[np.arange(1, 5), j, i]
    beached, alive = (status == ParticleStatus[n] for n in ("BEACHED", "ALIVE"))
    assert (beached[:, :-1] & alive[:, 1:]).any(axis=1).sum() > 20 and (beached | alive).all()
    np.testing.assert_allclose(share, np.broadcast_to(_seeds(500, 1.3)[:, 2:], share.shape),
                               rtol=1e-9)
