"""Configured 3-D runs with mixing on the files of the C-grid readers: the horizontal kick and
the vertical one, with ``A_z`` as a constant and, from NEMO's W points, as a field.

The kicks have their own tests (``test_side_diffusion.py``, ``test_side_az_column.py``) and so
have the readers (``test_nemo_var_az.py``, ``test_scalar_files_cgrid.py``).  Here a run goes from
the files to its output: what is refused is refused in one text by the run and by ``kelp info``,
and a run that is cut, resumed, split or read ahead writes the bytes of the whole one.
"""
import sys
from pathlib import Path

import numba
import numpy as np
import pytest
import xarray as xr

from kelp.core.particles import ParticleStatus
from kelp.numerics.side_velocity import BED_GAP
from kelp.readers.nemo import NemoReader
from kelp.statistics import FlowSampler, open_statistics
from kelp.writers import load_trajectories
from tests._info_refusal import refusal
from tests import _mitgcm_files as mit
from tests import test_nemo_var_az as nemo
from tests._shelf_case import kelp, line
from tests.test_az_source import _change
from tests.test_mitgcm_reader import _output, _same, _track, _yaml
from tests.test_nemo_cgrid3d import D, DZ, K, NX, NY, ZW
from tests.test_scalar_files_cgrid import Case, _refused
from tests.test_side_az_column import LIGHT, STILL

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from concat_trajectories import concat_trajectories  # noqa: E402
from split_seeds import split_seeds  # noqa: E402

ALIVE = int(ParticleStatus.ALIVE)
AZ = {"enabled": True, "az_enabled": True, "var_az": "avt"}
#: both kicks, three sub-steps of the vertical one in a step of 900 s
BOTH = {**AZ, "kh_zonal": 20.0, "kh_meridional": 20.0, "az_dt_sub_max": 300.0}
CONST = {**{k: v for k, v in BOTH.items() if k != "var_az"}, "az_const": 1e-3}
#: the two files of ``A_z``, each named by a glob
W_FILES = ["x_1_*.nc", "x_2_*.nc"]
STEPS = 8


# ---------------------------------------------------------------------------
# what is refused
# ---------------------------------------------------------------------------

def _config(files, tag, *, dt=900, three_d=True, modules=None, diffusion=AZ, **time_):
    """The run of :func:`_yaml` on the files of ``test_nemo_var_az._files``."""
    data, mask = files
    return _yaml(Path(data).parent, [[3.4 * D, 2.4 * D, 5.0]], tag=tag, dt=dt, n_steps=2,
                 three_d=three_d, mesh={"type": "nemo", "meshpath": mask, "nemo_grid": "cgrid"},
                 data={"ncinput": data}, numerics={"diffusion": diffusion},
                 modules=modules or {}, time=time_)


def _everywhere(write, capsys, modules=(None, STILL)):
    """The text of ``kelp run`` and ``kelp info``, with and without a step, for every entry of
    ``modules``: it must be one, and no output exists.  ``write(tag, dt=, modules=)``: the
    configuration."""
    said = {_refused(None, write(f"r{k}{step}", dt=dt, modules=m), capsys)
            for k, m in enumerate(modules) for step, dt in (("", 900), ("_no_dt", "unset"))}
    assert len(said) == 1, said
    return said.pop()


def _first_record(files):
    """The files with their first record alone: without ``numerics.dt`` no step is known."""
    for grid in "TUV":
        path = files[0].replace("grid_T", f"grid_{grid}")
        with xr.open_dataset(path) as ds:
            ds = ds.isel(time_counter=[0]).load()
        ds.to_netcdf(path)
    return files


@pytest.mark.parametrize("case,rows,dim,depths,text", nemo.LAYOUTS)
def test_what_is_not_on_the_w_axis_is_refused_everywhere(tmp_path, capsys, case, rows, dim,
                                                         depths, text):
    """Mutant: the layout looked at only where ``kelp info`` describes the kick -> red."""
    a = nemo._values(rows) if rows else nemo._values(1)[:, 0]
    files = _first_record(nemo._files(tmp_path, a, dim=dim, depths=depths))
    said = _everywhere(lambda tag, **kw: _config(files, tag, **kw), capsys)
    assert said == f"diffusion.var_az='avt' {text}{nemo.W_POINTS}"


def test_a_missing_name_is_refused_everywhere(tmp_path, capsys):
    files = _first_record(nemo._files(tmp_path, nemo._values(K)))
    said = _everywhere(lambda tag, **kw: _config(files, tag, diffusion={**AZ, "var_az": "avs"},
                                                 **kw), capsys)
    assert said.startswith("diffusion.var_az='avs' not found in the dataset (variables: [")


def test_the_kick_in_2d_is_refused(tmp_path, capsys):
    """Without a vertical module, which has its own refusal in 2-D."""
    files = _first_record(nemo._files(tmp_path, nemo._values(K)))
    for diffusion in (AZ, CONST):
        said = _everywhere(lambda tag, **kw: _config(files, tag, three_d=False,
                                                     diffusion=diffusion, **kw), capsys, (None,))
        assert said.startswith("diffusion.az_enabled requires 3-D tracking (mode.Fdrift3D: true)")


def test_a_field_of_mitgcm_is_refused_everywhere(tmp_path, capsys):
    """A field that the files do not hold: the reader's sentence, also from a run with a vertical module
    whose step is not known."""
    b = mit.box(4.4, 0.1, 12, -0.5, 0.5, 10)
    mit.write(tmp_path, "xmitgcm", mit.uniform(0.1, 0.0), b, amp=(1.0,))
    said = _everywhere(lambda tag, dt, modules: _yaml(
        tmp_path, tag=tag, dt=dt, three_d=True, numerics={"diffusion": AZ},
        modules=modules or {}), capsys)
    assert said.startswith("MITgcm reader: diffusion.var_az: avt is not in the files of data.ncinput, which hold ")
    assert said.endswith("; take the constant az_const instead")


def _gap(folder, record):
    """Files whose ``A_z`` holds no number at two wet interfaces of ``record``, and the text."""
    a = nemo._values(K)
    for j, i in np.argwhere(nemo._columns()[0] >= 2)[[2, -3]]:
        a[record, 1, j, i] = np.nan
    return nemo._files(folder, a), (
        "diffusion.var_az='avt': 2 wet cells have no value at an interface above their sea floor "
        f"in the record of 2020-01-01T{record:02}:00:00")


@pytest.mark.parametrize("record,time_", [(0, {}), (1, {"num_runs": 2, "run_interval": 1})])
def test_a_gap_in_a_starting_record(tmp_path, capsys, record, time_):
    """Refused before any output, also when only the second realization starts there.
    Mutant: the values not looked at before the run -> its output file exists."""
    files, text = _gap(tmp_path, record)
    said = _everywhere(lambda tag, **kw: _config(files, tag, **time_, **kw), capsys,
                       (None, LIGHT, STILL))
    assert said.startswith(text)


@pytest.mark.parametrize("modules", [None, STILL])
def test_a_gap_in_a_later_record(tmp_path, modules):
    """The run stops when it reads the record, with the text of a starting one; what it wrote
    before that can be read."""
    files, text = _gap(tmp_path, 2)
    path = _config(files, "late", modules=modules, n_steps=STEPS)
    assert kelp("info", path).code == 0
    with refusal(ValueError) as err:
        kelp("run", path)
    assert str(err.value).startswith(text)
    z = load_trajectories(str(tmp_path / "late.zarr"))["z"]
    assert np.isfinite(z[:, :4]).all() and np.ptp(z[:, :4]) > 0


# ---------------------------------------------------------------------------
# one run with both kicks, and the ways to make it
# ---------------------------------------------------------------------------

STATISTICS = {
    "windows": {"hour": {"every_days": 1.0 / 24.0}}, "depth_bins": {"layers": ZW.tolist()},
    "grids": {"cells": {"lonlat": {"lon": [0.0, 0.8, D], "lat": [0.0, 0.4, D]}}},
    "items": [{"name": "fates", "type": "budget", "by": ["window"], "window": "hour"},
              {"name": "where", "type": "counts", "by": ["cell", "depth"], "grid": "cells",
               "depth_bins": "layers"}]}


@pytest.fixture(scope="module")
def basin(tmp_path_factory):
    """A closed NEMO basin with partial cells and a current; T, S and ``avt`` in grid_T, and in
    files of their own.  120 particles between the surface and the floor, half a cell away from
    the west and the south wall: land in the first column or row of a raster is no cell of the
    mesh, and a kick beyond the mesh ends the particle."""
    rng = np.random.default_rng(12)
    case = Case(tmp_path_factory.mktemp("basin") / "run", "nemo",
                bottom=rng.uniform(2.0, DZ, (NY, NX)))
    case.write("x_1_grid_W.nc", ["avt"], slice(0, 2))
    case.write("x_2_grid_W.nc", ["avt"], slice(2, None), epoch="2019-12-25")
    case.write("TS.nc", case.scalars)
    lon, lat = rng.uniform((0.05, 0.05), (0.8, 0.4), (120, 2)).T
    case.seeds = np.column_stack([lon, lat, rng.uniform(0.0, 1.0, 120) * _floor(case, lon, lat)])
    return case


def _at(raster, lon, lat):
    """The values of a raster of T points in the cells that hold the points."""
    return raster[(np.floor(lat / D) + 1).astype(int), (np.floor(lon / D) + 1).astype(int)]


def _floor(case, lon, lat):
    return _at(case.floor, lon, lat)


def _path(case, tag, *, main="main", scalars=("TS.nc", *W_FILES), diffusion=BOTH, **sections):
    """The configuration of a run of ``case``, its output in one NetCDF file."""
    path = case.config(tag, main, list(scalars), numerics={"diffusion": diffusion})
    sections["data"] = {"output_path": f"{tag}.nc", **sections.get("data", {})}
    return _change(path, **sections)


def _run(case, tag, **kw):
    return _track(_path(case, tag, **kw))[0]


@pytest.fixture(scope="module")
def whole(basin):
    """The run itself, all variables from their own files."""
    return _run(basin, "whole")


def test_nemo_run_with_both_kicks(basin, whole):
    """No particle is lost or lies under the bed of its cell; it carries T and S of that cell at its
    depth; the statistics count each one at every step; the output says how it was mixed."""
    path = _path(basin, "stats", statistics=STATISTICS)
    ran = kelp("run", path)
    assert ran.code == 0
    assert line(ran.out, "Particles at end:") == "Particles at end: alive 120"
    out = _output(path)[0]
    _same(out, whole)
    lon, lat, z = out["lon"], out["lat"], out["z"]
    assert lon.shape == (120, STEPS) and (out["status"] == ALIVE).all()
    floor = _floor(basin, lon, lat)
    assert (z <= floor - BED_GAP).all() and (z >= 0.0).all()
    still = _run(basin, "still", diffusion={"enabled": False})
    assert np.median(np.abs(z - still["z"])) > 0.5
    # T and S between the two records of the hour, in the cell of the particle on the line
    # between the centres of its layer and of the next one that is open
    r, a = np.divmod(np.arange(1, STEPS + 1) / 4.0, 1.0)
    r = r.astype(int)
    j, i = (np.floor(p / D).astype(int) + 1 for p in (lat, lon))
    k = np.floor(z / DZ).astype(int)
    centre = lambda n: n * DZ + 0.5 * np.minimum(DZ, floor - n * DZ)
    near = np.where(z < centre(k), k - 1, k + 1)
    near = np.where((near < 0) | (near * DZ >= floor), k, near)
    by = np.where(near == k, 0.0, (z - centre(k)) / np.where(near == k, 1.0, centre(near) - centre(k)))
    for name in basin.scalars:
        f = basin.full[name].values
        a_k, a_near = ((1 - a) * f[r, n, j, i] + a * f[r + 1, n, j, i] for n in (k, near))
        np.testing.assert_allclose(out[name], a_k + by * (a_near - a_k), rtol=1e-6)

    items = open_statistics(str(basin.folder / "stats_stats.zarr")).items
    fates = items["fates"]["count"]                  # a step that ends on the hour opens it
    for row in (fates.sum("status"), fates.sel(status="alive")):
        np.testing.assert_array_equal(row, [3 * 120, 4 * 120, 120])
    counts = np.zeros((4, 8, K), int)
    np.add.at(counts, (j - 1, i - 1, k), 1)
    np.testing.assert_array_equal(np.squeeze(items["where"]["count"].values).reshape(-1, K),
                                  counts.reshape(-1, K))

    with xr.open_dataset(basin.folder / "stats.nc", decode_times=False) as ds:
        attrs = ds.attrs
    want = {"diffusion_enabled": 1, "diffusion_scheme": "uniform", "diffusion_kh_zonal": 20.0,
            "diffusion_kh_meridional": 20.0, "diffusion_composition": "split",
            "diffusion_az_enabled": 1, "diffusion_az_const": 0.0, "diffusion_var_az": "avt",
            "diffusion_az_n_sub": 3, "partial_cells": "shrunk"}
    assert {k: attrs[k] for k in want} == want
    assert attrs["mesh_layout"] and not any(k.startswith("column_") for k in attrs)


def test_seeds_without_water_under_mixing(basin):
    """The message on such seeds does not promise that they never move: the one below the floor
    comes to the bed and is mixed from there, the one on land ends where it is."""
    lon, lat = 2.4 * D, 1.6 * D
    floor = _floor(basin, lon, lat)
    seeds = np.array([[lon, lat, floor + 4.0], [8.5 * D, lat, 3.0]])
    path = _path(basin, "dry", numerics={"diffusion": {**CONST, "az_const": 1e-2}})
    np.savetxt(path.with_suffix(".dat"), seeds, fmt="%.17g")
    said = [w for w in kelp("run", path).warned if "seeds lie on land" in w]
    assert len(said) == 1 and "2 of 2 seeds" in said[0]
    assert "without a physics module and without diffusion they never move" in said[0]
    out = _output(path)[0]
    assert (out["status"][0] == 1).all() and (out["status"][1] == 3).all()
    assert (out["z"][0] <= floor - BED_GAP).all() and np.ptp(out["z"][0]) > 0.1
    for name, at in zip(("lon", "lat", "z"), seeds[1]):
        np.testing.assert_allclose(out[name][1], at, rtol=1e-13)


# -- the same run -------------------------------------------------------------------------------

def test_a_field_from_its_own_file_is_the_same_run(basin, whole):
    """``A_z`` in grid_T against two grid_W files given as a list of two globs."""
    _same(_run(basin, "joined", main="all", scalars=()), whole)


def test_kick_off_reads_nothing(basin, monkeypatch):
    """A name that no file holds, with the vertical kick switched off."""
    monkeypatch.setattr(NemoReader, "_az_field", staticmethod(
        lambda *args: pytest.fail("the field was read")))
    off = {**BOTH, "az_enabled": False}
    out = [_run(basin, tag, scalars=["TS.nc"], diffusion=diffusion) for tag, diffusion in (
        ("named", {**off, "var_az": "avs"}), ("unnamed", {**off, "var_az": None}),
        ("no_kick", {"enabled": False}))]
    _same(out[0], out[1])
    assert (out[0]["lon"] != out[2]["lon"]).mean() > 0.9        # a few kicks are not done


@pytest.mark.parametrize("size,background", [(1, 1), (3, 0), (3, 1)])
def test_the_field_through_prefetch(basin, whole, size, background):
    """``whole`` reads one record at a time, when it needs it."""
    _same(_run(basin, f"ahead_{size}{background}", numerics={
        "prefetch_size": size, "prefetch_background": background}), whole)


def test_the_field_through_the_shared_cache(basin, whole, monkeypatch):
    """The run that fills the cache, and one that takes every record from it: of the files it
    reads the starting record alone, for the check before the run."""
    calls = []
    read = NemoReader._az_field
    monkeypatch.setattr(NemoReader, "_az_field", staticmethod(
        lambda *args: calls.append(args[1]) or read(*args)))
    shared = {"shared_fields_dir": str(basin.folder / "cache"), "shared_fields_generation": "one"}
    _same(_run(basin, "writes", numerics=shared), whole)
    assert calls[0] == 0 and sorted(calls[1:]) == [0, 1, 2, 3]
    calls.clear()
    _same(_run(basin, "reads", numerics=shared), whole)
    assert calls == [0]


@pytest.mark.parametrize("modules", [None, STILL])
def test_cut_resumed_sharded_threads(basin, whole, modules):
    """One thread, a run cut after five steps and resumed, and two shards joined, with the
    vertical kick in the step function and in the column step."""
    name = "cut" if modules is None else "still"
    numba_threads = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        one = _run(basin, f"{name}_one", modules=modules or {})
    finally:
        numba.set_num_threads(numba_threads)
    for key in ("lon", "lat", "z", "status", *basin.scalars):
        np.testing.assert_array_equal(one[key], whole[key], err_msg=key)

    path = _path(basin, f"{name}_cut", modules=modules or {})
    codes = [kelp("run", path, "--resume", "--stop-every", "5").code for _ in range(2)]
    assert codes == [75, 0]
    _same(_output(path)[0], one)

    parts = []
    for k, seeds in enumerate(split_seeds(path.with_suffix(".dat"), 2,
                                          outdir=basin.folder / f"{name}_shards")):
        part = _path(basin, f"{name}_{k}", modules=modules or {},
                     data={"inicloud": str(seeds), "output_path": f"{name}_{k}.zarr"})
        assert kelp("run", part).code == 0
        parts.append(part.with_suffix(".zarr"))
    joined = basin.folder / f"{name}_joined.zarr"
    concat_trajectories(parts, joined)
    _same(load_trajectories(str(joined)), one)


def test_a_resumed_job_keeps_its_files(basin):
    """The numbers of ``A_z`` move the particles: another file of theirs is another run."""
    basin.write("again.nc", ["avt"])
    path = _path(basin, "other", scalars=["TS.nc", "again.nc"])
    assert kelp("run", path, "--resume", "--stop-every", "5").code == 75
    _change(path, data={"ncinput_scalars": ["TS.nc", *W_FILES]})
    with refusal(ValueError, match="ncinput_scalars"):
        kelp("run", path, "--resume", "--stop-every", "5")


def _realizations(path, n=2):
    return [load_trajectories(str(path.with_name(f"{path.stem}_r{k}.nc"))) for k in range(n)]


def test_two_realizations_and_backward(basin, whole):
    """Two draws of one run differ, the first is the run alone, and each repeats itself.  A
    backward run with kicks of kilometres ends too."""
    twice = {"num_runs": 2, "run_interval": 0}
    first, again = (_path(basin, tag, time=twice) for tag in ("first", "again_first"))
    for path in (first, again):
        assert kelp("run", path).code == 0
    a, b = _realizations(first), _realizations(again)
    for x, y in zip(a, b):
        _same(x, y)
    _same(a[0], whole)
    assert (a[0]["lon"] != a[1]["lon"]).mean() > 0.9 and (a[0]["z"] != a[1]["z"]).any(axis=1).all()

    back = _path(basin, "back", mode={"time_dir": -1.0}, diffusion={**BOTH, "kh_zonal": 1e4,
                                                                    "kh_meridional": 1e4},
                 time={"start_time_idx": 2, "num_runs": 2, "run_interval": 1})
    ran = kelp("run", back)
    assert ran.code == 0
    for out in _realizations(back):
        on = out["status"] == ALIVE             # kicks of kilometres also pass the west wall
        assert on.mean() > 0.5
        assert (out["z"][on] <= _floor(basin, out["lon"][on], out["lat"][on]) - BED_GAP).all()


def test_flow_sampler_with_diffusion(basin):
    """The velocities are those of the configuration without diffusion; what a run refuses is
    refused in the run's text."""
    dated = {"start_date": "2020-01-01T00:00", "start_time_idx": None}
    lon, lat, z = basin.seeds.T
    got = []
    for tag, diffusion in (("mixed", BOTH), ("calm", {"enabled": False})):
        with FlowSampler(str(_path(basin, tag, diffusion=diffusion, time=dated))) as sampler:
            got.append(sampler.velocity(lon, lat, z, release_sec=4500.0))
    for a, b in zip(*got):
        np.testing.assert_array_equal(a, b)
    assert np.abs(got[0][0]).max() > 0.1
    path = _path(basin, "uneven", diffusion={**BOTH, "kh_meridional": 5.0}, time=dated)
    with refusal(NotImplementedError) as run:
        kelp("run", path)
    with pytest.raises(NotImplementedError) as sampled:
        FlowSampler(str(path))
    assert str(sampled.value) == str(run.value)
    assert "kh_zonal != kh_meridional in 3-D (20 and 5 m2/s" in str(run.value)


# ---------------------------------------------------------------------------
# a floor below the last interface of the table
# ---------------------------------------------------------------------------

def test_a_last_layer_thicker_than_the_table_in_a_run(tmp_path):
    """Particles in the lowest 30 % of a cell that reaches 5 m below the table, with both kicks:
    one more interface for ``A_z`` in the run, in the column step and in ``kelp info``."""
    nl, bottom = nemo._columns()
    nl[3, 4], bottom[3, 4] = K, 1.5 * DZ
    files = nemo._files(tmp_path, nemo._values(K), nl=nl, e3b=bottom)
    rng = np.random.default_rng(6)
    seeds = np.column_stack([rng.uniform(3.02 * D, 3.98 * D, 60),
                             rng.uniform(2.02 * D, 2.98 * D, 60), rng.uniform(50.5, 54.99, 60)])
    runs = []
    for tag, modules in (("plain", None), ("still", STILL)):
        path = _config(files, tag, modules=modules, diffusion=BOTH, n_steps=STEPS)
        np.savetxt(path.with_suffix(".dat"), seeds, fmt="%.17g")
        assert kelp("info", path).code == 0
        runs.append(_track(path)[0])
    plain, still = runs
    for name in ("lon", "lat", "z", "status"):
        np.testing.assert_array_equal(still[name], plain[name], err_msg=name)
    assert (plain["status"] == ALIVE).all()
    floor = _at(ZW[nl - 1] + bottom, plain["lon"], plain["lat"])
    assert (plain["z"] <= floor - BED_GAP).all() and (plain["z"][:, -1] > ZW[-1]).sum() > 5
    assert (np.abs(plain["z"][:, 0] - seeds[:, 2]) > 0.01).mean() > 0.9


# ---------------------------------------------------------------------------
# MITgcm
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module", params=("xmitgcm", "gluemncbig"))
def box(tmp_path_factory, request):
    return Case(tmp_path_factory.mktemp("box") / "run", request.param)


def test_mitgcm_run_with_constant_az(box):
    """Both kicks with a constant ``A_z``, the temperature from a file of its own: the run on one
    file, no particle under its bed or lost, and other ways than without the kicks."""
    b, rng = box.box, np.random.default_rng(14)
    lon, lat = rng.uniform((4.7, -0.3), (5.3, 0.3), (80, 2)).T

    def floor(lon, lat):
        i = np.floor((lon - b.west) / b.dlon).astype(int)
        j = np.searchsorted(b.edges, lat, side="right") - 1
        lev = b.levels[j, i]
        return np.where(lev > 0, mit.ZW[lev - 1] + b.share[j, i] * mit.DZ[lev - 1], 0.0)
    box.seeds = np.column_stack([lon, lat, rng.uniform(0.0, 1.0, 80) * floor(lon, lat)])
    box.seeds = box.seeds[box.seeds[:, 2] > 0]              # not on the island
    box.write("scalars.nc", box.scalars)
    out = [_run(box, tag, main=main, scalars=scalars, diffusion=diffusion)
           for tag, main, scalars, diffusion in (("one", "all", (), CONST),
                                                 ("own", "main", ("scalars.nc",), CONST),
                                                 ("calm", "all", (), {"enabled": False}))]
    _same(out[1], out[0])
    mixed, calm = out[1:]
    assert np.isfinite(mixed[box.scalars[0]]).all()
    assert (mixed["status"] == ALIVE).all()
    assert (mixed["z"] <= floor(mixed["lon"], mixed["lat"]) - BED_GAP).all()
    # sqrt(2 A_z t) = 3.8 m after the 8 steps
    assert 2.0 < np.std((mixed["z"] - calm["z"])[:, -1]) < 6.0
