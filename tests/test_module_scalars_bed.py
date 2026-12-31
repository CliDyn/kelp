"""The scalars a module reads near the bed of a z-level mesh.

A store of a z-level model holds something below the bed of every column shallower than the level
table: no data, a fill value or zero.  A module reads the last wet layer of a node down to its bed
and nothing from below it (``hold_bed`` of ``numerics/sampling.py``), so a grain that sinks by a
settling law passes the lower half of the bottom layer with the water of that layer and settles.

* Configured runs on FESOM2 meshes whose bed lies above the deepest level, flat and sloping, with
  and without ``A_z``: the step of settling, no invalid sample, and the same run whatever the store
  holds below the bed; resumed runs and shards; ``max_levels``; a partial bottom cell that reaches
  into the next, dry layer.
* A wet layer without data is still counted, and the scalars sampled along the trajectories keep
  their own rule beside the module.
* The same rule for a stream on the mesh of the run.
* The limits of the columns and the four horizontal methods against a plain reference.

Each test but one guard names in its docstring the mutant of the source that turns it red.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.core.particles import ParticleStatus
from tests import _column_mesh as cm
from tests import _column_runs as cr
from tests import _fouling_runs as fr
from tests import _resume_helpers as rh
from tests import _seawater_reference as ref
from tests.test_buoyancy_v3_runs import _cli, _quietly, _shards, _utils

SETTLED, ALIVE = int(ParticleStatus.SETTLED), int(ParticleStatus.ALIVE)
HOUR = 3600.0
LEVELS = np.arange(0.0, 101.0, 10.0)                     # 10 layers of 10 m
MIDS = 0.5 * (LEVELS[:-1] + LEVELS[1:])
TEMP, SALT = 10.0, 35.0
#: a grain 3 kg/m3 above the density of the water, about 1.5 m per hour
GRAIN = {"a": 5e-4, "b": 5e-4, "c": 5e-4, "rho_p": 1030.0}
#: what the store holds below the bed
BELOW = {"filled": None, "nan": np.nan, "zero": 0.0, "fill": 9.96921e36}
COUNTERS = ("buoyancy_invalid_ts_steps", "buoyancy_layer_cross_steps")


@pytest.fixture(autouse=True, scope="module")
def generated(tmp_path_factory):
    """The drivers of every run of this file go into one folder of the test session."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        yield


# ---------------------------------------------------------------------------
# the case
# ---------------------------------------------------------------------------

def _slope(lon, lat):
    """The bed on interfaces, 40 m in the west to 80 m in the east (nodes 0.5 degrees apart)."""
    return 40.0 + 20.0 * (lon - 4.0)


def _write(folder: Path, below: str, *, bed=60.0, last=None, declare=False, temp=TEMP,
           hole=None, n_time=30) -> tuple:
    """A 5 x 5 node FESOM2 mesh and its still water, ``(mesh path, data path)``.

    ``bed`` is one depth or a function of ``(lon, lat)``; ``last`` the last wet layer of every
    node (default: the layer that ends at the bed), written as ``nlevels_nod2D`` with
    ``declare``.  ``temp`` is a number or a function of the layer mids; ``below`` a key of
    :data:`BELOW`; ``hole`` a wet layer without temperature.  ``DIN`` is a copy of ``temp``."""
    from tests._fesom2_synth import write_meshdiag
    folder.mkdir(parents=True, exist_ok=True)
    mesh = cm.column_mesh(LEVELS)
    lon, lat = np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat)
    depth = bed(lon, lat) if callable(bed) else np.full(lon.size, float(bed))
    if last is None:
        last = np.searchsorted(LEVELS, depth) - 1
    last = np.broadcast_to(np.asarray(last), lon.shape)
    mesh_path = write_meshdiag(
        folder / "fesom.mesh.diag.nc", "ugrid", geometry=(lon, lat, mesh.elem_nodes + 1),
        zbar=-LEVELS, zbar_n_bottom=-depth, nlevels_nod2D=last + 2 if declare else None)
    dry = np.arange(MIDS.size)[:, None] > last[None, :]
    k, n = MIDS.size, lon.size

    def column(values):
        a = np.repeat(np.broadcast_to(np.asarray(values, dtype=np.float64), (k,))[:, None], n, 1)
        a = np.take_along_axis(a, np.minimum(np.arange(k)[:, None], last[None, :]), axis=0)
        if BELOW[below] is not None:
            a[dry] = BELOW[below]
        return a

    t = column(temp(MIDS) if callable(temp) else temp)
    if hole is not None:
        t[hole] = np.nan
    hours = ("time", np.arange(n_time) * HOUR,
             {"units": "seconds since 2000-01-01 00:00:00", "calendar": "proleptic_gregorian"})
    layer, face = ("time", "nz1", "nod2"), ("time", "nz", "nod2")

    def records(a):
        return np.broadcast_to(a, (n_time, *a.shape))

    xr.Dataset({
        "unod": (layer, np.zeros((n_time, k, n))), "vnod": (layer, np.zeros((n_time, k, n))),
        "w": (face, np.zeros((n_time, k + 1, n))), "ssh": (("time", "nod2"), np.zeros((n_time, n))),
        "temp": (layer, records(t), {"units": "degC"}),
        "salt": (layer, records(column(SALT)), {"units": "psu"}),
        "DIN": (layer, records(t), {"units": "mmol m-3"}),
    }, coords={"time": hours}).to_netcdf(folder / "data.nc")
    return mesh_path, folder / "data.nc"


def _modules(bed_outcome="to_settled", **grain) -> dict:
    return {"buoyancy": {
        "law": "stokes", "temp_var": "temp", "salt_var": "salt",
        "particle": {k: {"source": "constant", "value": v} for k, v in {**GRAIN, **grain}.items()},
        "surface_outcome": "clamp_alive", "bed_outcome": bed_outcome}}


def _config(folder: Path, files, seeds, *, n_steps=28, modules=None, **kw) -> Path:
    return cm.column_config(folder, *files, seeds, dt=HOUR, n_steps=n_steps,
                            modules=_modules() if modules is None else modules, **kw)


def _speed(z=50.0) -> float:
    """``w_sink`` of the grain in the water of the case at ``z``, m/s (the NumPy reference)."""
    q = {k: np.full(1, v) for k, v in GRAIN.items()}
    _, _, rho_w, _, nu = ref.seawater_state(np.full(1, TEMP), np.full(1, SALT), np.full(1, z),
                                            "eos80")
    return float(ref.w_sink("stokes", q, ref.excess_density(q["rho_p"], rho_w), nu)[0])


def _settling_record(t: dict, i: int = 0) -> int:
    """The first record of particle ``i`` with the status SETTLED (-1: none)."""
    at = np.flatnonzero(t["status"][i] == SETTLED)
    return int(at[0]) if at.size else -1


# ---------------------------------------------------------------------------
# 1. grains that settle
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("below", ["nan", "zero", "fill"])
def test_grain_reaches_the_bed(below, tmp_path):
    """Still water of 10 degC and 35, bed at 60 m, level table to 100 m: a grain released at 41.3 m
    passes 55 m, the last wet mid-depth, sinks on at the speed of the last wet layer and settles
    at the step a constant speed gives; no sample is invalid.  The module that reads the layers
    below the bed holds the grain near 55 m (no data) or changes its speed there (zeros).

    Mutant: the sampler called without ``hold_bed`` in ``sample_primary`` -> red."""
    t = fr.run(_config(tmp_path / "run", _write(tmp_path / "case", below),
                       cm.seed_rows([41.3])))
    w = _speed()
    step = int(np.ceil((60.0 - 41.3) / (w * HOUR)))
    assert 5 < step < 25
    assert _settling_record(t) == step - 1
    np.testing.assert_allclose(t["w_sink"][0, :step], w, rtol=0.02)
    assert t["z"][0, -1] == np.nextafter(60.0, 0.0)
    assert fr.counters(t, COUNTERS) == (0, 0)


@pytest.mark.parametrize("diffusion", [None, {"enabled": True, "az_enabled": True,
                                              "az_const": 1e-4, "seed": 5}],
                         ids=["still", "az"])
@pytest.mark.parametrize("bed", [60.0, _slope], ids=["flat", "slope"])
def test_values_below_the_bed_never_enter(bed, diffusion, tmp_path):
    """Temperature that falls with depth, grains over a flat bed and over a slope whose neighbour
    nodes are 10 m apart in depth, with and without ``A_z``: the store with no data, a fill value
    or zeros below the bed gives the run of the store whose last wet value goes on to the bottom,
    bit for bit, and every grain settles.

    Mutants: ``held`` always -1 -> red; the limits of the nearest node used for every neighbour ->
    red on the slope."""
    seeds = [(lon, 4.95, z) for lon in (4.3, 4.8, 5.05, 5.45, 5.7) for z in (30.0, 44.0)]
    runs = {}
    for below in BELOW:
        files = _write(tmp_path / below / "case", below, bed=bed,
                       temp=lambda z: 14.0 - 0.1 * z)
        runs[below] = fr.run(_config(tmp_path / below / "run", files, seeds, n_steps=28,
                                     modules=_modules(rho_p=1036.0), diffusion=diffusion))
    want = runs.pop("filled")
    assert (want["status"][:, -1] == SETTLED).all()
    assert fr.counters(want, COUNTERS)[0] == 0
    for below, t in runs.items():
        for name in ("z", "status", "w_sink", *COUNTERS):
            np.testing.assert_array_equal(t[name], want[name], err_msg=f"{below}: {name}")


def test_partial_bottom_cell(tmp_path):
    """FESOM2 deepens a bottom cell down to the mid-depth of the next, dry layer: five wet layers
    (to 50 m) and the bed at 54 m, or at 55 m, the end of that range, with the levels in the file.
    The grains settle on the bed without an invalid sample.

    Mutants: the last wet layer taken as the layer that holds the bed -> red (54 m without the
    levels); ``node_last_layer`` one layer deeper -> red."""
    for name, bed, declare in (("declared", 55.0, True), ("from the bed", 54.0, False),
                               ("on a mid-depth", 55.0, False)):
        files = _write(tmp_path / name / "case", "nan", bed=bed, last=4, declare=declare)
        t = fr.run(_config(tmp_path / name / "run", files, cm.seed_rows([41.3])))
        assert _settling_record(t) == int(np.ceil((bed - 41.3) / (_speed() * HOUR))) - 1, name
        assert t["z"][0, -1] == np.nextafter(bed, 0.0) and fr.counters(t, COUNTERS) == (0, 0), name


def test_max_levels(tmp_path):
    """``mode.max_levels`` above and below the bed: the same settling as without it.

    Mutant: the last wet layer not cut to the levels in use -> red (an index past the table)."""
    files = _write(tmp_path / "case", "nan", declare=True)
    whole = fr.run(_config(tmp_path / "all", files, cm.seed_rows([41.3])))
    assert whole["status"][0, -1] == SETTLED
    for levels in (9, 7, 5):
        t = fr.run(_config(tmp_path / str(levels), files, cm.seed_rows([41.3]),
                           mode={"max_levels": levels}))
        assert fr.counters(t, COUNTERS)[0] == 0
        if levels >= 7:
            np.testing.assert_array_equal(t["z"], whole["z"])


def test_missing_wet_layer_is_counted(tmp_path):
    """No temperature in the layer from 40 to 50 m, wet by the mesh: a grain released at 30 m stops
    below 35 m and every step there is counted; one released at 56 m, below the last wet
    mid-depth, reads the last wet layer alone and settles.

    Mutant: a missing value replaced by the nearest one above or below in the column -> red."""
    files = _write(tmp_path / "case", "nan", hole=4)
    t = fr.run(_config(tmp_path / "run", files, cm.seed_rows([30.0, 56.0])))
    invalid = t[COUNTERS[0]]
    assert 35.0 < t["z"][0, -1] < 37.0 and t["status"][0, -1] == ALIVE
    assert invalid[0] == np.count_nonzero(t["w_sink"][0] == 0.0) > 20
    assert invalid[1] == 0 and t["status"][1, -1] == SETTLED


# ---------------------------------------------------------------------------
# 2. beside the module
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("below", ["nan", "zero"])
def test_sampled_scalars_keep_their_rule(below, tmp_path):
    """``mode.sample_vars`` holds the variable the module reads: the values along the trajectory
    are those of the public sampler at the recorded positions, with what the store holds below the
    bed (no value, or a share of the zeros), bit for bit, while the module reads the wet layer.

    Mutant: the rule of the modules in ``sample_field`` -> red."""
    from types import SimpleNamespace

    from kelp.numerics.sampling import sample_field
    from kelp.readers import get_reader
    files = _write(tmp_path / "case", below, bed=_slope)
    seeds = [(5.05, 4.95, z) for z in (45.0, 51.0, 57.0)]
    t = fr.run(_config(tmp_path / "run", files, seeds, n_steps=10,
                       modules=_modules("clamp_alive"), mode={"sample_vars": ["temp"]}))
    mesh = get_reader("fesom2").load_mesh(SimpleNamespace(type="fesom2", meshpath=str(files[0])))
    with xr.open_dataset(files[1]) as ds:
        field = ds["temp"].values[0]
    method = yaml.safe_load((tmp_path / "run" / "config.yaml").read_text())["numerics"].get(
        "sample_interp", "leastsq")
    off = 0
    for g in range(t["z"].shape[1]):
        want = sample_field(field, mesh, t["lon"][:, g], t["lat"][:, g], zs=t["z"][:, g],
                            method=method)
        np.testing.assert_array_equal(t["temp"][:, g], want)
        off += np.count_nonzero(~(np.abs(want - TEMP) < 1e-9))
    assert off > 5
    assert fr.counters(t, COUNTERS)[0] == 0


def test_resume_and_shards(tmp_path):
    """Grains over the slope with ``A_z``, no data below the bed: the run cut every 4 steps and two
    merged shards equal the uncut run bit for bit.  (A guard: the limits of the columns come from
    the mesh alone, so no mutant of the rule turns it red.)"""
    _utils()
    import concat_trajectories
    files = _write(tmp_path / "case", "nan", bed=_slope)
    seeds = [(lon, 4.95, z) for lon in (4.3, 5.05, 5.45, 5.7) for z in (36.0, 46.0)]
    kw = dict(n_steps=14, output="out.zarr",
              diffusion={"enabled": True, "az_enabled": True, "az_const": 1e-4, "seed": 5})
    cfg = _config(tmp_path / "whole", files, seeds, **kw)
    whole = {}
    _quietly(lambda: whole.update(cr.run(cfg)))
    status = np.asarray(cr.traj_arrays(whole["traj"])["status"])
    assert (status[:, -1] == SETTLED).any()

    tracks = []
    for shard in _shards(cfg, tmp_path / "shards", 2):
        _quietly(lambda: tracks.append(cr.run(shard)["traj"]))
    _quietly(lambda: concat_trajectories.main([str(tmp_path / "m.zarr"), *map(str, tracks)]))
    rh.assert_stores_bitwise(tmp_path / "m.zarr", whole["traj"],
                             skip_attrs=("kelp_run_record", "sharded_from"), label="shards")

    legs = _config(tmp_path / "legs", files, seeds, **kw)
    codes = []
    while not codes or codes[-1] == 75:
        codes.append(_cli(legs, "--resume", "--stop-every", "4")[0])
        assert len(codes) < 6, codes
    assert codes[-1] == 0
    rh.assert_stores_bitwise(legs.parent / "out.zarr", whole["traj"],
                             skip_attrs=("kelp_run_record",), label="legs")
    cr.assert_same(cr.restart_arrays(legs.parent / "out_restart.nc"),
                   cr.restart_arrays(whole["restart"]), "legs")


@pytest.mark.parametrize("stream", ["primary", "bgc"])
def test_nitrogen_near_the_bed(stream, tmp_path):
    """``regulated_sinking`` reads DIN from the run's own output or from a FESOM2 stream on its
    mesh: cells that start at 57 m, below the last wet mid-depth, read the DIN of the last wet
    layer whatever the store holds below the bed, and no sample is invalid.

    Mutant: ``hold_bed`` left out of ``sample_passive`` -> red for the stream."""
    runs = {}
    for below in ("filled", "nan", "zero"):
        files = _write(tmp_path / below / "case", below, temp=0.5)
        section = {**fr.RS, "bed_outcome": "clamp_alive"}
        if stream == "bgc":
            section.pop("din_var", None)
            section["bgc_stream"] = "bgc"
        cfg = _config(tmp_path / below / "run", files, cm.seed_rows([57.0, 59.5]), n_steps=6,
                      modules={"regulated_sinking": section})
        if stream == "bgc":
            fr.edit(cfg, lambda doc: doc["data"].update(aux_streams={"bgc": {
                "reader": "fesom2", "path": str(files[1]), "time_averaging": "instant",
                "variables": {"din": "DIN"}}}))
        runs[below] = fr.run(cfg)
    want = runs.pop("filled")
    assert (want["rs_s"][:, -1] > 0).all()
    for below, t in runs.items():
        assert fr.counters(t, ("rs_invalid_din_steps",)) == (0,), below
        for name in ("z", "rs_s", "rs_w"):
            np.testing.assert_array_equal(t[name], want[name], err_msg=f"{below}: {name}")


# ---------------------------------------------------------------------------
# 3. the sampler
# ---------------------------------------------------------------------------

def _mesh(depths, levels=(0.0, 10.0, 20.0, 40.0), **metadata):
    """The 9-node patch around (5, 5) with one bed depth per node."""
    mesh = cm.column_mesh(levels)
    mesh.depth = np.resize(np.asarray(depths, dtype=np.float64), mesh.n_nodes)
    mesh.metadata = dict(metadata)
    return mesh


def test_column_limits():
    """Mid-depths 5, 15 and 30 m.  By node: a bed on an interface; in the lower half of a layer; in
    the upper half (the layer above ends the column); on a mid-depth; above the first mid-depth;
    below the table; a single-precision bed on an interface; no depth.

    Mutants: the layer that holds the bed taken for the last wet one -> red; the limits kept when
    the level table is cut -> red."""
    from kelp.numerics.sampling import _bed_columns
    depths = [20.0, 17.0, 12.0, 15.0, 3.0, 90.0, float(np.float32(20.000001)), np.nan]
    mesh = _mesh(depths)
    n = len(depths)
    bed = _bed_columns(mesh)
    np.testing.assert_array_equal(bed.held[:n], [1, 1, 0, 0, -1, 2, 1, -1])
    np.testing.assert_array_equal(bed.layer_limit[:n], [15.0, 15.0, 5.0, 5.0, 3.0, 30.0, 15.0,
                                                        np.nan])
    np.testing.assert_allclose(bed.interface_limit[:n], [20.0, 17.0, 10.0, 10.0, 3.0, 40.0, 20.0,
                                                         np.nan], rtol=1e-15)
    assert bed.interface_limit[0] < 20.0 and bed.interface_limit[5] == 40.0
    assert _bed_columns(mesh) is bed                                    # built once
    mesh.sigma = mesh.sigma[:3]                                         # mode.max_levels
    np.testing.assert_array_equal(_bed_columns(mesh).held[:n], [1, 1, 0, 0, -1, 1, 1, -1])

    declared = _mesh([15.0, 15.0, 12.0, 20.0],
                     node_last_layer=np.resize(np.array([0, 1, 1, 1], np.int32), 25))
    bed = _bed_columns(declared)
    np.testing.assert_array_equal(bed.held[:4], [0, 1, -1, 1])
    np.testing.assert_array_equal(bed.layer_limit[:4], [5.0, 15.0, 12.0, 15.0])

    assert _bed_columns(_mesh([20.0], scalars_filled_down=True)) is None
    sigma = _mesh([20.0])
    sigma.vertical_coord = "sigma"
    assert _bed_columns(sigma) is None
    one = _bed_columns(_mesh([3.0, 8.0], levels=(0.0, 10.0)))
    np.testing.assert_array_equal(one.held[:2], [-1, 0])


@pytest.mark.parametrize("two", [False, True], ids=["one record", "two records"])
@pytest.mark.parametrize("method", ["nearest", "leastsq", "barycentric", "idw"])
def test_methods_and_layouts(method, two, tmp_path):
    """Random layer and interface fields over random beds: with ``hold_bed`` the four horizontal
    methods give the sample of the field filled downward from each node's last wet value, without
    a value from below the bed; above the last wet mid-depth of every neighbour the sample without
    ``hold_bed`` is the same bit for bit.  The interface field agrees to rounding.  Without the
    keyword (the statistics) the values are those of ``sample_field``.

    Mutants: ``hold_bed`` True by default -> red; the plain bracket at the limit depth -> red (the layer below has the weight 0 and no
    data); the interface limit left at the bed -> red."""
    from kelp.core.mesh import find_nearest_nodes
    from kelp.numerics.sampling import sample_field, sample_scalars_bracketed_compact
    rng = np.random.default_rng(3)
    levels = LEVELS
    last = rng.integers(2, 8, 25)
    # beds of full cells, of shallower and of deeper partial cells
    depth = levels[last + 1] + rng.choice([0.0, -4.0, 4.0], 25)
    mesh = _mesh(depth, levels=levels, node_last_layer=last.astype(np.int32))
    n = 4000
    lon, lat = rng.uniform(4.1, 5.9, n), rng.uniform(4.1, 5.9, n)
    nn = find_nearest_nodes(mesh, lon, lat)
    z = rng.uniform(0.0, 1.0, n) * depth[nn]
    z[:25] = MIDS[last[nn[:25]]]                                        # exactly on a mid-depth
    rows = np.arange(n, dtype=np.int64)

    def pair(top):
        """Two records ``(K, N)``: values to layer or interface ``top``, then none; and filled."""
        size = levels.size - (0 if top is not last else 1)
        a = rng.uniform(1.0, 9.0, (2, size, 25))
        k = np.arange(size)[:, None]
        holed = np.where(k > top, np.nan, a)
        return holed, np.stack([np.take_along_axis(r, np.minimum(k, top[None, :]), 0) for r in a])

    def sample(f, hold):
        return sample_scalars_bracketed_compact(
            [f[0]], [f[1]] if two else None, 0.3, mesh, lon, lat, rows, z, nearest=nn,
            method=method, alpha_snap=0.0, hold_bed=hold)[0]

    layer, layer_filled = pair(last)
    got = sample(layer, True)
    assert np.isfinite(got).all()
    # the filled field is read to the bed: the layers below a held one hold its value
    np.testing.assert_allclose(got, sample(layer_filled, False), rtol=1e-12)
    deepest = (last.min() * 10.0 + 5.0)
    above = z < deepest
    assert above.sum() > 500
    np.testing.assert_array_equal(got[above], sample(layer, False)[above])
    assert np.isnan(sample(layer, False)).any()
    zeros = np.where(np.isnan(layer), 0.0, layer)
    np.testing.assert_array_equal(sample(zeros, True), got)
    for f in (layer, zeros):
        plain = sample_scalars_bracketed_compact([f[0]], None, 0.0, mesh, lon, lat, rows, z,
                                                 nearest=nn, method=method)[0]
        np.testing.assert_array_equal(
            plain, sample_field(f[0], mesh, lon, lat, zs=z, nearest=nn, method=method))

    face, face_filled = pair(last + 1)
    got = sample(face, True)
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, sample(face_filled, False), rtol=1e-9)


@pytest.mark.parametrize("store", ["nc", "zarr"])
def test_node_levels_of_the_mesh_file(store, tmp_path):
    """``nlevels_nod2D`` (1-based levels, one more than the wet layers) of a NetCDF or Zarr mesh
    file becomes the 0-based last wet layer; a count that is no level of the table, or a file
    without the variable, declares nothing.

    Mutant: the count taken for a 0-based layer -> red."""
    from types import SimpleNamespace

    from kelp.readers import get_reader
    from tests._fesom2_synth import write_meshdiag, write_meshdiag_zarr

    def declared(name, levels):
        path = tmp_path / f"{name}.{store}"
        if store == "nc":
            write_meshdiag(path, "comp", nlevels_nod2D=levels)
        else:
            write_meshdiag_zarr(path, nlevels_nod2D=levels)
        mesh = get_reader("fesom2").load_mesh(SimpleNamespace(type="fesom2", meshpath=str(path)))
        return mesh.metadata.get("node_last_layer")

    got = declared("mesh", [3, 2, 3, 2])                                # 3 interfaces, 2 layers
    np.testing.assert_array_equal(got, [1, 0, 1, 0])
    assert got.dtype == np.int32
    assert declared("empty", [0, 0, 0, 0]) is None and declared("without", None) is None
