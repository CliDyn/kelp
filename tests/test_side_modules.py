"""Physics modules on meshes with velocities on the cell sides (``mesh.sides``): the scalars
of the run's own output a module reads once per step.

A sample is the value of the cell and layer the particle is in, blended in time between two
records; at the bed the lowest wet layer holds, and land is never a valid number.  The meshes
come from the small reader of ``tests/_side_reader.py`` (files written by
``tests/test_side_reader_contract.py``) and, for the names of the dimensions, from native NEMO
files.
"""
import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.core.config import load_config
from kelp.core.io import LazyLerpField, VelocityField
from kelp.core.particles import make_state
from kelp.engine import capabilities, registry
from kelp.numerics import side_velocity
from kelp.numerics.side_velocity import cell_floor, sample_side_cells
from kelp.numerics.stream_sampling import sample_primary
from kelp.readers import get_reader
from tests import test_field_has_depth as fd
from tests import test_nemo_cgrid3d as nemo3d
from tests import test_side_reader_contract as contract
from tests.test_primary_passive import _info
from tests.test_side_reader_contract import two_names  # noqa: F401  (registers the reader)


@pytest.fixture(scope="module")
def mosaic(tmp_path_factory):
    """The 3-D mesh of the four tiles: 3 or 4 wet levels, partial bottom cells, one dry shore."""
    d = tmp_path_factory.mktemp("mosaic")
    contract._write(d, contract.Flow.uniform(0.1, 0.0), three_d=True)
    cfg = load_config(str(contract._yaml(d, "sidea", "mesh", three_d=True)))
    return get_reader("sidea").load_mesh(cfg.mesh)


def _cell_field(mesh, seed, k=4):
    """Another number in every cell and layer, NaN on land, as a reader hands it over."""
    a = np.random.default_rng(seed).uniform(1.0, 30.0, (k, mesh.n_elements))
    return np.where(np.arange(k)[:, None] < mesh.sides.cell_levels, a, np.nan)


def _sample(mesh, e, z, a, b=None, alpha=0.0, *, three_d=True):
    """``sample_primary`` of the variables ``a`` (and ``b``, the record ahead) for particles in
    the middle of the cells ``e``: ``{name: (field, ok)}``."""
    def snap(scalars):
        return VelocityField(u=np.empty(0), v=np.empty(0), eta=np.zeros(mesh.n_nodes),
                             uv_layout="side", scalars=scalars)
    state = make_state(mesh.elem_center_lon[e], mesh.elem_center_lat[e], np.asarray(z, float))
    fields = [registry.PrimaryField(module="m", module_id=7, role=n, source_var=n) for n in a]
    payload = snap(a) if b is None else LazyLerpField(snap(a), snap(b), alpha)
    got = sample_primary(fields, payload, mesh, state, sample_interp="leastsq", Dmin=0.5,
                         three_d=three_d)
    return {n: got[("primary", 7, n)] for n in a}


def test_a_module_reads_the_cell_it_is_in(mosaic, monkeypatch):
    """The value of the containing cell and layer, ``(1 - a) A + a B`` between two records, from
    one containment search for all variables and both records; in 2-D the value of the cell.
    Mutant: the weights of the two records exchanged -> red."""
    rng = np.random.default_rng(0)
    e = rng.choice(mosaic.sides.n_wet, 200, replace=False)
    k = rng.integers(0, 2, e.size)                      # above every bottom cell
    z = contract.ZW[k] + rng.uniform(0.1, 0.9, e.size) * contract.DZ[k]
    a = {n: _cell_field(mosaic, s) for n, s in (("t", 1), ("s", 2))}
    b = {n: _cell_field(mosaic, s) for n, s in (("t", 3), ("s", 4))}
    calls, search = [], side_velocity.find_containing_elements
    monkeypatch.setattr(side_velocity, "find_containing_elements",
                        lambda *args: calls.append(1) or search(*args))
    got = _sample(mosaic, e, z, a, b, 0.25)
    assert len(calls) == 1
    for n in a:
        np.testing.assert_array_equal(got[n][0], 0.75 * a[n][k, e] + 0.25 * b[n][k, e])
        np.testing.assert_array_equal(got[n][1], 1.0)
    flat = _sample(mosaic, e, z, {"t": a["t"][0]}, {"t": b["t"][0]}, 0.25, three_d=False)["t"]
    np.testing.assert_array_equal(flat[0], 0.75 * a["t"][0, e] + 0.25 * b["t"][0, e])
    np.testing.assert_array_equal(flat[1], 1.0)


def test_the_lowest_layer_holds_at_the_bed(mosaic):
    """At the floor of a partial cell, 1 mm above it and 5 m below it a module reads the lowest
    wet layer; a sample of ``mode.sample_vars`` is missing at and below the floor, as before.
    Mutant: ``sample_primary`` without ``hold_bed`` -> red."""
    levels = mosaic.sides.cell_levels
    e = np.repeat([np.flatnonzero(levels == n)[5] for n in (3, 4)], 3)
    assert (mosaic.sides.vertical.cell_bottom_e3[e] < contract.DZ[levels[e] - 1]).all()
    z = cell_floor(mosaic, e, np.ones(e.size, bool)) + np.tile([0.0, -1e-3, 5.0], 2)
    a = _cell_field(mosaic, 1)
    lowest = a[levels[e] - 1, e]
    value, ok = _sample(mosaic, e, z, {"t": a})["t"]
    np.testing.assert_array_equal(value, lowest)
    np.testing.assert_array_equal(ok, 1.0)
    lon, lat = mosaic.elem_center_lon[e], mosaic.elem_center_lat[e]
    np.testing.assert_array_equal(sample_side_cells(a, mosaic, lon, lat, z),
                                  np.where(np.tile([False, True, False], 2), lowest, np.nan))


@pytest.mark.parametrize("three_d", [False, True])
def test_land_is_not_a_valid_zero(mosaic, three_d):
    """A dry cell, also one the field holds 0 in, and a wet cell without a value give 0 with
    ``ok`` 0; the wet cell beside them its value.  Mutant: dry cells not told apart in
    ``sample_side_cells`` -> red."""
    dry, wet = mosaic.sides.n_wet + 3, np.array([10, 11])
    assert mosaic.sides.cell_levels[dry] == 0 and (mosaic.sides.cell_levels[wet] > 0).all()
    a = _cell_field(mosaic, 1)
    a[:, dry], a[:, wet[0]] = 0.0, np.nan
    a = a if three_d else a[0]
    e = np.array([dry, *wet])
    value, ok = _sample(mosaic, e, [0.0, 5.0, 5.0], {"t": a}, three_d=three_d)["t"]
    np.testing.assert_array_equal(ok, [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(value, [0.0, 0.0, a[..., wet[1]].flat[0]])


@pytest.mark.parametrize("shape", ["(1, E)", "(E,)"])
def test_a_surface_field_in_a_3d_run(mosaic, shape):
    """A field without a depth, stored with one level or none, gives its one value at every
    depth, down to the bed.  Mutant: the layer not cut to the field's levels -> red."""
    e = np.flatnonzero(mosaic.sides.cell_levels == 4)[[3, 3, 8]]
    a = _cell_field(mosaic, 1, k=1)
    value, ok = _sample(mosaic, e, [2.0, 62.0, 500.0], {"t": a if shape == "(1, E)" else a[0]})["t"]
    np.testing.assert_array_equal(value, a[0, e])
    np.testing.assert_array_equal(ok, 1.0)


def test_bgc_decay_follows_the_cell_temperature(tmp_path):
    """A 2-D run through YAML across several cells and between two records: ``bgc_n`` after each
    step is the product of ``exp(-m0 2^((T - 10)/10) dt)`` with the temperature of the cell each
    step starts in.  Mutant: the first record alone -> red."""
    n_steps, dt, m0 = 12, 3600, 2e-6
    contract._write(tmp_path, contract.Flow.uniform(0.6, 0.35), amp=(1.0, 1.0),
                    dt_file=n_steps * dt)
    rng = np.random.default_rng(5)
    with xr.open_dataset(tmp_path / "data.nc") as ds:
        ds = ds.load()
    lattice = rng.uniform(2.0, 28.0, (2, 2 * contract.N, 2 * contract.N))

    def tile(t, j, i):
        x, y = contract._lattice(t, j + 0.5, i + 0.5)
        return lattice[:, np.floor(x).astype(int) + contract.N, np.floor(y).astype(int) + contract.N]
    temp = contract._tiles(tile, contract.N, contract.N)
    ds["temp"] = ds["mark"].dims, temp[:, None], {"units": "degC"}
    ds.to_netcdf(tmp_path / "with_temp.nc")
    seeds = np.array([[-8.3, -5.2], [-0.4, 3.3], [4.6, -7.7], [9.2, 6.4]])
    path = contract._yaml(
        tmp_path, "sidea", "decay", seeds, dt=dt, n_steps=n_steps, data={"ncinput": "with_temp.nc"},
        modules={"bgc_traits": {"m0": m0, "q10": 2.0, "t_ref": 10.0, "temp_var": "temp"}})
    x, y, out = contract._track(path)
    assert (out["status"] == contract.ALIVE).all()
    cell = tuple(np.floor(p[:, :-1]).astype(int) + contract.N for p in (x, y))
    assert all(np.unique(np.stack(cell)[:, p], axis=1).shape[1] > 3 for p in range(len(seeds)))
    a = np.arange(n_steps) / n_steps
    t = (1.0 - a) * lattice[0][cell] + a * lattice[1][cell]
    want = np.cumprod(np.exp(-m0 * 2.0 ** ((t - 10.0) / 10.0) * dt), axis=1)
    np.testing.assert_allclose(out["bgc_n"], want, rtol=1e-13)
    with xr.open_zarr(tmp_path / "decay.zarr", decode_times=False) as ds:
        np.testing.assert_array_equal(ds["bgc_invalid_rate_steps"], 0)


def test_native_nemo_fields_with_and_without_depth(tmp_path, monkeypatch):
    """A 3-D run on native NEMO files (dimensions ``deptht``, renamed by the reader): the field
    on the levels has a depth, the surface field none, in ``kelp info`` and in the run, and the
    module reads the cell values.  The 3-D modules themselves are refused by the row ``side_3d``,
    set aside here.  Mutant: the depth handed over in the run only -> red."""
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(fd.DepthProbe)
    monkeypatch.setattr(capabilities, "ROWS",
                        tuple(r for r in capabilities.ROWS if r.row_id != "side_3d"))
    K, NY, NX, D = nemo3d.K, nemo3d.NY, nemo3d.NX, nemo3d.D
    levels, bottom = np.full((NY, NX), K), np.full((NY, NX), nemo3d.DZ)
    levels[2:4, 3:6], bottom[2:4, 3:6] = 2, 4.0                 # floor 14 m
    theta = np.random.default_rng(2).uniform(1.0, 30.0, (K, NY, NX))
    still = np.zeros((K, NY, NX))
    data, mask = nemo3d._write_case(tmp_path, levels, bottom, still, still, thetao=theta)
    with xr.open_dataset(data) as ds:
        ds = ds.load()
    ds["sst"] = ds["ssh"].dims, np.broadcast_to(theta[0], ds["ssh"].shape).copy()
    ds.to_netcdf(tmp_path / "F_grid_T.nc")
    for g in "UV":
        (tmp_path / f"E_grid_{g}.nc").rename(tmp_path / f"F_grid_{g}.nc")
    seeds = [(1.5 * D, 2.5 * D, 25.0), (3.5 * D, 2.5 * D, 13.0), (3.5 * D, 2.5 * D, 14.0)]
    np.savetxt(tmp_path / "seeds.dat", seeds, fmt="%.12g")
    ask = [["primary", "t"], ["primary", "c"]]
    path = tmp_path / "nemo.yaml"
    path.write_text(yaml.safe_dump({
        "mode": {"Fdrift2D": False, "Fdrift3D": True},
        "numerics": {"dt": 600, "integrator": "euler", "temporal_interp": True},
        "mesh": {"type": "nemo", "meshpath": mask, "nemo_grid": "cgrid"},
        "data": {"ncinput": str(tmp_path / "F_grid_T.nc"), "inicloud": str(tmp_path / "seeds.dat"),
                 "time_averaging": "instant", "output_path": str(tmp_path / "out.nc")},
        "time": {"start_time_idx": 0, "n_steps": 2},
        "modules": {"depth_probe": {"ask": ask, "fields": [["primary", "t", "thetao", None],
                                                           ["primary", "c", "sst", None]]}}}))
    want = {("primary", "t"): True, ("primary", "c"): False}
    fd.ASKED.clear()
    _info(path)
    assert fd._answers() == want
    fd.ASKED.clear()
    _, _, out = contract._track(path)
    assert fd._answers() == want
    cells = [theta[2, 3, 2] + theta[0, 3, 2]] + 2 * [theta[1, 3, 4] + theta[0, 3, 4]]
    np.testing.assert_allclose(out["dp_value"], np.repeat(cells, 2).reshape(3, 2), rtol=1e-14)
    np.testing.assert_array_equal(out["dp_ok"], 1.0)
