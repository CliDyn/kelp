"""Physics modules on meshes with velocities on the cell sides (``mesh.sides``): the scalars
of the run's own output a module reads once per step, and the vertical modules in 3-D.

A sample is the value of the cell and layer the particle is in, blended in time between two
records; at the bed the lowest wet layer holds, and land is never a valid number.  The bed and
the layer are those of the cell too: a grain is held ``BED_GAP`` above the floor.  The meshes
come from the small reader of ``tests/_side_reader.py`` (files written by
``tests/test_side_reader_contract.py``) and, for the names of the dimensions, from native NEMO
files.
"""
import numba
import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.api import seawater
from kelp.cli.main import main as kelp
from kelp.core.config import load_config
from kelp.core.io import LazyLerpField, VelocityField
from kelp.core.particles import ParticleStatus, make_state
from kelp.engine import capabilities, registry
from kelp.numerics import side_velocity
from kelp.numerics.side_velocity import (BED_GAP, cell_floor, level_coord, module_bed,
                                         module_layer, sample_side_cells)
from kelp.numerics.stream_sampling import sample_primary
from kelp.readers import get_reader
from kelp.writers import load_trajectories
from tests import _column_mesh as cm
from tests import _side_reader
from tests import test_field_has_depth as fd
from tests import test_nemo_cgrid3d as nemo3d
from tests import test_side_reader_contract as contract
from tests._stage2_modules import BedProbe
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
    """The value of the containing cell at the centre of a layer, ``(1 - a) A + a B`` between two
    records, from one containment search for all variables and both records; in 2-D the value of the cell.
    Mutant: the weights of the two records exchanged -> red."""
    rng = np.random.default_rng(0)
    e = rng.choice(mosaic.sides.n_wet, 200, replace=False)
    k = rng.integers(0, 2, e.size)                      # above every bottom cell
    z = contract.ZW[k] + 0.5 * contract.DZ[k]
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


def _nemo_yaml(folder, seeds, modules, *, levels=None, surface=None):
    """A 3-D run of two steps of 600 s on native NEMO files at rest: 10-m layers, floor 50 m, 14 m
    in a patch (``j`` 2-3, ``i`` 3-5); ``levels`` and ``surface`` are fields of grid_T."""
    shape = (nemo3d.NY, nemo3d.NX)
    nl, bottom = np.full(shape, nemo3d.K), np.full(shape, nemo3d.DZ)
    still = np.zeros((nemo3d.K, *shape))
    nl[2:4, 3:6], bottom[2:4, 3:6] = 2, 4.0
    data, mask = nemo3d._write_case(folder, nl, bottom, still, still)
    with xr.open_dataset(data) as ds:
        ds = ds.load()
    for fields, dims in ((levels, ("time_counter", "deptht", "y", "x")), (surface, ds["ssh"].dims)):
        for name, a in (fields or {}).items():
            ds[name] = dims, np.broadcast_to(a, (2,) + a.shape).copy(), {"units": "mmol/m3"}
    ds.to_netcdf(folder / "F_grid_T.nc")
    for g in "UV":
        (folder / f"E_grid_{g}.nc").rename(folder / f"F_grid_{g}.nc")
    np.savetxt(folder / "seeds.dat", seeds, fmt="%.12g")
    path = folder / "nemo.yaml"
    path.write_text(yaml.safe_dump({
        "mode": {"Fdrift2D": False, "Fdrift3D": True},
        "numerics": {"dt": 600, "integrator": "euler", "temporal_interp": True},
        "mesh": {"type": "nemo", "meshpath": mask, "nemo_grid": "cgrid"},
        "data": {"ncinput": str(folder / "F_grid_T.nc"), "inicloud": str(folder / "seeds.dat"),
                 "time_averaging": "instant", "output_path": str(folder / "out.nc")},
        "time": {"start_time_idx": 0, "n_steps": 2}, "modules": modules}))
    return path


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
    theta = np.random.default_rng(2).uniform(1.0, 30.0, (K, NY, NX))
    seeds = [(1.5 * D, 2.5 * D, 25.0), (3.5 * D, 2.5 * D, 13.0), (3.5 * D, 2.5 * D, 14.0)]
    path = _nemo_yaml(tmp_path, seeds, {"depth_probe": {
        "ask": [["primary", "t"], ["primary", "c"]],
        "fields": [["primary", "t", "thetao", None], ["primary", "c", "sst", None]]}},
        levels={"thetao": theta}, surface={"sst": theta[0]})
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


# ---------------------------------------------------------------------------
# 3-D: the bed, the layer and the modules that move a particle in the column
# ---------------------------------------------------------------------------

N, HOUR, DAY = contract.N, 3600, 86400.0
SETTLED = int(ParticleStatus.SETTLED)
#: a grain whose speed follows from the water around it, about 2.3 mm/s
GRAIN = {"a": 1.45e-4, "b": 1.45e-4, "c": 1.45e-4, "rho_p": 1300.0}
LAW = {"law": "stokes", "temp_var": "temp", "salt_var": "salt",
       "particle": {k: {"source": "constant", "value": v} for k, v in GRAIN.items()},
       "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}


def _sinking(w, bed="clamp_alive"):
    return {"buoyancy": {"w_sink": {"source": "constant", "value": w},
                         "surface_outcome": "clamp_alive", "bed_outcome": bed}}


def _grain_speed(temp, salt, z):
    """Stokes' law for ``GRAIN`` in water of the given temperature and salinity."""
    rho, nu = np.vectorize(seawater.state)(temp, salt, z, 0.0)
    return (GRAIN["rho_p"] - rho) / rho * 9.81 * GRAIN["a"] ** 2 / (18.0 * nu)


def _case(folder, monkeypatch, flow, *, levels=None, bottom, dz=contract.DZ, fields=None, **kw):
    """The four tiles with the given wet levels (default: all) and thickness of the lowest layer
    on the lattice; the flux through a side is ``flow`` times the reference layer, so ``u`` in a
    bottom cell is that of ``flow`` times the reference thickness over its own.  ``fields``:
    ``{name: (record, layer, x, y) or (layer, x, y), units}``.  Returns levels and floors."""
    dz = np.asarray(dz, dtype=float)
    lev = np.broadcast_to(dz.size if levels is None else levels, (2 * N, 2 * N))
    bottom = np.broadcast_to(np.asarray(bottom, dtype=float), lev.shape)
    monkeypatch.setattr(contract, "DZ", dz)
    monkeypatch.setattr(contract, "_bathymetry", lambda rng, *, flat=False: (lev, bottom))
    contract._write(folder, flow, three_d=True, **kw)
    if fields:
        with xr.open_dataset(folder / "data.nc") as ds:
            ds = ds.load()
        for name, (a, units) in fields.items():
            def tile(t, j, i, a=np.asarray(a, dtype=float)):
                x, y = contract._lattice(t, j + 0.5, i + 0.5)
                return a[..., np.floor(x).astype(int) + N, np.floor(y).astype(int) + N]
            ds[name] = (ds["mark"].dims, np.broadcast_to(contract._tiles(tile, N, N),
                                                         ds["mark"].shape).copy(), {"units": units})
        (folder / "data.nc").unlink()
        ds.to_netcdf(folder / "data.nc")
    return lev, np.r_[0.0, np.cumsum(dz)][lev - 1] + bottom


def _run(folder, tag, seeds, modules, **kw):
    """The run: ``(x, y, z)`` on the lattice and in m with the release first, the output and the
    attributes of the store."""
    x, y, out = contract._track(contract._yaml(folder, "sidea", tag, seeds, three_d=True,
                                               modules=modules, **kw))
    z = np.column_stack([np.asarray(seeds, dtype=float)[:, 2], out["z"]])
    with xr.open_zarr(folder / f"{tag}.zarr", decode_times=False) as ds:
        return x, y, z, out, {**ds.attrs, **{n: ds[n].values for n in ds if ds[n].ndim == 1}}


def _cell(x, y):
    return np.floor(x).astype(int) + N, np.floor(y).astype(int) + N


def test_bed_and_layer_of_a_cell(mosaic):
    """1 mm above the floor of the containing cell, its lowest layer with its own thickness at,
    above and below the floor; the surface in a dry cell, outside every cell and outside the mask.
    Mutant: the lowest wet layer not held in ``module_layer`` -> red."""
    levels, bottom = mosaic.sides.cell_levels, mosaic.sides.vertical.cell_bottom_e3
    e = np.repeat([np.flatnonzero(levels == n)[5] for n in (3, 4)], 3)
    lon, lat = (np.r_[c[e], c[mosaic.sides.n_wet + 3], 60.0, c[e[0]]]
                for c in (mosaic.elem_center_lon, mosaic.elem_center_lat))
    mask = np.arange(9) < 8
    floor = contract.ZW[levels[e] - 1] + bottom[e]
    state = make_state(lon, lat, np.zeros(9))
    nn = side_velocity.find_nearest_nodes(mosaic, state.lon, state.lat)
    bed = module_bed(mosaic, state.lon, state.lat, nn, mask, 0.0)
    np.testing.assert_allclose(bed, np.r_[floor - 1e-3, 0.0, 0.0, 0.0], rtol=1e-14)
    z = np.r_[floor + np.tile([0.0, -1e-3, 45.0], 2), 0.0, 0.0, 50.0]
    layer, dz = module_layer(mosaic, state.lon, state.lat, z, nn, mask)
    np.testing.assert_array_equal(layer, np.r_[levels[e] - 1.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(dz, np.r_[bottom[e], 10.0, 10.0, 10.0])


def test_a_bottom_cell_thicker_than_its_layer(tmp_path, monkeypatch):
    """The lowest layer (30 to 60 m on the table) reaches to 75 m, as NEMO's deepest level may:
    down to the floor the depth belongs to this layer, for the level coordinate, the samples and
    the step; the way back from below the floor ends on the floor, not in the water."""
    _case(tmp_path, monkeypatch, contract.Flow.uniform(0.1, 0.0), levels=3, bottom=45.0)
    cfg = load_config(str(contract._yaml(tmp_path, "sidea", "mesh", three_d=True)))
    mesh = get_reader("sidea").load_mesh(cfg.mesh)
    z = np.array([45.0, 60.0, 72.0, 75.0 - BED_GAP, 75.0, 80.0])
    e, ok = np.full(6, 10), np.ones(6, bool)
    s = level_coord(mesh, e, ok, z=z)
    np.testing.assert_allclose(s[:4], 2.0 + (z[:4] - 30.0) / 45.0, rtol=1e-14)
    assert (s[4:] >= 3.0).all()
    np.testing.assert_allclose(level_coord(mesh, e, ok, s=s[:4].repeat(2)[:6]),
                               z[:4].repeat(2)[:6], rtol=1e-14)
    np.testing.assert_array_equal(level_coord(mesh, e, ok, s=np.full(6, 3.01)), 75.0)
    field = _cell_field(mesh, 1)
    got = sample_side_cells(field, mesh, mesh.elem_center_lon[e], mesh.elem_center_lat[e], z)
    at_45 = field[2, 10] + (field[1, 10] - field[2, 10]) * 7.5 / 32.5    # the centres: 20 and 52.5 m
    np.testing.assert_allclose(got, np.r_[at_45, np.full(3, field[2, 10]), np.nan, np.nan], rtol=1e-12)
    # the same current in the whole layer: 0.1 m/s times 30 m over 45 m
    seeds = np.column_stack([np.full(4, 0.5), [0.5, 1.5, 2.5, 3.5], z[:4]])
    x, y, depth, _, _ = _run(tmp_path, "thick", seeds, {}, n_steps=3)
    way = (x[:, -1] - x[:, 0]) * contract.M * np.cos(np.deg2rad(y[:, 0] * contract.H))
    np.testing.assert_allclose(way, 3 * HOUR * 0.1 * 30.0 / 45.0, rtol=1e-6)
    np.testing.assert_allclose(depth[:, -1], z[:4], rtol=1e-12)


def test_other_cells_keep_their_level_coordinate(mosaic):
    """Bottom cells no thicker than their layer: the numbers of the plain table, bit for bit."""
    rng = np.random.default_rng(4)
    e = rng.integers(0, mosaic.n_elements, 4000)
    z, s = rng.uniform(-1, 120, 4000), rng.uniform(0, 4.5, 4000)
    z[:200] = cell_floor(mosaic, e[:200], np.ones(200, bool))
    zw, lev, own = contract.ZW, mosaic.sides.cell_levels[e], mosaic.sides.vertical.cell_bottom_e3[e]
    for given, k in ((z, np.searchsorted(zw, z, side="right") - 1), (s, np.floor(s).astype(int))):
        k = np.clip(k, 0, zw.size - 2)
        e3 = np.where(k == lev - 1, own, zw[k + 1] - zw[k])
        plain = k + (z - zw[k]) / e3 if given is z else zw[k] + (s - k) * e3
        got = level_coord(mosaic, e, np.ones(e.size, bool), **({"z": z} if given is z else {"s": s}))
        np.testing.assert_array_equal(got, plain)


@pytest.mark.parametrize("bottom,floor", [(24.0, 84.0), (40.0, 100.0)], ids=["partial", "full"])
def test_a_grain_reaches_the_bed_on_time(tmp_path, monkeypatch, bottom, floor):
    """7.2 m per step onto a flat floor: the step of contact, the way of the current until then
    and the depth 1 mm above the floor, where the grain settles for good."""
    _case(tmp_path, monkeypatch, contract.Flow.uniform(0.1, 0.0), bottom=bottom)
    n_steps, w, above = 8, 0.002, np.array([3.0, 10.0, 24.0, 40.0])
    seeds = np.column_stack([[-7.5, -3.5, 2.5, 8.5], [0.5, 1.5, -2.5, 4.5], floor - above])
    x, y, z, out, _ = _run(tmp_path, "sink", seeds, _sinking(w, "to_settled"), n_steps=n_steps)
    contact = np.ceil((above - BED_GAP) / (w * HOUR)).astype(int)
    assert contact.tolist() == [1, 2, 4, 6]
    step = np.arange(n_steps + 1)
    np.testing.assert_allclose(z, np.minimum(seeds[:, 2:] + w * HOUR * step, floor - 1e-3),
                               rtol=1e-12)
    np.testing.assert_array_equal(out["status"] == SETTLED, step[1:] >= contact[:, None])
    # above the bottom layer the current is 0.1 m/s, in it 0.1 times 40 m over its thickness
    way = np.zeros_like(x)
    for g in range(n_steps):
        u = np.where(z[:, g] >= 60.0, 0.1 * 40.0 / bottom, 0.1)
        way[:, g + 1] = way[:, g] + np.where(g < contact, u * HOUR, 0.0)
    np.testing.assert_allclose((x - x[:, :1]) * contract.M * np.cos(np.deg2rad(y * contract.H)),
                               way, rtol=1e-6, atol=1e-6)


def test_a_grain_held_at_the_bed_keeps_moving(tmp_path, monkeypatch):
    """200 columns whose bottom layers are 4 to 40 m thick: from the contact in the first step on
    a grain held at the bed moves with the bottom current in every step.  Mutant: ``BED_GAP = 0``
    -> some stand still."""
    rng = np.random.default_rng(4)
    u, n_steps = 0.002, 6
    _, floor = _case(tmp_path, monkeypatch, contract.Flow.uniform(u, 0.0),
                     bottom=rng.uniform(4.0, 40.0, (2 * N, 2 * N)))
    i, j = np.divmod(rng.choice(4 * N * N, 200, replace=False), 2 * N)
    seeds = np.column_stack([i - N + 0.3, j - N + 0.5, floor[i, j] - 1.0])
    x, y, z, out, _ = _run(tmp_path, "held", seeds, _sinking(0.002), n_steps=n_steps)
    assert (out["status"] == contract.ALIVE).all()
    way = np.diff(x, axis=1) * contract.M * np.cos(np.deg2rad(y[:, :1] * contract.H))
    want = u * HOUR * 40.0 / (floor[i, j] - 60.0)
    np.testing.assert_allclose(way, np.tile(want, (n_steps, 1)).T, rtol=1e-5)
    np.testing.assert_allclose(z[:, 1:], np.tile(floor[i, j] - 1e-3, (n_steps, 1)).T, rtol=1e-12)


def test_from_deep_to_shallow(tmp_path, monkeypatch):
    """West of 0 the floor is at 84 m, east of it at 42 m (three layers, the lowest 12 of 20 m):
    grains in the upper layers cross the bottom step and sink 7 to 9 m per step.  No depth is
    below the floor of its cell; the depths are those of the level step and the law; the counter
    of the law counts a step where 8 m is more than half the layer of the cell, 12 m, not of the
    reference layer, 20 m.  Mutant: the reference thickness in ``module_layer`` -> red."""
    west = np.arange(2 * N)[:, None] < N
    lev, floor = _case(tmp_path, monkeypatch, contract.Flow.uniform(0.3 * contract.M / HOUR, 0.0),
                       levels=np.where(west, 4, 3), bottom=np.where(west, 24.0, 12.0),
                       profile=(1.0, 1.0, 1.0, 0.0),
                       fields={"temp": (np.full((4, 48, 48), 10.0), "degC"),
                               "salt": (np.full((4, 48, 48), 35.0), "psu")})
    n_steps, zw = 7, contract.ZW
    seeds = np.column_stack([np.linspace(-0.95, -0.05, 10), np.arange(10) - 4.5,
                             np.linspace(3.0, 58.0, 10)])
    x, y, z, out, at = _run(tmp_path, "step", seeds, {"buoyancy": LAW}, n_steps=n_steps)
    assert (out["status"] == contract.ALIVE).all()
    cell = _cell(x, y)
    own_floor = floor[cell]
    assert (z <= own_floor - 1e-3 + 1e-12).all()
    want, count = z[:, 0].copy(), np.zeros(len(seeds), int)
    seen = np.zeros(2, int)
    for g in range(n_steps):
        k = np.searchsorted(zw, want, side="right") - 1
        here, there = (np.where(k == lev[c] - 1, floor[c] - zw[k], contract.DZ[k])
                       for c in (tuple(i[:, n] for i in cell) for n in (g, g + 1)))
        sink = _grain_speed(10.0, 35.0, want) * HOUR
        assert ((sink > 6.0) & (sink < 10.0)).all()
        count += sink > 0.5 * here
        seen += (here == 12.0).sum(), (here != there).sum()
        want = np.minimum(zw[k] + (want - zw[k]) / here * there + sink, own_floor[:, g + 1] - 1e-3)
        np.testing.assert_allclose(z[:, g + 1], want, rtol=1e-9)
    assert (seen > 5).all()                             # steps in the thin layer, changes of cell
    assert (z[:, -1] == own_floor[:, -1] - 1e-3).sum() > 5
    np.testing.assert_array_equal(at["buoyancy_layer_cross_steps"], count)


def test_the_law_uses_the_water_of_the_cell(tmp_path, monkeypatch):
    """Another temperature and salinity in every cell, layer and record: each step sinks by the
    law in the water of its cell at the depth it starts at, between the centres of the layers.  Red
    with the water of the layer (1.5.0).  Mutant: the bed of the nearest node, 0 m
    here -> every grain at the surface."""
    n_steps, rng = 8, np.random.default_rng(6)
    temp, salt = rng.uniform(2.0, 28.0, (2, 4, 48, 48)), rng.uniform(30.0, 38.0, (2, 4, 48, 48))
    _case(tmp_path, monkeypatch, contract.Flow.uniform(0.6, 0.35), bottom=40.0,
          amp=(1.0, 1.0), dt_file=n_steps * HOUR,
          fields={"temp": (temp, "degC"), "salt": (salt, "psu")})
    seeds = np.array([[-8.3, -5.2, 1.0], [-0.4, 3.3, 5.0], [4.6, -7.7, 12.0], [9.2, 6.4, 0.5]])
    x, y, z, out, at = _run(tmp_path, "law", seeds, {"buoyancy": LAW}, n_steps=n_steps)
    x, y, z0 = x[:, :-1], y[:, :-1], z[:, :-1]
    k = np.searchsorted(contract.ZW, z0, side="right") - 1
    assert (z < 99.0).all() and set(k.flat) == {0, 1, 2, 3}
    a = np.arange(n_steps) / n_steps
    centre = [5.0, 20.0, 45.0, 80.0]
    t, s = (np.array([[(1.0 - a[n]) * np.interp(z0[p, n], centre, f[0][(slice(None), *cell)])
                       + a[n] * np.interp(z0[p, n], centre, f[1][(slice(None), *cell)])
                       for n, cell in enumerate(zip(*_cell(x[p], y[p])))] for p in range(len(seeds))])
            for f in (temp, salt))
    np.testing.assert_allclose(np.diff(z, axis=1), _grain_speed(t, s, z0) * HOUR, rtol=1e-9)
    np.testing.assert_array_equal(at["buoyancy_invalid_ts_steps"], 0)


def test_the_level_step_and_the_metre_step(tmp_path, monkeypatch):
    """Two layers of 10 m, the lower one 4 m thick in the column 0 <= x < 1; no vertical current.
    From 17 m (s = 1.7) into the thin cell: 12.8 m, and 0.5 m of sinking gives 13.3 m; the next
    step starts there at s = 1.825, which is 18.25 m in the deep cell behind, and sinks to
    18.75 m."""
    thin = np.arange(2 * N)[:, None] == N
    _case(tmp_path, monkeypatch, contract.Flow.uniform(0.3 * contract.M / HOUR, 0.0),
          bottom=np.where(thin, 4.0, 10.0), dz=(10.0, 10.0))
    x, _, z, _, _ = _run(tmp_path, "level", [[-0.1, 0.5, 17.0]], _sinking(0.5 / HOUR), n_steps=2)
    assert x[0, 0] < 0.0 < x[0, 1] < 1.0 < x[0, 2]
    np.testing.assert_allclose(z[0], [17.0, 13.3, 18.75], rtol=1e-9)


@pytest.mark.parametrize("metres,n_sub,depth", [("shrunk", 3, 11.2), ("porous", 1, 9.6)])
def test_dvm_substeps_over_a_thin_bottom_cell(tmp_path, monkeypatch, metres, n_sub, depth):
    """The band 12-20 m, swimming at 0.04 m/s, against a rise of 0.02 m/s in a step of 120 s from
    12 m.  The 4-m bottom layer of one far cell asks for sub-steps of 50 s, so 3 of 40 s: the
    first rises 0.8 m to 11.2 m, in the others the swimming makes up for the rise.  Where a
    partial cell spans its reference layer in metres one step of 120 s is short enough: 9.6 m."""
    vertical = _side_reader.ZLevelSides
    monkeypatch.setattr(_side_reader, "ZLevelSides", lambda *a: vertical(*a[:4], metres))
    bottom = np.full((2 * N, 2 * N), 10.0)
    bottom[40, 40] = 4.0
    _case(tmp_path, monkeypatch, contract.Flow.uniform(0.0, 0.0), bottom=bottom, dz=(10.0, 10.0))
    modules = {**_sinking(-0.02), "dvm": {"rule": "fixed_band", "w_down": 0.04, "w_up": 0.04,
                                          "band": [12.0, 20.0]}}
    _, _, z, _, at = _run(tmp_path, "band", [[0.5, 0.5, 12.0]], modules, dt=120)
    assert at["dvm_n_sub"] == n_sub
    np.testing.assert_allclose(z[0, 1], depth, rtol=1e-9)


def test_native_nemo_din(tmp_path):
    """``regulated_sinking`` on the nitrate of native NEMO files, also at the floor of a partial
    cell: ``kelp info`` and the run; the index relaxes to K / (K + DIN) of the cell at the depth
    of the grain (the first is under the centre of its layer at 25 m, the others beyond the last)
    and the depth changes by the speed at that index."""
    D, din = nemo3d.D, np.random.default_rng(3).uniform(0.1, 20.0, (nemo3d.K, nemo3d.NY, nemo3d.NX))
    din[1, 3, 4] = 0.5
    seeds = [(1.5 * D, 2.5 * D, 25.5), (3.5 * D, 2.5 * D, 3.0), (3.5 * D, 2.5 * D, 13.5)]
    path = _nemo_yaml(tmp_path, seeds, {"regulated_sinking": {
        "din_var": "no3", "tau": 1.0, "k_n": 2.0, "w_min": 0.0, "w_max": 2000.0,
        "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}}, levels={"no3": din})
    assert "regulated_sinking" in _info(path)
    _, _, out = contract._track(path)
    s, z = np.zeros(3), np.array([25.5, 3.0, 13.5])
    for g in range(2):
        cells = np.array([np.interp(z[0], [25.0, 35.0], din[2:4, 3, 2]), din[0, 3, 4], din[1, 3, 4]])
        target = 2.0 / (2.0 + cells)
        s = target + (s - target) * np.exp(-600.0 / 3600.0)
        z = np.minimum(z + 2000.0 * s * 600.0 / DAY, [49.999, 13.999, 13.999])
        np.testing.assert_allclose(out["rs_s"][:, g], s, rtol=1e-12)
        np.testing.assert_allclose(out["z"][:, g], z, rtol=1e-12)
    assert z[2] == 13.999 and (z[:2] > [25.6, 3.1]).all() and (z[:2] < [30.0, 10.0]).all()


def test_same_depths_as_on_a_triangle_mesh(tmp_path, monkeypatch):
    """Still water over a flat floor at 100 m, temperature and salinity that change from record to
    record and are the same at every depth (a node mesh interpolates a profile between the layers,
    a cell does not), a settling law and a band to swim to: the same depths on the cells with
    sides and on the triangles of a node mesh until the floor."""
    depths, n_steps = np.array([0.5, 9.0, 25.0, 47.0, 61.0, 90.0]), 12
    series = {"temp": (np.linspace(2.0, 28.0, n_steps + 2), "degC"),
              "salt": (np.linspace(38.0, 30.0, n_steps + 2), "psu")}
    modules = {"buoyancy": LAW, "dvm": {"rule": "fixed_band", "w_down": 0.001, "w_up": 0.0005,
                                        "band": [50.0, 80.0]}}
    _case(tmp_path, monkeypatch, contract.Flow.uniform(0.0, 0.0), bottom=40.0,
          amp=np.ones(n_steps + 2), dt_file=HOUR,
          fields={n: (np.broadcast_to(a[:, None, None, None], (n_steps + 2, 4, 48, 48)), u)
                  for n, (a, u) in series.items()})
    seeds = np.column_stack([np.arange(6) + 0.5, np.arange(6) - 2.5, depths])
    _, _, z, _, _ = _run(tmp_path, "sides", seeds, modules, n_steps=n_steps)
    mesh, data = cm.column_files(tmp_path / "nodes", contract.ZW, scalars=series,
                                 n_time=n_steps + 2)
    _, _, out = contract._track(cm.column_config(tmp_path / "nodes", mesh, data,
                                                 cm.seed_rows(depths), dt=HOUR, n_steps=n_steps,
                                                 modules=modules))
    water = out["z"] < 99.99
    assert water.sum() > 30 and (~water).sum() > 5
    np.testing.assert_allclose(z[:, 1:][water], out["z"][water], rtol=0, atol=1e-9)
    np.testing.assert_allclose(z[:, 1:][~water], 99.999, rtol=1e-12)


#: a first step of an hour at 10 degC, salinity 35, DIN 6, algae 2 and production 0.5 mmol/m3/d
FIELDS = {"temp": (10.0, "degC"), "salt": (35.0, "psu"), "DIN": (6.0, "mmol/m3"),
          "DiaC": (2.0, "mmol/m3"), "NPPd3D": (0.5, "mmol m-3 d-1")}


def _fouled_way(z):
    """A sphere of 0.1 mm and 920 kg/m3 with 1e11 cells/m2 of 2e-16 m3 and 1388 kg/m3, which
    grow by production over algae and are lost by grazing and respiration (no encounters)."""
    a = 1e11 * np.exp((0.5 / 2.0 - 0.39 - 0.1 * 2.0 ** ((10.0 - 20.0) / 10.0)) / DAY * HOUR)
    film = 3.0 * 2e-16 * a / 1e-4
    r, rho = 1e-4 * np.cbrt(1.0 + film), (920.0 + film * 1388.0) / (1.0 + film)
    rho_w, nu = np.vectorize(seawater.state)(10.0, 35.0, z, 0.0)
    return (rho - rho_w) / rho_w * 9.81 * (2.0 * r) ** 2 / (18.0 * nu) * HOUR


def _regulated_way(z):
    target = 1.95 / (1.95 + 6.0)
    return np.full_like(z, 100.0 / DAY * HOUR * target * (1.0 - np.exp(-1.0 / 5.0)))


ENDS = {"surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}
FIRST_STEPS = {
    "dvm": ({"rule": "fixed_band", "w_down": 0.001, "w_up": 0.0005, "band": [35.0, 45.0]},
            lambda z: np.where(z < 35.0, 3.6, np.where(z > 45.0, -1.8, 0.0))),
    "biofouling": ({"r_pl": 1e-4, "rho_pl": 920.0, "a0": 1e11, "law": "stokes", "growth": "npp",
                    "collision_eff": 0.0, "algae_vars": ["DiaC"], "npp_vars": ["NPPd3D"],
                    "npp_units": "mmol_m3_d", **ENDS}, _fouled_way),
    "regulated_sinking": ({"tau": 5.0, "w_max": 100.0, **ENDS}, _regulated_way),
    "bgc_traits": ({"m0": 2e-5, "q10": 2.0, "t_ref": 20.0, "temp_var": "temp"}, None)}


@pytest.mark.filterwarnings("ignore:.*biofilm-depth coupling")
@pytest.mark.parametrize("module", sorted(FIRST_STEPS))
def test_every_allowed_module_runs(tmp_path, monkeypatch, module):
    """The first step of every module: the change of each depth, or the weight left, by hand."""
    _case(tmp_path, monkeypatch, contract.Flow.uniform(0.0, 0.0), bottom=8.0,
          fields={n: (np.full((4, 48, 48), a), u) for n, (a, u) in FIELDS.items()})
    section, way = FIRST_STEPS[module]
    seeds = np.column_stack([np.arange(5) + 0.5, np.arange(5) - 2.5, [12, 22, 40, 55, 62]])
    _, _, z, out, at = _run(tmp_path, module, seeds, {module: section})
    if module in ("biofouling", "regulated_sinking"):
        assert at[f"{module}_dz_min_m"] == pytest.approx(8.0, rel=1e-12)    # the partial bottom layer
    if way is None:
        np.testing.assert_allclose(out["bgc_n"][:, 0], np.exp(-2e-5 * 0.5 * HOUR), rtol=1e-13)
        way = np.zeros_like
    else:
        assert (np.abs(way(z[:, 0])) > 0.1).sum() >= 4
    np.testing.assert_allclose(z[:, 1] - z[:, 0], way(z[:, 0]), rtol=1e-9, atol=1e-12)


@pytest.mark.filterwarnings("ignore:.*biofilm-depth coupling")
def test_a_fouled_sphere_on_the_floor_of_its_cell(tmp_path, monkeypatch):
    """Plastic spheres made heavy by their biofilm, in lit water with algae, are carried over a
    floor of partial bottom cells 4 to 40 m thick.  A sphere held 1 mm above the floor of its cell
    at the end of a step is on the bed at the start of the next one, also after it has moved into
    another cell; one above a deeper floor is not.  In a step that starts on the bed the biofilm is
    only lost, by grazing and respiration at 10 degC; off the bed it grows; a sphere that has
    become light leaves the bed.  (The row ``side_3d``, which refuses the probe, is set aside.)

    Mutants: the floor of the reference layer, or the floor without the 1 mm, for the bed -> red;
    ``on_bed`` not read by the kernel -> red."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(BedProbe)
    monkeypatch.setattr(capabilities, "ROWS",
                        tuple(r for r in capabilities.ROWS if r.row_id != "side_3d"))
    rng = np.random.default_rng(11)
    fields = {**FIELDS, "NPPd3D": (2.4, "mmol m-3 d-1")}
    _, floor = _case(tmp_path, monkeypatch, contract.Flow.uniform(0.25, 0.1),
                     bottom=rng.uniform(4.0, 40.0, (2 * N, 2 * N)),
                     fields={n: (np.full((4, 48, 48), a), u) for n, (a, u) in fields.items()})
    i, j = np.divmod(rng.choice(4 * N * N, 80, replace=False), 2 * N)
    px, py = 0.7 * (i - N + 0.3), 0.7 * (j - N + 0.5)
    seeds = np.column_stack([px, py, floor[_cell(px, py)] - 2.0])
    sphere = {**FIRST_STEPS["biofouling"][0], "r_pl": 1e-3, "a0": 5.1e11, "law": "dietrich1982",
              "collision_eff": 1.0}
    x, y, z, out, _ = _run(tmp_path, "fouled", seeds, {"biofouling": sphere, "bed_probe": {}},
                           n_steps=10)
    assert (out["status"] == contract.ALIVE).all()
    cell = _cell(x, y)
    bed = floor[cell] - BED_GAP
    assert (z <= bed).all()
    held = (z == bed)[:, :-1]
    np.testing.assert_array_equal(out["bp_on_bed"], held)
    came = np.zeros_like(held)
    came[:, 1:] = ((np.diff(cell[0]) != 0) | (np.diff(cell[1]) != 0))[:, :-1]
    assert (held & came).sum() > 20 and (~held & came).sum() > 20
    a, w = out["bf_a"], out["bf_w"]
    survival = np.exp(-(0.39 + 0.1 * 2.0 ** ((10.0 - 20.0) / 10.0)) / DAY * HOUR)
    ratio, rest = a[:, 1:] / a[:, :-1], held[:, 1:]
    assert rest.sum() > 200 and (~rest).sum() > 50
    np.testing.assert_allclose(ratio[rest], survival, rtol=1e-12)
    assert (ratio[~rest] > 1.0).all()
    rises = held & (w < 0.0)
    assert rises.sum() > 20 and (z[:, 1:] < bed[:, 1:])[rises].all()


@pytest.mark.parametrize("bed", ["to_settled", "clamp_alive"])
def test_a_grain_seeded_on_land_is_no_settled_grain(tmp_path, monkeypatch, capsys, bed):
    """West of x = -23 is land.  A grain released there ends OUTSIDE at once, as on a node mesh,
    also in a later pulse; the one beside it sinks, the one released below its floor lies on it.
    The seed message does not promise that they never move."""
    _case(tmp_path, monkeypatch, contract.Flow.uniform(0.0, 0.0), bottom=24.0,
          levels=np.where(np.arange(2 * N)[:, None] == 0, 0, 4))
    seeds = np.array([[-23.5, 0.5, 5.0], [-22.5, 0.5, 5.0], [-20.5, 0.5, 90.0]])
    path = contract._yaml(tmp_path, "sidea", "land", seeds, n_steps=3, three_d=True,
                          modules=_sinking(0.002, bed))
    raw = yaml.safe_load(path.read_text())
    raw["time"].update(n_pulses=2, pulse_interval=HOUR)
    path.write_text(yaml.safe_dump(raw))
    with pytest.warns(UserWarning, match="lie on land or below the floor") as seen:
        assert kelp(["run", str(path)]) == 0
    text = " ".join(str(w.message) for w in seen)
    assert "2 of 3 seeds" in text and "without a physics module" in text
    out = load_trajectories(str(tmp_path / "land.zarr"))
    end = SETTLED if bed == "to_settled" else contract.ALIVE
    np.testing.assert_array_equal(out["status"][:, -1], 2 * [int(ParticleStatus.OUTSIDE),
                                                             contract.ALIVE, end])
    np.testing.assert_allclose(out["z"][[2, 5], -1], 84.0 - 1e-3, rtol=1e-12)
    np.testing.assert_allclose(out["z"][[1, 4], -1], 5.0 + 7.2 * np.array([3, 2]), rtol=1e-12)
    assert "outside: 2 started in a land cell of the mesh\n" in capsys.readouterr().out


@pytest.mark.parametrize("extra", ["alone", "sinking"])
def test_what_is_released_on_land_keeps_its_release_weight(tmp_path, monkeypatch, capsys, extra):
    """It ends before the modules run: no mortality, no missing sample, also in a later pulse."""
    warm = {"temp": (np.where(np.arange(48)[:, None] < 2, np.nan, 10.0) * np.ones((4, 48, 48)),
                     "degree_C")}
    _case(tmp_path, monkeypatch, contract.Flow.uniform(0.0, 0.0), bottom=24.0, fields=warm,
          levels=np.where(np.arange(2 * N)[:, None] == 0, 0, 4))
    modules = {"bgc_traits": {"m0": 1e-4, "q10": 2.0, "t_ref": 10.0}}
    if extra == "sinking":
        modules.update(_sinking(0.001))
    path = contract._yaml(tmp_path, "sidea", "land", np.array([[-23.5, 0.5, 5.0], [0.5, 0.5, 5.0]]),
                          n_steps=3, three_d=True, modules=modules)
    raw = yaml.safe_load(path.read_text())
    raw["time"].update(n_pulses=2, pulse_interval=HOUR)
    path.write_text(yaml.safe_dump(raw))
    with pytest.warns(UserWarning, match="lie on land or below the floor"):
        assert kelp(["run", str(path)]) == 0
    out = load_trajectories(str(tmp_path / "land.zarr"))
    np.testing.assert_array_equal(out["status"][:, -1], 2 * [int(ParticleStatus.OUTSIDE),
                                                             contract.ALIVE])
    np.testing.assert_allclose(out["bgc_n"][:, -1], [1.0, np.exp(-1.08), 1.0, np.exp(-0.72)],
                               rtol=1e-12)
    log = capsys.readouterr().out
    assert "outside: 2 started in a land cell of the mesh\n" in log
    assert " 0 particle-steps with an invalid temperature" in log


@pytest.mark.parametrize("extra", ["alone", "sinking"])
def test_the_end_counts_who_lies_below_the_floor(tmp_path, monkeypatch, capsys, extra):
    """Mortality moves nobody: the particle released below the floor of its cell stays there.  A
    module that moves particles in the vertical has brought it onto the floor."""
    _case(tmp_path, monkeypatch, contract.Flow.uniform(0.0, 0.0), bottom=24.0)
    modules = {"bgc_traits": {"m0": 1e-5}, **(_sinking(0.001) if extra == "sinking" else {})}
    path = contract._yaml(tmp_path, "sidea", "below", np.array([[0.5, 0.5, 90.0], [3.5, 0.5, 5.0]]),
                          n_steps=2, three_d=True, modules=modules)
    with pytest.warns(UserWarning, match="below the floor"):
        assert kelp(["run", str(path)]) == 0
    line = "    alive: 1 are below the floor of their cell, where the velocity is zero\n"
    assert (line in capsys.readouterr().out) == (extra == "alone")


@pytest.mark.parametrize("bed,n", [("clamp_alive", 1), ("to_settled", 0)])
def test_the_run_says_that_the_floor_is_a_staircase(tmp_path, monkeypatch, capsys, bed, n):
    _case(tmp_path, monkeypatch, contract.Flow.uniform(0.0, 0.0), bottom=24.0)
    path = contract._yaml(tmp_path, "sidea", "say", np.array([[0.5, 0.5, 5.0]]), n_steps=1,
                          three_d=True, modules=_sinking(0.001, bed))
    for command in ("info", "run"):
        assert kelp([command, str(path)]) == 0
        assert capsys.readouterr().out.count("the floor is a staircase of cells") == n


def test_a_grain_reenters_above_the_floor_of_its_cell(tmp_path, monkeypatch):
    """Grains that surfaced come back between 2 m and 50 m or the bed, over floors at 3 m and 20 m.
    Mutant: the bed of the nearest node, 0 m here, in ``PostStep`` -> all back at 0 m."""
    shallow = np.arange(2 * N)[:, None] < N
    _case(tmp_path, monkeypatch, contract.Flow.uniform(0.0, 0.0), dz=(10.0, 10.0),
          levels=np.where(shallow, 1, 2), bottom=np.where(shallow, 3.0, 10.0))
    modules = _sinking(-0.002)
    modules["buoyancy"].update(surface_outcome="to_surfaced",
                               reentrain={"tau": 1.0, "depth": [2.0, 50.0]})
    x = np.arange(-20, 20) + 0.5
    _, _, z, out, _ = _run(tmp_path, "back", np.column_stack([x, 0.0 * x + 0.5, 0.0 * x + 1.0]),
                           modules, n_steps=2)
    assert (out["status"] == [int(ParticleStatus.SURFACED), contract.ALIVE]).all()
    assert (z[:, 1] == 0.0).all() and (z[:, 2] >= 2.0).all()
    assert (z[x < 0, 2] <= 2.999).all() and 10.0 < z[x > 0, 2].max() <= 19.999


def test_cut_resumed_threads(tmp_path, monkeypatch):
    """An uneven flow over an uneven floor with grains on the bed when the run is cut: one thread,
    four, and a run cut and resumed after every fifth step write the same bytes."""
    rng = np.random.default_rng(7)
    noise, mean = contract.Flow.noise(rng, 0.2), contract.Flow.uniform(0.3, 0.2)
    _, floor = _case(tmp_path, monkeypatch, lambda *e: noise(*e) + mean(*e),
                     levels=rng.integers(3, 5, (48, 48)), bottom=rng.uniform(4.0, 20.0, (48, 48)),
                     amp=(1.0, -0.4, 1.3, 0.8, 1.1), dt_file=3 * HOUR,
                     fields={"temp": (rng.uniform(2.0, 28.0, (5, 4, 48, 48)), "degC"),
                             "salt": (rng.uniform(30.0, 38.0, (5, 4, 48, 48)), "psu")})
    seeds = np.column_stack([rng.uniform(-20.0, 20.0, (60, 2)), rng.uniform(1.0, 60.0, 60)])
    modules = {"buoyancy": LAW, "bgc_traits": {"m0": 1e-5, "q10": 2.0, "t_ref": 10.0,
                                               "temp_var": "temp"}}

    def run(tag, threads, **numerics):
        path = contract._yaml(tmp_path, "sidea", tag, seeds, n_steps=12, three_d=True,
                              modules=modules)
        raw = yaml.safe_load(path.read_text())
        raw["numerics"].update(numerics)
        path.write_text(yaml.safe_dump(raw))
        before = numba.get_num_threads()
        numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
        try:
            codes = [kelp(["run", str(path)])]
            while codes[-1] == 75 and len(codes) < 9:
                codes.append(kelp(["run", str(path)]))
        finally:
            numba.set_num_threads(before)
        return codes, dict(load_trajectories(str(tmp_path / f"{tag}.zarr")))
    codes, whole = run("one", 1)
    assert codes == [0]
    held = whole["z"] == floor[_cell(whole["lon"] / contract.H, whole["lat"] / contract.H)] - 1e-3
    assert (held & (whole["status"] == contract.ALIVE))[:, [4, 9]].sum(axis=0).min() > 10
    codes, four = run("four", 4)
    assert codes == [0]
    contract._assert_equal(four, whole)
    codes, cut = run("cut", 4, resume="auto", stop_every=5)
    assert codes == [75, 75, 0]
    contract._assert_equal(cut, whole)
