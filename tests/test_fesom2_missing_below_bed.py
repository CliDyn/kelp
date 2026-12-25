"""Missing velocities (NaN) of a FESOM2 store below the bed.

FESOM2 writes zeros below the last wet layer; many stores made from its output
hold a fill value there, which arrives as NaN.  Both must give the same run, on
every path that reads velocities, and a value missing inside the water is
refused at the read of its record.

Each test names in its docstring the change of the source that turns it red.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from kelp.readers import get_reader
from tests import _column_mesh as cm
from tests import _fouling_runs as fr
from tests._bitwise import assert_bitwise
from tests._fesom2_synth import grid_geometry, write_meshdiag

ZI = np.array([0.0, 10.0, 20.0, 40.0, 60.0, 100.0])
MIDS = 0.5 * (ZI[:-1] + ZI[1:])
NX, NY = 15, 5
LON, LAT, TRI = grid_geometry(NX, NY, 5.0, 5.0, 0.02)
N, E, K = LON.size, len(TRI), ZI.size
HOUR = 3600.0
LEVEL_NAMES = ("nlevels", "nlevels_nod2D", "zbar_e_bottom")


def _levels():
    """A shelf that rises from 100 m in the west to 20 m in the east, as FESOM2 builds it: the
    levels of every element first, a node as deep as the deepest element around it.  The last wet
    layers of the nodes and of the elements (0-based)."""
    bed = 100.0 - 80.0 * np.clip((LON - 5.04) / 0.18, 0.0, 1.0)
    elem = np.searchsorted(MIDS, bed[TRI - 1].mean(axis=1)) - 1
    node = np.zeros(N, dtype=int)
    np.maximum.at(node, (TRI - 1).ravel(), np.repeat(elem, 3))
    return node, elem


NODE_LAST, ELEM_LAST = _levels()


def _mesh_file(folder: Path, *, drop=(), bed=None, zarr=False, **levels) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    table = {"nlevels": ELEM_LAST + 2, "nlevels_nod2D": NODE_LAST + 2,
             "zbar_e_bottom": ZI[ELEM_LAST + 1], **levels}
    for name in drop:
        table.pop(name)
    path = write_meshdiag(folder / "fesom.mesh.diag.nc", "ugrid", geometry=(LON, LAT, TRI),
                          zbar=-ZI, zbar_n_bottom=-(ZI[NODE_LAST + 1] if bed is None else bed),
                          **table)
    return path


def _fields(layout="node", n_time=8) -> xr.Dataset:
    """A flow up the shelf that changes with depth, place and time, zero in the ground."""
    x = LON if layout == "node" else LON[TRI - 1].mean(axis=1)
    last = NODE_LAST if layout == "node" else ELEM_LAST
    t = np.arange(n_time)[:, None, None]
    z = MIDS[None, :, None]
    u = 0.35 + 0.05 * np.sin(0.9 * t) - 0.002 * z + 0.4 * (x - 5.0)
    v = 0.04 * np.cos(0.7 * t) + 0.0005 * z + 0.0 * x
    zi = ZI[None, :, None]
    w = 2e-4 * np.sin(0.05 * zi) * (1.0 + 0.2 * t) * (1.0 + LON - 5.0)
    dry = np.arange(K - 1)[:, None] > last
    u[:, dry], v[:, dry], w[:, np.arange(K)[:, None] > NODE_LAST] = 0.0, 0.0, 0.0
    layer = ("time", "nz1", "nod2" if layout == "node" else "elem")
    time = ("time", np.arange(n_time) * 6 * HOUR,
            {"units": "seconds since 2000-01-01 00:00:00", "calendar": "proleptic_gregorian"})
    return xr.Dataset({"unod": (layer, u), "vnod": (layer, v),
                       "w": (("time", "nz", "nod2"), w),
                       "ssh": (("time", "nod2"), np.zeros((n_time, N)))}, coords={"time": time})


def _masked(ds: xr.Dataset, layout="node") -> xr.Dataset:
    """The same store with NaN in the ground (for ``w`` from the bed itself on)."""
    last = NODE_LAST if layout == "node" else ELEM_LAST
    out = ds.copy(deep=True)
    for name in ("unod", "vnod"):
        out[name].values[:, np.arange(K - 1)[:, None] > last] = np.nan
    out["w"].values[:, np.arange(K)[:, None] > NODE_LAST] = np.nan
    return out


SEEDS = [(5.03, 5.031, 75.0), (5.05, 5.043, 45.0), (5.051, 5.05, 18.0), (5.07, 5.037, 30.0),
         (5.1, 5.045, 35.0), (5.12, 5.03, 5.0)]


def _config(folder: Path, mesh: Path, ds: xr.Dataset, *, encoding=None, mode=None, **kw) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(folder / "data.nc", encoding=encoding)
    kw = {"n_steps": 36, "integrator": "rk2", **kw}
    return cm.column_config(folder, mesh, folder / "data.nc", SEEDS, dt=HOUR, mode=mode, **kw)


FLAT = {"Fdrift2D": True, "Fdrift3D": False}
PATHS = {
    "nodes": {},
    "nodes, euler, leastsq w": {"integrator": "euler", "numerics": {"w_interp": "leastsq"}},
    "nodes, rk4, nearest w": {"integrator": "rk4", "numerics": {"w_interp": "nearest"}},
    "linear in depth": {"mode": {"uv_vertical": "linear"}},
    "elements": {"layout": "element", "numerics": {"uv_interp": "leastsq"}},
    "elements, edges": {"layout": "element", "numerics": {"uv_interp": "edge_leastsq"}},
    "elements, linear": {"layout": "element", "numerics": {"uv_interp": "leastsq"},
                         "mode": {"uv_vertical": "linear"}},
    "pchip": {"numerics": {"temporal_reconstruction": "pchip"}},
    "window": {"numerics": {"prefetch_size": 3}},
    "background": {"numerics": {"prefetch_size": 2, "prefetch_background": 1}},
    "float32": {"numerics": {"velocity_float32": True}},
    "packed": {"packed": True},
    "max_levels": {"mode": {"max_levels": 4}},
    "2-D at layer 3": {"mode": {**FLAT, "sigma_layer": 2}},
    "2-D elements": {"layout": "element", "mode": {**FLAT, "sigma_layer": 2},
                     "numerics": {"uv_interp": "leastsq"}},
    "rotated": {"rotation": True},
    "shared": {"shared": True},
}


@pytest.mark.parametrize("name", PATHS)
def test_a_run_over_the_shelf_equals_the_run_with_zeros(name, tmp_path):
    """Particles drift up a shelf: with NaN below the bed the store of the run holds the bits of
    the run with zeros there.

    On the old source the runs stop with "'x' must be finite" or write a depth of NaN.  Mutant:
    any one of the three calls of ``_zero_in_the_ground`` removed -> red."""
    kw = dict(PATHS[name])
    layout, packed = kw.pop("layout", "node"), kw.pop("packed", False)
    rotated, shared = kw.pop("rotation", False), kw.pop("shared", False)
    mesh = _mesh_file(tmp_path / "mesh")
    zeros = _fields(layout)
    pack = {n: {"dtype": "i2", "scale_factor": 1e-4, "_FillValue": -32768}
            for n in ("unod", "vnod")} if packed else None
    runs = {}
    for below, ds in (("zero", zeros), ("nan", _masked(zeros, layout))):
        folder = tmp_path / below
        num = dict(kw.get("numerics", {}))
        if shared:
            num["shared_fields_dir"] = str(folder / "cache")
        cfg = _config(folder, mesh, ds, encoding=pack, **{**kw, "numerics": num})
        if rotated:
            text = cfg.read_text()
            assert text.count("type: fesom2") == 1
            cfg.write_text(text.replace("type: fesom2", "type: fesom2\n  rotation: fesom2"))
        runs[below] = fr.run(cfg)
    want, got = runs["zero"], runs["nan"]
    assert np.ptp(want["lon"][0]) > 0.02                     # they do cross the slope
    for v in ("lon", "lat", "z", "status"):
        assert_bitwise(got[v], want[v], f"{name}: {v}")
    if "2-D" not in name:
        assert np.isfinite(got["z"][got["status"] == 0]).all()


def _read(mesh_path, ds, t=0, **mode):
    reader = get_reader("fesom2")
    mesh = reader.load_mesh(SimpleNamespace(meshpath=str(mesh_path)))
    cfg = SimpleNamespace(**{"Fdrift3D": True, "sigma_layer": None, "var_u": "unod",
                             "var_v": "vnod", "max_levels": None, **mode})
    if cfg.max_levels:
        from kelp.readers import _apply_max_levels
        _apply_max_levels(mesh, cfg)
    return reader.read_velocities(xr.decode_cf(ds), t, mesh, cfg)


@pytest.mark.parametrize("layout", ["node", "element"])
@pytest.mark.parametrize("mode", [{}, {"max_levels": 4}, {"Fdrift3D": False, "sigma_layer": 2}],
                         ids=["3-D", "max_levels", "2-D"])
def test_the_read_gives_the_zeros_and_leaves_the_store(layout, mode, tmp_path):
    """The record read is that of the store with zeros, signed zeros included, and the dataset in
    memory keeps its NaN.

    Mutants: the zeros written into the array read (no copy) -> red; ``w`` filled after its sign
    is turned -> red."""
    mesh = _mesh_file(tmp_path)
    zeros = _fields(layout)
    holes = _masked(zeros, layout)
    before = holes.copy(deep=True)
    got, want = _read(mesh, holes, 1, **mode), _read(mesh, zeros, 1, **mode)
    assert_bitwise(got.u, want.u)
    assert_bitwise(got.v, want.v)
    if want.w is not None:
        assert_bitwise(got.w, want.w)
    xr.testing.assert_identical(holes, before)


def _hole(ds, name, k, columns, t=2):
    ds[name].values[t][k, np.asarray(columns)] = np.nan
    return ds


@pytest.mark.parametrize("name, layout, k, noun, level", [
    ("unod", "node", 1, "node", "layer 1 "), ("vnod", "element", 0, "element", "layer 0 "),
    ("w", "node", 1, "node", "interface 1 ")])
def test_a_value_missing_in_the_water_is_refused(name, layout, k, noun, level, tmp_path):
    """Two columns without a value in a wet layer: the read of that record names the variable, the
    time, how many and the first; the other records are read.

    Mutant: every NaN set to zero -> red."""
    mesh = _mesh_file(tmp_path)
    ds = _hole(_masked(_fields(layout), layout), name, k, [17, 23])
    _read(mesh, ds, 1)
    with pytest.raises(ValueError) as err:
        _read(mesh, ds, 2)
    text = str(err.value)
    for part in (repr(name), f"at 2 {noun}s", "2000-01-01T12:00:00", f"first at {noun} 17", level):
        assert part in text, (part, text)
    assert "nlevels" not in text                              # the levels are known here


@pytest.mark.parametrize("numerics", [{}, {"prefetch_size": 3},
                                      {"prefetch_size": 2, "prefetch_background": 1}])
def test_a_run_stops_with_that_message(numerics, tmp_path):
    """The run stops at the record of the gap with its time, also from a window of records.

    Mutant: the index of the record in place of its time -> red with a window."""
    ds = _hole(_masked(_fields()), "unod", 0, [40], t=4)
    cfg = _config(tmp_path / "run", _mesh_file(tmp_path), ds, numerics=numerics)
    with pytest.raises(ValueError, match=r"'unod' has no value inside the water at 1 node in the "
                                         r"record of 2000-01-02T00:00:00"):
        fr.run(cfg)


def test_the_last_wet_layer_and_the_bed(tmp_path):
    """The last wet layer is water and the bed below it is not.

    Mutant: ``k < last`` in place of ``k <= last`` -> red."""
    mesh = _mesh_file(tmp_path)
    n = int(np.flatnonzero(NODE_LAST == 2)[0])
    e = int(np.flatnonzero(ELEM_LAST == 2)[0])
    for name, layout, col in (("unod", "node", n), ("unod", "element", e), ("w", "node", n)):
        _read(mesh, _hole(_fields(layout), name, 3, [col]), 2)
        with pytest.raises(ValueError, match="inside the water"):
            _read(mesh, _hole(_fields(layout), name, 2, [col]), 2)


def test_max_levels_does_not_move_the_bed(tmp_path):
    """With ``max_levels: 4`` interface 4 of a deep column is water, with and without the levels
    in the mesh file.

    Mutant: the cut table in place of the full one in ``_wet_layers`` -> red without the levels."""
    deep = int(np.flatnonzero(NODE_LAST == 4)[0])
    for i, drop in enumerate([(), ("nlevels_nod2D", "nlevels")]):
        mesh = _mesh_file(tmp_path / str(i), drop=drop)
        with pytest.raises(ValueError, match="'w' has no value inside the water"):
            _read(mesh, _hole(_fields(), "w", 3, [deep]), 2, max_levels=4)


def test_nodes_without_levels_in_the_file(tmp_path):
    """Without ``nlevels_nod2D`` the bed depth tells the last wet layer, a partial bottom cell
    that reaches into the next layer included; a gap in the water is refused and the message says
    which variable the mesh file lacks.  With ``nlevels`` in the file the deepest element around
    the node tells it exactly.

    Mutants: the layer that holds the bed taken as wet -> red; the elements not asked -> red."""
    bed = ZI[NODE_LAST + 1].copy()
    low = NODE_LAST == 2
    bed[low] = 0.5 * (40.0 + MIDS[3])
    zeros = _fields()
    mesh = _mesh_file(tmp_path / "elements", drop=("nlevels_nod2D",), bed=np.full(N, 100.0))
    assert_bitwise(_read(mesh, _masked(zeros)).u, _read(mesh, zeros).u)
    mesh = _mesh_file(tmp_path / "depth", drop=("nlevels_nod2D", "nlevels"), bed=bed)
    assert_bitwise(_read(mesh, _masked(zeros)).u, _read(mesh, zeros).u)
    with pytest.raises(ValueError, match="no nlevels_nod2D.*fesom.mesh.diag.nc"):
        _read(mesh, _hole(_masked(zeros), "unod", 2, np.flatnonzero(low)[:1]), 2)


def test_elements_without_levels_in_the_file(tmp_path):
    """``zbar_e_bottom`` or ``nlevels`` alone tells the layers of the elements.  Without both an
    element is dry below its shallowest node; between there and its own bed the mesh cannot tell,
    and the message says so.

    Mutants: ``elem_last_layer`` not read -> red; the deepest node in place of the shallowest ->
    red; a silent zero there -> red."""
    zeros = _fields("element")
    for absent in ("nlevels", "zbar_e_bottom"):
        one = _mesh_file(tmp_path / absent, drop=(absent,))
        assert_bitwise(_read(one, _masked(zeros, "element")).u, _read(one, zeros).u)
    none = _mesh_file(tmp_path / "none", drop=("nlevels", "zbar_e_bottom"))
    shallowest = NODE_LAST[TRI - 1].min(axis=1)
    sure = zeros.copy(deep=True)
    sure["unod"].values[:, np.arange(K - 1)[:, None] > shallowest] = np.nan
    assert np.isnan(sure["unod"].values).any()
    assert_bitwise(_read(none, sure).u, _read(none, zeros).u)
    assert (shallowest > ELEM_LAST).any()
    with pytest.raises(ValueError, match="has no nlevels.*below the bed.*extract_fesom_region"):
        _read(none, _masked(zeros, "element"))


def test_a_mesh_without_any_depth(tmp_path):
    """A mesh file without levels and bed depths (depth 0 everywhere) cannot place the gap: it is
    refused and says what is missing.

    Mutant: the depth 0 read as a bed -> every layer below the first silently zero -> red."""
    mesh = _mesh_file(tmp_path, drop=LEVEL_NAMES, bed=np.zeros(N))
    with pytest.raises(ValueError, match="no nlevels_nod2D .and no zbar_n_bottom"):
        _read(mesh, _masked(_fields()))


def test_the_ice_above_a_cavity(tmp_path):
    """Under an ice shelf the layers above the first wet one are ice: a missing value there is
    that of the first wet layer on nodes and zero on elements and in ``w``, below it refused.

    Mutant: ``first`` left out -> red."""
    ul_n, ul_e = np.ones(N, int), np.ones(E, int)
    ul_n[:4], ul_e[:4] = 3, 3
    mesh = _mesh_file(tmp_path, ulevels=ul_e)
    with xr.open_dataset(mesh) as ds:
        full = ds.load()
    full["ulevels_nod2D"] = (("nod2",), ul_n.astype(np.int32))
    full.to_netcdf(tmp_path / "cavity.nc")
    for layout, k_ice in (("node", 2), ("element", 2)):
        ds = _fields(layout)
        for name in ("unod", "vnod"):
            ds[name].values[:, :k_ice, :4] = np.nan
        ds["w"].values[:, :k_ice + 1, :4] = np.nan
        vel = _read(tmp_path / "cavity.nc", ds)
        assert (vel.u[:2, :4] == (vel.u[2, :4] if layout == "node" else 0)).all()
        assert (vel.w[:3, :4] == 0).all()
        with pytest.raises(ValueError, match="layer 2 "):
            _read(tmp_path / "cavity.nc", _hole(ds, "unod", 2, [1]), 2)
    with pytest.raises(ValueError, match="interface 3 "):
        _read(tmp_path / "cavity.nc", _hole(_fields(), "w", 3, [1]), 2)


def test_w_missing_at_the_sea_surface_is_zero(tmp_path):
    """FESOM2 since 2026 writes the fill value in place of every number below 1e-30, and ``w``
    through the sea surface is exactly 0 at a few nodes of an ordinary record.

    Mutant: the gap at interface 0 refused, as before -> red."""
    ds = _fields()
    assert (ds["w"].values[2][0] == 0).all()
    mesh = _mesh_file(tmp_path)
    assert_bitwise(_read(mesh, _hole(ds.copy(deep=True), "w", 0, [17, 30]), 2).w, _read(mesh, ds, 2).w)


def test_a_file_cut_to_one_layer(tmp_path):
    """A 2-D run on a file that keeps one layer with its depth: the depth tells the layer, so the
    shelf is ground there.

    Mutant: the position in the file taken as the layer -> red."""
    mesh = _mesh_file(tmp_path)
    zeros = _fields()
    cut = {n: d.drop_vars(["w"]).assign_coords(nz1=MIDS).isel(nz1=[3])
           for n, d in (("nan", _masked(zeros)), ("zero", zeros))}
    got, want = (_read(mesh, cut[n], Fdrift3D=False) for n in ("nan", "zero"))
    assert_bitwise(got.u, want.u)


def test_a_field_without_a_depth_is_left_alone(tmp_path):
    """A velocity without a vertical dimension (ice, one level of unknown depth) is taken as it
    is stored."""
    mesh = _mesh_file(tmp_path)
    ds = _masked(_fields()).isel(nz1=4).drop_vars("w")
    vel = _read(mesh, ds, Fdrift3D=False)
    assert_bitwise(vel.u, ds["unod"].values[0])


def test_an_extracted_region_keeps_the_levels(tmp_path):
    """The subset mesh of ``utils/extract_fesom_region.py`` gives the same wet layers, cavities
    included.

    Mutant: ``ulevels_nod2D`` not copied -> red."""
    from kelp.readers.fesom2 import _wet_layers
    path = Path(__file__).resolve().parents[1] / "utils" / "extract_fesom_region.py"
    spec = importlib.util.spec_from_file_location("extract_fesom_region", path)
    tool = importlib.util.module_from_spec(spec)
    sys.modules["extract_fesom_region"] = tool
    spec.loader.exec_module(tool)
    ul_n = np.ones(N, np.int32)
    ul_n[20:30] = 2
    mesh = _mesh_file(tmp_path, ulevels=np.ones(E, int))
    with xr.open_dataset(mesh) as ds:
        ds.load().assign(ulevels_nod2D=(("nod2",), ul_n)).to_netcdf(tmp_path / "full.nc")
    source = tool.load_mesh_source(tmp_path / "full.nc")
    keep = np.flatnonzero(LON[TRI - 1].min(axis=1) > 5.09)
    nodes = np.unique(TRI[keep] - 1)
    local = np.full(N, -1)
    local[nodes] = np.arange(nodes.size)
    sel = SimpleNamespace(node_ids=nodes, elem_ids=keep, node_global_to_local=local)
    subset = tool.build_subset_mesh_dataset(source, sel, {}, False)
    for fmt, out in (("netcdf", tmp_path / "s.nc"), ("zarr", tmp_path / "s.zarr")):
        tool._write_dataset(subset, out, fmt)
        small = get_reader("fesom2").load_mesh(SimpleNamespace(meshpath=str(out)))
        first, last, missing = _wet_layers(small, "node")
        np.testing.assert_array_equal(last, NODE_LAST[nodes])
        np.testing.assert_array_equal(first, ul_n[nodes] - 1)
        assert missing == ""
        np.testing.assert_array_equal(_wet_layers(small, "element")[1], ELEM_LAST[keep])


def test_the_velocity_sampler_reads_the_same(tmp_path):
    """``FlowSampler`` reads through the reader of the run: over the shelf it returns the velocity
    of the store with zeros.

    Mutant: ``u`` not filled -> red."""
    from kelp.statistics import FlowSampler
    mesh = _mesh_file(tmp_path)
    zeros = _fields()
    lon, lat = np.linspace(5.05, 5.25, 21), np.full(21, 5.043)
    got = []
    for name, ds in (("nan", _masked(zeros)), ("zero", zeros)):
        cfg = _config(tmp_path / name, mesh, ds,
                      time_={"start_time_idx": None, "start_date": "2000-01-01T06:00"})
        with FlowSampler(cfg) as fs:
            got.append(fs.velocity(lon, lat, np.full(21, 35.0)))
    for a, b in zip(*got):
        assert np.isfinite(a).all()
        assert_bitwise(np.asarray(a), np.asarray(b))


def test_a_field_without_gaps_is_not_copied(tmp_path):
    """A record without a missing value is handed on as the array read.

    Mutant: the copy made before the test for NaN -> red."""
    from kelp.readers.fesom2 import _zero_in_the_ground
    a = np.ones((K - 1, N), dtype=np.float32)
    assert _zero_in_the_ground(a, "u", None, "node", range(K - 1), None, 0) is a
