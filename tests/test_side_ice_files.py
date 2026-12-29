"""Sea-ice files on the cells and sides of a C-grid mesh, read as an auxiliary stream.

The reader of the run's own mesh opens them (``data.aux_streams.<name>.reader``): the ice speeds
come on the sides of the mesh, a side without a number stays without one, a closed side is 0, and
speeds that are not on the U and V points are refused.  The files are synthetic: a global raster
with its seam and north fold (``tests/_nemo_cgrid_orca.py``), a small box, the three file forms of
``tests/_mitgcm_files.py`` and the four tiles of ``tests/_side_reader.py``.  The expected speeds
are picked from the rasters by this file.
"""
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp import readers
from kelp.cli.main import main as kelp
from kelp.core.config import ModeConfig, load_config, parse_aux_streams
from kelp.engine import registry
from kelp.numerics.stream_sampling import rotate_record_vectors
from kelp.readers import get_reader
from kelp.readers.nemo._layout import nemo_cgrid_canonical, nemo_cgrid_to_canonical
from kelp.readers.streams import source_vars
from kelp.tracking import run_tracking
from tests import _side_reader, _surface_drift_synth as sd
from tests._mitgcm_files import DIMS, FORMS, NAMES, box, save, make, uniform
from tests._module_stream_ice import PlainIce, StreamIce
from tests._nemo_cgrid_orca import canon_layout, strip
from tests.test_nemo_cgrid import ORCA_IDS, ORCA_LAYOUTS, _orca_case, _write as write_box
from tests.test_side_reader_contract import Flow, _write as write_tiles

MODE = ModeConfig(Fdrift2D=True, Fdrift3D=False)
ROLES = {"u": "siu", "v": "siv", "conc": "siconc"}
NOT_UV = "these are not the normal speeds at the U and V points of the grid"


def _spec(path, roles=ROLES, reader="nemo", **more):
    raw = {"reader": reader, "variables": dict(roles), "time_averaging": "instant", **more,
           "path": [str(p) for p in path] if isinstance(path, (list, tuple)) else str(path)}
    return parse_aux_streams({"ice": raw}, None)["ice"]


def _open(path, mesh, roles=ROLES, reader="nemo", **more):
    """The stream: ``read(index)`` gives a record of all roles."""
    spec, cls = _spec(path, roles, reader, **more), get_reader(reader)
    ds = cls.open_stream(spec, mesh, MODE)
    grid = cls.stream_grid(ds, spec, mesh, MODE)
    names = {v.role: v.names for v in spec.variables}
    return SimpleNamespace(ds=ds, grid=grid, read=lambda k: cls.read_stream_record(
        ds, k, grid, names, None, MODE, open_water_ok=tuple(names), ice_guard=None))


# ---------------------------------------------------------------------------
# a global raster with seam and fold
# ---------------------------------------------------------------------------

AMP = (1.0, -0.5, 2.0, 0.25)
DAYS = ("2019-12-30T12", "2019-12-31T12", "2020-01-01T12", "2020-01-02T12")


@pytest.fixture(params=ORCA_LAYOUTS, ids=ORCA_IDS)
def globe(request, tmp_path):
    """The mesh, and the speeds ``u``, ``v`` (m/s) and the concentration ``a`` (%) of the ice on
    the canonical raster: another number at every point, 0 on closed sides and on land; ``own``:
    the same with a number only where the cell with the same indices has ice, as CMIP6 files."""
    fold, halo = request.param
    cfg, *_ = _orca_case(tmp_path, fold, halo)
    with xr.open_dataset(tmp_path / "mesh_mask.nc") as ds:
        ds = ds.load()
    ds["tmask"][0, 4:6, 8:11] = 0.0                                 # an island
    cfg.mesh.meshpath = str(tmp_path / "with_island.nc")
    ds.to_netcdf(cfg.mesh.meshpath)
    mesh = get_reader("nemo").load_mesh(cfg.mesh)
    wet = nemo_cgrid_to_canonical(ds["tmask"].values[0], mesh.reader_data.layout, "T") > 0
    lay, rng = canon_layout(fold), np.random.default_rng(3)
    a = nemo_cgrid_to_canonical(rng.uniform(20.0, 95.0, lay.shape) * (rng.random(lay.shape) > 0.4),
                                lay, "T") * wet
    open_u, open_v = wet.copy(), wet.copy()
    open_u[:, :-1] &= wet[:, 1:]
    open_v[:-1] &= wet[1:]
    u, v = (nemo_cgrid_to_canonical(rng.normal(0.0, 0.2, lay.shape) * o, lay, k, vector=True)
            for o, k in ((open_u, "U"), (open_v, "V")))
    own = [np.where(a > 0, x, np.nan) for x in (u, v, a)]
    for x, kind in zip(own, "UV"):                                  # no number on closed sides
        x[(u, v)[kind == "V"] == 0] = np.nan
    return SimpleNamespace(folder=tmp_path, mesh=mesh, lay=lay, halo=halo, u=u, v=v, a=a, own=own)


def _ice(g, name, u, v, a, records=range(4), epoch="2000-01-01", only=ROLES.values()):
    """A file of the records; the rasters without what the raw form of the layout lacks."""
    t = np.array(DAYS, "M8[s]")[list(records)]
    days = (t - np.datetime64(epoch, "s")) / np.timedelta64(1, "D")
    amp = np.array(AMP)[list(records), None, None]
    data = {n: (("time_counter", "y", "x"), f * strip(x, g.halo), {"units": w})
            for n, x, f, w in (("siu", u, amp, "m s-1"), ("siv", v, amp, "m s-1"),
                               ("siconc", a, np.ones_like(amp), "%")) if n in only}
    xr.Dataset(data, coords={"time_counter": ("time_counter", days, {
        "units": f"days since {epoch}", "calendar": "standard"})}).to_netcdf(g.folder / name)
    return g.folder / name


def _without_copies(g, x, kind):
    """``x`` with no number at the points the global raster holds twice."""
    jj, ii = np.indices(g.lay.shape)
    j, i, _ = nemo_cgrid_canonical(kind, jj, ii, g.lay)
    return np.where((j == jj) & (i == ii), x, np.nan)


def _picked(g, u, v):
    """The speeds on the sides from the canonical rasters; 0 on closed sides."""
    rd = g.mesh.reader_data
    s = np.concatenate([u.ravel()[rd.u_faces], v.ravel()[rd.v_faces]])
    s[rd.face_levels == 0] = 0.0
    return s


def test_a_missing_thickness_stays_missing(globe):
    """Published files hold a thickness only where there is ice: a wet cell without a number has
    none, in the stream and in the ordinary read of a cell scalar, the copies of the global raster
    included; between two records it is then unknown.  Mutant: the missing number read as 0."""
    g = globe
    thick = np.where(g.a > 0, 0.02 * g.a, np.nan)
    path = _ice(g, "ice.nc", g.u, g.v, g.a)
    with xr.open_dataset(path, decode_times=False) as ds:
        ds = ds.load()
    ds["sithick"] = ds["siconc"].copy(data=np.repeat(strip(thick, g.halo)[None], 4, 0))
    ds.to_netcdf(g.folder / "thick.nc")
    n = g.mesh.sides.n_wet
    want = thick.ravel()[g.mesh.reader_data.cells[:n]]
    assert 5 < np.isnan(want).sum() < n - 5
    rec = _open(g.folder / "thick.nc", g.mesh, {**ROLES, "thickness": "sithick"}).read(1)
    np.testing.assert_array_equal(rec["thickness"][:n], want)
    got = get_reader("nemo").read_scalar_fields(
        ds.rename(time_counter="time"), 1, g.mesh, ["sithick"], MODE)["sithick"]
    np.testing.assert_array_equal(got[:n], want)
    assert np.isnan(got[n:]).all()


def test_a_file_with_every_number(globe):
    """The bytes of a normal read of the same rasters.  Mutant: v beside u."""
    g = globe
    s = _open(_ice(g, "ice.nc", g.u, g.v, g.a), g.mesh)
    assert s.grid.kind == "side" and s.grid.mesh is g.mesh
    closed = g.mesh.reader_data.face_levels == 0
    assert closed.sum() > 5
    for k, amp in enumerate(AMP):
        rec = s.read(k)
        plain = xr.Dataset({"u": (("time", "y", "x"), s.ds["siu"].values),
                            "v": (("time", "y", "x"), s.ds["siv"].values)})
        want = get_reader("nemo").read_velocities(plain, k, g.mesh, MODE).u
        assert rec["u"].tobytes() == want.tobytes()
        np.testing.assert_array_equal(rec["u"], amp * _picked(g, g.u, g.v))
        assert rec["v"].shape == (0,) and (rec["u"][closed] == 0).all()
        n = g.mesh.sides.n_wet
        np.testing.assert_array_equal(rec["conc"][:n], g.a.ravel()[g.mesh.reader_data.cells[:n]])


@pytest.mark.parametrize("copies", ["empty", "as their own cell"])
def test_missing_sides_stay_missing(globe, copies):
    """A number only where the file's own cell has ice; the points that a global raster holds twice
    have none in the copies, or have one where the cell of the copy has ice.  Mutants: a missing
    speed read as 0; a copy compared with a missing number."""
    g, (u, v, a) = globe, globe.own
    want = _picked(g, u, v)
    if copies == "empty":
        u, v, a = (_without_copies(g, x, kind) for x, kind in zip((u, v, a), "UVT"))
    else:                                       # both kinds of difference are there
        jj, ii = np.indices(g.lay.shape)
        j, i, _ = nemo_cgrid_canonical("V", jj, ii, g.lay)
        there, original = (np.isfinite(x) & (g.v != 0) for x in (v, v[j, i]))
        assert (there & ~original).any() and (~there & original & (g.v != 0)).any()
    s = _open(_ice(g, "ice.nc", u, v, a), g.mesh)
    closed = g.mesh.reader_data.face_levels == 0
    assert 10 < np.isnan(want).sum() < 0.8 * want.size and not np.isnan(want[closed]).any()
    for k, amp in enumerate(AMP):
        rec = s.read(k)
        np.testing.assert_array_equal(rec["u"], amp * want)
        n = g.mesh.sides.n_wet
        conc = rec["conc"][:n]
        assert 0 < np.isnan(conc).sum() < n
        np.testing.assert_array_equal(np.nan_to_num(conc),
                                      g.a.ravel()[g.mesh.reader_data.cells[:n]])


def test_one_file_three_files_two_years(globe):
    """The same records from one file, one per variable, and yearly files with an epoch each."""
    g = globe
    whole = _open(_ice(g, "ice.nc", *g.own), g.mesh)
    split = [_ice(g, f"{n}.nc", *g.own, only=(n,)) for n in ROLES.values()]
    years = [_ice(g, "y2020.nc", *g.own, records=(2, 3), epoch="2020-01-01"),
             _ice(g, "y2019.nc", *g.own, records=(0, 1), epoch="2019-01-01")]
    for files in (split, years):
        s = _open(files, g.mesh)
        for var, ref in zip(source_vars(s.ds), source_vars(whole.ds)):
            assert var.source_labels == ref.source_labels and len(var.source_labels) == 4
            assert all(d in label for d, label in zip(DAYS, var.source_labels))
        for k in range(4):
            got, want = s.read(k), whole.read(k)
            for role in ("u", "v", "conc"):
                assert got[role].tobytes() == want[role].tobytes()


def test_speeds_at_the_cell_centres(globe):
    """The mean of two sides, as a model with cell-centred ice output writes it, is refused at the
    open, from the first record that has ice.  Red without the check of the closed sides, and on a
    mesh with a fold with the copies compared before it."""
    g = globe
    ut, vt = 0.5 * (g.u + np.roll(g.u, 1, 1)), 0.5 * (g.v + np.roll(g.v, 1, 0))
    path = _ice(g, "centre.nc", ut, vt, g.a)
    with xr.open_dataset(path, decode_times=False) as ds:
        ds = ds.load()
    ds["siu"][0], ds["siv"][0] = np.nan, np.nan
    ds.to_netcdf(g.folder / "later.nc")
    with pytest.raises(ValueError, match=r"data.aux_streams.ice: sea ice: \d+ closed cell sides have "
                                         rf"a speed: {NOT_UV} \(siu, siv\)"):
        _open(g.folder / "later.nc", g.mesh)


def test_copies_that_differ(globe):
    """Two different numbers for one point: refused also in a file with missing values."""
    g = globe
    u, v, a = (x.copy() for x in g.own)
    if not g.halo and g.lay.fold == "F":
        kind, x = "V", v                                    # the fold row alone is there twice
    else:
        kind, x = ("U", u) if g.halo else ("V", v)
    jj, ii = np.indices(g.lay.shape)
    j, i, _ = nemo_cgrid_canonical(kind, jj, ii, g.lay)
    both = ((j != jj) | (i != ii)) & np.isfinite(x) & np.isfinite(x[j, i])
    if not g.halo:
        both[-1], both[:, 0], both[:, -1] = False, False, False
    if not both.any():
        pytest.skip("no point is there twice")
    x[tuple(np.argwhere(both)[0])] += 0.01
    with pytest.raises(ValueError, match="1 halo / fold copies differ"):
        _open(_ice(g, "ice.nc", u, v, a), g.mesh)


# ---------------------------------------------------------------------------
# a small box, through the configuration
# ---------------------------------------------------------------------------

@pytest.fixture
def modules(monkeypatch, tmp_path):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(StreamIce)
    registry.register_module(PlainIce)


NY, NX, D = 8, 9, 0.1


def _box(folder, *, factor=100.0, centre=False, calendar="standard", shape=(NY, NX)):
    """An ocean at rest and an ice file beside it, hourly from 2020-01-01."""
    tmask = np.ones((NY, NX))
    tmask[3:5, 4:6] = 0.0
    still = np.zeros((NY, NX))
    data, mask = write_box(folder, NY, NX, 0.0, tmask, still, still)
    wet, rng = tmask > 0, np.random.default_rng(1)
    u, v = rng.normal(0.0, 0.1, (2, NY, NX))
    u[:, :-1] *= wet[:, 1:]
    v[:-1] *= wet[1:]
    u, v = u * wet, v * wet
    if centre:
        u, v = 0.5 * (u + np.roll(u, 1, 1)), 0.5 * (v + np.roll(v, 1, 0))
    ice = {"siu": (u, "m s-1"), "siv": (v, "m s-1"), "siconc": (0.9 * factor * wet, "%")}
    xr.Dataset({n: (("time_counter", "y", "x"), np.broadcast_to(a, (3, NY, NX))[:, :shape[0], :shape[1]],
                    {"units": w}) for n, (a, w) in ice.items()},
               coords={"time_counter": ("time_counter", np.arange(3) * 3600.0, {
                   "units": "seconds since 2020-01-01", "calendar": calendar})}
               ).to_netcdf(folder / "icemod.nc")
    return data, mask


def _yaml(folder, data, mask, *, stream=None, module=None, mode=None, **box_mesh):
    np.savetxt(folder / "seeds.dat", [[2.5 * D, 2.0 * D]])
    raw = {"mode": mode or {"Fdrift2D": True, "Fdrift3D": False},
           "numerics": {"dt": 600, "integrator": "euler", "temporal_interp": True},
           "mesh": {"type": "nemo", "meshpath": mask, "nemo_grid": "cgrid", **box_mesh},
           "data": {"ncinput": data, "inicloud": str(folder / "seeds.dat"),
                    "time_averaging": "instant", "output_path": str(folder / "out.zarr"),
                    "aux_streams": {"ice": {
                        "reader": "nemo", "path": str(folder / "icemod.nc"), "time_averaging": "instant",
                        "variables": {"u": "siu", "v": "siv", "a_ice": "siconc"}, **(stream or {})}}},
           "time": {"start_time_idx": 0, "n_steps": 2}, "modules": module or {"stream_ice": {}}}
    path = folder / "run.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def _refused(path, capsys, *words):
    """``kelp info`` and the run refuse with the same words, before any output."""
    capsys.readouterr()
    assert kelp(["info", str(path)]) == 1
    said = capsys.readouterr().err
    with pytest.raises((ValueError, NotImplementedError)) as why:
        run_tracking(load_config(str(path)))
    for text in (said, str(why.value)):
        assert all(w in text for w in words), text
    assert not (path.parent / "out.zarr").exists()


@pytest.mark.parametrize("factor", [100.0, 1.0])
def test_info_names_the_stream(modules, tmp_path, capsys, factor):
    """Percent and fraction are told by the values (the attribute says % both times)."""
    path = _yaml(tmp_path, *_box(tmp_path, factor=factor))
    assert kelp(["info", str(path)]) == 0
    said = capsys.readouterr().out
    assert "ice: nemo, icemod.nc (1 file)" in said and "u <- siu" in said and "covered" in said
    assert "the run mesh (56 cells)" in said
    assert ("disagrees with the values; using fraction" in said) == (factor == 1.0)


def test_speeds_at_the_cell_centres_are_refused_before_any_output(modules, tmp_path, capsys):
    path = _yaml(tmp_path, *_box(tmp_path, centre=True))
    _refused(path, capsys, "data.aux_streams.ice: sea ice:", NOT_UV, "(siu, siv)")


def test_another_raster_is_refused(modules, tmp_path, capsys):
    path = _yaml(tmp_path, *_box(tmp_path, shape=(NY, NX - 1)))
    _refused(path, capsys, "data.aux_streams.ice: si", f"({NY}, {NX - 1})", f"({NY}, {NX})")


def test_ice_on_latitudes_and_longitudes_is_refused(modules, tmp_path, capsys):
    path = _yaml(tmp_path, *_box(tmp_path), stream={"reader": "cf_latlon"})
    _refused(path, capsys, "must be on the run's own mesh", "reader cf_latlon",
             "the reader of the run's mesh")


def test_a_mesh_without_sides_is_refused(modules, tmp_path, capsys):
    path = _yaml(tmp_path, *_box(tmp_path), nemo_grid="tpoint")
    raw = yaml.safe_load(path.read_text())
    raw["numerics"]["uv_interp"] = "barycentric"
    path.write_text(yaml.safe_dump(raw))
    _refused(path, capsys, "velocities on the cell sides")


@pytest.mark.parametrize("module,roles", [
    ({"plain_ice": {}}, {"a_ice": "siconc"}),
    ({"windage": {"stream": "ice", "wind_factor": 0.03}}, {"u10": "siu", "v10": "siv"})])
def test_no_other_field_comes_from_such_a_stream(modules, tmp_path, capsys, module, roles):
    """The core has no sample of a plain field on cells or sides from a stream."""
    path = _yaml(tmp_path, *_box(tmp_path), module=module, stream={"variables": roles})
    _refused(path, capsys, "data.aux_streams.ice", "sea ice", "cf_latlon")


def test_levels_and_sums(tmp_path):
    """One level is dropped, more are refused; a speed is one variable."""
    data, mask = _box(tmp_path)
    mesh = get_reader("nemo").load_mesh(SimpleNamespace(
        meshpath=mask, options={"nemo_grid": "cgrid", "nemo_partial_cells": "shrunk"},
        rotation=None, r_earth=None))
    with xr.open_dataset(tmp_path / "icemod.nc", decode_times=False) as ds:
        ds = ds.load()
    for n in (1, 2):
        ds.expand_dims(ncat=n, axis=1).to_netcdf(tmp_path / f"cat{n}.nc")
    want, got = (_open(tmp_path / f, mesh).read(1) for f in ("icemod.nc", "cat1.nc"))
    for role in want:
        np.testing.assert_array_equal(got[role], want[role])
    with pytest.raises(ValueError, match="siu .* has 2 levels"):
        _open(tmp_path / "cat2.nc", mesh)
    with pytest.raises(ValueError, match="variables.u: the ice velocity is one variable"):
        _open(tmp_path / "icemod.nc", mesh, {**ROLES, "u": ["siu", "siv"]})
    twice = _open(tmp_path / "icemod.nc", mesh, {**ROLES, "conc": ["siconc", "siconc"]}).read(1)
    np.testing.assert_array_equal(twice["conc"], 2.0 * want["conc"])


def test_calendar_spelling(modules, tmp_path):
    """``360d``, as the model's output server writes it."""
    data, mask = _box(tmp_path, calendar="360d")
    mesh = get_reader("nemo").load_mesh(load_config(str(_yaml(tmp_path, data, mask))).mesh)
    assert source_vars(_open(tmp_path / "icemod.nc", mesh).ds)[0].calendar == "360_day"


# ---------------------------------------------------------------------------
# the three file forms of the other C-grid model
# ---------------------------------------------------------------------------

MIT_ROLES = {"u": "SIuice", "v": "SIvice", "conc": "SIarea"}


def _mit_case(folder, form):
    """The grid, the ocean and the ice speeds of its top layer, with a level dimension of length 1
    in the mnc forms; the concentration names the cell."""
    grid, data = make(form, uniform(0.1, 0.05), box(0.0, 0.1, 8, 0.0, 0.6, 6, islands=((3, 4), (3, 5))),
                      amp=(1.0, 2.0))
    t = DIMS[form][0]
    names = dict(zip(("SIuice", "SIvice", "SIarea"), (NAMES[form][k] for k in (0, 1, 3))))
    top = {n: data[o].isel(Z=slice(0, 1)) for n, o in names.items()}
    ice = xr.Dataset({n: ((t, "Zd000001") + a.dims[2:], a.values.copy()) for n, a in top.items()},
                     coords={t: data[t]})
    save(folder, grid, data)
    return ice if form != "xmitgcm" else ice.isel(Zd000001=0), data


def _mit_mesh(folder):
    from kelp.readers.mitgcm._grid import build_mesh, load_grid
    return build_mesh(load_grid(folder / "grid.nc"), "test")


@pytest.mark.parametrize("form", FORMS)
def test_the_other_forms(tmp_path, form):
    """The speeds of a normal read of the top layer, bit for bit; a side without a number stays so,
    and only for the ice.  Mutant: the missing speed refused, or read as 0."""
    ice, data = _mit_case(tmp_path, form)
    ice.to_netcdf(tmp_path / "ice.nc")
    mesh, cls = _mit_mesh(tmp_path), get_reader("mitgcm")
    s = _open(tmp_path / "ice.nc", mesh, MIT_ROLES, "mitgcm")
    ocean = cls.open_dataset(str(tmp_path / "data.nc"), mode_cfg=MODE)
    n = mesh.sides.n_wet
    for k in (0, 1):
        rec, want = s.read(k), cls.read_velocities(ocean, k, mesh, MODE)
        assert rec["u"].tobytes() == want.u.tobytes() and rec["v"].size == 0
        np.testing.assert_array_equal(rec["conc"][:n], cls.read_scalar_fields(
            ocean.assign(m=ocean.u.dims and (("time", "y", "x"), data[NAMES[form][3]].values[:, 0])),
            k, mesh, ["m"], MODE)["m"][:n])
    row = [slice(None)] * (ice["SIuice"].ndim - 2) + [2, 3]
    ice["SIuice"].values[tuple(row)] = np.nan
    ice.to_netcdf(tmp_path / "gap.nc")
    got = _open(tmp_path / "gap.nc", mesh, MIT_ROLES, "mitgcm").read(0)["u"]
    side = np.flatnonzero(np.isnan(got))
    assert side.size == 1 and mesh.reader_data.used[side[0]] == 2 * mesh.reader_data.shape[1] + 3
    np.testing.assert_array_equal(np.delete(got, side), np.delete(s.read(0)["u"], side))
    gap = xr.Dataset({"u": (("time", "y", "xg"), ice["SIuice"].values.reshape(
        2, *ice["SIuice"].shape[-2:])), "v": (("time", "yg", "x"), ice["SIvice"].values.reshape(
            2, *ice["SIvice"].shape[-2:]))}, coords={"time": [0, 1]})
    with pytest.raises(ValueError, match="U has no number at 1 open sides"):
        cls.read_velocities(gap, 0, mesh, MODE)


@pytest.mark.parametrize("form", FORMS)
def test_the_other_forms_refuse(tmp_path, form):
    ice, _ = _mit_case(tmp_path, form)
    mesh = _mit_mesh(tmp_path)
    centre = ice.copy(deep=True)
    a = centre["SIuice"].values
    a[...] = 0.5 * (a + np.roll(a, -1, -1))
    centre.to_netcdf(tmp_path / "centre.nc")
    with pytest.raises(ValueError, match=rf"{NOT_UV} \(SIuice, SIvice\)"):
        _open(tmp_path / "centre.nc", mesh, MIT_ROLES, "mitgcm")
    y = ice["SIarea"].dims[-2]
    ice.isel({y: slice(0, -2)}).to_netcdf(tmp_path / "cut.nc")
    with pytest.raises(ValueError, match=r"data.aux_streams.ice: SI\w+ .*\(6, 8\)"):
        _open(tmp_path / "cut.nc", mesh, MIT_ROLES, "mitgcm")
    # a mesh with sides that another reader made
    with pytest.raises(ValueError, match="data.aux_streams.ice: .*the reader of the run's mesh"):
        _open(tmp_path / "centre.nc", mesh, MIT_ROLES, "nemo")


# ---------------------------------------------------------------------------
# the four tiles, and what holds for every reader
# ---------------------------------------------------------------------------

def test_four_tiles(tmp_path, monkeypatch):
    """A reader has the stream from the mixin and two small methods; its raster has three
    dimensions here."""
    monkeypatch.setitem(readers._READERS, "tiles", _side_reader.SideReader)
    write_tiles(tmp_path, Flow.noise(np.random.default_rng(4), 0.3), amp=(1.0, 0.5))
    cls = _side_reader.SideReader
    mesh = cls.load_mesh(SimpleNamespace(meshpath=str(tmp_path / "grid.nc"), rotation=None,
                                         crop_bbox=None))
    ocean = cls.open_dataset(str(tmp_path / "data.nc"))
    surface = ocean.isel(z=0).rename(U="ui", V="vi", mark="a").drop_vars("levels")
    surface.to_netcdf(tmp_path / "ice.nc")
    roles = {"u": "ui", "v": "vi", "conc": "a"}
    s = _open(tmp_path / "ice.nc", mesh, roles, "tiles")
    for k in (0, 1):
        want = cls.read_velocities(ocean, k, mesh, MODE, sample_vars=["mark"])
        rec = s.read(k)
        assert rec["u"].tobytes() == want.u.tobytes()
        np.testing.assert_array_equal(rec["conc"], want.scalars["mark"])
    surface["ui"].values[:] = np.nan_to_num(surface["ui"].values) + 0.1
    surface.to_netcdf(tmp_path / "wrong.nc")
    with pytest.raises(ValueError, match=NOT_UV):
        _open(tmp_path / "wrong.nc", mesh, roles, "tiles")


def test_a_speed_through_a_side_has_no_frame():
    """Nothing is turned on a rotated mesh with sides.  Red on a pair turned as at nodes."""
    mesh = SimpleNamespace(sides=object(), rotation_angles=(50.0, 15.0, -90.0),
                           _vec_rot_factors={"node": (np.zeros(3), np.ones(3))})
    rec = {"u": np.arange(3.0), "v": np.empty(0), "conc": np.ones(2)}
    out = rotate_record_vectors(rec, SimpleNamespace(mesh=mesh), [("u", "v")])
    assert all(out[k] is rec[k] for k in rec)


def test_the_refusal_lists_the_readers_that_can(tmp_path):
    """From the registry, a reader made outside the package included."""
    with pytest.raises(ValueError, match="valid: cf_latlon, fesom14, fesom2, fvcom, healpix, icon, lonlat_centre, mitgcm, mom6, nemo, roms"):
        _spec("x.nc", reader="fesomc")
