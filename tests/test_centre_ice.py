"""Sea ice of ``lonlat_centre``, ICON-O, MOM6 and ROMS: from the centres of the cells to their sides, or on
the sides as the model has it.

Each test names in its docstring the change of the source (mutant) that turns it red."""
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import DataConfig, MeshConfig, ModeConfig, parse_aux_streams
from kelp.readers import get_reader
from kelp.readers._sides import IceCover, side_of_ice
from tests import _icon_files as icon, _mom6_files as mom6, _roms_files as roms
from tests._centre_files import axes, save, static

SURFACE = ModeConfig(Fdrift2D=True, Fdrift3D=False)
FLOOR = 0.15
RNG = np.random.default_rng(3)


def _stream(path, reader, names):
    raw = {"reader": reader, "path": str(path), "time_averaging": "instant", "variables": dict(names)}
    return parse_aux_streams({"ice": raw}, None)["ice"]


def _by_hand(mesh, u_at, v_at, has, n_u):
    """The speed of every side from its cells with ice, one side at a time."""
    out = np.empty(mesh.sides.n_sides)
    for s, (a, b) in enumerate(mesh.sides.side_cells):
        if mesh.reader_data.side_levels[s] == 0:
            out[s] = 0.0
            continue
        speeds = (u_at if s < n_u else v_at)
        cells = [c for c in (a, b) if c >= 0 and has[c]]
        out[s] = np.mean([speeds[c] for c in cells]) if cells else np.nan
    return out


def test_the_weights_of_those_with_ice():
    """Both, one of them, none.  Mutant: the part of the missing one left out of the divisor."""
    got = side_of_ice(np.array([0.3, 0.3, np.nan, np.nan]), np.array([0.7, np.nan, 0.7, np.nan]), 0.25, 0.75)
    np.testing.assert_allclose(got, [1.0, 1.2, 0.7 / 0.75, np.nan])


def test_the_cover_of_the_file():
    """The sum of the variables times the factor; a missing number is no ice.
    Mutants: the factor left out; the floor not included."""
    ds = xr.Dataset({"a": (("time", "c"), [[0.0, 10.0, np.nan, 40.0]]), "b": (("time", "c"), [[5.0, 5.0, 20.0, np.nan]])})
    assert IceCover(("a", "b"), 0.01, 0.15).reached(ds, 0).tolist() == [False, True, True, True]


# ---------------------------------------------------------------------------
# longitude and latitude
# ---------------------------------------------------------------------------

NY, NX = 7, 9
LON, LAT = 10.0 + 0.1 * np.arange(NX), 60.0 + 0.1 * np.arange(NY)
ICE = {"usi": "eastward_sea_ice_velocity", "vsi": "northward_sea_ice_velocity", "siconc": "sea_ice_area_fraction",
       "sithick": "sea_ice_thickness"}


def _lonlat(folder, *, lat=LAT, percent=False):
    """An ocean, a static file and the ice: a third of the cells without ice, some of them with an old
    speed, some with a cover below the floor and the speed 0, some without any number."""
    depth = np.full((NY, NX), 50.0)
    depth[2:4, 5] = np.nan
    wet = np.isfinite(depth)
    still = np.where(wet, 0.0, np.nan)[None]
    folder.mkdir(exist_ok=True)
    save(folder / "static.nc", static(LON, LAT, depth))
    save(folder / "cur.nc", _fields(LAT, uo=still, vo=still))
    kind = RNG.permuted(np.arange(NY * NX) % 6).reshape(NY, NX)
    u, v = RNG.normal(0.0, 0.2, (2, NY, NX))
    cover = np.where(kind < 4, RNG.uniform(0.2, 1.0, (NY, NX)), np.where(kind == 4, 0.0, 0.05))
    u, v = (np.where(kind == 5, 0.0, x) for x in (u, v))
    gone = (kind == 4) & (RNG.random((NY, NX)) < 0.5) | ~wet
    u, v, cover = (np.where(gone, np.nan, x) for x in (u, v, cover))
    ice = dict(usi=u, vsi=v, siconc=cover * (100.0 if percent else 1.0), sithick=np.where(cover > 0, 2.0, np.nan))
    save(folder / "ice.nc", _fields(lat, **{n: a[None] for n, a in ice.items()}))
    return SimpleNamespace(u=u, v=v, cover=cover, wet=wet)


def _fields(lat, **variables):
    ds = xr.Dataset({n: (("time", "latitude", "longitude"), a, {"standard_name": ICE[n]} if n in ICE else {})
                     for n, a in variables.items()}, coords=axes(LON, lat))
    ds["time"] = "time", np.zeros(1), {"units": "days since 2020-01-01", "standard_name": "time"}
    return ds


def _mesh(folder, ncinput="cur.nc", meshpath="static.nc", **mode):
    reader = get_reader("lonlat_centre")
    return reader.load_mesh(
        MeshConfig(type="lonlat_centre", meshpath=str(folder / meshpath) if meshpath else ""),
        DataConfig(ncinput=str(folder / ncinput)), ModeConfig(Fdrift2D=True, Fdrift3D=False, **mode))


@pytest.mark.parametrize("percent", [False, True])
def test_a_stream_of_centres(tmp_path, percent):
    """A side takes the speed of its cells with ice alone, 0 on closed sides.  Mutants: the mean of both
    cells; the cover not asked (the cells with an old speed and those below the floor count); the factor
    of per cent left out."""
    f = _lonlat(tmp_path, percent=percent)
    mesh, reader = _mesh(tmp_path), get_reader("lonlat_centre")
    names = {"u": "usi", "v": "vsi", "conc": "siconc", "thickness": "sithick"}
    ds = reader.open_stream(_stream(tmp_path / "ice.nc", "lonlat_centre", names), mesh, SURFACE,
                            vector_roles=("u", "v"))
    grid = reader.stream_grid(ds, None, mesh, SURFACE)
    rec = reader.read_stream_record(ds, 0, grid, {r: (n,) for r, n in names.items()}, None, SURFACE,
                                    ice_guard=("conc", "u", "v", 0.01 if percent else 1.0, FLOOR))
    n, cells = mesh.sides.n_wet, mesh.reader_data.cells
    u, v, cover = (x.ravel()[cells] for x in (f.u, f.v, f.cover))
    has = np.zeros(mesh.n_elements, bool)
    has[:n] = np.nan_to_num(cover[:n]) >= FLOOR
    want = _by_hand(mesh, u, v, has, mesh.reader_data.n_u)
    np.testing.assert_allclose(rec["u"], want, atol=1e-12)
    assert np.isnan(want).sum() > 5 and (want == 0).any() and rec["v"].shape == (0,)
    # a cell with ice has four numbers
    assert np.isfinite(rec["u"][mesh.sides.cell_sides[:n][has[:n]]]).all()
    assert np.isnan(rec["thickness"][:n]).any() and np.nanmax(rec["thickness"]) == 2.0


def test_a_stream_without_its_cover(tmp_path):
    """The look at the file before the run: every cell with a number.  Mutant: no cover, no ice."""
    f = _lonlat(tmp_path)
    mesh, reader = _mesh(tmp_path), get_reader("lonlat_centre")
    ds = reader.open_stream(_stream(tmp_path / "ice.nc", "lonlat_centre", {"u": "usi", "v": "vsi"}), mesh, SURFACE)
    grid = reader.stream_grid(ds, None, mesh, SURFACE)
    rec = reader.read_stream_record(ds, 0, grid, {"u": ("usi",), "v": ("vsi",)}, None, SURFACE)
    n, cells = mesh.sides.n_wet, mesh.reader_data.cells
    u, v = (x.ravel()[cells] for x in (f.u, f.v))
    has = np.zeros(mesh.n_elements, bool)
    has[:n] = np.isfinite(u[:n])
    np.testing.assert_allclose(rec["u"], _by_hand(mesh, u, v, has, mesh.reader_data.n_u), atol=1e-12)


def test_ice_of_another_region(tmp_path):
    """As many points, but elsewhere.  Mutant: the size alone compared."""
    _lonlat(tmp_path, lat=LAT + 5.0)
    with pytest.raises(ValueError, match=r"data.aux_streams.ice: .*latitude 0 is 65 against 60"):
        get_reader("lonlat_centre").open_stream(
            _stream(tmp_path / "ice.nc", "lonlat_centre", {"u": "usi", "v": "vsi"}), _mesh(tmp_path), SURFACE)


def test_the_land_of_a_run_on_ice(tmp_path):
    """The speeds of the ice have no number in open water: land is what the static file says.
    Mutants: the land of the first record; no static file asked for."""
    f = _lonlat(tmp_path)
    ice = dict(ncinput="ice.nc", var_u="usi", var_v="vsi")
    mesh, water = _mesh(tmp_path, **ice), _mesh(tmp_path)
    assert mesh.sides.n_wet == water.sides.n_wet == f.wet.sum()
    with pytest.raises(ValueError, match="mesh.meshpath"):
        _mesh(tmp_path, meshpath=None, **ice)
    reader, mode = get_reader("lonlat_centre"), ModeConfig(Fdrift2D=True, Fdrift3D=False, var_u="usi", var_v="vsi")
    ds = reader.open_dataset(str(tmp_path / "ice.nc"), mode_cfg=mode, scalar_names=["siconc"])
    kw = reader.ice_read_kwargs(conc_var="siconc", floor=FLOOR, scale=1.0)
    reader.prepare(mesh, ds, mode_cfg=mode, keep_gaps=True)
    got = reader.read_velocities(ds, 0, mesh, mode, sample_vars=["siconc"], **kw)
    n, cells = mesh.sides.n_wet, mesh.reader_data.cells
    u, v, cover = (x.ravel()[cells] for x in (f.u, f.v, f.cover))
    has = np.zeros(mesh.n_elements, bool)
    has[:n] = np.nan_to_num(cover[:n]) >= FLOOR
    np.testing.assert_allclose(got.u, _by_hand(mesh, u, v, has, mesh.reader_data.n_u), atol=1e-12)
    with pytest.raises(ValueError, match="standard_name"):          # a mesh made from the currents
        reader.prepare(water, ds, mode_cfg=mode, keep_gaps=True)


# ---------------------------------------------------------------------------
# triangles
# ---------------------------------------------------------------------------

def _triangles(folder, style):
    """An ocean at rest and its ice, a third of the cells without ice, half of them with an old speed."""
    p = icon.Patch()
    still = np.zeros((1, 3, p.size))
    grid, ocean = icon.write(folder, p, still, still, style=style)
    kind = RNG.permuted(np.arange(p.size) % 6)
    u, v = np.where(kind == 5, 0.0, RNG.normal(0.0, 0.2, (2, p.size)))
    cover = 100.0 * np.where(kind < 4, RNG.uniform(0.2, 1.0, p.size), 0.0)
    dry = p.levels == 0
    data = {n: (("time", "i"), np.where(dry, icon.FILL, a)[None], {"units": unit}) for n, a, unit in (
        ("siu", u, "m s-1"), ("siv", v, "m s-1"), ("siconc", cover, "%"))}
    xr.Dataset(data, coords={"time": ("time", [20200102.0], {"units": "day as %Y%m%d.%f",
                                                              "calendar": "proleptic_gregorian"}),
                             "clon": ("i", p.clon * icon.RAD, {"units": "radian"}),
                             "clat": ("i", p.clat * icon.RAD, {"units": "radian"})}
               ).to_netcdf(folder / "ice.nc", encoding={n: {"_FillValue": icon.FILL} for n in data})
    return SimpleNamespace(p=p, grid=grid, ocean=ocean, u=u, v=v, has=(cover >= 100.0 * FLOOR) & ~dry)


def _triangle_mesh(f, ncinput, **mode):
    mode = ModeConfig(Fdrift2D=True, Fdrift3D=False, **mode)
    paths = [str(x) for x in ncinput] if isinstance(ncinput, list) else str(ncinput)
    return get_reader("icon").load_mesh(MeshConfig(type="icon", meshpath=str(f.grid)), mode,
                                        DataConfig(ncinput=paths)), mode


def _check_triangles(mesh, u, f):
    """The transports through the edges of every triangle, those of its cells with ice alone."""
    s, n = mesh.sides, mesh.sides.n_wet
    flow = (u * s.side_width)[s.cell_sides[:n]] * s.cell_side_sign[:n] * np.array([-1.0, 1.0, -1.0, 1.0])
    # W and S of a part lie on the edges, E and N inside
    whole = np.bincount(mesh.reader_data.cells[:n], flow[:, [0, 2]].sum(1), f.p.size)
    f.p.zw = np.array([0.0, 1.0])
    want = f.p.through(f.u, f.v, 0, f.has)
    np.testing.assert_allclose(whole, np.where(f.p.levels > 0, want.sum(1), 0.0), atol=1e-5 * np.nanmax(np.abs(want)))
    assert np.isfinite(want[f.has]).all() and np.isnan(whole).sum() > 3
    assert np.isfinite(u[s.cell_sides[:n]][f.has[mesh.reader_data.cells[:n]]]).all()


@pytest.mark.parametrize("style", ["model", "cmip6"])
def test_a_stream_of_triangles(tmp_path, style):
    """An edge takes the speed of its triangles with ice, with the weights the current has.
    Mutants: the mean of both; the parts of the edge exchanged; the fill value read as a cover."""
    f = _triangles(tmp_path, style)
    (mesh, _), reader = _triangle_mesh(f, f.ocean), get_reader("icon")
    names = {"u": "siu", "v": "siv", "conc": "siconc"}
    ds = reader.open_stream(_stream(tmp_path / "ice.nc", "icon", names), mesh, SURFACE)
    rec = reader.read_stream_record(ds, 0, reader.stream_grid(ds, None, mesh, SURFACE),
                                    {r: (n,) for r, n in names.items()}, None, SURFACE,
                                    ice_guard=("conc", "u", "v", 0.01, FLOOR))
    _check_triangles(mesh, rec["u"], f)
    n = mesh.sides.n_wet
    assert np.nanmax(rec["conc"][:n]) <= 100.0 and np.isnan(rec["conc"][n:]).all()


def test_ice_of_other_triangles(tmp_path):
    """The same number of cells in another order.  Mutant: the size alone compared."""
    f = _triangles(tmp_path, "model")
    with xr.open_dataset(tmp_path / "ice.nc", decode_cf=False) as ds:
        ds.isel(i=slice(None, None, -1)).to_netcdf(tmp_path / "turned.nc")
    with pytest.raises(ValueError, match=r"data.aux_streams.ice: .*in another order"):
        get_reader("icon").open_stream(_stream(tmp_path / "turned.nc", "icon", {"u": "siu", "v": "siv"}),
                                       _triangle_mesh(f, f.ocean)[0], SURFACE)


def test_a_run_on_the_ice_of_triangles(tmp_path):
    """Water without ice has the speed 0 or an old one, land has no number: the cells of the mesh are those
    of the ocean.  Without missing values land and open water are one, and the run is refused."""
    f, reader = _triangles(tmp_path, "model"), get_reader("icon")
    mesh, mode = _triangle_mesh(f, tmp_path / "ice.nc", var_u="siu", var_v="siv")
    assert mesh.sides.n_wet == _triangle_mesh(f, f.ocean)[0].sides.n_wet
    ds = reader.open_dataset(str(tmp_path / "ice.nc"), mode_cfg=mode, scalar_names=["siconc"], mesh=mesh)
    reader.prepare(mesh, ds, mode_cfg=mode, keep_gaps=True)
    got = reader.read_velocities(ds, 0, mesh, mode, sample_vars=["siconc"],
                                 **reader.ice_read_kwargs(conc_var="siconc", floor=FLOOR, scale=0.01))
    _check_triangles(mesh, got.u, f)
    with xr.open_dataset(tmp_path / "ice.nc") as raw:
        full = raw.fillna(0.0).load()
    full.to_netcdf(tmp_path / "zero.nc")
    mesh, mode = _triangle_mesh(f, tmp_path / "zero.nc", var_u="siu", var_v="siv")
    ds = reader.open_dataset(str(tmp_path / "zero.nc"), mode_cfg=mode, mesh=mesh)
    with pytest.raises(ValueError, match="no missing values"):
        reader.prepare(mesh, ds, mode_cfg=mode, keep_gaps=True)


def test_ice_of_triangles_with_gaps_in_open_water(tmp_path):
    """Files with no number where a cell has no ice: the mesh would end at the ice of the first record.  Mutant: the
    first record alone looked at."""
    f, reader = _triangles(tmp_path, "model"), get_reader("icon")
    with xr.open_dataset(tmp_path / "ice.nc", decode_times=False) as raw:
        one = raw.load()
    gone = one.where(one.siconc > 0).assign_coords(time=one.time + 1.0)
    paths = {"after": (one, gone), "before": (gone.assign_coords(time=one.time), one.assign_coords(time=one.time + 1.0))}
    for name, records in paths.items():
        path = tmp_path / f"{name}.nc"
        xr.concat(records, "time", data_vars="minimal").to_netcdf(path)
        mesh, mode = _triangle_mesh(f, path, var_u="siu", var_v="siv")
        ds = reader.open_dataset(str(path), mode_cfg=mode, mesh=mesh)
        with pytest.raises(ValueError, match="have a speed of the ice in one record and none in another"):
            reader.prepare(mesh, ds, mode_cfg=mode, keep_gaps=True)


# ---------------------------------------------------------------------------
# MOM6: at the centres (siu, siv) or on the sides (UI, VI), along the axes of the grid
# ---------------------------------------------------------------------------

def _raster_ice(wet):
    """u, v, cover at the centres: a third without ice, half of it with an old speed."""
    kind = RNG.permuted(np.arange(wet.size) % 6).reshape(wet.shape)
    u, v = np.where(kind == 5, 0.0, RNG.normal(0.0, 0.2, (2, *wet.shape)))
    return u, v, np.where(kind < 4, RNG.uniform(0.2, 1.0, wet.shape), 0.0)


def _mom6(folder, layout):
    depth = np.full((6, 8), 40.0)
    depth[2:4, 3] = 0.0
    c = mom6.Case(depth, np.array([0.0, 10.0, 40.0]))
    paths = mom6.write(folder, c, np.zeros((1, 2, 6, 9)), np.zeros((1, 2, 7, 8)), layout=layout, speeds=True)
    mode = ModeConfig(Fdrift2D=True, Fdrift3D=False)
    mesh = get_reader("mom6").load_mesh(MeshConfig(type="mom6", meshpath=str(paths[0])), mode)
    return c, mesh, paths[1]


def _write_mom6(path, ocean, layout, **variables):
    """``variables``: name -> (place, array); SIS2 calls the axes T and B, their numbers are the ocean's."""
    def named(d):
        return d.replace("h", "T").replace("q", "B")

    with xr.open_dataset(ocean, decode_times=False) as ds:
        x = {named(d): (named(d), ds[d].values) for d in ("xh", "yh", "xq", "yq")}
    data = {n: (("time", *map(named, mom6.DIMS[at])), mom6._part(np.where(np.isfinite(a), a, mom6.FILL), layout, at)[None],
                {"units": "m/s" if at in "uv" or n.startswith("si") and n[2:] in "uv" else "0-1", "_FillValue": mom6.FILL})
            for n, (at, a) in variables.items()}
    used = {d for v in data.values() for d in v[0]}
    xr.Dataset(data, coords={**{d: v for d, v in x.items() if d in used}, "time": (
        "time", [0.0], {"units": mom6.EPOCH, "calendar": "gregorian"})}).to_netcdf(path)


@pytest.mark.parametrize("layout", ["symmetric", "plain"])
def test_mom6_at_the_centres(tmp_path, layout):
    """Mutants: the mean of both cells; u and v exchanged; the raster of the ocean's u for that of the cells."""
    c, mesh, ocean = _mom6(tmp_path, layout)
    wet = c.depth > 0
    u, v, a = _raster_ice(wet)
    _write_mom6(tmp_path / "ice.nc", ocean, layout, **{n: ("h", np.where(wet, x, np.nan)) for n, x in (
        ("siu", u), ("siv", v), ("siconc", a))})
    reader, names = get_reader("mom6"), {"u": "siu", "v": "siv", "conc": "siconc"}
    ds = reader.open_stream(_stream(tmp_path / "ice.nc", "mom6", names), mesh, SURFACE)
    rec = reader.read_stream_record(ds, 0, reader.stream_grid(ds, None, mesh, SURFACE),
                                    {r: (n,) for r, n in names.items()}, None, SURFACE,
                                    ice_guard=("conc", "u", "v", 1.0, FLOOR))
    at = mesh.reader_data.cells
    has = (a.ravel()[at] >= FLOOR) & (np.arange(mesh.n_elements) < mesh.sides.n_wet)
    want = _by_hand(mesh, u.ravel()[at], v.ravel()[at], has, mesh.reader_data.u_ids.size)
    np.testing.assert_allclose(rec["u"], want, atol=1e-12)
    assert np.isnan(want).sum() > 3
    # the run on the ice itself reads the same
    mode = ModeConfig(Fdrift2D=True, Fdrift3D=False, var_u="siu", var_v="siv")
    ds = reader.open_dataset(str(tmp_path / "ice.nc"), mode_cfg=mode, scalar_names=["siconc"], mesh=mesh)
    reader.prepare(mesh, ds, mode_cfg=mode, keep_gaps=True)
    got = reader.read_velocities(ds, 0, mesh, mode, sample_vars=["siconc"],
                                 **reader.ice_read_kwargs(conc_var="siconc", floor=FLOOR, scale=1.0))
    np.testing.assert_allclose(got.u, want, atol=1e-12)
    # a CMIP6 archive holds all variables on (y, x), their places beside them
    with xr.open_dataset(tmp_path / "ice.nc", decode_times=False, mask_and_scale=False) as raw:
        archive = raw.drop_vars(["yT", "xT"]).rename(yT="y", xT="x")
        archive.assign(lon=(("y", "x"), 0.0 * u), lat=(("y", "x"), 0.0 * u)).to_netcdf(tmp_path / "archive.nc")
    other = reader.open_stream(_stream(tmp_path / "archive.nc", "mom6", names), mesh, SURFACE)
    again = reader.read_stream_record(other, 0, reader.stream_grid(other, None, mesh, SURFACE),
                                      {r: (n,) for r, n in names.items()}, None, SURFACE,
                                      ice_guard=("conc", "u", "v", 1.0, FLOOR))
    np.testing.assert_array_equal(again["u"], rec["u"])
    # and as a current it is refused as before
    with pytest.raises(ValueError, match="does not lie on the cell sides"):
        reader.prepare(mesh, ds, mode_cfg=mode)


def test_mom6_on_the_sides(tmp_path):
    """``UI``, ``VI`` as they are; no number stays none, closed sides are 0.  Mutant: such speeds taken for
    those of the cells."""
    c, mesh, ocean = _mom6(tmp_path, "symmetric")
    (ou, ov), rd = c.masks(), mesh.reader_data
    u, v = (np.where(RNG.random(o.shape) < 0.2, np.nan, np.where(o, RNG.normal(0, 0.2, o.shape), 0.0)) for o in (ou, ov))
    _write_mom6(tmp_path / "ice.nc", ocean, "symmetric", UI=("u", u), VI=("v", v), siconc=("h", 0.0 * c.depth + 0.9))
    reader, names = get_reader("mom6"), {"u": "UI", "v": "VI", "conc": "siconc"}
    ds = reader.open_stream(_stream(tmp_path / "ice.nc", "mom6", names), mesh, SURFACE)
    rec = reader.read_stream_record(ds, 0, reader.stream_grid(ds, None, mesh, SURFACE),
                                    {r: (n,) for r, n in names.items()}, None, SURFACE,
                                    ice_guard=("conc", "u", "v", 1.0, FLOOR))
    want = np.where(rd.side_levels > 0, np.concatenate([u.ravel()[rd.u_ids], v.ravel()[rd.v_ids]]), 0.0)
    np.testing.assert_array_equal(rec["u"], want)


def test_mom6_refuses(tmp_path):
    """Ice of another region; u at the centres beside v on the sides.  Mutants: no look at the axes; the place
    of u alone asked."""
    c, mesh, ocean = _mom6(tmp_path, "symmetric")
    still, reader = ("h", 0.0 * c.depth), get_reader("mom6")
    _write_mom6(tmp_path / "a.nc", ocean, "symmetric", siu=still, siv=still)
    with xr.open_dataset(tmp_path / "a.nc", decode_times=False) as ds:
        ds.assign_coords(xT=ds.xT + 1.0).to_netcdf(tmp_path / "east.nc")
    with pytest.raises(ValueError, match="data.aux_streams.ice: .*the axis xT of siu .*another region"):
        reader.open_stream(_stream(tmp_path / "east.nc", "mom6", {"u": "siu", "v": "siv"}), mesh, SURFACE)
    _write_mom6(tmp_path / "b.nc", ocean, "symmetric", siu=still, VI=("v", np.zeros((7, 8))))
    with pytest.raises(ValueError, match="siu .* does not lie on the cell sides"):
        reader.open_stream(_stream(tmp_path / "b.nc", "mom6", {"u": "siu", "v": "VI"}), mesh, SURFACE)


# ---------------------------------------------------------------------------
# ROMS: on the sides
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dcrit", [None, 0.1])
def test_roms(tmp_path, dcrit):
    """``uice``, ``vice`` as they are; without a number at a side of water: none; at the mouth of a river, whose
    side is land for the ice: 0, so that the cell before it keeps its ice.  The same in a run whose cells can fall dry.
    Mutants: the river left without a number; the fill value kept; no number read as 0 where cells fall dry."""
    mask = np.ones((8, 9))
    mask[3:5, 4] = 0.0
    c = roms.Case(h=np.full((8, 9), 30.0), mask=mask, rivers=[("u", 3, 4)])
    u = np.zeros((1, c.K, 8, 8))
    u[0, :, 3, 4] = 0.3
    zero = np.zeros((1, 8, 9))
    roms.make(tmp_path / "history.nc", c, u, np.zeros((1, c.K, 7, 9)), zero, dcrit=dcrit)
    dry = roms.Case(h=c.h, mask=mask)
    (ou, ov) = dry.open_sides
    ui, vi = (np.where(RNG.random(o.shape) < 0.2, np.nan, RNG.normal(0, 0.2, o.shape)) for o in (ou, ov))
    ice = xr.Dataset({n: (("ocean_time", *d), np.where(o & np.isfinite(x), x, 1e37)[None].astype("f4"),
                          {"_FillValue": np.float32(1e37), "units": w}) for n, d, x, o, w in (
        ("uice", ("eta_u", "xi_u"), ui, ou, "meter second-1"), ("vice", ("eta_v", "xi_v"), vi, ov, "meter second-1"),
        ("aice", ("eta_rho", "xi_rho"), np.full((8, 9), 0.9), mask > 0, ""),
        ("hice", ("eta_rho", "xi_rho"), np.full((8, 9), 1.8), mask > 0, "meter"))},
        coords={"ocean_time": ("ocean_time", [0.0], {"units": roms.EPOCH, "calendar": "proleptic_gregorian"})})
    ice.to_netcdf(tmp_path / "ice.nc")
    reader = get_reader("roms")
    mesh = reader.load_mesh(MeshConfig(type="roms", meshpath=str(tmp_path / "history.nc")), SURFACE,
                            DataConfig(ncinput=str(tmp_path / "history.nc")))
    names, rd = {"u": "uice", "v": "vice", "conc": "aice", "volume": "hice"}, mesh.reader_data
    assert (rd.model_h is None) == (dcrit is None)
    ds = reader.open_stream(_stream(tmp_path / "ice.nc", "roms", names), mesh, SURFACE)
    rec = reader.read_stream_record(ds, 0, reader.stream_grid(ds, None, mesh, SURFACE),
                                    {r: (n,) for r, n in names.items()}, None, SURFACE,
                                    ice_guard=("conc", "u", "v", 1.0, FLOOR))
    want = np.concatenate([np.where(ou, ui, 0.0).ravel()[rd.u_ids], np.where(ov, vi, 0.0).ravel()[rd.v_ids]])
    np.testing.assert_allclose(rec["u"], want, rtol=1e-6)
    assert np.isnan(want).any() and rd.rivers.size == 1 and not rd.closed[rd.rivers[0]] and want[rd.rivers[0]] == 0
    n = mesh.sides.n_wet
    np.testing.assert_allclose([rec["conc"][:n], rec["volume"][:n]], [np.full(n, 0.9), np.full(n, 1.8)], rtol=1e-6)
    mode = ModeConfig(Fdrift2D=True, Fdrift3D=False, var_u="uice", var_v="vice")
    ds = reader.open_dataset(str(tmp_path / "ice.nc"), mode_cfg=mode, scalar_names=["aice"], mesh=mesh)
    reader.prepare(mesh, ds, mode_cfg=mode, keep_gaps=True)
    got = reader.read_velocities(ds, 0, mesh, mode, **reader.ice_read_kwargs(conc_var="aice", floor=FLOOR, scale=1.0))
    np.testing.assert_allclose(got.u, want, rtol=1e-6)
