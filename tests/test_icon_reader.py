"""The ICON-O reader (``mesh.type: icon``) on synthetic output files.

The files come from ``tests/_icon_files.py``, which knows nothing of the reader.  Each test names in its
docstring the change of the source (mutant) that turns it red.
"""
import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.cli.main import main as kelp
from kelp.core.config import AppConfig, DataConfig, MeshConfig, ModeConfig
from kelp.core.side_grid import E, N, S, W
from kelp.readers import _open_run_dataset, load_run_mesh
from kelp.readers.icon.reader import IconReader as Reader
from kelp.writers import load_trajectories
from tests._icon_files import RAD, R, Patch, write


def _speeds(p, nt=1, seed=3):
    rng = np.random.default_rng(seed)
    return tuple(0.2 * rng.normal(size=(nt, p.zw.size - 1, p.size)) for _ in range(2))


def _open(grid, out, *, three_d=True, rotation=None, mode=None, data=None):
    """``(mesh, dataset, mode)`` as a run opens them."""
    out = [str(x) for x in out] if isinstance(out, list) else str(out)
    config = AppConfig(mode=ModeConfig(Fdrift2D=not three_d, Fdrift3D=three_d, **(mode or {})),
                       mesh=MeshConfig(type="icon", meshpath=str(grid), rotation=rotation),
                       data=DataConfig(ncinput=out, time_averaging="instant", **(data or {})))
    mesh = load_run_mesh(Reader, config)
    Reader.check_run(mesh, config)
    ds = _open_run_dataset(Reader, mesh, config)
    Reader.prepare(mesh, ds, mode_cfg=config.mode)
    return mesh, ds, config.mode


def _out(mesh, u, k):
    """Transport (m3/s) of level ``k`` out of every wet part, ``(n_wet, 4)`` in the order W, E, S, N."""
    s, n = mesh.sides, mesh.sides.n_wet
    flow = u[k] * s.side_width * s.vertical.side_thickness(k)
    return flow[s.cell_sides[:n]] * s.cell_side_sign[:n] * np.array([-1.0, 1.0, -1.0, 1.0])[[W, E, S, N]]


@pytest.mark.parametrize("style", ["model", "cmip6"])
def test_every_triangle_gets_the_transports_of_its_edges(tmp_path, style):
    """The parts of a triangle lose through its edges what the model carries there, each part a third of the
    whole, and w is that of the triangle.  Mutants: the weights of the two cells exchanged; a corner order
    not turned; the sign of a side inside; radians taken as degrees; land not closed."""
    p = Patch()
    u, v = _speeds(p)
    mesh, ds, mode = _open(*write(tmp_path, p, u, v, style=style))
    n = mesh.sides.n_wet
    cells = mesh.reader_data.cells[:n]
    assert np.array_equal(np.unique(cells), np.flatnonzero(p.levels)) and n == 3 * (p.levels > 0).sum()
    got = Reader.read_velocities(ds, 0, mesh, mode)
    div = np.zeros((3, p.size))
    for k in range(3):
        want = p.through(u[0, k], v[0, k], k)
        div[k] = want.sum(1)
        parts = _out(mesh, got.u, k)
        # W and S of a part lie on the edges, E and N inside
        whole = np.bincount(cells, parts[:, [W, S]].sum(1), p.size)
        np.testing.assert_allclose(whole, div[k], atol=1e-5 * np.abs(want).max())
        np.testing.assert_allclose(parts.sum(1), div[k][cells] / 3.0, atol=1e-5 * np.abs(want).max())
    w = np.cumsum(div[::-1], 0)[::-1] / p.area()
    np.testing.assert_allclose(got.w[:3, :n], np.where(np.arange(3)[:, None] < p.levels, w, 0.0)[:, cells], atol=1e-11)
    assert (got.w[3] == 0).all()


def test_the_edges_one_by_one(tmp_path):
    """The two halves of an edge have the speed of the model there.  Mutant: the middle of the edge not used for
    the weights."""
    p = Patch(island=False)
    u, v = _speeds(p)
    mesh, ds, mode = _open(*write(tmp_path, p, u, v))
    got = Reader.read_velocities(ds, 0, mesh, mode)
    want, parts = p.through(u[0, 0], v[0, 0], 0), _out(mesh, got.u, 0)
    halves = {}
    n = mesh.sides.n_wet
    for part in range(n):
        cell = mesh.reader_data.cells[part]
        sw = np.argmin(np.hypot(*(np.stack([p.lon, p.lat])[:, p.tri[cell]].T
                                  - [mesh.nodes_lon[mesh.elem_nodes[part, 0]], mesh.nodes_lat[mesh.elem_nodes[part, 0]]]).T))
        halves[cell, sw] = parts[part, S]              # the edge that begins at this corner
        halves[cell, sw, "before"] = parts[part, W]    # the one that ends there
    for cell in np.flatnonzero(p.levels):
        for c in range(3):
            np.testing.assert_allclose(halves[cell, c], want[cell, c] / 2, atol=1e-6 * np.abs(want).max())
            np.testing.assert_allclose(halves[cell, (c + 1) % 3, "before"], want[cell, c] / 2,
                                       atol=1e-6 * np.abs(want).max())


def test_land_without_missing_values(tmp_path):
    """Files that hold 0 on land give the mesh and the speeds of files with missing values.  Mutant: 0 read as
    water at rest."""
    p = Patch()
    u, v = _speeds(p)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    (m1, d1, mode), (m2, d2, _) = _open(*write(a, p, u, v)), _open(*write(b, p, u, v, land=0.0))
    assert np.array_equal(m1.sides.cell_levels, m2.sides.cell_levels)
    assert np.array_equal(Reader.read_velocities(d1, 0, m1, mode).u, Reader.read_velocities(d2, 0, m2, mode).u)


@pytest.mark.parametrize("land", [1.0e20, 0.0])
def test_a_cut_of_the_open_ocean_with_a_sloping_bed(tmp_path, land):
    """No land at the surface, missing values (or 0) below the sea floor; water that flows to the east alone and
    rests at one level of the first record.  Mutants: missing values looked for at the first level only; a cell
    with v = 0 taken as land; a level at rest taken as the floor."""
    p = Patch(island=False)
    p.levels = np.random.default_rng(4).integers(1, 4, p.size)
    u, v = 0.2 * np.ones((2, 3, p.size)), np.zeros((2, 3, p.size))
    u[0, 1, p.levels == 3] = 0.0
    paths = write(tmp_path, p, u, v, land=land)
    mesh, ds, mode = _open(*paths)
    n = mesh.sides.n_wet
    np.testing.assert_array_equal(mesh.sides.cell_levels[:n], p.levels[mesh.reader_data.cells[:n]])
    assert n == 3 * p.size
    np.testing.assert_allclose(np.unique(_open(*paths, three_d=False)[0].depth), [10.0, 30.0, 60.0])


@pytest.mark.parametrize("apart", [False, True])
def test_a_run_from_rest_without_missing_values(tmp_path, apart):
    """Files with 0 on land whose first record is the state at rest, in one file and in a file per record: the
    water is where it moves later.  Mutants: the first record alone; the records of the first file alone."""
    p = Patch()
    u, v = _speeds(p, nt=3)
    u[0], v[0] = 0.0, 0.0
    u[1, 1:], v[1, 1:] = 0.0, 0.0                   # the wind has set the top level in motion
    grid, out = write(tmp_path, p, u, v, land=0.0)
    if apart:
        with xr.open_dataset(out, decode_times=False) as ds:
            parts = [ds.isel(time=[k]).load() for k in range(3)]
        out = [tmp_path / f"oce_{k}.nc" for k in range(3)]
        for part, path in zip(parts, out):
            part.to_netcdf(path)
    mesh, ds, mode = _open(grid, out)
    n = mesh.sides.n_wet
    assert n == 3 * (p.levels > 0).sum()
    np.testing.assert_array_equal(mesh.sides.cell_levels[:n], p.levels[mesh.reader_data.cells[:n]])
    assert "no missing values" in Reader.mesh_layout(mesh)
    assert _open(grid, out, three_d=False)[0].sides.n_wet == n


def test_a_later_record_without_a_number_at_an_edge(tmp_path):
    """Mutant: the refusal."""
    p = Patch(island=False)
    u, v = _speeds(p, nt=2)
    u[1, 0, np.flatnonzero(p.levels)[5]] = np.nan
    mesh, ds, mode = _open(*write(tmp_path, p, u, v))
    with pytest.raises(ValueError, match="no number at [123] edges between cells of water, level 0, in the record of 2020-01-03"):
        Reader.read_velocities(ds, 1, mesh, mode)


def test_the_edge_of_a_cut_is_open(tmp_path):
    """Where the file ends, the water goes on: with the speed of the one cell there.  The coast stays closed.
    Mutant: every edge with one cell closed."""
    p = Patch(island=False)
    p.levels[p.levels > 0] = 3
    cut = p.cut(p.clon < 11.4)
    ones = np.ones((1, 3, cut.size))
    mesh, ds, mode = _open(*write(tmp_path, cut, 0.3 * ones, 0.0 * ones))
    s, u = mesh.sides, Reader.read_velocities(ds, 0, mesh, mode).u[0]
    end = s.side_cells[:, 1] < 0
    assert (end & ~s.closed_sides).any() and (end & s.closed_sides).any()
    assert (u[s.closed_sides] == 0).all()
    want = cut.through(0.3 * ones[0, 0], 0.0 * ones[0, 0], 0).sum(1)
    cells = mesh.reader_data.cells[:s.n_wet]
    np.testing.assert_allclose(np.bincount(cells, _out(mesh, np.stack([u] * 3), 0)[:, [W, S]].sum(1), cut.size), want,
                               atol=1e-5 * np.abs(want).max())
    assert "open edges at the end of the file" in Reader.mesh_layout(mesh)


def test_the_surface_in_2d(tmp_path):
    """A 2-D run moves with the top level and knows how deep the water is.  Mutants: the lowest level; the
    depth of the top level."""
    p = Patch()
    u, v = _speeds(p)
    paths = write(tmp_path, p, u, v)
    (deep, ds, mode), (flat, d2, m2) = _open(*paths), _open(*paths, three_d=False)
    got = Reader.read_velocities(d2, 0, flat, m2)
    assert got.w is None and flat.sides.vertical is None and flat.sides.cell_levels.max() == 1
    np.testing.assert_array_equal(got.u, Reader.read_velocities(ds, 0, deep, mode).u[0])
    np.testing.assert_allclose(flat.depth, deep.depth)
    assert flat.depth.max() == 60.0


def test_a_rotated_frame_has_the_same_speeds(tmp_path):
    """Mutant: the normals taken from the corners of the rotated frame."""
    p = Patch()
    paths = write(tmp_path, p, *_speeds(p))
    (m1, d1, mode), (m2, d2, _) = _open(*paths), _open(*paths, rotation="fesom2")
    np.testing.assert_array_equal(Reader.read_velocities(d1, 0, m1, mode).u, Reader.read_velocities(d2, 0, m2, mode).u)
    assert np.abs(m1.nodes_lon - m2.nodes_lon).max() > 1.0


def test_a_cell_at_the_pole_asks_for_the_rotated_frame(tmp_path):
    """The model has a corner at the pole, written as 90.0000025 degrees.  Mutant: such a file refused as one
    without corners."""
    p = Patch(island=False)
    p.levels[p.levels > 0] = 3
    p.lat += 90.0 - p.lat.max()
    top = np.flatnonzero(p.lat == p.lat.max())
    # a ring of five cells around the pole
    lon = np.arange(5) * 72.0 + 1.0
    p.lon, p.lat = np.r_[lon, lon, 1.0], np.r_[np.full(5, 89.0), np.full(5, 88.0), 90.0000025]
    k = np.arange(5)
    p.tri = np.r_[np.c_[k, (k + 1) % 5, np.full(5, 10)], np.c_[k, k + 5, (k + 1) % 5],
                  np.c_[(k + 1) % 5, k + 5, (k + 1) % 5 + 5]]
    p.levels = np.r_[np.full(5, 3), np.zeros(10, int)]
    c = np.stack([np.cos(p.lat * RAD) * np.cos(p.lon * RAD), np.cos(p.lat * RAD) * np.sin(p.lon * RAD),
                  np.sin(p.lat * RAD)], -1)[p.tri].sum(1)
    p.clon, p.clat = np.arctan2(c[:, 1], c[:, 0]) / RAD, np.arctan2(c[:, 2], np.hypot(c[:, 0], c[:, 1])) / RAD
    paths = write(tmp_path, p, *_speeds(p))
    assert top.size
    with pytest.raises(ValueError, match="at a pole.*mesh.rotation: fesom2"):
        _open(*paths)
    mesh, ds, mode = _open(*paths, rotation="fesom2")
    assert mesh.sides.n_wet == 15 and mesh.sides.closed_sides.sum() == 10


def test_scalars_are_those_of_the_triangle(tmp_path):
    """Mutant: the numbers of the parts taken as those of the triangles."""
    p = Patch()
    t = np.random.default_rng(5).uniform(0.0, 20.0, (1, 3, p.size))
    paths = write(tmp_path, p, *_speeds(p), scalars={"to": t, "mld": t[:, 0]})
    mesh, ds, mode = _open(*paths, mode={"sample_vars": ["to", "mld"]})
    got, n = Reader.read_scalar_fields(ds, 0, mesh, ["to", "mld"], mode), mesh.sides.n_wet
    cells = mesh.reader_data.cells[:n]
    want = np.where(np.arange(3)[:, None] < p.levels, t[0], np.nan)[:, cells]
    np.testing.assert_allclose(got["to"][:, :n], want)
    np.testing.assert_allclose(got["mld"][:n], t[0, 0, cells])
    assert np.isnan(got["to"][:, n:]).all()


def _config(folder, grid, out, *, seeds, dt=600.0, steps=36, three_d=True, averaging="instant", name="run", **more):
    np.savetxt(folder / "seeds.dat", seeds, fmt="%.8f")
    out = [str(x) for x in out] if isinstance(out, list) else str(out)
    data = {"ncinput": out, "inicloud": str(folder / "seeds.dat"), "output_path": str(folder / f"{name}.nc")}
    if averaging:
        data["time_averaging"] = averaging
    cfg = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d, "time_dir": more.pop("time_dir", 1.0)},
           "numerics": {"dt": dt, "integrator": "rk2", "temporal_interp": True, "output_freq": 6},
           "mesh": {"type": "icon", "meshpath": str(grid)}, "data": data,
           "time": {"start_time_idx": more.pop("start", 0), "n_steps": steps}, **more}
    (folder / f"{name}.yaml").write_text(yaml.safe_dump(cfg))
    return folder / f"{name}.yaml"


def test_a_run_follows_an_even_flow(tmp_path):
    """Water that turns with the Earth's axis, u = U cos(lat): a particle keeps its latitude and goes round at
    U / R.  Mutant: the speeds inside a triangle left out."""
    p = Patch(nx=16, ny=16, island=False)
    p.levels[p.levels > 0] = 3
    u = np.broadcast_to(0.5 * np.cos(p.clat * RAD), (2, 3, p.size))
    paths = write(tmp_path, p, u, 0.0 * u)
    seeds = np.c_[np.linspace(11.6, 12.0, 9), np.linspace(50.9, 51.8, 9), np.full(9, 5.0)]
    assert kelp(["run", str(_config(tmp_path, *paths, seeds=seeds, steps=72, three_d=False))]) in (0, None)
    ds = load_trajectories(str(tmp_path / "run.nc"))
    moved = np.asarray(ds["lon"])[:, -1] - seeds[:, 0]
    # displacements count 111 120 m per degree
    np.testing.assert_allclose(moved, 0.5 * 43200.0 / 111120.0, rtol=4e-3)
    np.testing.assert_allclose(np.asarray(ds["lat"])[:, -1], seeds[:, 1], atol=2e-3)


def test_an_even_mixture_stays_even(tmp_path):
    """A closed basin whose lower levels carry back what the upper one takes away: particles spread evenly over
    the water stay so, and none leaves.  Mutant: w left out."""
    p = Patch(nx=8, ny=8, island=False)
    p.levels[p.levels > 0] = 3
    u, v = _speeds(p, nt=1)
    dz = np.diff(p.zw)
    for a in (u, v):
        a[0, 0] *= 0.5
        a[0, 1:] = 0.0
        a[0, 2] = -a[0, 0] * dz[0] / dz[2]
    paths = write(tmp_path, p, np.repeat(u, 2, 0), np.repeat(v, 2, 0))
    mesh, _, _ = _open(*paths)
    rng, n = np.random.default_rng(2), mesh.sides.n_wet
    P = 6000
    e = rng.choice(n, P, p=mesh.sides.cell_area[:n] / mesh.sides.cell_area[:n].sum())
    a, b = rng.uniform(size=(2, P))
    corner = mesh.elem_nodes[e]
    weight = np.stack([(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b], 1)
    seeds = np.c_[(mesh.nodes_lon[corner] * weight).sum(1), (mesh.nodes_lat[corner] * weight).sum(1),
                  rng.uniform(0, 60, P)]
    assert kelp(["run", str(_config(tmp_path, *paths, seeds=seeds, dt=300.0, steps=288))]) in (0, None)
    ds = load_trajectories(str(tmp_path / "run.nc"))
    z = np.asarray(ds["z"])[:, -1]
    assert (np.asarray(ds["status"])[:, -1] == 1).all()
    share = np.histogram(z, [0, 10, 30, 60])[0] / P
    np.testing.assert_allclose(share, [1 / 6, 1 / 3, 1 / 2], atol=0.02)
    assert np.abs(z - seeds[:, 2]).max() > 5.0


def test_a_grain_is_lifted_off_the_bed(tmp_path):
    """It settles in the slack water of the first two records and is in the water again in the current.
    Mutant: the stress taken from the current of another layer."""
    p = Patch(nx=16, ny=16, island=False)
    p.levels[p.levels > 0] = 3
    u = np.zeros((3, 3, p.size))
    u[2, 2] = 0.8                                           # the lowest layer alone
    paths = write(tmp_path, p, u, 0.0 * u, times=[0.0, 0.25, 0.5])
    seeds = np.atleast_2d([11.8, 51.3, 58.0])
    assert kelp(["run", str(_config(tmp_path, *paths, seeds=seeds, steps=60, modules={"buoyancy": {
        "w_sink": {"source": "constant", "value": 1.0e-3}, "surface_outcome": "clamp_alive", "bed_outcome": "to_settled",
        "resuspend": {"rate": 1.0, "height": 1.0, "critical_stress": 0.1, "drag_coefficient": 2.5e-3}}}))]) in (0, None)
    status = list(np.asarray(load_trajectories(str(tmp_path / "run.nc"))["status"])[0])      # every sixth step
    assert 7 in status and 1 in status[status.index(7):] and 1 not in status[status.index(7):5]


def test_the_centred_stamps_of_cmip6_are_not_shifted(tmp_path, capsys):
    """The model stamps a mean at the end of its interval, CMIP6 at the centre and says so by bounds: a run
    that names nothing is refused there.  Mutants: the bounds not handed on; ``instant`` declared for every file; the names
    in the files (``uo``, ``vo``) not said."""
    p = Patch(island=False)
    u, v = _speeds(p, nt=3)
    seeds = [[11.0, 50.8, 5.0]]
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    cmip = _config(tmp_path / "a", *write(tmp_path / "a", p, u, v, style="cmip6"), seeds=seeds, averaging=None)
    assert kelp(["info", str(cmip)]) not in (0, None)
    assert "Set data.time_stamp: centre and data.time_window" in "".join(capsys.readouterr())
    said = _config(tmp_path / "a", *write(tmp_path / "a", p, u, v, style="cmip6"), seeds=seeds, averaging="instant")
    assert kelp(["info", str(said)]) in (0, None)
    text = "".join(capsys.readouterr())
    assert "u = uo" in text and "v = vo" in text and "w from the flow through the sides of the cells" in text
    own = _config(tmp_path / "b", *write(tmp_path / "b", p, u, v), seeds=seeds, averaging=None)
    assert kelp(["info", str(own)]) in (0, None)
    assert "stamps a mean at the END of its interval" in "".join(capsys.readouterr())


def test_dates_written_as_numbers(tmp_path):
    """In its usual mode the model writes the 2nd of January 2020, 6 h, as 20200102.25.  Mutants: the numbers taken
    as they are; the part of the day left out; another calendar than that of the file."""
    p = Patch(island=False)
    u, v = _speeds(p, nt=3)
    want = ["2020-02-28T00:00:00", "2020-02-29T06:00:00", "2020-03-01T23:59:00"]
    axis = [20200228.0, 20200229.25, 20200301.0 + 1439 / 1440]
    paths = write(tmp_path, p, u, v, axis=(axis, "day as %Y%m%d.%f"))
    _, ds, _ = _open(*paths)
    assert (ds["time"].values == np.array(want, "datetime64[ns]")).all()
    cfg = _config(tmp_path, *paths, seeds=[[11.0, 50.8, 5.0]], dt=3600.0, steps=30)
    assert kelp(["run", str(cfg)]) in (0, None)
    time = load_trajectories(str(tmp_path / "run.nc"))["time"]
    assert float(time[-1]) == 30 * 3600.0


@pytest.mark.parametrize("calendar, axis, text", [
    (None, [10101.0, 10102.0], "0001-01-01 00:00:00  →  0001-01-02 00:00:00"),
    ("360_day", [20200230.0, 20200301.0], "2020-02-30 00:00:00  →  2020-03-01 00:00:00")])
def test_dates_as_numbers_in_other_calendars(tmp_path, capsys, calendar, axis, text):
    """The first years of a spin-up, and a calendar with 30 days in February.  Mutants: the calendar of the file not used;
    the one that was used not handed on."""
    p = Patch(island=False)
    grid, out = write(tmp_path, p, *_speeds(p, nt=2), axis=(axis, "day as %Y%m%d.%f"))
    with xr.open_dataset(out, decode_times=False) as ds:
        ds = ds.load()
    del ds["time"].attrs["calendar"]
    if calendar:
        ds["time"].attrs["calendar"] = calendar
    ds.to_netcdf(tmp_path / "other.nc")
    assert kelp(["info", str(_config(tmp_path, grid, tmp_path / "other.nc", seeds=[[11.0, 50.8, 5.0]]))]) in (0, None)
    assert text in "".join(capsys.readouterr())


def test_other_dates_as_numbers_are_refused(tmp_path):
    """Mutant: the refusal."""
    p = Patch(island=False)
    paths = write(tmp_path, p, *_speeds(p, nt=2), axis=([202001.5, 202002.5], "month as %Y%m.%f"))
    with pytest.raises(ValueError, match="units 'month as %Y%m.%f'.*cdo -r copy"):
        _open(*paths)


def _other_cells(p, folder, kw):
    grid, out = write(folder, p, *_speeds(p), style="cmip6")
    with xr.open_dataset(out[0], decode_cf=False) as ds:
        ds.load().isel(i=slice(None, None, -1)).to_netcdf(folder / "turned.nc")
    return folder / "turned.nc", out


def _without_the_first_level(p, folder, kw):
    p.zw = np.array([0.0, 12.0, 22.0, 32.0])
    grid, out = write(folder, p, *_speeds(p))
    with xr.open_dataset(out, decode_cf=False) as ds:
        ds.load().isel(depth=slice(1, None)).to_netcdf(folder / "part.nc")
    return grid, folder / "part.nc"


def _on_edges(p, folder, kw):
    grid, out = write(folder, p, *_speeds(p))
    with xr.open_dataset(out, decode_cf=False) as ds:
        ds.load().isel(ncells=slice(0, -3)).to_netcdf(folder / "edges.nc")
    return grid, folder / "edges.nc"


def _in_centimetres(p, folder, kw):
    grid, out = write(folder, p, *_speeds(p))
    with xr.open_dataset(out, decode_cf=False) as ds:
        ds = ds.load()
    ds["u"].attrs["units"] = "cm s-1"
    ds.to_netcdf(folder / "cm.nc")
    return grid, folder / "cm.nc"


@pytest.mark.parametrize("make, kw, text", [
    (_in_centimetres, {}, "u has the units 'cm s-1', not m s-1"),
    (_other_cells, {}, "are not those of mesh.meshpath, or are in another order"),
    (_without_the_first_level, {}, "not the middles of layers that begin at the surface"),
    (_on_edges, {}, "speeds on the edges"),
    (None, {"mode": {"var_u": "un", "var_v": "vn"}}, "un and vn are not in the files, which hold u, v"),
    (None, {"mode": {"var_w": "w"}}, "W comes from the transports"),
    (None, {"data": {"ncinput_w": "w.nc"}}, "ncinput_w is not used by mesh.type icon")])
def test_refused_with_the_way_out(tmp_path, make, kw, text):
    """Mutants: the refusals, one by one."""
    p = Patch()
    paths = write(tmp_path, p, *_speeds(p)) if make is None else make(p, tmp_path, kw)
    with pytest.raises(ValueError, match=text):
        _open(*paths, **kw)


def test_an_output_file_is_no_grid_without_corners(tmp_path):
    """Mutant: the message that names what is needed."""
    p = Patch()
    _, out = write(tmp_path, p, *_speeds(p))
    with pytest.raises(ValueError, match="holds no centres and corners of the cells"):
        _open(out, out)
