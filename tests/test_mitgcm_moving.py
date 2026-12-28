"""The MITgcm reader with layers that stretch with the sea surface (``mesh.moving_layers: rstar``),
velocities in transport form (``UVELMASS``, ``VVELMASS``) and stamps at the centre of a window.

:func:`_files` writes a run of the model from volume fluxes through the sides, one per side and
layer.  Their sum over a column is the motion of its surface, so eta, the speeds, the transport
form and the flow through the moving interfaces are known without the reader.
"""
import dataclasses
import warnings

import numpy as np
import pytest
import xarray as xr

from kelp.cli.main import main as kelp
from kelp.core.config import load_config
from kelp.readers import _open_run_dataset, load_run_mesh
from kelp.readers.mitgcm.reader import MitgcmReader
from kelp.statistics import FlowSampler
from kelp.statistics.collection import compat_record, resolve_inputs
from kelp.statistics.groups import trajectory_key
from tests._info_refusal import refusal
from tests._mitgcm_files import DZ, ZW, box, four_quarters, in_tiles, make, save, uniform
from tests.test_mitgcm_reader import ALIVE, H, _refused, _same, _track, _yaml

HOUR, DAY = 3600, 86400
NY, NX = 8, 12
RIM = tuple((j, i) for j in range(NY) for i in range(NX) if j in (0, NY - 1) or i in (0, NX - 1))
RSTAR = {"mesh": {"moving_layers": "rstar"}}
SPEED = ("UVEL", "VVEL")
MASS = ("UVELMASS", "VVELMASS")


def _basin():
    """A closed basin with partial lowest cells; the rows are 0.1 to 0.14 of a unit wide, so two
    neighbours in a column of the grid have other areas."""
    return box(5.0, 0.1, NX, -0.4, 0.4, NY, islands=RIM + ((3, 5),))


def _random_flux(grid, seed=3, speed=0.05):
    """m3/s through the west and south sides of every layer, 0 where they are closed."""
    rng = np.random.default_rng(seed)
    out = []
    for h, width in (("hFacW", "dyG"), ("hFacS", "dxG")):
        open_ = grid[h].values * DZ[:, None, None]
        out.append(speed * rng.normal(size=open_.shape) * open_ * grid[width].values)
    return out


def _files(b, flux=_random_flux, amp=(1.0,) * 5, dt_file=HOUR, eta0=None):
    """``(grid, data, truth)``.

    ``flux(grid)``: the fluxes; ``amp``: their factor at each record, linear between two.  ``truth``
    holds ``eta``, ``H``, ``J`` and ``w`` (m/s, down) through the interfaces of the layers.
    """
    grid, data = make("xmitgcm", uniform(0.0, 0.0), b, amp=amp, dt_file=dt_file, land=np.nan)
    area, amp = grid.rA.values, np.asarray(amp, float)
    flow_u, flow_v = flux(grid)
    # what leaves each cell, m/s
    out = (np.roll(flow_u, -1, 2) - flow_u + np.roll(flow_v, -1, 1) - flow_v) / area
    rate = -out.sum(axis=0)
    H = (grid.hFacC.values * DZ[:, None, None]).sum(axis=0)
    passed = np.r_[0.0, np.cumsum(0.5 * (amp[1:] + amp[:-1]) * dt_file)]
    eta = (0.0 if eta0 is None else eta0) + passed[:, None, None] * rate
    eta = np.where(H > 0, eta, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        J = np.where(H > 0, 1.0 + eta / H, 1.0)
        # the water below an interface grows by (H - depth) dJ/dt, what does not come from the sides
        # comes through the interface
        below = np.concatenate([np.cumsum(out[::-1], axis=0)[::-1], np.zeros((1,) + H.shape)])
        w = np.maximum(H - ZW[:, None, None], 0.0) * np.where(H > 0, rate / H, 0.0) + below
    w = np.where(ZW[:, None, None] < H, w, 0.0)

    for name, flow, h, width, axis in (("UVEL", flow_u, "hFacW", "dyG", 1), ("VVEL", flow_v, "hFacS", "dxG", 0)):
        open_ = grid[h].values
        column = (open_ * DZ[:, None, None]).sum(axis=0)
        at = area * eta
        change = (at + np.roll(at, 1, axis + 1)) / (area + np.roll(area, 1, axis))
        with np.errstate(divide="ignore", invalid="ignore"):
            now = open_ * (1.0 + change / column)[:, None]                  # hFac of the moment
            mass = amp[:, None, None, None] * flow / grid[width].values / DZ[:, None, None]
            data[name] = data[name].dims, np.where(open_ > 0, mass / now, np.nan)
            data[f"{name}MASS"] = data[name].dims, np.where(open_ > 0, mass, np.nan)
    data["ETAN"] = data.ETAN.dims, np.where(H > 0, eta, np.nan)
    return grid, data, {"eta": eta, "H": H, "J": J, "w": amp[:, None, None, None] * w}


def _only(data, names, *more):
    return data.drop_vars([n for n in (*SPEED, *MASS) if n not in (*names, *more)])


def _open(path):
    """``(mesh, dataset, mode)`` as a run opens them."""
    config = load_config(str(path))
    mesh = load_run_mesh(MitgcmReader, config)
    ds = _open_run_dataset(MitgcmReader, mesh, config)
    MitgcmReader.prepare(mesh, ds, mode_cfg=config.mode)
    return mesh, ds, config.mode


def _read(path, record=0):
    mesh, ds, mode = _open(path)
    return mesh, MitgcmReader.read_velocities(ds, record, mesh, mode)


def _in_cells(a, mesh):
    n = mesh.sides.n_wet
    return a.reshape(a.shape[:-2] + (-1,))[..., mesh.reader_data.cells[:n]]


@pytest.fixture(scope="module")
def basin(tmp_path_factory):
    """The folder, its datasets and the truth; ``speed.nc`` and ``mass.nc`` hold one kind each."""
    d = tmp_path_factory.mktemp("rstar")
    eta0 = np.random.default_rng(8).uniform(-3.0, 3.0, (NY, NX))
    grid, data, truth = _files(_basin(), eta0=eta0)
    save(d, grid, _only(data, SPEED), data_name="speed.nc")
    save(d, grid, _only(data, MASS), data_name="mass.nc")
    save(d, grid, data)
    assert np.abs(truth["eta"]).max() > 5.0 and truth["J"].min() > 0.5
    return d, grid, data, truth


# ---------------------------------------------------------------------------
# one record
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name,source", [("speed.nc", "column"), ("mass.nc", "files")])
def test_the_flow_through_the_moving_layers(basin, name, source, capsys):
    """W of the reader is the analytic one in every wet cell, J is that of the record.
    Mutants: hFac divided out twice; J left out; the rule ``layer``; plain weights; the surface not
    closed; eta of the record before."""
    d, _, _, truth = basin
    mesh, vel = _read(_yaml(d, tag="w", three_d=True, data={"ncinput": name}, **RSTAR), 3)
    n, want = mesh.sides.n_wet, _in_cells(truth["w"][3], mesh)
    np.testing.assert_allclose(vel.stretch[:n], _in_cells(truth["J"][3], mesh), rtol=1e-13)
    assert (vel.stretch[n:] == 1.0).all() and (vel.w[0] == 0.0).all()
    np.testing.assert_allclose(vel.w[:, :n], want, rtol=0, atol=1e-11 * np.abs(want).max())
    assert np.abs(want).max() > 1e-5
    J = _in_cells(truth["J"], mesh)
    moving = mesh.sides.moving
    assert moving.side_thickness == source
    np.testing.assert_allclose([moving.least, moving.most], [J.min(), J.max()], rtol=1e-13)
    assert f"moving layers: J from {J.min():.5f} to {J.max():.5f} (5 of 5 records)" in capsys.readouterr().out


def test_both_kinds_of_speed_carry_the_same_transport(basin):
    """``UVEL`` with the side rule and ``UVELMASS`` without it: the fluxes of the files.
    Mutants: as above, of the sides alone."""
    d, grid, data, _ = basin
    flux = {}
    for name in ("speed.nc", "mass.nc"):
        mesh, vel = _read(_yaml(d, tag="flux", three_d=True, data={"ncinput": name}, **RSTAR), 2)
        flux[name] = vel.u
    rd, z = mesh.reader_data, mesh.sides.vertical
    ids = (rd.used[:rd.n_u], rd.used[rd.n_u:] - NY * NX)
    want = np.concatenate([data[m].values[2].reshape(4, -1)[:, i] for m, i in zip(MASS, ids)], axis=1)
    k = np.arange(4)[:, None]
    h = np.where(k < rd.side_levels, np.where(k == z.side_kb, z.side_e3, DZ[:, None]), 0.0)
    assert (h > 0).sum() > 100
    for u in flux.values():
        np.testing.assert_allclose(u * h, np.where(h > 0, np.nan_to_num(want) * DZ[:, None], 0.0), atol=1e-13)


def test_a_mean_over_a_changing_surface(tmp_path):
    """The mean of ``UVELMASS`` is the mean transport of the records, whatever the sea surface did
    in between; the product of the means of ``UVEL`` and of the thickness is not."""
    phase = 2.0 * np.pi * np.arange(12) / 12.0
    eta0 = np.random.default_rng(8).uniform(-3.0, 3.0, (NY, NX))
    grid, data, _ = _files(_basin(), amp=1.0 + np.cos(phase), eta0=eta0)
    mean = data.drop_vars("iter").mean("time", keep_attrs=True).expand_dims(time=data.time[:1])
    for name, kind in (("speed.nc", SPEED), ("mass.nc", MASS)):
        save(tmp_path, grid, _only(mean, kind), data_name=name)
    got = {n: _read(_yaml(tmp_path, tag="mean", three_d=True, data={"ncinput": n}, **RSTAR))
           for n in ("speed.nc", "mass.nc")}
    mesh, vel = got["mass.nc"]
    rd = mesh.reader_data
    ids = (rd.used[:rd.n_u], rd.used[rd.n_u:] - NY * NX)
    at_rest = np.concatenate([grid[h].values.reshape(4, -1)[:, i] for h, i in zip(("hFacW", "hFacS"), ids)], 1)
    want = np.concatenate([data[m].values.mean(0).reshape(4, -1)[:, i] for m, i in zip(MASS, ids)], 1)
    np.testing.assert_allclose(vel.u * at_rest, np.nan_to_num(want), atol=1e-15)
    assert np.abs(got["speed.nc"][1].u - vel.u).max() > 1e-3 * np.abs(vel.u).max()


# ---------------------------------------------------------------------------
# tracks
# ---------------------------------------------------------------------------

#: J = 1 + 2 A t
A = 0.05 / (10 * HOUR)


def _filling(grid):
    """Water runs in from all sides, as much into every m3."""
    area, thick = grid.rA.values, DZ[:, None, None]
    i = np.arange(area.shape[1]) - 0.5 * area.shape[1]
    rows = np.vstack([np.zeros(area.shape[1]), np.cumsum(area, axis=0)[:-1]])
    return -A * thick * area * i, -A * thick * (rows - 0.5 * area.sum(axis=0))


@pytest.mark.parametrize("kind", [SPEED, MASS], ids=["UVEL", "UVELMASS"])
def test_a_particle_keeps_its_place_in_the_column(tmp_path, kind):
    """A flat basin fills evenly: the relative depth stays, and the columns, thicker by J, draw
    together by J ** -1/2.  Mutants: J left out; hFac twice."""
    b = box(5.0, 0.1, 20, -1.0, 1.0, 20)
    b.levels[:], b.share[:] = 4, 1.0
    grid, data, truth = _files(b, _filling, amp=(1.0,) * 11)
    # the last column and row go on over the edge
    inner = np.s_[-1, 5:15, 5:15]
    np.testing.assert_allclose(truth["J"][inner], 1.1, rtol=1e-12)
    data["ETAN"] = data.ETAN.dims, np.broadcast_to(truth["eta"][:, 5:6, 5:6], data.ETAN.shape)
    if kind is SPEED:                           # a side at the edge has lost its neighbour
        for name in SPEED:
            data[name] = data[f"{name}MASS"] / (1.0 + data.ETAN.values[:, :1, :1, None] / 100.0)
    save(tmp_path, grid, _only(data, kind))
    seeds = np.array([[6.4, 0.2, 3.0], [5.7, -0.35, 45.0], [6.23, 0.31, 97.0]])
    out, lon, lat = _track(_yaml(tmp_path, seeds, dt=1200, n_steps=30, three_d=True, **RSTAR))
    J = 1.0 + 2.0 * A * 1200.0 * np.arange(1, 31)
    np.testing.assert_allclose(out["z"], seeds[:, 2:] * J, rtol=1e-9)
    middle = 0.5 * (b.edges[0] + b.edges[-1])
    np.testing.assert_allclose(lon[:, 1:] - 6.0, (seeds[:, :1] - 6.0) * J ** -0.5, atol=2e-5)
    np.testing.assert_allclose(lat[:, 1:] - middle, (seeds[:, 1:2] - middle) * J ** -0.5, atol=2e-3)
    attrs = xr.open_zarr(tmp_path / "run.zarr", decode_times=False).attrs
    assert (attrs["moving_layers"], attrs["side_thickness"]) == ("yes", "files" if kind is MASS else "column")
    assert attrs["mesh_layout"].endswith("; mesh.moving_layers: rstar")


SEEDS = np.column_stack([np.random.default_rng(4).uniform((5.15, -0.3), (6.05, 0.3), (30, 2)),
                         np.random.default_rng(5).uniform(1.0, 40.0, 30)])


def _run(folder, tag, name, **more):
    more["mode"] = {"sample_vars": ["ETAN"], **more.get("mode", {})}
    return _track(_yaml(folder, SEEDS, tag=tag, dt=1200, n_steps=12, three_d=True,
                        data={"ncinput": name}, **{**RSTAR, **more}))[0]


def test_both_kinds_of_speed_give_the_same_tracks(basin):
    d, *_ = basin
    a, b = (_run(d, tag, f"{tag}.nc") for tag in ("speed", "mass"))
    for key in ("lon", "lat", "z", "status"):
        np.testing.assert_allclose(a[key], b[key], atol=1e-8)
    assert np.abs(a["z"][:, -1] - SEEDS[:, 2]).max() > 1.0


@pytest.mark.parametrize("name,single", [("speed.nc", False), ("mass.nc", True)])
def test_the_ways_of_running_give_the_same_bits(basin, name, single):
    """Cut and resumed, read ahead, through the shared cache as its writer and its reader; in single
    precision too.  Mutant: the stretch or the kind of the speeds lost on one of the ways."""
    d, *_ = basin
    of_all = {"velocity_float32": single}
    whole = _run(d, f"whole{single}", name, numerics=of_all)
    cache = {"shared_fields_dir": str(d / f"cache{single}"), "shared_fields_generation": "one"}
    for tag, numerics in (("cut", {"resume": "auto", "stop_every": 5}), ("ahead", {"prefetch_size": 2}),
                          ("writes", cache), ("reads", cache)):
        _same(_run(d, f"{tag}{single}", name, numerics={**of_all, **numerics}), whole)
    assert [p for p in (d / f"cache{single}").rglob("*") if p.is_file()]


def _gyre(grid, x, y):
    """A gyre along the coasts, its transport shared out over the open layers of a side, and random
    fluxes that lift and lower the surface."""
    dry = np.pad(grid.hFacC.values[0] == 0, 1, constant_values=True)
    psi = 1.5e6 * np.cos(np.pi * x / 2.4) * np.cos(np.pi * y / 2.4)
    psi[dry[1:, 1:] | dry[1:, :-1] | dry[:-1, 1:] | dry[:-1, :-1]] = 0.0
    out = []
    for h, total, more in zip(("hFacW", "hFacS"), (psi[:-1, :-1] - psi[1:, :-1], psi[:-1, 1:] - psi[:-1, :-1]),
                              _random_flux(grid, speed=0.003)):
        open_ = grid[h].values * DZ[:, None, None]
        out.append(total * open_ / np.maximum(open_.sum(axis=0), 1e-30) + more)
    return out


@pytest.mark.parametrize("kind,layout", [(SPEED, "llc"), (MASS, "cs")], ids=["UVEL", "UVELMASS"])
def test_tiles_give_the_tracks_of_the_raster(tmp_path, kind, layout):
    """One run as a raster and cut into 16 tiles, turned against each other in four quarters.
    Mutants: eta of the first tile in every tile (both); the open part of a V side taken from hFacW,
    or from the first tile (``UVELMASS``)."""
    n = 26
    shore = tuple((j, i) for j in range(n) for i in range(n) if {j, i} & {0, 1, n - 2, n - 1})
    b = box(3.7, H, n, -1.3, 1.3, n, islands=shore + ((13, 18), (20, 7)))
    b.edges[13] = 0.0
    eta0 = np.random.default_rng(8).uniform(-3.0, 3.0, (n, n))
    lon, lat = b.corners
    grid, data, truth = _files(b, lambda g: _gyre(g, lon - 5.0, lat), eta0=eta0, dt_file=12 * HOUR)
    names = dict(zip(SPEED, kind))
    raster = _only(data, kind)
    tiles, cut = in_tiles(grid, data.assign({a: data[k] for a, k in names.items()}), b.corners,
                          four_quarters(12, 13), 6, layout)
    save(tmp_path / "raster", grid, raster)
    save(tmp_path / "tiles", tiles, cut.rename({a: k for a, k in names.items() if a != k}))
    rng = np.random.default_rng(6)
    seeds = np.column_stack([rng.uniform(4.0, 6.0, 60), rng.uniform(-1.0, 1.0, 60), rng.uniform(1.0, 30.0, 60)])
    run = {}
    for d in ("raster", "tiles"):
        run[d] = _track(_yaml(tmp_path / d, seeds, dt=HOUR, n_steps=40, three_d=True,
                              mode={"sample_vars": ["ETAN"]}, **RSTAR))[0]
    want, got = run["raster"], run["tiles"]
    assert (want["status"] == ALIVE).sum() > 40 * 40 and np.ptp(truth["J"]) > 0.1
    # over the joints, which lie at 5 E, 0 N and half way to the edges of the tiles
    assert ((want["lon"][:, 0] - 5.0) * (want["lon"][:, -1] - 5.0) < 0).sum() > 5
    np.testing.assert_array_equal(got["status"], want["status"])
    for name, near in (("lon", 1e-9), ("lat", 1e-9), ("z", 1e-6), ("vel_w", 1e-10), ("ETAN", 0.0)):
        np.testing.assert_allclose(got[name], want[name], rtol=0, atol=near)
    (a, va), (c, vc) = (_read(tmp_path / d / "run.yaml", 2) for d in ("raster", "tiles"))
    assert c.sides.n_wet == a.sides.n_wet == (truth["H"] > 0).sum()
    assert "24 joints with water, 8 of them turned" in c.reader_data.layout
    np.testing.assert_allclose(*(np.sort(v.stretch[:a.sides.n_wet]) for v in (vc, va)), rtol=1e-14)
    assert dataclasses.astuple(c.sides.moving) == pytest.approx(dataclasses.astuple(a.sides.moving))


# ---------------------------------------------------------------------------
# where eta comes from, and layers at rest
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("how", ["files of its own", "a level of size 1 and another name"])
def test_where_eta_is_found(tmp_path, basin, how):
    _, grid, data, _ = basin
    speeds, eta = _only(data, MASS).drop_vars("ETAN"), data[["ETAN"]]
    more = {"data": {"ncinput_scalars": "eta.nc"}}
    if how != "files of its own":
        more["mode"] = {"var_eta": "surface"}
        eta = eta.rename(ETAN="surface").expand_dims(Zd000001=1, axis=1)
    save(tmp_path, grid, speeds)
    eta.to_netcdf(tmp_path / "eta.nc")
    got = _read(_yaml(tmp_path, three_d=True, **RSTAR, **more), 2)[1]
    want = _read(_yaml(basin[0], tag="own", three_d=True, data={"ncinput": "mass.nc"}, **RSTAR), 2)[1]
    for a in ("u", "w", "stretch"):
        np.testing.assert_array_equal(getattr(got, a), getattr(want, a))


def test_the_files_of_eta_are_part_of_the_trajectory_key(tmp_path, basin):
    """Two files with ``ETAN`` in ``data.ncinput_scalars`` move the particles in two ways; beside an
    ``ETAN`` of ``data.ncinput``, or with layers at rest, these files are only sampled.
    Mutants: the files left out of the key; kept wherever layers move."""
    _, grid, data, _ = basin
    save(tmp_path, grid, _only(data, SPEED))
    save(tmp_path, grid, _only(data, SPEED).drop_vars(["ETAN", "SALT"]), data_name="speed.nc")
    for name in ("a.nc", "b.nc"):
        data[["ETAN", "SALT"]].to_netcdf(tmp_path / name)
    counts = {"grids": {"g": {"lonlat": {"lon": [5, 7, 1], "lat": [-1, 1, 1]}}},
              "items": [{"name": "c", "type": "counts", "by": ["cell"], "grid": "g"}]}

    def key(ncinput, scalars, **more):
        path = _yaml(tmp_path, tag="key", three_d=True, statistics=counts,
                     data={"ncinput": ncinput, "ncinput_scalars": scalars}, **more)
        config, mesh = load_config(str(path)), _open(path)[0]
        record = compat_record(config, mesh, temporal_interp=True, composition=None, time_averaging="instant",
                               inputs=resolve_inputs(config.statistics))
        assert ("moving_layers_from" in record["resolved"]["text"]) == (ncinput == "speed.nc" and more == RSTAR)
        return trajectory_key(record)

    assert key("speed.nc", "a.nc", **RSTAR) != key("speed.nc", "b.nc", **RSTAR)
    assert key("data.nc", "a.nc", **RSTAR) == key("data.nc", "b.nc", **RSTAR)
    assert key("speed.nc", "a.nc") == key("speed.nc", "b.nc")


def test_the_transport_form_at_rest(tmp_path):
    """``off``: ``UVELMASS`` over hFac is ``UVEL``, in 3-D and at the top; eta is not read.
    Mutants: hFac not divided out; divided out at every level."""
    b = _basin()
    b.levels[2, 3], b.share[2, 3] = 1, 0.4                  # a column of one partial layer
    grid, data = make("xmitgcm", uniform(0.1, 0.05), b)
    for name, h in zip(SPEED, ("hFacW", "hFacS")):
        data[f"{name}MASS"] = data[name].dims, data[name].values * grid[h].values
    save(tmp_path, grid, _only(data, SPEED), data_name="speed.nc")
    save(tmp_path, grid, _only(data, MASS), data_name="mass.nc")
    for three_d in (True, False):
        (mesh, got), (_, want) = (_read(_yaml(tmp_path, three_d=three_d, data={"ncinput": f"{n}.nc"},
                                             mesh={"moving_layers": "off"})) for n in ("mass", "speed"))
        np.testing.assert_allclose(got.u, want.u, rtol=1e-14)
        assert got.stretch is None and mesh.sides.moving is None and np.abs(got.u).max() > 0.1


def test_a_2d_run(tmp_path, basin, capsys):
    """``rstar`` changes nothing in 2-D and needs no eta there; the transport form is taken, and a
    line says that its speeds hold J."""
    _, grid, data, _ = basin
    save(tmp_path, grid, data.drop_vars("ETAN"))
    plain, moved, mass = (
        _read(_yaml(tmp_path, tag=f"r{k}", **more))[1] for k, more in enumerate((
            {}, RSTAR, {**RSTAR, "mode": {"var_u": "UVELMASS", "var_v": "VVELMASS"}})))
    np.testing.assert_array_equal(plain.u, moved.u)
    assert moved.stretch is None and moved.w is None
    said = capsys.readouterr().out
    assert said.count("a 2-D run takes UVELMASS, VVELMASS as they are, J times the speed of the water "
                      "(J = 1 + ETAN / depth)") == 1
    top = data.UVELMASS.values[0, 0].reshape(-1)
    assert np.isin(mass.u[mass.u != 0], np.r_[top, data.VVELMASS.values[0, 0].reshape(-1)]).all()


def test_what_a_run_says_without_the_key(basin, capsys):
    """One line where the files hold ``ETAN``, with the key ``off`` too; none in 2-D."""
    d, *_ = basin
    line = "  moving layers: mesh.moving_layers is not set, the layers are taken at rest; the files hold ETAN"
    cases = (({}, True, 1), ({}, False, 0))
    for k, (more, three_d, times) in enumerate(cases):
        path = _yaml(d, [[5.45, 0.0, 1.0]], tag=f"said{k}", three_d=three_d, data={"ncinput": "speed.nc"}, **more)
        capsys.readouterr()
        assert kelp(["info", str(path)]) == 0
        assert capsys.readouterr().out.count(line) == times
        _track(path)
        assert capsys.readouterr().out.count(line) == times


def test_what_a_run_says_with_layers_at_rest(tmp_path, basin, capsys):
    """``off`` is told where the files hold ``ETAN``, also those of the scalars."""
    _, grid, data, _ = basin
    save(tmp_path, grid, data.drop_vars("ETAN"))
    data[["ETAN"]].to_netcdf(tmp_path / "eta.nc")
    line = "  moving layers: mesh.moving_layers is off, so the layers are taken at rest; the files hold ETAN"
    for tag, extra, times in (("with", {"data": {"ncinput_scalars": "eta.nc"}}, 1), ("without", {}, 0)):
        path = _yaml(tmp_path, [[5.45, 0.0, 1.0]], tag=tag, three_d=True, mesh={"moving_layers": "off"}, **extra)
        capsys.readouterr()
        assert kelp(["info", str(path)]) == 0
        assert capsys.readouterr().out.count(line) == times
        _track(path)
        assert capsys.readouterr().out.count("  moving layers: ") == times


def test_the_key_is_part_of_the_record(basin):
    """A part of a run with the key is not taken up without it; at its default it is not written."""
    from kelp.readers._declare import record_mesh_section
    d, *_ = basin
    of = lambda **more: load_config(str(_yaml(d, tag="record", three_d=True, **more))).mesh
    assert "moving_layers" not in record_mesh_section(of())
    assert record_mesh_section(of(**RSTAR))["moving_layers"] == "rstar"


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------

REFUSED = {
    "no key": (lambda d: _only(d, MASS), {}, ["UVELMASS is the velocity times hFac of that moment",
                                             "set mesh.moving_layers", "select_rStar above 0", "ECCO v4"]),
    "two kinds": (None, {**RSTAR, "mode": {"var_u": "UVELMASS"}},
                  ["UVELMASS is the velocity times hFac, VVEL the velocity",
                   "of one kind in mode.var_u and mode.var_v"]),
    "SSH by name": (lambda d: d.assign(SSH=d.ETAN), {**RSTAR, "mode": {"var_eta": "SSH"}},
                    ["mode.var_eta: SSH is the sea level corrected", "valid: ETAN"]),
    "SSH alone": (lambda d: d.rename(ETAN="SSH").assign(time_bnds=(("time", "nv"), np.zeros((5, 2))), depth=d.Z),
                  RSTAR, ["rstar needs the sea surface height of the model, ETAN",
                          # the fields of the files, neither coordinates nor bounds
                          "which hold UVEL, VVEL, WVEL, THETA, SALT, SSH, UVELMASS, VVELMASS; SSH, SSHIBC, "
                          "SSHNOIBC cannot take its place"]),
    "two heights": (lambda d: d.assign(Eta=d.ETAN), RSTAR, ["the files hold ETAN and Eta; set mode.var_eta"]),
    "no surface": (lambda d: d.assign(deep=(("time", "Z", "YC", "XC"), d.THETA.values)),
                   {**RSTAR, "mode": {"var_eta": "deep"}}, ["deep has 4 levels, it is no sea surface height"]),
    "dry": (lambda d: d.assign(ETAN=d.ETAN - 200.0), RSTAR, ["the sea surface is no number above the floor"]),
    "var_eta at rest": (None, {"mode": {"var_eta": "ETAN"}}, ["does not support mode.var_eta",
                                                             "mode.var_eta is read with mesh.moving_layers"]),
    "a wrong value": (None, {"mesh": {"moving_layers": "auto"}}, ["mesh.moving_layers must be None or 'off' or "
                                                                 "'rstar', got 'auto'"]),
}


@pytest.mark.parametrize("case", REFUSED)
def test_refused(tmp_path, basin, capsys, case):
    change, more, texts = REFUSED[case]
    _, grid, data, _ = basin
    save(tmp_path, grid, data if change is None else change(data))
    _refused(_yaml(tmp_path, [5.45, 0.0, 1.0], three_d=True, **more), capsys, *texts)


def test_eta_at_other_times_is_refused(tmp_path, basin, capsys):
    """Snapshots at the ends of the windows beside means."""
    _, grid, data, _ = basin
    save(tmp_path, grid, data.drop_vars("ETAN"))
    eta = data[["ETAN"]].isel(time=slice(0, 4))
    eta.assign_coords(time=("time", eta.time.values + 0.5 * HOUR, data.time.attrs)).to_netcdf(tmp_path / "eta.nc")
    _refused(_yaml(tmp_path, [5.45, 0.0, 1.0], three_d=True, data={"ncinput_scalars": "eta.nc"}, **RSTAR),
             capsys, "eta.nc) has 4 records and UVEL (", "must have the same times",
             "Where U is a mean and ETAN a snapshot, give the mean of the snapshots at both ends of each "
             "averaging window, with the times of U")


@pytest.mark.parametrize("snapshots", [False, True])
def test_other_times_of_a_sampled_variable(tmp_path, basin, capsys, snapshots):
    """Snapshots are at none of the times of the means; missing records leave the others."""
    _, grid, data, _ = basin
    save(tmp_path, grid, data.drop_vars("THETA"))
    theta = data[["THETA"]].isel(time=slice(0, 4))
    theta.assign_coords(time=("time", theta.time.values + 0.5 * HOUR * snapshots, data.time.attrs)
                        ).to_netcdf(tmp_path / "t.nc")
    path = _yaml(tmp_path, [5.45, 0.0, 1.0], three_d=True, mode={"sample_vars": ["THETA"]},
                 data={"ncinput_scalars": "t.nc"}, **RSTAR)
    assert kelp(["info", str(path)]) == 1
    said = capsys.readouterr().err
    assert "must have the same times" in said
    assert ("Where U is a mean and THETA a snapshot, give the mean of the snapshots" in said) == snapshots


# ---------------------------------------------------------------------------
# stamps
# ---------------------------------------------------------------------------

def _monthly(folder, basin, *, at=0.5, records=4, kind=SPEED):
    """Means of the months from January 2010 with their bounds; stamped at the share ``at``."""
    _, grid, data, _ = basin
    edge = np.cumsum([0, 31, 28, 31, 30])[:records + 1] * 24.0
    low, high = edge[:-1], edge[1:]
    out = _only(data, kind).isel(time=slice(0, records)).drop_vars("iter")
    out = out.assign_coords(time=("time", low + at * (high - low), {
        "units": "hours since 2010-01-01", "calendar": "standard", "bounds": "time_bnds"}))
    out["time_bnds"] = ("time", "nv"), np.stack([low, high], axis=1)
    save(folder, grid, out)


def _stamped(folder, tag, time=None, **data):
    return _yaml(folder, [5.45, 0.0, 1.0], tag=tag, three_d=True, **({"time": time} if time else {}),
                 data={"time_averaging": "unset", **data})


@pytest.mark.parametrize("kind", [SPEED, MASS], ids=["UVEL", "UVELMASS"])
def test_centred_stamps_without_a_word_are_refused(tmp_path, basin, capsys, kind):
    """The bounds say CENTRE, the default of this model END.  Mutants: the bounds not handed on by
    the opener of the reader; the default taken in silence."""
    _monthly(tmp_path, basin, kind=kind)
    path = _stamped(tmp_path, "run")
    if kind is MASS:
        path = _yaml(tmp_path, [5.45, 0.0, 1.0], three_d=True, data={"time_averaging": "unset"}, **RSTAR)
    _refused(path, capsys, "data.time_averaging is not set, and mesh.type mitgcm", "at the CENTRE",
             "Set data.time_stamp: centre and data.time_window (calendar_year")
    if kind is SPEED:                       # the seeds by transport read the same clock
        with pytest.raises(ValueError, match="at the CENTRE"):
            FlowSampler(str(_stamped(tmp_path, "sampler", {"start_date": "2010-02-01"})))


def test_centred_stamps_named_by_the_user(tmp_path, basin):
    """The two keys of the text run without a warning about stamps; ``mean`` by hand still warns."""
    _monthly(tmp_path, basin)
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        _track(_stamped(tmp_path, "keys", time_stamp="centre", time_window="calendar_month"))
        assert not [w for w in told if "time_averaging" in str(w.message)]
        _track(_stamped(tmp_path, "mean", time_averaging="mean"))
    assert len([w for w in told if "half a window early" in str(w.message)]) == 1
    with pytest.warns(RuntimeWarning, match="half a window early"):
        FlowSampler(str(_stamped(tmp_path, "sampler", {"start_date": "2010-02-01"}, time_averaging="mean"))).close()


def test_stamps_at_the_end_run_as_before(tmp_path, basin):
    """The bounds agree with the model: no refusal.  One mean alone is not moved, so it runs too,
    and the clock of the two keys needs its window."""
    _monthly(tmp_path / "end", basin, at=1.0)
    _monthly(tmp_path / "one", basin, records=1)
    for d in ("end", "one"):
        with pytest.warns(UserWarning, match="time_averaging is not set"):
            _track(_stamped(tmp_path / d, "run"))
    with refusal(ValueError, match="time_window"):
        kelp(["run", str(_stamped(tmp_path / "one", "window", time_stamp="centre"))])
