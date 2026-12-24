"""What a reader of a new C-grid model has to provide, and what it gets for it.

``tests/_side_reader.py`` is a small reader of an invented model whose speeds sit
on the west and south sides of the cells of a mosaic of four tiles.  Registered
under two names no line of the package knows, it is driven here through ``kelp
run``, ``kelp info``, sampling, statistics, ``FlowSampler``, the seeds of a
section and a cut and resumed run.

The files are written below from the geometry alone: every tile point is placed
on one lattice of cells, every speed is the flux of a given flow through its side
over the side's width and thickness, both of them uneven.  So the answers are
known: circles around the corner where the four tiles meet, straight lines
across the joints, the depth of a particle in a flow that spreads.  A reader that
turns the sign of every side round passes the checks made at load time and fails
here (the last section).
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from kelp import readers
from kelp.cli.main import main as kelp
from kelp.core.config import load_config
from kelp.core.particles import ParticleStatus
from kelp.statistics import FlowSampler, open_statistics
from kelp.tracking import run_tracking
from kelp.writers import load_trajectories
from tests import _side_reader

NAMES = ("sidea", "sideb")
N = 24                                      # cells along the edge of a tile
H = 0.04                                    # cell size (deg)
M = 111120.0 * H                            # cell size (m)
DZ = np.array([10.0, 20.0, 30.0, 40.0])     # reference layers (m)
ZW = np.r_[0.0, np.cumsum(DZ)]
#: lattice position of each tile's corner (0, 0), its +xi and its +eta direction
TILES = (((-N, -N), (1, 0), (0, 1)), ((0, N), (-1, 0), (0, -1)),
         ((0, 0), (0, -1), (1, 0)), ((N, 0), (0, 1), (-1, 0)))
ALIVE, OUTSIDE = int(ParticleStatus.ALIVE), int(ParticleStatus.OUTSIDE)


@pytest.fixture(scope="module", autouse=True)
def two_names():
    for name in NAMES:
        readers.register(name, _side_reader.DECLARATION)(_side_reader.SideReader)
    yield
    for name in NAMES:
        del readers._READERS[name], readers._DECLARATIONS[name]


# ---------------------------------------------------------------------------
# the files, from the geometry
# ---------------------------------------------------------------------------

def _lattice(t, j, i):
    """Lattice position (cells east and north of the centre) of a point of tile ``t``."""
    (x0, y0), xi, eta = TILES[t]
    return x0 + i * xi[0] + j * eta[0], y0 + i * xi[1] + j * eta[1]


def _tiles(f, ny, nx):
    """``f(tile, j, i)`` on all tiles, ``(..., tile, y, x)``."""
    jj, ii = np.mgrid[0:ny, 0:nx].astype(float)
    return np.stack([f(t, jj, ii) for t in range(4)], axis=-3)


def _bathymetry(rng, *, flat=False):
    """Wet levels and bottom thicknesses on the lattice: a shore along the west
    edge and a few islands far from the centre; the other three edges are open."""
    lev = np.full((2 * N, 2 * N), 4) if flat else rng.integers(3, 5, (2 * N, 2 * N))
    lev[0] = 0
    lev[[2, 3, 45, 46], [2, 45, 2, 45]] = 0
    share = np.full(lev.shape, 0.6) if flat else 0.3 + 0.6 * rng.random(lev.shape)
    return lev, share * DZ[np.maximum(lev, 1) - 1]


class Flow:
    """The volume flux per metre of depth (m2/s) through a straight side, toward
    the right of the way from its end ``a`` to its end ``b`` (lattice positions)."""

    @staticmethod
    def around(psi):
        """u = -d(psi)/dy, v = d(psi)/dx."""
        return lambda xa, ya, xb, yb: psi(xa * M, ya * M) - psi(xb * M, yb * M)

    @classmethod
    def uniform(cls, u, v):
        return cls.around(lambda x, y: v * x - u * y)

    @classmethod
    def rotation(cls, omega):
        """Counter-clockwise; at rest more than 22 cells from the centre."""
        return cls.around(lambda x, y: 0.5 * omega * np.minimum(x * x + y * y, (22 * M) ** 2))

    @staticmethod
    def spreading(a):
        """u = a x, v = 0."""
        return lambda xa, ya, xb, yb: a * 0.5 * (xa + xb) * (yb - ya) * M * M

    @staticmethod
    def noise(rng, speed):
        """Another speed on every side."""
        table = rng.normal(0.0, speed, (2, 4 * N + 1, 4 * N + 1))

        def flux(xa, ya, xb, yb):
            u, v = table[:, (xa + xb + 2 * N).astype(int), (ya + yb + 2 * N).astype(int)]
            return (u * (yb - ya) - v * (xb - xa)) * M
        return flux


def _write(folder: Path, flow, *, seed=1, three_d=False, flat=False, profile=1.0,
           amp=(1.0, 1.0), dt_file=86400):
    """``grid.nc`` and ``data.nc`` of ``flow`` times ``amp`` (one factor per record)
    and ``profile`` (per layer).  Over an uneven floor the flux through a side is the
    reference layer times ``flow``, also where the side is thinner; over a ``flat``
    one the speeds are those of ``flow`` down to the bottom."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    lev, bottom = _bathymetry(rng, flat=flat)
    dz = DZ if three_d else np.ones(1)
    nz = dz.size
    k = np.arange(nz)[:, None, None]
    e3 = np.where(k < lev, dz[:, None, None], 0.0)
    if three_d:
        e3 = np.where(k == lev - 1, bottom, e3)
    around = np.pad(e3, ((0, 0), (1, 1), (1, 1)), constant_values=np.inf)   # open edges
    uneven = 1.0 + 0.1 * rng.random((4 * N + 1, 4 * N + 1))

    def cell(a, t, j, i):
        x, y = _lattice(t, j + 0.5, i + 0.5)
        return a[..., np.floor(x).astype(int) + N, np.floor(y).astype(int) + N]

    def side(dj, di):
        """Width, thickness and speed along the tile's axis at the west (``dj, di =
        1, 0``) or south sides; the flux runs to the right of ``a -> b``."""
        shape = (N + (dj == 0), N + (di == 0))

        def ends(t, j, i):
            a, b = _lattice(t, j, i), _lattice(t, j + dj, i + di)
            return (*a, *b) if dj else (*b, *a)

        def width(t, j, i):
            xa, ya, xb, yb = ends(t, j, i)
            plane = M * np.hypot((xb - xa) * np.cos(np.deg2rad(ya * H)), yb - ya)
            return plane * uneven[(xa + xb + 2 * N).astype(int), (ya + yb + 2 * N).astype(int)]

        def thickness(t, j, i):
            pair = []
            for back in (0, 1):
                x, y = _lattice(t, j + 0.5 - back * (dj == 0), i + 0.5 - back * (di == 0))
                pair.append(around[:, np.floor(x).astype(int) + N + 1,
                                   np.floor(y).astype(int) + N + 1])
            return np.minimum(*pair)
        w, e = _tiles(width, *shape), _tiles(thickness, *shape)
        flux = np.broadcast_to(profile, nz)[:, None, None, None] * _tiles(
            lambda *p: flow(*ends(*p)), *shape) * (e if flat else dz[:, None, None, None])
        with np.errstate(divide="ignore", invalid="ignore"):
            return w, np.where(e > 0, flux / (w * e), np.nan)               # land: no number
    (u_width, u), (v_width, v) = side(1, 0), side(0, 1)
    rec = np.asarray(amp, float)[:, None, None, None, None]
    c, uf, vf = ("tile", "y", "x"), ("tile", "y", "x1"), ("tile", "y1", "x")
    cells = lambda a: _tiles(lambda t, j, i: cell(a, t, j, i), N, N)
    grid = xr.Dataset({
        "corner_lon": (("tile", "y1", "x1"), H * _tiles(lambda *p: _lattice(*p)[0], N + 1, N + 1)),
        "corner_lat": (("tile", "y1", "x1"), H * _tiles(lambda *p: _lattice(*p)[1], N + 1, N + 1)),
        "levels": (c, cells(lev if three_d else np.minimum(lev, 1))),
        "u_width": (uf, u_width), "v_width": (vf, v_width)})
    if three_d:
        grid["dz"] = "z", DZ
        grid["bottom_dz"] = c, cells(bottom)
        grid["area"] = c, M * M * (1.0 + 0.1 * rng.random((4, N, N)))
    grid.to_netcdf(folder / "grid.nc")
    mark = np.where(k < lev, _mark(k, *np.mgrid[0:2 * N, 0:2 * N]), 0.0)    # land holds 0
    xr.Dataset({"U": (("time", "z") + uf, rec * u), "V": (("time", "z") + vf, rec * v),
                "mark": (("time", "z") + c, np.broadcast_to(cells(mark), (len(amp), nz, 4, N, N))),
                "levels": grid["levels"]},
               coords={"time": pd.date_range("2020-01-01", periods=len(amp), freq=f"{dt_file}s")}
               ).to_netcdf(folder / "data.nc")
    return lev, bottom


def _mark(k, x, y):
    """A number that names the cell: level, column east, row north."""
    return 1.0 + 10000.0 * k + 100.0 * x + y


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------

def _yaml(folder: Path, name: str, tag: str, seeds=None, *, dt=3600, n_steps=1, three_d=False,
          **more) -> Path:
    """Seeds (lattice positions) and configuration of a run in ``folder``."""
    raw = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d},
           "numerics": {"dt": dt, "integrator": "rk4", "temporal_interp": True},
           "mesh": {"type": name, "meshpath": "grid.nc"},
           "data": {"ncinput": "data.nc", "inicloud": f"{tag}.dat", "time_averaging": "instant",
                    "output_path": f"{tag}.zarr"},
           "time": {"start_date": "2020-01-01T00:00", "n_steps": n_steps}}
    for key, value in more.items():
        raw[key] = {**raw.get(key, {}), **value}
    if seeds is not None:
        rows = np.atleast_2d(np.asarray(seeds, float)) * ([H, H, 1.0] if three_d else [H, H])
        np.savetxt(folder / f"{tag}.dat", rows, fmt="%.17g")
    path = folder / f"{tag}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def _track(path: Path):
    """The run of a configuration; positions on the lattice with the release first."""
    cfg = load_config(str(path))
    run_tracking(cfg)
    out = load_trajectories(cfg.data.output_path)
    x, y = (np.column_stack([out[f"release_{c}"], out[c]]) / H for c in ("lon", "lat"))
    return x, y, out


def _polar(x, y):
    """Distance from the centre and the angle turned through since the release."""
    angle = np.unwrap(np.arctan2(y, x), axis=1)
    return np.hypot(x, y), angle - angle[:, :1]


#: one turn of the rotation; the speed along a side jumps from cell to cell, so a
#: step is a small part (0.06) of a cell
STEPS, DT = 2400, 500
OMEGA = 2.0 * np.pi / (STEPS * DT)
#: seeds on circles of 17 to 21 cells, two in each tile
ANGLES = np.deg2rad([10.0, 60.0, 100.0, 170.0, 190.0, 250.0, 290.0, 350.0])
RADII = np.array([17.0, 18.0, 19.0, 20.0, 21.0, 17.5, 19.5, 20.5])
CIRCLE = np.stack([RADII * np.cos(ANGLES), RADII * np.sin(ANGLES)], axis=1)


@pytest.fixture(scope="module")
def rotation(tmp_path_factory):
    d = tmp_path_factory.mktemp("rotation")
    _write(d, Flow.rotation(OMEGA), dt_file=STEPS * DT)
    return d


@pytest.fixture(scope="module")
def rotation_3d(tmp_path_factory):
    d = tmp_path_factory.mktemp("rotation_3d")
    # nothing moves in the fourth layer, where the shallower columns close it
    _write(d, Flow.rotation(OMEGA), three_d=True, profile=[1, 1, 1, 0], dt_file=STEPS * DT)
    return d


# ---------------------------------------------------------------------------
# known answers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", NAMES)
def test_a_circle_across_all_tiles_closes(rotation, name):
    """One counter-clockwise turn about the corner of the four tiles, across every
    joint: the radius is kept to 1e-3 of it, and the turn is a full one."""
    x, y, out = _track(_yaml(rotation, name, f"turn_{name}", CIRCLE, dt=DT, n_steps=STEPS))
    r, turned = _polar(x, y)
    assert (out["status"] == ALIVE).all()
    assert np.abs(r / r[:, :1] - 1.0).max() < 1e-3
    np.testing.assert_allclose(turned[:, -1], 2.0 * np.pi, rtol=0.01)


def test_a_circle_in_the_layers(rotation_3d):
    """The same in 3-D, in the uppermost layer and in the third, which is the
    partial bottom layer of about half of the columns: the flux through every side
    is that of the full layer, so there is no vertical velocity and no other path."""
    seeds = np.vstack([np.column_stack([CIRCLE, np.full(8, z)]) for z in (4.0, 33.0)])
    x, y, out = _track(_yaml(rotation_3d, "sidea", "turn", seeds, dt=DT, n_steps=STEPS,
                             three_d=True))
    r, turned = _polar(x, y)
    assert (out["status"] == ALIVE).all()
    error = np.abs(r / r[:, :1] - 1.0).max(axis=1)
    assert error[:8].max() < 1e-3 and error[8:].max() < 3e-3
    np.testing.assert_allclose(turned[:8, -1], 2.0 * np.pi, rtol=0.01)
    assert (turned[8:, -1] > 2.4 * np.pi).all()             # faster where the layer is thinner
    np.testing.assert_allclose(out["z"][:8], 4.0, atol=1e-6)
    assert np.abs(out["vel_w"]).max() < 1e-12


def test_the_edge_walk_finds_the_same_cells(rotation):
    """``elem_search: walk`` crosses the joints from cell to cell, whatever tile they
    belong to: bit for bit the run that searches every step."""
    runs = [_track(_yaml(rotation, name, "walk", CIRCLE, dt=DT, n_steps=STEPS // 4, numerics={
        "dt": DT, "integrator": "rk4", "temporal_interp": True, "elem_search": how}))
        for name, how in zip(NAMES, ("local", "walk"))]
    for p, q in zip(runs[0][:2], runs[1][:2]):
        np.testing.assert_array_equal(p, q)
    assert (np.sign(runs[0][0][:, 0]) != np.sign(runs[0][0][:, -1])).any()


@pytest.mark.parametrize("u,v", [(0.4, 0.3), (-0.3, -0.4), (0.0, 0.5), (-0.5, 0.0)])
def test_a_uniform_flow_moves_by_u_dt(tmp_path, u, v):
    """In every tile, along its axes or against them, and across every joint."""
    _write(tmp_path, Flow.uniform(u, v), dt_file=20 * 3600)
    a = np.array([-0.4, 0.4])
    near = np.array([(p + s, q) for p in (-9.7, 9.3) for q in a for s in (0.0, 0.2)])
    seeds = np.vstack([near, near[:, ::-1]])                # on both sides of the four joints
    x, y, out = _track(_yaml(tmp_path, "sidea", "line", seeds, n_steps=20))
    cos = np.cos(np.deg2rad(y[:, :-1] * H))
    step = np.stack([np.diff(x, axis=1) * M * cos, np.diff(y, axis=1) * M])
    want = np.broadcast_to(np.array([u, v])[:, None, None] * 3600.0, step.shape)
    np.testing.assert_allclose(step, want, atol=5e-4 * 1800.0)
    crossed = (np.sign(x[:, 0]) != np.sign(x[:, -1])) | (np.sign(y[:, 0]) != np.sign(y[:, -1]))
    assert crossed.sum() >= 4 and (out["status"] == ALIVE).all()


def test_the_shore_is_closed_and_the_other_edges_are_open(tmp_path):
    """Along the shore the reader closes the sides, whatever the file says there;
    at an edge of the grid the water flows out."""
    edges = np.array([[-22.5, 5.5], [-22.5, -5.5], [23.5, 5.5], [23.5, -5.5], [5.5, 23.5],
                      [5.5, -23.5]])
    for u, v, leaves in ((-0.5, 0.0, []), (0.5, 0.0, [2, 3]), (0.0, 0.5, [4]), (0.0, -0.5, [5])):
        _write(tmp_path, Flow.uniform(u, v), dt_file=20 * 3600)
        x, _, out = _track(_yaml(tmp_path, "sidea", "edge", edges, n_steps=20))
        assert np.flatnonzero(out["status"][:, -1] == OUTSIDE).tolist() == leaves, (u, v)
        assert (out["status"][~np.isin(np.arange(6), leaves), -1] == ALIVE).all()
        if u < 0:
            assert (x[:2] > -23.0).all() and (x[:2, -1] < -22.9).all()


def test_a_spreading_flow_sinks(tmp_path):
    """u = a x over a flat floor at H0 with a partial bottom cell: the continuity
    gives w = a (H0 - z), positive down, so x grows like exp(a t) and H0 - z falls
    like exp(-a t)."""
    a, n = 2e-6, 40
    _write(tmp_path, Flow.spreading(a), three_d=True, flat=True, dt_file=n * 3600)
    floor = ZW[3] + 0.6 * DZ[3]
    seeds = np.array([[-6.3, -0.3, 40.0], [-6.3, 0.3, 40.0], [6.3, 0.3, 70.0], [6.3, -0.3, 55.0]])
    x, _, out = _track(_yaml(tmp_path, "sidea", "sink", seeds, n_steps=n, three_d=True))
    assert (out["status"] == ALIVE).all()
    grown = np.exp(a * 3600.0 * np.arange(n + 1))
    np.testing.assert_allclose(x, seeds[:, :1] * grown, rtol=5e-4)
    np.testing.assert_allclose(floor - out["z"], (floor - seeds[:, 2:]) / grown[1:], rtol=5e-4)


# ---------------------------------------------------------------------------
# the parts of KELP on an uneven flow
# ---------------------------------------------------------------------------

N_RUN = 12
STATISTICS = {
    "variables": ["mark"],
    "quantities": {"mark": {"quantum": 1.0, "max": 1e5}, "w": {"quantum": 1e-7, "max": 0.1}},
    "grids": {"map": {"lonlat": {"lon": [-1.0, 1.0, 0.25], "lat": [-1.0, 1.0, 0.25]}}},
    "items": [
        {"name": "presence", "type": "counts", "by": ["cell"], "grid": "map"},
        {"name": "joints", "type": "crossings", "by": ["line", "direction"], "log": True,
         "lines": {"inline": [{"name": "row", "coords": [[-0.9, 0.0], [0.9, 0.0]]},
                              {"name": "column", "coords": [[0.0, -0.9], [0.0, 0.9]]}]}},
        {"name": "flow", "type": "sums", "by": ["cell"], "grid": "map",
         "quantities": ["u", "v", "w", "mark"], "products": [["u", "v"]]}]}


@pytest.fixture(scope="module")
def uneven(tmp_path_factory):
    """Another speed on every side, records that differ, partial cells; the folder,
    the bathymetry and 60 seeds around the joints and anywhere, at all depths."""
    d = tmp_path_factory.mktemp("uneven")
    rng = np.random.default_rng(7)
    noise, mean = Flow.noise(rng, 0.4), Flow.uniform(0.3, 0.2)
    lev, bottom = _write(d, lambda *e: noise(*e) + mean(*e), three_d=True,
                         amp=(1.0, -0.4, 1.3, 0.8, 1.1), dt_file=3 * 3600)
    xy = rng.uniform(-20.0, 20.0, (60, 2))
    xy[:20, 0] *= 0.03
    xy[20:40, 1] *= 0.03
    seeds = np.column_stack([xy, rng.uniform(1.0, 60.0, 60)])
    return d, lev, bottom, seeds


def _run_all(uneven, name, tag, **numerics):
    """``kelp run``: exit status, trajectories and statistics as arrays."""
    d, _, _, seeds = uneven
    path = _yaml(d, name, tag, seeds, n_steps=N_RUN, three_d=True,
                 mode={"Fdrift2D": False, "Fdrift3D": True, "sample_vars": ["mark"]},
                 statistics=STATISTICS)
    if numerics:
        raw = yaml.safe_load(path.read_text())
        raw["numerics"].update(numerics)
        path.write_text(yaml.safe_dump(raw))
    codes = [kelp(["run", str(path)])]
    while codes[-1] == 75 and len(codes) < 9:
        codes.append(kelp(["run", str(path)]))
    out = dict(load_trajectories(str(d / f"{tag}.zarr")))
    res = open_statistics(str(d / f"{tag}_stats.zarr"))
    for item, ds in res.items.items():
        out.update({f"{item}.{v}": ds[v].values for v in ds.variables})
    rows = list(res.rows("joints"))
    out.update({f"row.{c}": np.concatenate([r[c] for r in rows]) for c in rows[0]})
    return codes, out


@pytest.fixture(scope="module")
def whole(uneven):
    codes, out = _run_all(uneven, "sidea", "whole")
    assert codes == [0]
    return out


def _assert_equal(got, want):
    assert sorted(got) == sorted(want)
    for key in want:
        a, b = np.asarray(got[key]), np.asarray(want[key])
        assert a.dtype == b.dtype, key
        np.testing.assert_array_equal(a, b, err_msg=key)


def test_the_run_met_the_grid(uneven, whole):
    """The comparisons below rest on a run that crossed every joint, changed its
    layer and read the partial cells."""
    seeds = uneven[3]
    x, y = (np.column_stack([whole[f"release_{c}"], whole[c]]) / H for c in ("lon", "lat"))
    assert whole["joints.count"].sum() == whole["row.particle"].size > 10
    for along, across in ((x, y), (y, x)):
        cross = np.sign(across[:, 1:]) != np.sign(across[:, :-1])
        for half in (along[:, 1:] < -0.5, along[:, 1:] > 0.5):
            assert (cross & half).any()
    k = np.searchsorted(ZW, np.column_stack([seeds[:, 2], whole["z"]]), side="right") - 1
    assert (np.diff(k, axis=1) != 0).sum() > 10
    assert np.ptp(whole["presence.count"]) > 0 and np.nanmax(np.abs(whole["vel_w"])) > 1e-5


def test_a_sample_is_the_value_of_the_cell_it_was_taken_in(uneven, whole):
    """``mark`` names its cell; NaN at and below the floor and on land."""
    _, lev, bottom, _ = uneven
    ok = whole["status"] == ALIVE
    x, y = (np.floor(whole[c][ok] / H).astype(int) + N for c in ("lon", "lat"))
    z, got = whole["z"][ok], whole["mark"][ok]
    k = np.searchsorted(ZW, z, side="right") - 1
    column = lev[x, y]
    floor = np.where(column > 0, ZW[np.maximum(column - 1, 0)] + bottom[x, y], 0.0)
    np.testing.assert_allclose(got, np.where(z < floor, _mark(k, x, y), np.nan), rtol=1e-12)
    assert (k == column - 1).sum() > 20


def test_the_name_changes_nothing(uneven, whole):
    codes, out = _run_all(uneven, "sideb", "other")
    assert codes == [0]
    _assert_equal(out, whole)


def test_a_cut_and_resumed_run_is_the_same_run(uneven, whole):
    codes, out = _run_all(uneven, "sideb", "cut", resume="auto", stop_every=5)
    assert codes == [75, 75, 0]
    _assert_equal(out, whole)


@pytest.mark.parametrize("numerics", [{"velocity_float32": True}, {"prefetch_size": 2}],
                         ids=lambda n: next(iter(n)))
def test_other_ways_to_hold_the_records(uneven, whole, numerics):
    codes, out = _run_all(uneven, "sidea", "held", **numerics)
    assert codes == [0]
    if "prefetch_size" in numerics:
        _assert_equal(out, whole)
    else:
        np.testing.assert_allclose(out["lon"], whole["lon"], atol=1e-6)
        assert not np.array_equal(out["lon"], whole["lon"])


def test_the_output_says_what_it_was_made_with(uneven, whole):
    attrs = xr.open_zarr(uneven[0] / "whole.zarr", decode_times=False).attrs
    assert (attrs["uv_interp"], attrs["mesh_type"]) == ("side", "sidea")
    assert not [k for k, v in attrs.items() if "nemo" in f"{k} {v}".lower()]


def test_info(uneven, capsys):
    d, _, _, seeds = uneven
    said = []
    for name in NAMES:
        path = _yaml(d, name, "info", seeds, three_d=True)
        assert kelp(["info", str(path)]) == 0
        said.append(capsys.readouterr().out)
    assert f"elements: {4 * N * N}" in said[0] and "5 interfaces" in said[0]
    assert "nemo" not in said[0].lower()
    assert said[0].replace("sidea", "sideb") == said[1]


def test_flow_sampler(rotation, uneven):
    """The solid-body rotation at points away from the sides, and the floor; both
    names read the same velocity of the uneven flow."""
    rng = np.random.default_rng(3)
    x, y = rng.uniform(-14.0, 14.0, (2, 200))
    with FlowSampler(str(_yaml(rotation, "sidea", "points", CIRCLE))) as sampler:
        u, v = sampler.velocity(x * H, y * H)
    # inside a cell the speed across a pair of sides is the mean along them
    np.testing.assert_allclose(u, -OMEGA * M * (np.floor(y) + 0.5), rtol=5e-4)
    np.testing.assert_allclose(v, OMEGA * M * (np.floor(x) + 0.5), rtol=5e-4)

    d, lev, bottom, seeds = uneven
    lon, lat, z = seeds.T * np.array([H, H, 1.0])[:, None]
    got = []
    for name in NAMES:
        with FlowSampler(str(_yaml(d, name, "points", seeds, three_d=True, n_steps=N_RUN))) as s:
            got.append([*s.velocity(lon, lat, z, release_sec=7200.0), s.bed_depth(lon, lat)])
    np.testing.assert_array_equal(got[0], got[1])
    cell = tuple(np.floor(seeds[:, :2]).astype(int).T + N)
    np.testing.assert_allclose(got[0][2], ZW[lev[cell] - 1] + bottom[cell], rtol=1e-12)


def test_seeds_by_transport(rotation_3d, monkeypatch):
    """Seeds on a line from the centre along +x carry the transport of the rotation
    through it down to the bed, toward +y; both names write the same rows."""
    path = Path(__file__).resolve().parents[1] / "utils" / "seed_by_transport.py"
    spec = importlib.util.spec_from_file_location("seed_by_transport_contract", path)
    tool = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, tool)
    spec.loader.exec_module(tool)
    rows = []
    for name in NAMES:
        _yaml(rotation_3d, name, f"line_{name}", CIRCLE[:1].repeat(2, 0)[:, [0, 1, 1]],
              three_d=True, n_steps=2)
        job = rotation_3d / f"job_{name}.yaml"
        job.write_text(yaml.safe_dump({
            "config": f"line_{name}.yaml", "depth_edges": [0.0, 10.0, 30.0], "release_sec": [0],
            "section": {"inline": [{"name": "line", "coords": [[0.02 * H, 0.5 * H],
                                                              [20.0 * H, 0.5 * H]]}]},
            "max_piece_km": 2.0, "max_transport": 2.0e4, "output": f"seeds_{name}.dat"}))
        assert tool.main([str(job)]) == 0
        rows.append(np.loadtxt(rotation_3d / f"seeds_{name}.dat"))
    np.testing.assert_array_equal(rows[0], rows[1])
    want = 0.5 * OMEGA * ((20.0 * M) ** 2 - (0.02 * M) ** 2) * 30.0
    np.testing.assert_allclose(rows[0][:, 4].sum(), want, rtol=5e-3)


# ---------------------------------------------------------------------------
# refusals, without a word about them in the reader
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("more,kind,text", [
    ({"modules": {"oil": {"rho_kgm3": 880, "mu_pas": 0.05, "sigma_ow": 0.022, "temp_var": "temp",
                          "salt_var": "salt", "evaporation": "none", "atmos_stream": "wind",
                          "entrainment": False}},
      "data": {"aux_streams": {"wind": {"reader": "cf_latlon", "path": "wind.nc",
                                        "time_averaging": "instant",
                                        "variables": {"u10": "u10", "v10": "v10"}}}}},
     ValueError, "side_3d"),
    ({"numerics": {"dt": 3600, "beaching": {"enabled": True, "criteria": ["coastal_element"]}}},
     NotImplementedError, "beaching.criteria .*give on_failure")], ids=["module", "beaching"])
def test_refused_before_any_output(uneven, more, kind, text):
    d, _, _, seeds = uneven
    path = _yaml(d, "sidea", "refused", seeds, three_d=True, **more)
    with pytest.raises(kind, match=text):
        run_tracking(load_config(str(path)))
    assert not (d / "refused.zarr").exists()


# ---------------------------------------------------------------------------
# wrong readers
# ---------------------------------------------------------------------------

def _mutant(monkeypatch, change):
    right = _side_reader.topology
    monkeypatch.setattr(_side_reader, "topology", lambda levels: change(right(levels)))


def _first_sign(t):
    sign = t.cell_side_sign.copy()
    sign[1000, 1] *= -1
    return t._replace(cell_side_sign=sign)


@pytest.mark.parametrize("change,text", [
    (lambda t: t._replace(cell_sides=t.cell_sides[:, [1, 0, 2, 3]]), "but not its corner nodes"),
    (lambda t: t._replace(cell_sides=t.cell_sides[:, [0, 1, 3, 2]]), "but not its corner nodes"),
    (lambda t: t._replace(cell_sides=t.cell_sides[:, [2, 3, 0, 1]],
                          cell_side_sign=t.cell_side_sign[:, [2, 3, 0, 1]]),
     "but not its corner nodes"),
    (_first_sign, "with the same outward sign"),
    (lambda t: t._replace(cell_side_sign=np.abs(t.cell_side_sign)), "with the same outward sign")],
    ids=["W and E", "S and N", "x and y", "one sign", "joints without their sign"])
def test_a_wrong_side_is_refused_at_load(rotation, monkeypatch, change, text):
    _mutant(monkeypatch, change)
    with pytest.raises(ValueError, match=text):
        _track(_yaml(rotation, "sidea", "wrong", CIRCLE))


def _short_turn(folder):
    """Largest error of the radius and the angles turned through in a tenth of a turn."""
    x, y, _ = _track(_yaml(folder, "sidea", "short", CIRCLE, dt=DT, n_steps=STEPS // 10))
    r, turned = _polar(x, y)
    return np.abs(r / r[:, :1] - 1.0).max(), turned[:, -1] / (0.2 * np.pi)


def test_the_short_turn_of_the_right_reader(rotation):
    error, turned = _short_turn(rotation)
    assert error < 1e-3
    np.testing.assert_allclose(turned, 1.0, atol=0.02)


def test_every_sign_turned_round_turns_the_other_way(rotation, monkeypatch):
    """The checks at load cannot see it; the circle is the same, the sense is not."""
    _mutant(monkeypatch, lambda t: t._replace(cell_side_sign=-t.cell_side_sign))
    error, turned = _short_turn(rotation)
    assert error < 1e-3
    np.testing.assert_allclose(turned, -1.0, atol=0.02)


@pytest.mark.parametrize("change", [
    lambda t: t._replace(points=np.roll(t.points, 1)),
    lambda t: t._replace(points=(t.points + 4 * N * (N + 1)) % (8 * N * (N + 1)))],
    ids=["sides rolled by one", "u and v exchanged"])
def test_a_record_in_another_order_leaves_the_circle(rotation, monkeypatch, change):
    """Mesh and record disagree about the order of the sides: no check sees it."""
    right = _side_reader.SideReader.read_velocities

    def read(*args, **kw):
        with pytest.MonkeyPatch.context() as mp:
            _mutant(mp, change)
            vel = right(*args, **kw)
        np.nan_to_num(vel.u, copy=False)        # land numbers have come onto open sides
        return vel
    monkeypatch.setattr(_side_reader.SideReader, "read_velocities", staticmethod(read))
    error, _ = _short_turn(rotation)
    assert error > 0.01


def test_cells_rolled_by_one_in_the_record(uneven, whole, monkeypatch):
    """The samples then name other cells."""
    right = _side_reader.SideReader.read_scalar_fields
    monkeypatch.setattr(_side_reader.SideReader, "read_scalar_fields", staticmethod(
        lambda *a, **k: {n: np.roll(f, 1, axis=-1) for n, f in right(*a, **k).items()}))
    codes, out = _run_all(uneven, "sidea", "rolled")
    assert codes == [0]
    with pytest.raises(AssertionError):
        test_a_sample_is_the_value_of_the_cell_it_was_taken_in(uneven, out)
