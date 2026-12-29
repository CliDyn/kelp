"""Whole runs below an ice shelf with everything that reads the depth of a particle or keeps its
state: jobs and shards, records read ahead, other integrators and reconstructions, currents linear
in depth, beaching, the sea level, statistics, and one vertical kick per step.

The mesh is that of ``tests/_cavity_case.py``.  60.2 N is a grid line of the mesh, so the seeds lie
beside it.

Each test names in its docstring the change of the source (mutant) that turns it red.
"""
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from kelp.core.particles import ParticleStatus as S
from tests import _cavity_case as cavity
from tests import _resume_helpers as rh
from tests import _shelf_case as case
from tests._cavity_case import FRONT, STEP1
from tests.test_ceiling_modules import _buoyancy, _ice, _latlon, _two_state
from tests.test_ceiling_step import _below, _ice_line

LAT = 60.23
N, STEPS, CUT = 60, 80, 37
LAYERS = np.arange(cavity.N_LAYERS)
KICKS = {"diffusion": {"enabled": True, "scheme": "uniform", "seed": 7, "kh_zonal": 5.0,
                       "kh_meridional": 5.0, "az_enabled": True, "az_const": 1e-2}}


def _run(c, folder, seeds, n_steps, *args, code=0, **sections):
    """``(records, printed text)`` of a run in steps of 1800 s with a record after each."""
    ran = case.kelp("run", case.config(c.shelf, folder, seeds, dt=1800.0, n_steps=n_steps,
                                       **sections), *args)
    assert ran.code == code, ran.err
    with xr.open_dataset(folder / "tracks.nc", decode_times=False) as ds:
        return SimpleNamespace(**{k: ds[k].values for k in ds.variables}), ran.out


def _seeds():
    """60 seeds on both sides of the face from 5 to 390 m, half of them released after 20 steps."""
    rng = np.random.default_rng(1)
    return np.column_stack([rng.uniform(0.94, 1.25, N), rng.uniform(60.15, 60.25, N),
                            np.linspace(5.0, 390.0, N), np.arange(N) % 2 * 20 * 1800.0])


BASE = {"numerics": {**KICKS, "sample_interp": "barycentric"}, "mode": {"sample_vars": ["temp"]}}


@pytest.fixture(scope="module")
def whole(tmp_path_factory):
    """The run of :func:`_seeds` in one go, with a temperature for each layer and water that rises:
    ``.c``, ``.folder``, ``.t``, ``.text``."""
    root = tmp_path_factory.mktemp("whole")
    c = cavity.build(root, FRONT, u=0.05, w=1e-3, scalars={"temp": -2.0 + 0.1 * LAYERS})
    t, text = _run(c, root / "run", _seeds(), STEPS, "--resume", **BASE)
    return SimpleNamespace(c=c, folder=root / "run", t=t, text=text)


def _same(got, want, rows=slice(None)):
    for k in ("lon", "lat", "z", "status", "vel_u", "vel_v", "vel_w", "temp", "release_z"):
        np.testing.assert_array_equal(getattr(got, k), getattr(want, k)[rows], err_msg=k)


# ---------------------------------------------------------------------------
# the run in parts, and with its records read in another way
# ---------------------------------------------------------------------------

def test_the_whole_run(whole):
    """What the other tests rely on: seeds in the ice, particles held at the face and put on the
    base, none of them above it, and the temperature of the layers of the water.

    Mutant: the scalars above the base not filled (no temperature just below it)."""
    t, line = whole.t, _ice_line(whole.text)
    _below(t, whole.c)
    x, _y, z, _s = _seeds().T
    in_ice = np.count_nonzero((x > 1.0) & (z < 100.0))
    assert in_ice > 5 and line.startswith(f"ice shelf: {in_ice} seeds inside the ice were put on")
    assert "stopped at its face" in line and "came onto its base" in line
    alive = t.status == S.ALIVE
    under = alive & (t.lon > 1.2)         # the least squares read the neighbours of the node
    assert under.sum() > 300 and np.isfinite(t.temp[alive]).all()
    assert t.temp[under].min() >= -2.0 + 0.1 * 6 - 1e-9          # that of 100 to 150 m


@pytest.mark.chain
def test_a_resumed_run_gives_the_same_bytes(whole, tmp_path):
    """Cut after steps 37 and 74: the trajectory file and the last restart are those of the uncut
    run.  The seeds in the ice are put on its base, and counted, in the first part only.

    Mutant: the step of the call, not of the run, in the draws of the kick."""
    cfg = case.config(whole.c.shelf, tmp_path / "r", _seeds(), dt=1800.0, n_steps=STEPS, **BASE)
    shutil.copy2(whole.folder / "seeds.dat", tmp_path / "r")     # the record of the run has its date
    ran = [case.kelp("run", cfg, "--resume", "--stop-every", str(CUT)) for _ in range(3)]
    assert [r.code for r in ran] == [75, 75, 0], ran[-1].err
    rh.assert_runs_equal(tmp_path / "r", whole.folder, traj_name="tracks.nc")
    seeds = _ice_line(whole.text).split(";")[0]
    lines = [_ice_line(r.out) or "" for r in ran]
    assert lines[0].startswith(seeds)
    assert not any("seeds" in ln for ln in lines[1:])


@pytest.mark.chain
def test_shards_give_the_same_numbers(whole, tmp_path):
    """Mutant: the particles of a shard numbered from 0 in the kick below the ice."""
    for k, rows in enumerate((slice(0, 25), slice(25, N))):
        t, _ = _run(whole.c, tmp_path / f"s{k}", _seeds()[rows], STEPS,
                    data={"particle_offset": rows.start}, **BASE)
        _same(t, whole.t, rows)


def test_records_read_ahead_and_shared(whole, tmp_path):
    """Three records ahead in the background; from the shared cache by the run that fills it and
    by one that finds every record there.

    Mutants: the layers above the base not filled in a window of records, or not in a record
    that goes into the cache."""
    ahead = {"prefetch_size": 3, "prefetch_background": True}
    cache = {"shared_fields_dir": str(tmp_path / "cache"), "shared_fields_generation": "one"}
    for name, more in (("ahead", ahead), ("fills", cache), ("takes", cache)):
        t, _ = _run(whole.c, tmp_path / name, _seeds(), STEPS,
                    **{**BASE, "numerics": {**BASE["numerics"], **more}})
        _same(t, whole.t)
    assert list((tmp_path / "cache").rglob("*"))


# ---------------------------------------------------------------------------
# integrators and reconstructions
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def beside(tmp_path_factory):
    """Steady water that goes along the face and out below it.  In the first row of elements it
    rises at the base, so the inner stages of a step lie above it."""
    return cavity.build(tmp_path_factory.mktemp("beside"), FRONT, u=-0.05, v=0.05, w=1e-3)


def _moves_with_the_water(c, folder, rtol=2e-3, **numerics):
    """Every step under the ice has the length of the current, the same in all of the water."""
    seeds = [[x, 60.13, 100.0] for x in (1.05, 1.1, 1.2, 1.3)]
    t, _ = _run(c, folder, seeds, 100, numerics=numerics)
    _below(t, c)
    np.testing.assert_array_equal(t.status, S.ALIVE)
    under = t.lon[:, 1:] > 1.0
    assert under.sum() > 200 and not under[0, -1]
    np.testing.assert_allclose(np.diff(t.lat, axis=1)[under] * 111120.0, 90.0, rtol=rtol)
    np.testing.assert_allclose((np.diff(t.lon, axis=1) * np.cos(np.radians(t.lat[:, 1:])))[under]
                               * 111120.0, -90.0, rtol=rtol)
    return t


def test_rk4(beside, tmp_path):
    """Mutant: the layers above the base not filled, which slows the steps near the face."""
    _moves_with_the_water(beside, tmp_path / "r", integrator="rk4")


def test_pchip(beside, tmp_path):
    """The reconstruction from four records of a steady current is that from two, bit for bit.

    Mutant: the layers above the base not filled."""
    a = _moves_with_the_water(beside, tmp_path / "a", temporal_reconstruction="pchip")
    b = _moves_with_the_water(beside, tmp_path / "b")
    for k in ("lon", "lat", "z"):
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k))


def test_float32(beside, tmp_path):
    """Mutant: float32 fields not filled."""
    _moves_with_the_water(beside, tmp_path / "r", velocity_float32=True)


def test_currents_linear_in_depth(tmp_path):
    """``mode.uv_vertical: linear`` with another current in each layer.  Where all three corners lie
    under the ice the first layer holds from the base to its centre at 125 m, and at 150 m the
    current is the mean of two layers.  In the elements at the face the corners in the open sea have
    the water above the base too: their current is linear between 80 and 125 m.

    Mutant: the layers above the base not filled."""
    speed = 0.01 * (LAYERS + 1.0)
    c = cavity.build(tmp_path, FRONT, u=speed)
    centre = 0.5 * (cavity.LEVELS[1:] + cavity.LEVELS[:-1])
    places = [(1.73, 60.23), (1.03, 60.22), (1.07, 60.28)]
    depths = [100.0, 110.0, 125.0, 150.0]
    seeds = [[*p, z] for p in places for z in depths]
    t, _ = _run(c, tmp_path / "r", seeds, 1, mode={"uv_vertical": "linear"},
                numerics={"integrator": "euler"})
    x, y, tri = cavity._grid()
    want, at_the_face = [], set()
    for px, py, z in seeds:
        A = np.stack([x[tri], y[tri], np.ones(tri.shape)], axis=1)
        weights = np.linalg.solve(A, np.broadcast_to([[px], [py], [1.0]], (len(tri), 3, 1)))[..., 0]
        (e,), = np.nonzero((weights > 0.0).all(axis=1))
        ice = c.node_top[tri[e]] > 0.0
        assert c.top[e] == 100.0
        at_the_face.add(int(ice.sum()))
        first = np.where(ice, 125.0, 0.0)               # no corner is read above its first layer
        want.append(sum(w * np.interp(max(z, z0), centre, speed)
                        for w, z0 in zip(weights[e], first)))
    assert at_the_face == {1, 2, 3}
    np.testing.assert_allclose(want[:4], [0.07, 0.07, 0.07, 0.075], rtol=1e-12)
    np.testing.assert_allclose(t.vel_u[:, 0], want, rtol=1e-6)


# ---------------------------------------------------------------------------
# a random walk with other parts of a run
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("what", ["rising", "backward", "turned", "beaching", "euler"])
def test_a_random_walk_with_other_parts(tmp_path, what):
    """A current, kicks both ways (190 m) and, with ``rising``, particles that come up: no record in the
    ice, what floats stays out of the shelf and keeps moving; the run cut in the middle gives the
    same numbers.

    Mutant: the kick of a floating particle not made, or made to a depth."""
    c = cavity.build(tmp_path, FRONT, u=0.03, v=0.01, w=1e-4)
    more = {"numerics": {**KICKS}}
    more["numerics"]["diffusion"] = {**KICKS["diffusion"], "kh_zonal": 10.0, "kh_meridional": 10.0}
    if what == "rising":
        more["modules"] = {"buoyancy": _buoyancy(-1e-3, surface_outcome="to_surfaced")}
    elif what == "backward":
        c = cavity.build(tmp_path / "back", FRONT, u=-0.03, v=-0.01, w=1e-4)
        more.update(mode={"time_dir": -1.0}, time={"start_time_idx": 7})
    elif what == "turned":
        more["mesh"] = {"rotation": "fesom2"}
    elif what == "beaching":
        more["numerics"]["beaching"] = {"enabled": True, "criteria": ["coastal_element", "on_failure"]}
    else:
        more["numerics"]["integrator"] = "euler"
    seeds = _seeds()
    if what == "rising":
        seeds[:, 0], seeds[:, 2] = np.linspace(0.96, 0.999, N), np.linspace(1.0, 40.0, N)
    t, text = _run(c, tmp_path / "one", seeds, 60, **more)
    _below(t, c)
    assert "stopped at its face" in _ice_line(text)
    if what == "rising":
        up = (t.status == S.SURFACED) & np.isfinite(t.lon)
        assert up[:, -1].sum() > 30 and (t.z[up] == 0.0).all() and (c.top_at(t.lon[up], t.lat[up]) == 0.0).all()
        both = up[:, 1:] & up[:, :-1]
        step = np.diff(t.lat, axis=1)[both] * 111120.0        # the current alone: 18 m
        assert (step != 0.0).all() and (np.abs(step - 18.0) > 50.0).mean() > 0.5
    cfg = case.config(c.shelf, tmp_path / "two", seeds, dt=1800.0, n_steps=60, **more)
    ran = [case.kelp("run", cfg, "--resume", "--stop-every", "25") for _ in range(3)]
    assert [r.code for r in ran] == [75, 75, 0], ran[-1].err
    with xr.open_dataset(tmp_path / "two" / "tracks.nc", decode_times=False) as cut:
        for k in ("lon", "lat", "z", "status"):
            np.testing.assert_array_equal(cut[k].values, getattr(t, k), err_msg=k)


def test_sea_ice_at_rest_holds_its_particles_in_a_random_walk(tmp_path):
    """Particles frozen into ice at rest beside the front take no kick, as without a shelf; the same
    particles in the water do.

    Mutant: the factor of the lock left out of the later kick."""
    c = cavity.build(tmp_path, FRONT)
    seeds = [[x, LAT, 0.0] for x in (0.5, 0.99, 0.999)]
    for state, conc in (("ice", 1.0), ("water", 0.0)):
        files = tmp_path / f"files_{state}"         # the first run may still hold its files open
        files.mkdir()
        parts = _two_state(files, state)
        parts["data"]["aux_streams"]["ice"] = _ice(files, conc)
        t, _text = _run(c, tmp_path / state, seeds, 10, numerics=KICKS, **parts)
        assert (t.status[:, -1] == (S.SURFACED if state == "ice" else S.ALIVE)).all()
        assert (np.diff(t.lon, axis=1) == 0.0).all() == (state == "ice")
        assert (t.lon[:, -1] == t.lon[:, 0]).any() == (state == "ice")


# ---------------------------------------------------------------------------
# beaching, the sea level, statistics
# ---------------------------------------------------------------------------

def test_beaching_at_the_grounding_line(tmp_path):
    """The ice ends with the mesh at 2 E, and there the water strands as without the ice: at the
    same place in the same step.  One whose last step leads it under a base one layer lower strands
    on that base.  One held at the face has made its step: it does not strand.

    Mutant: the coast looked at before the rule of the ice (120 m kept)."""
    def draft(x):
        """A base at 150 m in the elements with an edge on the coast."""
        return np.where(x > 1.95, 150.0, FRONT(x))
    beach = {"beaching": {"enabled": True, "criteria": ["coastal_element", "on_failure"]}}
    seeds = [[1.92, LAT, 120.0], [1.92, LAT, 250.0], [0.99, LAT, 15.0]]
    ice = cavity.build(tmp_path / "ice", draft, u=0.1)
    sea = SimpleNamespace(shelf=case.build(tmp_path / "sea", u=0.1))
    a, text = _run(ice, tmp_path / "a", seeds, 30, numerics=beach)
    b, _ = _run(sea, tmp_path / "b", seeds, 30, numerics=beach)
    np.testing.assert_array_equal(a.status[:, -1], [S.BEACHED, S.BEACHED, S.ALIVE])
    np.testing.assert_array_equal(a.z[:, 0], [120.0, 250.0, 15.0])
    np.testing.assert_array_equal(a.z[:, -1], [150.0, 250.0, 15.0])
    for k in ("lon", "lat", "status"):
        np.testing.assert_array_equal(getattr(a, k)[:2], getattr(b, k)[:2])
    np.testing.assert_array_equal(a.z[1], b.z[1])
    assert a.lon[2, -1] <= 1.0 < b.lon[2, -1]
    assert "1 particles stopped at its face" in _ice_line(text)


def _without_ssh(c):
    """The files as the model writes them: no sea level at the nodes under the ice."""
    path = c.shelf.data / "ssh.fesom.2010.nc"
    ds = xr.load_dataset(path)
    ds["ssh"][:, c.node_top > 0.0] = np.nan
    path.unlink()
    ds.to_netcdf(path, encoding={"time": {"units": "seconds since 2010-01-01"}})


def test_missing_ssh_under_ice(tmp_path):
    """The sea level is missing under the ice.  With ``use_eta`` a column of 400 m is too shallow
    there for a criterion of 450 m and deep enough for one of 350 m, as in the open sea; in the
    output the sea level stays missing.

    Old source: ALIVE under the ice.  Mutant: 0 written into the output too."""
    c = cavity.build(tmp_path, FRONT)
    _without_ssh(c)
    for depth_min, status in ((450.0, S.BEACHED), (350.0, S.ALIVE)):
        t, _ = _run(c, tmp_path / f"r{depth_min:g}", [[1.73, LAT, 200.0], [0.53, LAT, 200.0]], 3,
                    mode={"sample_vars": ["ssh"]},
                    numerics={"beaching": {"enabled": True, "criteria": ["depth"],
                                           "depth_min": depth_min, "use_eta": True}})
        np.testing.assert_array_equal(t.status, status)
    np.testing.assert_array_equal(t.ssh, np.broadcast_to([[np.nan], [0.0]], t.ssh.shape))


def test_missing_ssh_where_a_step_failed():
    """A step that failed in shallow water strands also where the sea level is missing; the
    elevation that ``post_step`` kernels read is 0 there, and between two records too.

    Old source: OUTSIDE; NaN."""
    from kelp.core.config import BeachingConfig
    from kelp.core.particles import make_state
    from kelp.numerics.beaching import BeachRunConfig
    from kelp.tracking import _apply_beaching_hook, _eta_at_nodes
    from tests.test_beaching import _grid_mesh
    mesh = _grid_mesh(np.linspace(0, 4, 5), np.linspace(0, 4, 5))
    mesh.depth[:] = 0.5
    eta = np.where(np.arange(mesh.n_nodes) == 12, np.nan, 0.05)
    state = make_state([2.0, 1.0], [2.0, 1.0]).replace(
        status=np.full(2, S.OUTSIDE, np.int32), nearest_node=np.array([12, 6], np.int32))
    cfg = BeachingConfig(enabled=True, criteria=["on_failure"], depth_min=0.3, use_eta=True)
    out, _ = _apply_beaching_hook(
        state, np.full(2, S.ALIVE, np.int32), mesh, SimpleNamespace(eta=eta, scalars=None),
        BeachRunConfig(cfg=cfg, crit=frozenset(cfg.criteria), need_topo=False, elem_coastal=None,
                       seed=1, zone=0.6),
        np.zeros(2, np.int32), real_id=0, step_i=0, dt=600.0)
    np.testing.assert_array_equal(out.status, S.BEACHED)
    a, b = SimpleNamespace(eta=eta), SimpleNamespace(eta=eta + 0.1)
    for pair, open_sea in (((a, a, 0.0), 0.05), ((a, b, 0.5), 0.1)):
        np.testing.assert_allclose(_eta_at_nodes(pair, np.array([12, 6]), np.ones(2, bool)),
                                   [0.0, open_sea], rtol=1e-12)


def test_statistics_of_a_cavity_run(whole, tmp_path):
    """Counts by cell and depth at every step are those of the records, all particles are in them,
    and none is counted above 100 m east of the face.

    Mutant: the statistics take the positions before the rule of the ice."""
    from kelp.statistics import open_statistics
    edges = [0.0, 50.0, 100.0, 200.0, 400.0]
    t, _ = _run(whole.c, tmp_path / "r", _seeds(), STEPS, **BASE, statistics={
        "grids": {"g": {"lonlat": {"lon": [0.0, 2.0, 1.0], "lat": [60.0, 60.4, 0.4]}}},
        "depth_bins": {"layers": edges},
        "items": [{"name": "n", "type": "counts", "by": ["cell", "depth"], "grid": "g",
                   "depth_bins": "layers"}]})
    _same(t, whole.t)
    count = open_statistics(str(tmp_path / "r" / "tracks_stats.zarr")).items["n"]["count"].values
    count = count.reshape(2, 4)
    alive = t.status == S.ALIVE
    want = [np.histogram(t.z[alive & side], edges)[0] for side in (t.lon < 1.0, t.lon >= 1.0)]
    np.testing.assert_array_equal(count, want)
    assert count.sum() == alive.sum() and alive[:, -1].sum() == N
    np.testing.assert_array_equal(count[1, :2], 0)
    assert (count[0, :2] > 0).all() and (count[1, 2:] > 0).all()


def test_no_cavities_same_bytes(tmp_path):
    """A mesh file whose elements and nodes all begin at the first level, one that says it for the
    elements only and one without the variables: the same trajectory file, and no word on ice.

    Mutant: the variables asked for, not their values."""
    got = {}
    for name in ("both", "elements", "none"):
        shelf = case.build(tmp_path / name, u=0.05)
        with xr.load_dataset(shelf.mesh) as ds:
            if name == "both":
                ds["ulevels_nod2D"] = (ds["nlevels_nod2D"].dims,
                                       np.ones(ds["nlevels_nod2D"].shape, "int32"))
            elif name == "none":
                ds = ds.drop_vars("ulevels")
            assert ("ulevels" in ds, "ulevels_nod2D" in ds) == (name != "none", name == "both")
            ds.to_netcdf(shelf.mesh)
        _t, text = _run(SimpleNamespace(shelf=shelf), tmp_path / name / "r", _seeds(), 30,
                        numerics=KICKS)
        assert "ice shel" not in text.lower() and _ice_line(text) is None
        _attrs, got[name] = rh.read_store(tmp_path / name / "r" / "tracks.nc")
    for name in ("elements", "none"):
        assert sorted(got[name]) == sorted(got["both"])
        for k, (attrs, a, dims) in got["both"].items():
            assert got[name][k][0] == attrs and got[name][k][2] == dims
            rh.assert_bitwise(got[name][k][1], a, k)


# ---------------------------------------------------------------------------
# one vertical kick per step; the first step under the ice
# ---------------------------------------------------------------------------

def test_one_kick_per_step_below_the_ice(tmp_path):
    """In a run without modules, with a module that has a column step (``buoyancy``) and with one
    that has none (``windage``) the vertical kick is made once per step: far from base and bed the
    square of the steps is ``2 K dt``, and the three runs have the same depths bit for bit.

    Mutants: the kick after the rule also with an active column step, or made in the step too (the
    same draw twice: 4 times ``2 K dt``); taken out of the step and not made after the rule (0)."""
    c = cavity.build(tmp_path, FRONT)
    K, n, steps = 1e-2, 1000, 12
    seeds = np.column_stack([np.linspace(1.55, 1.85, n), np.full(n, LAT), np.full(n, 250.0)])
    wind = _latlon(tmp_path, "wind", "m s-1", u10=10.0, v10=0.0)
    got = {}
    for name, sections in (
            ("none", {}), ("column", {"modules": {"buoyancy": _buoyancy(0.0)}}),
            ("no column", {"modules": {"windage": {"stream": "atmos", "wind_factor": 0.03}},
                           "data": {"aux_streams": {"atmos": wind}}})):
        t, _ = _run(c, tmp_path / name, seeds, steps, **sections, numerics={
            "diffusion": {"enabled": True, "seed": 3, "az_enabled": True, "az_const": K}})
        step = np.diff(t.z, axis=1, prepend=250.0)
        assert (step ** 2).mean() / (2.0 * K * 1800.0) == pytest.approx(1.0, abs=0.06), name
        got[name] = t.z
    np.testing.assert_array_equal(got["column"], got["none"])
    np.testing.assert_array_equal(got["no column"], got["none"])


@pytest.mark.parametrize("integrator", ["rk2", "rk4"])
def test_wind_missing_behind_the_face(tmp_path, integrator):
    """A particle at 6 m that a step leads from the open sea under a base at 5 m, with a wind that
    has no value there: the inner stages below the ice take no wind and it goes on.  Where the wind
    is missing in the open sea it stops, as without the ice.

    Old source: stopped by the missing wind.  Mutant: a missing wind is no wind everywhere."""
    c = cavity.build(tmp_path, STEP1, u=0.1)
    wind = _latlon(tmp_path, "wind", "m s-1", lambda lon: (lon > 1.0) | (lon == 0.25), u10=0.0,
                   v10=10.0)
    seeds = [[0.9985, LAT, 6.0], [0.98, LAT, 6.0], [0.3, LAT, 6.0]]
    t, text = _run(c, tmp_path / "r", seeds, 20, data={"aux_streams": {"atmos": wind}},
                   modules={"windage": {"stream": "atmos", "wind_factor": 0.03, "depth": 10.0}},
                   numerics={"integrator": integrator})
    np.testing.assert_array_equal(t.status[:2], S.ALIVE)
    assert (t.lon[:2, -1] > 1.03).all()
    np.testing.assert_array_equal(t.z[:2, -1], 6.0)
    assert t.status[2, -1] not in (S.ALIVE, S.SURFACED)
    assert "Stream atmos:" in text and "1 of 3 particles were stopped" in " ".join(text.split())
