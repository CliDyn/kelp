"""A step of the bed is a wall for the particles of a 3-D run (``kelp.engine.bed`` in the step loop,
``kelp.tracking``): runs through ``kelp run``.  The rule on one state is in ``test_bed_wall.py``, the
kicks in ``test_bed_kicks.py``.

The mesh is that of ``tests/_bed_case.py``: 0-2 E, 60-60.4 N, in cells of 0.1 degree (5.6 km by 11.1 km),
its bed in steps from west to east.  A current of 0.1 m/s moves a particle 180 m in a step of 1800 s.
Each test names in its docstring the change of the source (mutant) that turns it red.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
import yaml

import kelp.engine.bed as bed_module
from kelp.core.particles import ParticleStatus as S
from kelp.numerics import integrators
from tests import _resume_helpers as rh
from tests import _shelf_case as shelf_case
from tests._bed_case import LEVELS, bed_at, case_config, run_case, write_case

M = 111120.0
STAIR = [100.0, 60.0, 20.0, 20.0]           # steps up at 0.5 and 1.0 E


def _above(t, depths):
    """No record lies below the bed of its element."""
    seen = np.isfinite(t.z)
    assert seen.any()
    over = t.z[seen] - bed_at(depths, t.lon[seen])
    assert (over <= 0.0).all(), f"{over.max()} m below the bed"


def _bed_line(text):
    found = [ln for ln in text.splitlines() if ln.startswith("    bed: ")]
    assert len(found) <= 1
    return found[0] if found else None


def _wind(folder):
    """The sections of a run that ``windage`` pushes in the upper 10 m."""
    axis = {"time": np.datetime64("2010-01-01", "ns") + np.arange(9) * np.timedelta64(1, "D"),
            "lat": ("lat", [59.0, 60.0, 61.0], {"units": "degrees_north", "standard_name": "latitude"}),
            "lon": ("lon", [-1.0, 1.0, 3.0], {"units": "degrees_east", "standard_name": "longitude"})}
    xr.Dataset({name: (("time", "lat", "lon"), np.full((9, 3, 3), speed), {"units": "m s-1"})
                for name, speed in (("u10", 8.0), ("v10", 3.0))}, coords=axis).to_netcdf(folder / "wind.nc")
    return {"modules": {"windage": {"stream": "atmos", "wind_factor": 0.02, "depth": 10.0}},
            "data": {"aux_streams": {"atmos": {
                "reader": "cf_latlon", "path": str(folder / "wind.nc"), "time_averaging": "instant",
                "variables": {"u10": "u10", "v10": "v10"}}}}}


# ---------------------------------------------------------------------------
# the wall
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("integrator", ["rk2", "euler", "rk4"])
def test_no_lift_at_a_shelf_break(tmp_path, integrator):
    """Water that sinks 0.1 mm/s everywhere, 0.18 m a step, flows from 100 over 60 to 20 m, with
    currents on the nodes, on the elements and linear in depth: every particle sinks 0.18 m a
    step until it is on the bed of its element, and none is ever higher than before.

    Old source: lifted by up to 40 m onto the next step.  Mutant: the rule not handed to the step
    function."""
    rows = [[lon, lat, z] for lon, wall_z in ((0.49, (30.0, 59.9, 70.0, 99.9)), (0.97, (10.0, 19.0, 30.0, 59.9)))
            for lat, z in zip((60.13, 60.17, 60.13, 60.17), wall_z)]
    for layout, linear in (("node", False), ("element", False), ("node", True), ("element", True)):
        folder = tmp_path / f"{layout}{linear}"
        t = run_case(folder, STAIR, rows, u=0.1, v=0.03, w=-1e-4, layout=layout, linear=linear, n_steps=40,
                     numerics={"integrator": integrator})
        _above(t, STAIR)
        assert (t.status == S.ALIVE).all()
        z = np.c_[np.array(rows)[:, 2], t.z]
        bed = bed_at(STAIR, t.lon)
        sunk = np.minimum(z[:, :-1] + 0.18, np.nextafter(bed, 0.0))
        np.testing.assert_allclose(z[:, 1:], sunk, rtol=0, atol=1e-9, err_msg=folder.name)
        # those above the next step have passed it, the others stand before it
        np.testing.assert_array_equal(t.lon[:, -1] > np.repeat([0.5, 1.0], 4) + 1e-9, [1, 0, 0, 0] * 2)


@pytest.mark.parametrize("integrator", ["rk2", "rk4"])
@pytest.mark.parametrize("layout", ["node", "element"])
def test_water_flows_on_along_the_slope(tmp_path, integrator, layout):
    """100 m of water beside 20 m from 1 E on, 0.1 m/s at 45 degrees to the wall between them: from 1 m
    to 1 km before it, at 50 m, the way along the wall in 5 days is that of the water at the
    particle (the recorded current), within 5 %.  The middle stages of a step read the rock behind
    the wall: half the share of a cell by which the step would lead over it is lost, 1.6 % here.

    Mutant: a particle at the wall held at the start of its step."""
    speed = 0.1 / np.sqrt(2.0)
    c = np.cos(np.radians(60.05))
    seeds = [[1.0 - d / (M * c), 60.05, 50.0] for d in (1.0, 10.0, 100.0, 1000.0)]
    t = run_case(tmp_path, [100.0, 100.0, 20.0, 20.0], seeds, u=speed, v=speed, layout=layout, n_steps=240,
                 numerics={"integrator": integrator})
    assert (t.lon <= 1.0 + 1e-9).all() and (t.lon[:, -1] > 0.9977).all() and (t.z == 50.0).all()
    way = (t.lat[:, -1] - 60.05) * M
    water = t.vel_v.sum(axis=1) * 1800.0
    np.testing.assert_allclose(way / water, 1.0, atol=0.05)
    if layout == "node":                # the water in front of the wall has its full speed
        np.testing.assert_allclose(way / (speed * 240 * 1800.0), 1.0, atol=0.05)


def test_backward(tmp_path):
    """A run backward in the reversed currents gives the numbers of the run forward, also at the wall
    and on the bed.

    Mutant: the rule with the sign of time (left out where ``time_dir`` is -1)."""
    rows = [[0.49, 60.13, 70.0], [0.49, 60.17, 99.9], [0.97, 60.13, 30.0], [0.97, 60.17, 59.9]]
    ran = [run_case(tmp_path / str(way), STAIR, rows, u=0.1 * way, v=0.03 * way, w=-1e-4 * way, n_steps=30,
                    mode={"time_dir": float(way)}, time={"start_time_idx": 3}) for way in (1, -1)]
    for name in ("lon", "lat", "z", "status"):
        np.testing.assert_array_equal(getattr(ran[1], name), getattr(ran[0], name), err_msg=name)
    assert (ran[1].lon[:2, -1] <= 0.5).all() and (ran[1].lat[:, -1] > 60.135).all()
    _above(ran[1], STAIR)


@pytest.mark.parametrize("integrator", ["euler", "rk2"])
def test_walk_and_local_agree(tmp_path, monkeypatch, integrator):
    """Particles at the walls and on the bed, with random kicks in three directions, currents on the
    elements: both searches of the element give the same bits.

    Mutant: the element of the state in place of the one that the step function handed over (the
    compiled step of ``euler`` leaves the element of the start there)."""
    monkeypatch.setattr(integrators, "columns_pay", lambda *_: False)       # compiled also for few particles
    x = np.linspace(0.45, 1.05, 60)
    rows = np.c_[x, np.linspace(60.1, 60.2, 60), 0.97 * bed_at(STAIR, x)]
    mix = {"enabled": True, "scheme": "uniform", "seed": 7, "kh_zonal": 200.0, "kh_meridional": 100.0,
           "az_enabled": True, "az_const": 1e-3}
    shelf = write_case(tmp_path, STAIR, v=0.03, w=-1e-4, layout="element")
    a, b = (run_case(tmp_path / search, STAIR, rows, shelf=shelf, layout="element", n_steps=30, numerics={
        "integrator": integrator, "w_interp": "nearest", "elem_search": search, "diffusion": mix})
        for search in ("walk", "local"))
    for name in ("lon", "lat", "z", "status"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)
    assert "met a step of the bed" in a.out and _bed_line(a.out) == _bed_line(b.out)
    _above(a, STAIR)


def test_no_kick_leads_into_the_ground(tmp_path):
    """Kicks of ``hastings1970`` with wind, which the loop makes after the line of the flow has been
    looked at: no record lies below the bed of its element.

    Mutant: those kicks without the rule of the bed."""
    mix = {"enabled": True, "scheme": "hastings1970", "seed": 7, "kh_zonal": 500.0, "kh_meridional": 500.0,
           "az_enabled": True, "az_const": 1e-2}
    x = np.repeat(np.linspace(0.42, 1.08, 40), 5)
    rows = np.c_[x, np.linspace(60.1, 60.3, 200), np.tile([0.3, 0.6, 0.8, 0.9, 0.99], 40) * bed_at(STAIR, x)]
    t = run_case(tmp_path / "r", STAIR, rows, shelf=write_case(tmp_path, STAIR), n_steps=20,
                 numerics={"diffusion": mix}, **_wind(tmp_path))
    _above(t, STAIR)
    assert (t.status == S.ALIVE).sum() > 3000 and np.ptp(t.z, axis=1).min() > 1.0


def test_a_particle_moved_by_another_rule_is_searched_for():
    """The rules of the coast put particles back: their elements are emptied, those of the others stay.

    Mutant: nothing emptied."""
    from kelp.core.particles import make_state
    from tests._bed_case import stair
    case = stair([100.0, 20.0], layout="node")
    rule = bed_module.bed_rule_of(case.mesh, SimpleNamespace(Fdrift3D=True), 3)
    rule.end_elem[:] = 3, 4, 5
    before = make_state(np.array([0.01, 0.02, 0.03]), np.full(3, 0.05), np.full(3, 10.0))
    rule.moved(before, before)
    np.testing.assert_array_equal(rule.end_elem, [3, 4, 5])
    rule.moved(before, before.replace(lon=np.array([0.01, 0.05, 0.03]), lat=np.array([0.05, 0.05, 0.06])))
    np.testing.assert_array_equal(rule.end_elem, [3, -1, -1])


def test_floating_particles_pass_over_the_steps(tmp_path):
    """Water that sinks 36 m in a step below particles at the surface, over 20 m: what floats goes on
    with the current, as if there were no bed.

    Mutant: the floating particles not named to the rule (they are held before the step at 1 E)."""
    rise = {"buoyancy": {"w_sink": {"source": "constant", "value": -5e-2}, "surface_outcome": "to_surfaced",
                         "bed_outcome": "clamp_alive"}}
    t = run_case(tmp_path, STAIR, [[0.99, 60.13, 0.0]], w=-2e-2, n_steps=12, modules=rise)
    assert (t.status == S.SURFACED).all() and (t.z == 0.0).all()
    np.testing.assert_allclose(np.diff(t.lon[0]) * M * np.cos(np.radians(60.13)), 180.0, rtol=1e-3)
    assert t.lon[0, -1] > 1.02 and _bed_line(t.out) is None


# ---------------------------------------------------------------------------
# far from the bed
# ---------------------------------------------------------------------------

def _same_files(a, b):
    with xr.open_dataset(a, decode_times=False) as x, xr.open_dataset(b, decode_times=False) as y:
        assert set(x.variables) == set(y.variables)
        for name in x.variables:
            assert x[name].values.tobytes() == y[name].values.tobytes(), name
        return {str(k): x[k].values for k in x.variables}


@pytest.mark.parametrize("push", [False, True], ids=["currents", "wind"])
def test_far_from_the_bed_the_same_bytes(tmp_path, monkeypatch, push):
    """Over a flat bed at 400 m, from 150 to 250 m, with all three kicks and stranding, with a wind too
    (velocity terms, 0 at these depths): the output of a run is that of a loop without the rule.  A headland one
    cell wide stands in the water, and some kicks lead over it.

    Mutant: the horizontal kick made outside the step function, after the line of the flow has been
    looked at (other particles end at the headland)."""
    grid = shelf_case.grid_geometry

    def with_headland(*args):
        lon, lat, tri = grid(*args)
        x, y = lon[tri - 1].mean(axis=1), lat[tri - 1].mean(axis=1)
        return lon, lat, tri[~((x > 1.0) & (x < 1.1) & (y < 60.3))]
    monkeypatch.setattr(shelf_case, "grid_geometry", with_headland)
    shelf = write_case(tmp_path, [400.0], u=0.5, v=0.1)
    more = _wind(tmp_path) if push else {}
    rng = np.random.default_rng(3)
    n = 3000
    rows = np.c_[rng.uniform(0.85, 0.999, n), rng.uniform(60.2, 60.35, n), rng.uniform(150.0, 250.0, n)]
    mix = {"enabled": True, "scheme": "uniform", "seed": 7, "kh_zonal": 1500.0, "kh_meridional": 1500.0,
           "az_enabled": True, "az_const": 1e-3}
    beaching = {"enabled": True, "criteria": ["on_failure"]}
    for name in ("with", "without"):
        if name == "without":
            monkeypatch.setattr(bed_module, "bed_rule_of", lambda *_: None)
        t = run_case(tmp_path / name, [400.0], rows, shelf=shelf, dt=3600.0, n_steps=2,
                     numerics={"diffusion": mix, "beaching": beaching}, **more)
        assert _bed_line(t.out) is None
    got = _same_files(tmp_path / "with" / "tracks.nc", tmp_path / "without" / "tracks.nc")
    stranded = got["status"][:, -1] == S.BEACHED
    assert 20 < stranded.sum() < n / 2 and np.nanmax(got["lon"]) > 1.1


# ---------------------------------------------------------------------------
# other meshes
# ---------------------------------------------------------------------------

def test_ascii_mesh_without_elem_bed(tmp_path):
    """The mesh of the first test as ASCII files, which name no bed of an element: that of its shallowest
    node is taken, here the same steps.

    Old source: lifted from 70 to 60 m at 0.55 E, where the nearest node changes.  Mutant: the bed of the
    deepest node of the element (no wall before 0.6 E)."""
    from kelp.readers import get_reader
    shelf = write_case(tmp_path, STAIR)
    with xr.open_dataset(shelf.mesh) as ds:
        lon, lat, tri, depth = (ds[k].values for k in ("lon", "lat", "elements", "zbar_n_bottom"))
    folder = tmp_path / "ascii"
    folder.mkdir()
    (folder / "nod2d.out").write_text(f"{lon.size}\n" + "".join(
        f"{i + 1} {x:.17g} {y:.17g} 0\n" for i, (x, y) in enumerate(zip(lon, lat))))
    (folder / "elem2d.out").write_text(f"{tri.shape[1]}\n" + "".join(f"{a} {b} {c}\n" for a, b, c in tri.T))
    (folder / "aux3d.out").write_text("".join(f"{z:g}\n" for z in LEVELS))
    (folder / "depth.out").write_text("".join(f"{abs(z):g}\n" for z in depth))
    assert "elem_bed" not in get_reader("fesom2").load_mesh(SimpleNamespace(meshpath=str(folder))).metadata
    t = run_case(tmp_path / "r", STAIR, [[0.49, 60.13, 70.0], [0.49, 60.13, 50.0]],
                 shelf=shelf._replace(mesh=folder), n_steps=30)
    assert (t.z == [[70.0], [50.0]]).all()
    assert (t.lon[0] <= 0.5).all() and t.lon[1, -1] > 0.55


def test_fesom14_mesh(tmp_path):
    """Columns of 50 m and a row of 10 m at 44 N: the bed of an element is the shallowest last level of
    its nodes, 10 m from 43 N on.  A particle at 40 m that flows north-east goes on eastward along 43 N;
    one at 8 m passes.

    Old source: it goes on to 43.5 N, where the nearest node changes, and is lifted to 10 m."""
    fesom14 = pytest.importorskip("tests.test_fesom14_tracking")
    data = fesom14._data(tmp_path / "data", {
        "uo": lambda t, z, x, y: 0.1 + 0.0 * (t + z + x), "vo": lambda t, z, x, y: 0.2 + 0.0 * (t + z + x),
        "wo": fesom14._zero}, n_time=8)
    cfg = fesom14._cfg(tmp_path, data=data, seeds=[(11.6, 42.8, 40.0), (11.6, 42.8, 8.0)], n_steps=7)
    out = fesom14._run(cfg)
    with xr.open_dataset(cfg.data.output_path, decode_times=False) as ds:
        lon, lat, z = (ds[k].values for k in ("lon", "lat", "z"))
    np.testing.assert_array_equal(z, [[40.0] * 7, [8.0] * 7])
    assert (lat[0] <= 43.0).all() and lat[1, -1] > 43.5
    assert (np.diff(lon[0]) > 0.05).all()
    assert _bed_line(out).startswith("    bed: 1 particles met a step of the bed (")


def _unit(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def test_healpix(tmp_path):
    """Pixels of 70 m, and of 30 m from 45 E on: water at 50 m that flows eastward comes to pixels where
    it would lie in the ground, and keeps its depth; at 20 m it passes.

    Old source: lifted to 30 m."""
    pytest.importorskip("healpy")
    from tests.test_healpix_3d import _store_3d
    from tests.test_healpix_reader import LEVELS_M, _pix_lonlat, _wet
    x, y = _pix_lonlat(32, "nest")
    store = _store_3d(tmp_path, nside=32, u_value=2.0, w_value=0.0,
                      n_finite_levels=np.where(_wet(y), np.where((x > 45.0) & (x < 180.0), 2, 3), 0))
    rows = [[44.0, la, z] for z in (50.0, 20.0) for la in np.linspace(5.0, 9.0, 12)]
    (tmp_path / "seeds.dat").write_text("".join(f"{a} {b} {c}\n" for a, b, c in rows))
    doc = {"mode": {"Fdrift2D": False, "Fdrift3D": True},
           "numerics": {"dt": 7200.0, "integrator": "rk2", "temporal_interp": True, "uv_interp": "barycentric"},
           "mesh": {"type": "healpix", "meshpath": str(store), "levels": list(LEVELS_M)},
           "data": {"ncinput": str(store), "inicloud": "seeds.dat", "output_path": "tracks.nc",
                    "time_averaging": "instant"},
           "time": {"start_time_idx": 0, "n_steps": 24}}
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(doc))
    ran = shelf_case.kelp("run", tmp_path / "run.yaml")
    assert ran.code == 0, ran.err
    with xr.open_dataset(tmp_path / "tracks.nc", decode_times=False) as ds:
        lon, lat, z = ds.lon.values, ds.lat.values, ds.z.values
    np.testing.assert_allclose(z, np.repeat(np.array(rows)[:, 2:], 24, axis=1), rtol=0, atol=1e-9)
    near = np.abs(x - 45.0) < 10.0              # the cell of a particle is the nearest centre
    pixel = np.flatnonzero(near)[(_unit(lon, lat) @ _unit(x[near], y[near]).T).argmax(axis=-1)]
    assert (z <= np.where(x[pixel] > 45.0, 30.0, 70.0)).all() and (lon[12:, -1] > 46.5).all()
    assert _bed_line(ran.out).startswith("    bed: 12 particles met a step of the bed (")


def test_two_d_and_sigma_have_no_rule(tmp_path, monkeypatch):
    """Nothing of it is made in a 2-D run, on sigma layers and with velocities on the cell sides.

    Mutant: the rule made in every run."""
    from tests import _kh_cases as kc

    def none(*_args):
        raise AssertionError("a rule of the bed was made")
    monkeypatch.setattr(bed_module, "BedRule", none)
    shelf = write_case(tmp_path, STAIR)
    ran = shelf_case.kelp("run", shelf_case.config(shelf, tmp_path / "flat", [[0.3, 60.1, 0.0]], n_steps=2,
                                                   three_d=False, mode={"level": 0}))
    assert ran.code == 0, ran.err
    for reader in ("fesomc", "nemo"):
        path, _place, _depths = kc.write(tmp_path / reader, reader)
        ran = shelf_case.kelp("run", path)
        assert ran.code == 0, ran.err
    with pytest.raises(AssertionError, match="a rule of the bed was made"):
        shelf_case.kelp("run", case_config(tmp_path / "deep", shelf, [[0.3, 60.1, 0.0]]))


# ---------------------------------------------------------------------------
# cut runs, the end line
# ---------------------------------------------------------------------------

MIX = {"enabled": True, "scheme": "uniform", "seed": 7, "kh_zonal": 20.0, "kh_meridional": 20.0}


def _cut_case(folder, diffusion=MIX):
    """Two rows of particles that sink onto the bed on both sides of the steps and flow against them."""
    shelf = write_case(folder, STAIR, v=0.03, w=-2e-4)
    x = np.r_[np.linspace(0.48, 0.52, 8), np.linspace(0.98, 1.02, 8)]
    z = bed_at(STAIR, x) - 0.3
    rows = [[a, 60.13 + 0.02 * k, b] for k in range(2) for a, b in zip(x, z)]
    return shelf, rows


@pytest.mark.chain
def test_resumed_and_sharded_runs_give_the_same_bits(tmp_path, monkeypatch):
    """Cut after steps 0, 3 and 7, and in two shards cut elsewhere, with particles on the bed and at the walls
    at every cut: trajectories and restart files of the whole run.

    Mutant: the depths of a restart file read in single precision."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "utils"))
    import concat_trajectories
    shelf, rows = _cut_case(tmp_path / "files")
    kw = dict(n_steps=12, numerics={"diffusion": MIX}, data={"output_path": "out.zarr"})

    def config(name, part, **more):
        return case_config(tmp_path / name, shelf, part, **{**kw, **more})
    whole = config("run", rows)
    rh.uncut(whole)
    rh.move_outputs(tmp_path / "run", tmp_path / "whole")
    with xr.open_zarr(tmp_path / "whole" / "out.zarr", decode_times=False) as ds:
        lon, z = ds.lon.values, ds.z.values
    on_bed = z == np.nextafter(bed_at(STAIR, lon), 0.0)
    at_wall = np.isin(lon, (0.5, 1.0)) | (z > bed_at(STAIR, lon + 0.0033))
    for cut in (0, 3, 7):
        assert at_wall[:, cut].any() and (cut == 0 or on_bed[:, cut].any()), cut
    assert rh.jobs(whole, (0, 3, 7)) == [75, 75, 75, 0]
    rh.assert_runs_equal(tmp_path / "run", tmp_path / "whole", label="cut")

    half = len(rows) // 2
    for k, (part, cuts) in enumerate(((rows[:half], (2, 5)), (rows[half:], (4,)))):
        cfg = config(f"shard{k}", part)
        if k:
            with open(cfg.parent / "seeds.dat") as f:
                body = f.read()
            (cfg.parent / "seeds.dat").write_text(f"# kelp particle_offset {half}\n" + body)
        assert rh.jobs(cfg, cuts)[-1] == 0
    concat_trajectories.main([str(tmp_path / "merged.zarr"),
                              *(str(tmp_path / f"shard{k}" / "out.zarr") for k in range(2))])
    rh.assert_stores_bitwise(tmp_path / "merged.zarr", tmp_path / "whole" / "out.zarr",
                             skip_attrs=("kelp_run_record", "sharded_from"), label="shards")


def test_an_old_restart_below_the_bed(tmp_path):
    """A restart file with particles 5 m below the bed of their element, as an older version left them
    beside a deeper node: they are put on it in the first step and rise no farther; those on the
    shallow side stay there, those on the deep side wait before the step.

    Mutant: a particle below its bed taken for one at a wall (it stays in the ground)."""
    import netCDF4
    shelf = write_case(tmp_path / "files", STAIR, v=0.03)
    rows = [[0.501, 60.13, 59.0], [0.49, 60.13, 99.0]]
    cfg = case_config(tmp_path / "r", shelf, rows, n_steps=12, data={"output_path": "out.nc"})
    import kelp.resume
    from kelp.cli.main import main
    old = kelp.resume.WallBudget.should_stop
    kelp.resume.WallBudget.should_stop = lambda self, g: int(g) == 1
    try:
        assert main(["run", str(cfg), "--resume", "--max-wall", "600m"]) == 75
    finally:
        kelp.resume.WallBudget.should_stop = old
    with netCDF4.Dataset(tmp_path / "r" / "out_restart.nc", "a") as f:
        f["restart_z"][:] = f["restart_z"][:] + 6.0
    assert rh.jobs(cfg, ()) == [0]
    with xr.open_dataset(tmp_path / "r" / "out.nc", decode_times=False) as ds:
        lon, z = ds.lon.values, ds.z.values
    np.testing.assert_array_equal(z[:, 2:], np.nextafter([[60.0], [100.0]], 0.0) * np.ones((2, 10)))
    assert (lon[1] <= 0.5).all() and lon[0, -1] > 0.52


def test_the_end_line(tmp_path):
    """The particles and their steps along the wall, back to the start and onto the bed; ``in this
    call`` in a run that goes on; no line where the bed stopped nothing.

    Mutants: the steps counted once per particle; the held ones left out of the first number."""
    from kelp.tracking import _bed_end_line
    assert _bed_end_line(310, 30, 60, 120, 45, part=False) == (
        "    bed: 120 particles met a step of the bed (340 steps, 30 of them held back), 45 came onto the bed "
        "(60 steps)")
    assert _bed_end_line(0, 0, 3, 0, 2, part=True) == "    bed: 2 particles came onto the bed (3 steps) in this call"
    # the first goes along the wall, the second meets nothing
    shelf = write_case(tmp_path, [100.0, 60.0], v=0.05)
    t = run_case(tmp_path, [100.0, 60.0], [[0.999, 60.13, 80.0], [0.3, 60.13, 80.0]], shelf=shelf, n_steps=10)
    along = int((np.r_[0.999, t.lon[0]][:-1] == t.lon[0]).sum())
    assert along > 5
    assert _bed_line(t.out) == f"    bed: 1 particles met a step of the bed ({along} steps, 0 of them held back)"
