"""A field of the vertical diffusivity (``numerics.diffusion.var_az``) on FESOM-C sigma meshes.

On the axis ``s = 1 - sigma`` (0 at the surface, 1 at the bed) the layers of a sigma mesh are at
rest, and the depth of a particle is ``z = s H`` with ``H`` the height of the water over it.  The
kick is made on that axis with the stretch ``H`` and must behave in metres as the diffusion equation
says: an even column stays even while the surface and the bed under the particles move, a cloud
spreads by ``sqrt(2 A_z t)`` metres, and the kick is the same with and without physics modules.

All files are synthetic: the grid of eight triangles of ``tests/test_fesomc_w_contract.py`` (nodes at
4 .. 6 deg E, 1 deg S .. 1 deg N) with ``Kv`` on the nodes and the interfaces.

Each test names in its docstring the change of the source (mutant) that turns it red."""
from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace

import numba
import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.cli.main import main as kelp
from kelp.core.config import NumericsConfig, load_config
from kelp.core.particles import make_state
from kelp.engine import column
from kelp.engine import preflight as pre
from kelp.numerics.diffusion import DiffusionStepArgs
from kelp.numerics.integrators import euler_step
from kelp.readers import get_reader
from kelp.tracking import find_nearest_nodes, run_tracking
from tests import _column_runs as cr
from tests._gen_golden_stores import _yaml3d
from tests.test_fesomc_w_contract import SIG_S, _grid, _mode, _write

HOUR = 3600.0
LON, LAT = _grid()[:2]
S = 1.0 - SIG_S                         # the interfaces on the axis at rest, fine at the top
#: m2/s at the interfaces: mixed at the surface and over the bed, a quiet layer between them
PROFILE = np.array([2e-2, 5e-2, 3e-2, 1e-2, 2e-3, 1e-4, 1e-4, 3e-3, 2e-2, 4e-2, 1e-2])
FIELD = {"enabled": True, "az_enabled": True, "var_az": "Kv", "seed": 3}


@pytest.fixture(scope="module", autouse=True)
def _drivers(tmp_path_factory):
    """One folder of generated drivers for the module."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        yield


def _file(path, *, depth=20.0, eta=(0.0, 0.0), kv=PROFILE, dt=HOUR, u=0.0, v=0.0,
          dims=("time", "node", "sigma")):
    """A FESOM-C file: ``eta`` one value (or one per node) for each record, ``kv`` broadcast to
    ``(time, node, sigma)`` and written along ``dims``, ``u`` and ``v`` the same everywhere, no flow
    through the sigma interfaces."""
    path = Path(path)
    T, N, K = len(eta), LON.size, S.size
    eta = np.array([np.broadcast_to(e, N) for e in eta], float)
    flow = np.ones((T, 8, K - 1))
    _write(path, np.arange(T) * dt, eta, np.zeros((T, K, N)), sig=SIG_S, depth=depth,
           u_elem=u * flow, v_elem=v * flow)
    ds = xr.load_dataset(path, decode_times=False)
    ds["Kv"] = ("time", "node", "sigma"), np.broadcast_to(kv, (T, N, K)).copy(), {"units": "m2 s-1"}
    ds["Kv"] = ds["Kv"].transpose(*dims)
    path.unlink()
    ds.to_netcdf(path)
    return path


def _config(folder, data, seeds, *, dt=600.0, steps=6, modules=None, diffusion=FIELD, start=0,
            mode=None, **numerics):
    return _yaml3d(Path(folder), mesh={"type": "fesomc", "meshpath": str(data)}, data=data,
                   seeds=seeds, mode=mode or {}, modules=modules, output="out.nc",
                   numerics={"dt": dt, "integrator": "rk2", "w_interp": "leastsq",
                             "uv_interp": "leastsq", "temporal_interp": True, "z0b_min": 0.01,
                             "diffusion": diffusion, **numerics},
                   time_={"start_time_idx": start, "n_steps": steps})


def _run(cfg):
    """The records ``(particle, record)`` of a run and its attributes."""
    config = load_config(str(cfg))
    run_tracking(config)
    out = cr.traj_arrays(config.data.output_path)
    with xr.open_dataset(config.data.output_path, decode_times=False) as ds:
        out["attrs"] = dict(ds.attrs)
    return out


def _still(w=0.0):
    """A module that takes the kick into the vertical column step."""
    return {"buoyancy": {"w_sink": {"source": "constant", "value": w},
                         "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}}


#: grains that settle, rest and are lifted off the bed again
_LIFTING = {"buoyancy": {"w_sink": {"source": "constant", "value": 5e-3},
                         "surface_outcome": "clamp_alive", "bed_outcome": "to_settled",
                         "resuspend": {"critical_stress": 0.05, "rate": 1e-3, "height": 1.0,
                                       "roughness": 4e-4}}}


def _memory(path):
    """The mesh of a file and the velocities of its first record, with the field."""
    reader = get_reader("fesomc")
    mesh = reader.load_mesh(SimpleNamespace(meshpath=str(path)))
    with reader.open_dataset(str(path)) as ds:
        vel = reader.read_velocities(ds, 0, mesh, _mode(), diffusion=SimpleNamespace(**FIELD))
    return mesh, vel


def _args(step=0, n_sub=1):
    return DiffusionStepArgs("uniform", 0.0, 0.0, 5, 0, step, az_enabled=True, az_n_sub=n_sub,
                             az_requires_field=True)


def _uneven(s):
    """Chi-square of the counts in ten equal parts of the column."""
    count = np.histogram(s, np.linspace(0.0, 1.0, 11))[0]
    assert count.sum() == s.size
    return ((count - s.size / 10) ** 2).sum() / (s.size / 10)


# ---------------------------------------------------------------------------
# the kick
# ---------------------------------------------------------------------------

def _bed(lon, lat):
    return 14.0 + 4.0 * (lon - 5.0) + 3.0 * lat


@pytest.mark.parametrize("time_dir", [1.0, -1.0])
def test_an_even_column_stays_even_over_a_slope_in_a_tide(tmp_path, time_dir):
    """Particles that fill their columns evenly do so for five hours of a tide of +-5 m while the
    current carries them over a bed that falls and rises by several metres; the diffusivity
    changes by a factor of 500 over the depth and by one of three between the nodes.  The bed
    and the surface are planes, which the interpolation of the height reproduces.  The
    statistic has 9 degrees of freedom: 27.9 is passed by one even cloud in a thousand.
    Mutants: the kick on ``s`` with the height of the start of the step; the levels ``sigma``
    from the bed up; the plain interfaces with a stretch of 1."""
    tide = [0.0, 4.0, 5.0, 1.0, -5.0, -3.0]
    slope = 0.5 * (LON - 5.0)
    kv = PROFILE * (1.0 + 2.0 * (np.arange(9) % 3) / 2.0)[None, :, None]
    data = _file(tmp_path / "tide.nc", depth=_bed(LON, LAT), eta=[e + slope for e in tide], kv=kv,
                 u=0.9, v=-0.5)
    P, rng = 12_000, np.random.default_rng(2)
    lon, lat = rng.uniform(4.7, 5.1, P), rng.uniform(-0.1, 0.3, P)
    if time_dir < 0:
        lon, lat, tide = lon + 0.12, lat - 0.06, tide[::-1]
    h = _bed(lon, lat) + 0.5 * (lon - 5.0) + tide[0] - 0.01
    out = _run(_config(tmp_path, data, np.column_stack([lon, lat, rng.uniform(0, 1, P) * h]),
                       steps=30, start=0 if time_dir > 0 else 5, mode={"time_dir": time_dir},
                       uv_interp="barycentric"))
    assert (out["status"] == 1).all()
    for rec in (5, 11, 17, 23, 29):
        x, y = out["lon"][:, rec], out["lat"][:, rec]
        H = _bed(x, y) + 0.5 * (x - 5.0) + tide[(rec + 1) // 6] - 0.01
        s = out["z"][:, rec] / H
        assert s.min() >= 0.0 and s.max() < 1.0 + 1e-6
        assert _uneven(np.minimum(s, 1.0)) < 27.9, rec


def test_the_bits_of_a_run_on_z_levels(tmp_path):
    """Over a flat bed at rest the run gives the depths of one on z-levels at the depths of the
    sigma interfaces: 32 m, a power of two, so that the division by the height loses nothing.
    The bed of the z-levels is the last number above 32 m, so a kick back from it differs in the
    last digits.  Three sub-steps in each of eight steps.
    Mutants: ``h`` not divided by the square of the height; another draw; the first level only."""
    from tests import _column_mesh as cm
    data = _file(tmp_path / "sigma.nc", depth=32.0)
    z = np.linspace(0.0, 32.0, 400)
    sigma = _run(_config(tmp_path / "s", data, [(5.05, 0.05, d) for d in z], dt=900.0, steps=4,
                         w_interp="nearest", z0b_min=0.0))
    mesh, zdata = cm.column_files(tmp_path / "files", 32.0 * S, av=PROFILE)
    level = cr.traj_arrays(cr.run(cr.config(
        tmp_path / "z", mesh, zdata, seeds=[(cm.SEED_LON, cm.SEED_LAT, d) for d in z], n_steps=4,
        numerics={"dt": 900.0, "output_freq": 1}, diffusion={**FIELD, "var_az": "Av"}))["traj"])
    assert sigma["attrs"]["diffusion_az_n_sub"] == 3
    np.testing.assert_allclose(sigma["z"], level["z"], rtol=0, atol=1e-12)
    assert np.median(np.abs(sigma["z"][:, -1] - z)) > 1.0


def _in_the_step(state, vel, mesh, dt, args, eta_end):
    return euler_step(state, vel, mesh, dt, 1.0, diffusion=args, w_interp="leastsq", z0b_min=0.01,
                      sigma_eta_start=vel.eta, sigma_eta_end=eta_end)


def _in_the_column(folder, state, vel, mesh, dt, args, eta_end):
    """The same kick in the column step, after a step without one."""
    moved = _in_the_step(state, vel, mesh, dt, args._replace(az_enabled=False), eta_end)
    plan = SimpleNamespace(column=pre._render((), "vertical_velocity", "column", stretch=True),
                           n_sub=args.az_n_sub, kick_stretch=True, dz_min_stretch=None, tops=False)
    numerics = NumericsConfig(dt=dt, integrator="euler", w_interp="leastsq", z0b_min=0.01)
    step = column.ColumnStep(plan, mesh, numerics, folder, constants=np.zeros(0),
                             outcomes=((0, 0, False), (0, 0, False)))
    return step.step(state, moved, vel=vel, vel_next=None, dt_to_next=None, recon=None, step_len=dt,
                     sigma_eta_start=vel.eta, sigma_eta_end=eta_end, diff_args=args, t_n=0.0,
                     g=args.step_i, time_dir=1.0, real_id=0, particle_offset=0)[0]


def test_a_cloud_spreads_in_metres(tmp_path):
    """A cloud from the middle of the water in a field that grows by ``b`` = 1e-4 m/s with depth,
    of ``A`` at its start: after the time ``t`` its mean has moved by ``b t`` and its variance is
    ``2 A t + (b t)^2`` (the moments of the diffusion equation while no particle meets an end),
    in metres, in 30 m of water and in 60 m, for forty kicks in the step and in the column step.
    Mutants: ``h`` divided by the height, or not at all; the result not multiplied by it."""
    b, h, n, P = 1e-4, 30.0, 40, 40_000
    t = h * n
    for H in (30.0, 60.0):
        mesh, vel = _memory(_file(tmp_path / f"{H:g}.nc", depth=H, kv=1e-3 + b * H * S))
        x = np.full(P, 5.05)
        seed = make_state(x, np.full(P, 0.05), np.full(P, 0.5 * H))
        A = 1e-3 + 0.5 * b * H
        for kicked in (_in_the_step(seed, vel, mesh, t, _args(n_sub=n), vel.eta),
                       _in_the_column(tmp_path, seed, vel, mesh, t, _args(n_sub=n), vel.eta)):
            way = kicked.z - 0.5 * H
            var = 2 * A * t + (b * t) ** 2
            assert abs(way.mean() - b * t) < 5 * np.sqrt(var / P)
            assert abs(way.var() / var - 1.0) < 5 * np.sqrt(2 / P)
            assert 0.0 < kicked.z.min() and kicked.z.max() < H - 0.01


def test_the_column_of_the_end_of_the_step(tmp_path):
    """The kick keeps every particle in the water of the end of the step, also where the surface has
    fallen from 20 m of water to 0.5 m (``Dmin``), and it is made in that column: with 15 m left it
    spreads a cloud by ``sqrt(2 A h)`` metres.  One kick and three, in the step and in the
    column step to the same bits.
    Mutants: the height of the start; the bed and the stretch of different heights."""
    P, rng = 20_000, np.random.default_rng(1)
    mesh, vel = _memory(_file(tmp_path / "fall.nc", kv=0.01))
    even = make_state(np.full(P, 5.05), np.full(P, 0.05), rng.uniform(0, 19.9, P))
    middle = even.replace(z=np.full(P, 10.0))
    for n_sub in (1, 3):
        for state, eta in ((even, -19.8), (middle, -5.0)):
            args, end = _args(n_sub=n_sub), np.full(9, eta)
            a = _in_the_step(state, vel, mesh, 60.0, args, end)
            b = _in_the_column(tmp_path, state, vel, mesh, 60.0, args, end)
            np.testing.assert_array_equal(a.z, b.z)
            if state is even:
                assert a.z.min() >= 0.0 and a.z.max() <= 0.5 - 0.01 and np.unique(a.z).size > P / 2
            else:
                assert abs(a.z.mean() - 7.5) < 0.05
                assert abs(a.z.std() / np.sqrt(2 * 0.01 * 60.0) - 1.0) < 0.03


def test_the_column_of_the_nearest_node(tmp_path):
    """Each particle feels the diffusivity of its nearest node: water without mixing at the nodes
    of the west holds its particles still.
    Mutant: the field of node 0 for all."""
    west = LON < 4.5
    mesh, vel = _memory(_file(tmp_path / "west.nc", kv=np.where(west, 0.0, 0.01)[None, :, None]))
    lon = np.linspace(4.1, 5.9, 200)
    seed = make_state(lon, np.full(200, 0.05), np.full(200, 10.0))
    still = west[find_nearest_nodes(mesh, seed.lon, seed.lat)]
    assert 20 < still.sum() < 180
    z = _in_the_step(seed, vel, mesh, 600.0, _args(), vel.eta).z
    np.testing.assert_allclose(z[still], 10.0, rtol=1e-12)
    assert (z[~still] != 10.0).all() and z[~still].std() > 2.0


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------

def _tide_case(folder, P=300):
    """A run over a slope in a tide with a horizontal random walk, three kicks in each step."""
    eta = [e + 0.5 * (LON - 5.0) for e in (0.0, 3.0, -2.0)]
    data = _file(folder / "tide.nc", depth=_bed(LON, LAT), eta=eta, u=0.4, v=0.2)
    rng = np.random.default_rng(9)
    seeds = np.column_stack([rng.uniform(4.6, 5.2, P), rng.uniform(-0.3, 0.3, P),
                             rng.uniform(0, 10, P)])
    return data, seeds, {"dt": 900.0, "steps": 8,
                         "diffusion": {**FIELD, "kh_zonal": 20.0, "kh_meridional": 20.0}}


def test_with_and_without_a_module(tmp_path):
    """A module that adds nothing leaves every number of the run as it is: the kick of the column
    step is that of the step function, after a horizontal kick into another column too.
    Mutants: the plan of the run without the stretch; the column before the horizontal kick."""
    data, seeds, kw = _tide_case(tmp_path)
    alone = _run(_config(tmp_path / "alone", data, seeds, **kw))
    still = _run(_config(tmp_path / "still", data, seeds, modules=_still(), **kw))
    cr.assert_same(still, alone, "module", names=("lon", "lat", "z", "status"))
    assert alone["attrs"]["diffusion_az_n_sub"] == still["attrs"]["column_n_sub"] == 3
    assert alone["attrs"]["diffusion_var_az"] == "Kv"


@pytest.mark.parametrize("modules", [None, _still(1e-3), _LIFTING],
                         ids=["alone", "sinking", "lifting"])
def test_cut_run_shard_and_threads(tmp_path, modules):
    """A run cut after four steps, the second half of the particles on their own, and one thread in
    place of two give the numbers of the whole run.
    Mutant: the draws keyed by the place in the shard."""
    from kelp.resume import EXIT_BUDGET
    from tests import _resume_helpers as rh
    data, seeds, kw = _tide_case(tmp_path)

    def config(name, rows=seeds):
        return _config(tmp_path / name, data, rows, modules=modules, **kw)
    whole = cr.run(config("whole"))
    want, end = cr.traj_arrays(whole["traj"]), cr.restart_arrays(whole["restart"])
    if modules is _LIFTING:
        assert end["extra_buoyancy_n_lifts"].sum() > 50 and (want["status"] == 7).any()

    cut = config("cut")
    codes = [kelp(["run", str(cut), "--resume", "--stop-every", "4"]) for _ in range(2)]
    assert codes == [EXIT_BUDGET, 0]
    traj, _, restart = rh._discover_outputs(cut.parent)
    cr.assert_same(cr.traj_arrays(traj), want, "cut")
    cr.assert_same(cr.restart_arrays(restart), end, "cut")

    shard = config("shard", seeds[150:])
    doc = yaml.safe_load(shard.read_text())
    doc["data"]["particle_offset"] = 150
    shard.write_text(yaml.safe_dump(doc))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        part = cr.traj_arrays(cr.run(shard)["traj"])
    cr.assert_same(part, {k: v[150:] for k, v in want.items()}, "shard")

    before = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        cr.assert_same(cr.traj_arrays(cr.run(config("one"))["traj"]), want, "threads")
    finally:
        numba.set_num_threads(before)


def test_the_field_is_blended_in_time(tmp_path):
    """The diffusivity grows from 0 to 0.04 m2/s in the hour between two records.  Each step takes the
    one of its start, so the variance of a cloud is ``2 h`` times the sum of these.
    Mutant: the field of the record before."""
    kv = np.array([0.0, 0.04])[:, None, None]
    data = _file(tmp_path / "grow.nc", depth=200.0, kv=kv)
    P = 20_000
    out = _run(_config(tmp_path, data, np.tile([5.05, 0.05, 100.0], (P, 1)), dt=300.0, steps=12))
    want = 2 * 300.0 * (0.04 * np.arange(12) / 12).sum()
    assert abs(out["z"][:, -1].var() / want - 1.0) < 5 * np.sqrt(2 / P)


# ---------------------------------------------------------------------------
# the reader and the refusals
# ---------------------------------------------------------------------------

def test_the_field_as_the_reader_gives_it(tmp_path):
    """``(interfaces, nodes)`` from either order of the dimensions, cut with ``w``, a missing value
    without mixing; nothing is read where the kick is off.
    Mutants: the cut left out; the missing value passed on; the field read in every run."""
    N, K = LON.size, S.size
    values = 1e-3 * (1.0 + np.arange(N * K).reshape(N, K))
    values[3, 4] = np.nan
    reader = get_reader("fesomc")
    for dims in (("time", "node", "sigma"), ("time", "sigma", "node")):
        path = _file(tmp_path / f"{dims[1]}.nc", kv=values, dims=dims)
        mesh = reader.load_mesh(SimpleNamespace(meshpath=str(path)))
        with reader.open_dataset(str(path)) as ds:
            for keep in (None, 6):
                vel = reader.read_velocities(ds, 0, mesh, _mode(max_levels=keep),
                                             diffusion=SimpleNamespace(**FIELD))
                assert vel.az.shape == vel.w.shape == (keep or K, N)
                assert vel.az.flags.c_contiguous and vel.az.dtype == np.float64
                np.testing.assert_array_equal(vel.az, np.nan_to_num(values.T)[:keep])
            for off in (None, SimpleNamespace(**{**FIELD, "az_enabled": False, "var_az": "none"})):
                assert reader.read_velocities(ds, 0, mesh, _mode(), diffusion=off).az is None


def _refused(cfg, capsys):
    """The text of ``kelp info`` and of the run, which must be one; no output exists."""
    assert kelp(["info", str(cfg)]) == 1
    told = capsys.readouterr().err.strip().splitlines()[-1]
    with pytest.raises(ValueError) as err:
        run_tracking(load_config(str(cfg)))
    assert told == f"error: {err.value}" and not (cfg.parent / "out.nc").exists()
    return str(err.value)


@pytest.mark.parametrize("modules", [None, _still()], ids=["alone", "module"])
def test_refused_before_any_output(tmp_path, capsys, modules):
    """A field on the layers, one on the elements and one that is not there stop the run and ``kelp
    info`` with one text, also where ``mode.max_levels`` cuts the interfaces to the number of layers.
    Mutant: the check of the reader left out."""
    data = _file(tmp_path / "data.nc")
    ds = xr.load_dataset(data, decode_times=False)
    ds["mid"] = ds["Kv"].isel(sigma=slice(1, None)).rename(sigma="sigmam1")
    ds["deep"] = ds["Kv"].isel(sigma=slice(1, None)).rename(sigma="depth_index")
    ds["elem"] = ("time", "nele", "sigma"), np.zeros((2, 8, S.size))
    ds["flat"] = ds["Kv"].isel(sigma=0)
    data.unlink()
    ds.to_netcdf(data)
    valid = ("; valid: a variable on the nodes (9) and on the interfaces between the layers (11, "
             "dimension sigma), as the vertical velocity w")
    for name, where in (("mid", "is on the layers"), ("deep", "is on the layers"),
                        ("elem", "is on the elements"),
                        ("flat", "has the dimensions time: 2, node: 9")):
        for keep in (None, 10):
            cfg = _config(tmp_path / f"{name}{keep}", data, [(5.0, 0.0, 3.0)], modules=modules,
                          diffusion={**FIELD, "var_az": name}, mode={"max_levels": keep})
            assert _refused(cfg, capsys) == f"diffusion.var_az={name!r} {where}{valid}"
    cfg = _config(tmp_path / "none", data, [(5.0, 0.0, 3.0)], modules=modules,
                  diffusion={**FIELD, "var_az": "Av"})
    assert _refused(cfg, capsys).startswith("diffusion.var_az='Av' not found in the dataset")


def test_a_cut_ends_the_kick(tmp_path, capsys):
    """``mode.max_levels`` ends the field, and with it the kick, at the last interface it keeps, a
    fraction of the depth of the water; the run and ``kelp info`` say so.  Without the cut nobody is
    told anything.
    Mutant: the comparison of depths in metres, which never holds for sigma."""
    data = _file(tmp_path / "data.nc", kv=0.02)
    seeds = [(5.05, 0.05, z) for z in np.linspace(0.1, 19.0, 200)]
    for keep, deepest in ((None, 20.0), (8, 20.0 * S[7])):
        cfg = _config(tmp_path / str(keep), data, seeds, mode={"max_levels": keep})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            z = _run(cfg)["z"][:, -1]
            assert kelp(["info", str(cfg)]) == 0
        text = [str(w.message) for w in caught if "max_levels" in str(w.message)]
        assert len(text) == (0 if keep is None else 2)
        assert all("ends at 0.49 of the depth of the water" in t for t in text)
        assert 0.95 * deepest < z.max() <= deepest
    capsys.readouterr()
