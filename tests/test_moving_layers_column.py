"""Moving layers on C-grids: the vertical column step, the kicks and the beds.

A depth is metres below the moving surface.  A field ``A_z`` is given on the axis at rest and is
read there, at ``z / J``; a constant one, the sinking speeds and the gap above the bed are in
metres.  The bed and the thickness of the layers a module sees at the start of a step are those of
the start, everything that is put into the column at its end takes the ``J`` of the end.

Each test names in its docstring the change of the source (mutant) that turns it red."""
import contextlib
import dataclasses
import hashlib
import io
import warnings
from types import SimpleNamespace

import numba
import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.backends.numba import driver_gen
from kelp.cli.main import main as kelp
from kelp.core.config import NumericsConfig, load_config
from kelp.core.particles import FailureReason, ParticleStatus, make_state
from kelp.core.side_grid import MovingLayers
from kelp.engine import capabilities, column, registry
from kelp.engine import preflight as pre
from kelp.numerics.diffusion import DiffusionStepArgs
from kelp.numerics.side_velocity import BED_GAP, find_nearest_nodes, side_step_3d
from kelp.tracking import _rest_in_layer, run_tracking
from tests import _iceberg_case as ic
from tests import _side_iceberg_case as berg
from tests import _surface_drift_synth as sd
from tests import test_buoyancy_resuspend as lift
from tests import test_buoyancy_resuspend_waves as lift_waves
from tests._map_file import centres, write as write_map
from tests._module_post import PostOnly
from tests._moving_layers import D, DZ, K, NX, NY, _box, flow, nemo_files
from tests._stage2_modules import BedProbe
from tests.test_column_solar_inputs import TEXT_SHA256, _existing_drivers
from tests.test_moving_layers_core import _uneven
from tests.test_moving_layers_step import _cells, _still, _with
from tests.test_side_drift import T0
from tests.test_side_ice_runs import NAMES, _ice
from tests.test_side_modules import FIELDS, FIRST_STEPS, _sinking

HOUR, H0 = 3600.0, K * DZ
ALIVE, SURFACED, SETTLED = (int(ParticleStatus[n]) for n in ("ALIVE", "SURFACED", "SETTLED"))
GROUNDED, BOTTOM_HIT = int(FailureReason.GROUNDED), int(FailureReason.BOTTOM_HIT)


@pytest.fixture(scope="module", autouse=True)
def _drivers(tmp_path_factory):
    """One folder of generated drivers for the module."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        yield


@pytest.fixture
def plain_drivers(monkeypatch):
    """The generated drivers run as plain Python: to compile those of all modules takes a minute."""
    def as_python(*args, build=driver_gen.build, **kw):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(numba.config, "DISABLE_JIT", True)
            return build(*args, **kw)
    monkeypatch.setattr(driver_gen, "build", as_python)


# ---------------------------------------------------------------------------
# steps in memory
# ---------------------------------------------------------------------------

def _az(mesh, values):
    """``values`` (m2/s) at the interfaces at rest of every cell."""
    return np.repeat(np.asarray(values, float)[:, None], mesh.n_elements, axis=1)


def _args(step=0, *, seed=5, const=0.0, n_sub=1, kh=0.0):
    return DiffusionStepArgs("uniform", kh, kh, seed, 0, step, az_enabled=True, az_const=const,
                             az_n_sub=n_sub)


def _column_step(mesh, dt, *, field, n_sub=1, folder=None):
    """The column step of a run whose only vertical work is the kick."""
    kernels = pre._render((), "vertical_velocity", "column", stretch=field)
    plan = SimpleNamespace(column=kernels, n_sub=n_sub, kick_stretch=field, dz_min_stretch=None,
                           tops=False)
    return column.ColumnStep(plan, mesh, NumericsConfig(dt=dt, integrator="euler"), folder,
                             constants=np.zeros(0), outcomes=((0, 0, False), (0, 0, False)))


def _in_the_step(state, vel, mesh, dt, args, end, **kw):
    return side_step_3d(state, vel, mesh, dt, 1.0, "euler",
                        {"diffusion": args, "stretch_end": end, **kw})


def _in_the_column(step, state, vel, mesh, dt, args, end, **kw):
    """The same kick in the column step, after a step without one."""
    moved = _in_the_step(state, vel, mesh, dt, args._replace(az_enabled=False), end, **kw)
    return step.step(state, moved, vel=vel, vel_next=None, dt_to_next=None, recon=None, step_len=dt,
                     sigma_eta_start=None, sigma_eta_end=None, diff_args=args, t_n=0.0,
                     g=args.step_i, time_dir=1.0, real_id=0, particle_offset=0,
                     stretch_end=end)[0]


#: m2/s at the interfaces at rest: a strong gradient, and still water nowhere
PROFILE = (0.02, 0.10, 0.04, 0.005, 0.02, 0.06)


def _uneven_count(z, column):
    """Chi-square of the counts in ten equal parts of the column."""
    count = np.histogram(z / column, np.linspace(0.0, 1.0, 11))[0]
    assert count.sum() == z.size
    return ((count - z.size / 10) ** 2).sum() / (z.size / 10)


def _tidal_mixing(seed, P=20_000):
    """An even cloud over three hours of tide, ``J`` 1 -> 1.35 -> 0.5 in the west (in the east the
    other way), a step and a kick every ten minutes: the chi-square after each hour."""
    mesh = _box()[0]
    rng = np.random.default_rng(seed)
    state = make_state(rng.uniform(0.02, 0.78, P), rng.uniform(0.02, 0.38, P), rng.uniform(0, H0, P))
    up = flow(mesh, 0.35 / HOUR)
    down = flow(mesh, -0.425 / HOUR, start=up.second.stretch)
    last = flow(mesh, -0.425 / HOUR, start=down.second.stretch)
    out, g = [], 0
    for pair in (up, down, last):
        first, second = (_with(f, az=_az(mesh, PROFILE)) for f in pair[:2])
        at = [first, *(first.lerp(second, i / 6) for i in range(1, 6)), second]
        for i in range(6):
            state = _in_the_step(state, at[i], mesh, 600.0, _args(g, seed=seed), at[i + 1].stretch)
            g += 1
        J = second.stretch[_cells(mesh, state)]
        assert (state.status == ALIVE).all() and (state.z >= 0).all()
        assert (state.z <= J * H0 - BED_GAP).all() and {J.min(), J.max()} != {1.0}
        out.append(_uneven_count(state.z, J * H0))
    return out


def test_well_mixed_in_a_moving_column():
    """Mixing keeps an even column even while the column is stretched and squeezed.  The
    statistic has 9 degrees of freedom: mean 9, standard deviation 4.2 (over 40 seeds: 9.2 and
    4.4, the largest of 120 counts 22.3), and 27.9 is passed by one even cloud in a thousand.
    Mutants: the kick on the axis at rest; its bed with the ``J`` of the start of the step."""
    assert max(_tidal_mixing(1)) < 27.9


def test_one_kick_in_metres(tmp_path):
    """One kick of a cloud at one level of a field that grows by 1e-3 m/s: it spreads by ``sqrt(2
    A_z h)`` metres and drifts by ``h dA_z/dz``, the slope in metres of now, in the step and in
    the column step.  Evenness alone does not tell: the kick keeps it at any length.
    Mutants: ``h`` not divided by ``J^2``; the profile or the kick with the ``J`` of the start."""
    mesh = _box()[0]
    vel = _with(_still(mesh, np.ones(mesh.n_elements)), az=_az(mesh, 0.01 + 1e-3 * DZ * np.arange(K + 1)))
    P, h = 200_000, 100.0
    seed = make_state(np.full(P, 0.25), np.full(P, 0.25), np.full(P, 25.0))
    sigma = np.sqrt(2 * 0.035 * h)
    step = _column_step(mesh, h, field=True, folder=tmp_path)
    for J in (0.5, 1.35):
        end = np.full(mesh.n_elements, J)
        for kicked in (_in_the_step(seed, vel, mesh, h, _args(), end),
                       _in_the_column(step, seed, vel, mesh, h, _args(), end)):
            way = kicked.z - J * 25.0
            assert abs(way.std() / sigma - 1.0) < 0.01
            assert abs(way.mean() - h * 1e-3 / J) < 5 * sigma / np.sqrt(P)


def test_kick_and_driver_agree(tmp_path):
    """The kick gives the same bits in the step function and in the column step, for one kick and
    for three, over partial cells and after a horizontal kick into another cell; and so in a run
    with a module that adds nothing.
    Mutants: ``J`` missing in one of the two, or in the plan of the run; ``J`` of the cell before
    the horizontal kick."""
    mesh = _box(*_uneven())[0]
    n, rng, P = mesh.sides.n_wet, np.random.default_rng(4), 3000
    J0, J1 = np.ones((2, mesh.n_elements))
    J0[:n], J1[:n] = rng.uniform(0.5, 1.4, (2, n))
    vel = _with(_still(mesh, J0), az=rng.uniform(1e-3, 5e-2, (K + 1, mesh.n_elements)))
    seed = make_state(rng.uniform(0.02, 0.78, P), rng.uniform(0.02, 0.38, P), rng.uniform(0, 20, P))
    for n_sub, kh in ((1, 0.0), (3, 50.0)):
        args = _args(7, n_sub=n_sub, kh=kh)
        a = _in_the_step(seed, vel, mesh, 900.0, args, J1)
        step = _column_step(mesh, 900.0, field=True, n_sub=n_sub, folder=tmp_path)
        b = _in_the_column(step, seed, vel, mesh, 900.0, args, J1)
        np.testing.assert_array_equal(a.z, b.z)
        J = J1[_cells(mesh, seed)] / J0[_cells(mesh, seed)]
        assert np.median(np.abs(a.z - seed.z * J)) > 0.5
        assert np.count_nonzero(_cells(mesh, a) != _cells(mesh, seed)) >= (100 if kh else 0)
        with pytest.raises(ValueError, match="stretch"):            # the driver asks for it
            _in_the_column(step, seed, _with(vel, stretch=None), mesh, 900.0, args, None)

    files = _files(tmp_path, stretch=[1.0, 0.6, 1.2], avt=np.linspace(1e-3, 2e-2, K)[:, None, None])
    seeds = np.column_stack([rng.uniform(0.02, 0.78, 200), rng.uniform(0.02, 0.38, 200),
                             rng.uniform(0, 40, 200)])
    mixing = {"diffusion": {"enabled": True, "az_enabled": True, "var_az": "avt", "seed": 3}}
    alone, still = (_track(_yaml(tmp_path, files, seeds, tag=tag, modules=modules, steps=10,
                                 numerics=mixing))[0]
                    for tag, modules in (("alone", {}), ("still", _sinking(0.0))))
    for name in ("lon", "lat", "z", "status"):
        np.testing.assert_array_equal(alone[name], still[name], err_msg=name)


def test_constant_mixing_is_in_metres(tmp_path):
    """A constant ``A_z`` spreads a cloud by ``2 A_z t`` in metres where the layers are half as
    thick.  Mutant: ``h / J^2`` (or the axis at rest) for the constant too."""
    mesh = _box()[0]
    half = np.full(mesh.n_elements, 0.5)
    vel, P = _still(mesh, half), 50_000
    seed = make_state(np.full(P, 0.25), np.full(P, 0.25), np.full(P, 12.5))
    step = _column_step(mesh, 300.0, field=False, folder=tmp_path)
    a = b = seed
    for g in range(3):
        args = _args(g, const=5e-3)
        a = _in_the_step(a, vel, mesh, 300.0, args, half)
        b = _in_the_column(step, b, vel, mesh, 300.0, args, half)
    np.testing.assert_array_equal(a.z, b.z)
    assert abs(np.var(a.z) / (2 * 5e-3 * 900.0) - 1.0) < 5 * np.sqrt(2 / P)


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------

def _files(folder, *, stretch, records=None, nlev=None, e3b=None, **levels):
    """:func:`nemo_files` with more fields of grid_T, on the levels."""
    files = nemo_files(folder, stretch=stretch, records=records or len(stretch), nlev=nlev, e3b=e3b)
    ds = xr.load_dataset(files.data)
    for name, value in levels.items():
        a, units = value if isinstance(value, tuple) else (value, "m2/s")
        dims = ds["thetao"].dims if name != "avt" else ("time_counter", "depthw", "y", "x")
        ds[name] = dims, np.broadcast_to(a, ds["thetao"].shape).copy(), {"units": units}
    ds.to_netcdf(files.data)
    return files


def _yaml(folder, files, seeds, *, tag, modules, steps=6, dt=600.0, streams=None, numerics=None):
    """The configuration of a 3-D run on ``files`` from its first record."""
    sd.seeds_file(folder / f"{tag}.dat", seeds)
    path = folder / f"{tag}.yaml"
    path.write_text(yaml.safe_dump(sd._plain({
        "mode": {"Fdrift2D": False, "Fdrift3D": True, "track_failure_reason": True},
        "numerics": {"dt": dt, "integrator": "rk2", "temporal_interp": True, **(numerics or {})},
        "mesh": {"type": "nemo", "meshpath": files.mesh, "nemo_grid": "cgrid"},
        "data": {"ncinput": files.data, "inicloud": str(folder / f"{tag}.dat"),
                 "time_averaging": "instant", "output_path": str(folder / f"{tag}.nc"),
                 **({"aux_streams": streams} if streams else {})},
        "time": {"start_time_idx": 0, "n_steps": steps}, "modules": modules})))
    return path


def _track(path):
    """The variables of the store with the release first where it is known, the attributes and
    the texts of the warnings."""
    config = load_config(str(path))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_tracking(config)
    out = sd.traj(config.data.output_path)
    return out, sd.attrs(config.data.output_path), [str(w.message) for w in caught]


def _now(files, lon, lat, dt=600.0):
    """``J`` at the end of every step in the cell of the position there."""
    steps = lon.shape[1]
    t = np.arange(1, steps + 1) * dt / HOUR
    k = np.minimum(t.astype(int), files.stretch.shape[0] - 2)
    j, i = np.floor(lat / D).astype(int) + 1, np.floor(lon / D).astype(int) + 1
    a, b = files.stretch[k, j, i], files.stretch[k + 1, j, i]
    return a + (b - a) * (t - k)


def test_bed_of_the_moment(tmp_path, monkeypatch):
    """The bed rises and falls with the surface: a settled grain lies 1 mm above the floor of now
    after every step, and a grain held at the bed is on it, to the bit, when the next step starts.
    A kernel after the step that lays a particle down is given that bed too.  An iceberg aground
    stays at the surface.  Two and a half hours of tide over partial cells.
    Mutants: the bed at rest, or of the start, in the column step or after it; the bed of the next
    start with the ``J`` of the end of that step; the grounded one put on the bed."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(BedProbe)
    registry.register_module(PostOnly)
    monkeypatch.setattr(capabilities, "ROWS",
                        tuple(r for r in capabilities.ROWS if r.row_id != "side_3d"))
    nl, e3b = _uneven()
    files = _files(tmp_path, stretch=[1.0, 0.6, 1.3, 1.1], nlev=nl, e3b=e3b)
    lon, lat = (a.ravel() for a in np.meshgrid(np.arange(8) * D + 0.03, np.arange(4) * D + 0.04))
    floor = np.where(nl > 0, (nl - 1) * DZ + e3b, 0.0)

    def bed(out):
        j, i = np.floor(out["lat"] / D).astype(int) + 1, np.floor(out["lon"] / D).astype(int) + 1
        return _now(files, out["lon"], out["lat"]) * floor[j, i] - BED_GAP
    depth = floor[np.floor(lat / D).astype(int) + 1, np.floor(lon / D).astype(int) + 1] - 5.0
    seeds = np.column_stack([lon, lat, depth])
    for tag, modules in (("settled", _sinking(0.02, "to_settled")),
                         ("held", {**_sinking(0.02, "clamp_alive"), "bed_probe": {}}),
                         ("laid", {**_sinking(0.0), "post_only": {"kernel": "settle"}})):
        out, *_ = _track(_yaml(tmp_path, files, seeds, tag=tag, steps=15, modules=modules))
        now = bed(out)
        lies = np.isclose(out["z"], now, rtol=0, atol=1e-9)
        assert (lies | (out["z"] < now - 0.1)).all()
        if tag != "held":
            np.testing.assert_array_equal(out["status"] == SETTLED, lies)
            assert lies[:, 4 if tag == "settled" else 0:].all()
        else:
            assert (out["status"] == ALIVE).all()
            np.testing.assert_array_equal(out["bp_on_bed"][:, 1:], lies[:, :-1])
            assert lies.mean() > 0.8 and np.count_nonzero(~lies) > 5     # over a deeper cell

    mesh = _box()[0]
    J = np.full(mesh.n_elements, 0.7)
    state = make_state([0.25, 0.25, 0.25, 0.05], [0.25, 0.15, 0.05, 0.05], [49.0, 0.0, 49.0, 49.0])
    state.status[:3] = [SETTLED, SETTLED, ParticleStatus.BEACHED]
    state = state.replace(failure_reason=np.array([BOTTOM_HIT, GROUNDED, 0, 0], np.int8),
                          nearest_node=find_nearest_nodes(mesh, state.lon, state.lat))
    step = _column_step(mesh, 600.0, field=False, folder=tmp_path)
    after = step.step(state, state, vel=_still(mesh, np.ones_like(J)), vel_next=None, dt_to_next=None,
                      recon=None, step_len=600.0, sigma_eta_start=None, sigma_eta_end=None,
                      diff_args=_args(const=1e-9), t_n=0.0, g=0, time_dir=1.0, real_id=0,
                      particle_offset=0, stretch_end=J)[0]
    np.testing.assert_array_equal(after.z[:3], [0.7 * H0 - BED_GAP, 0.0, 49.0])
    assert after.z[3] <= 0.7 * H0 - BED_GAP


def test_who_rests_in_the_layer():
    """A stranded particle and one that this step ended where it began go with the column; one that
    ended earlier and one that the step moved keep the depth they have.
    Mutants: the particle ended in this step left out; all that are outside taken."""
    mesh = _box()[0]
    state = make_state([0.25] * 4, [0.15] * 4, [40.0] * 4)
    outside, beached = ParticleStatus.OUTSIDE, ParticleStatus.BEACHED
    state.status[:] = [beached, outside, outside, ALIVE]
    state = state.replace(nearest_node=find_nearest_nodes(mesh, state.lon, state.lat))
    start = np.full(mesh.n_elements, 1.25)
    after = _rest_in_layer(state, np.array([beached, ALIVE, outside, ALIVE]), mesh, start, 0.8 * start)
    np.testing.assert_allclose(after.z, [32.0, 32.0, 40.0, 40.0], rtol=1e-12)


def test_the_layer_of_the_start():
    """What a module is told of its layer at the start of a step: the layer that holds ``z / J`` and
    ``J`` times its thickness, also of the lowest one, 4 m at rest; and the bed there.
    Mutant: the thickness, the layer or the bed at rest."""
    mesh = _box(*_uneven())[0]
    step = object.__new__(column.UpdateStep)
    step._mesh, step._bed = mesh, None
    J = np.full(mesh.n_elements, 0.5)
    # T(2, 3): 10, 10, 4 m at rest, so 5, 5, 2 m now
    z = np.array([4.0, 6.0, 11.0, 12.0 - BED_GAP, 12.0 - 2 * BED_GAP])
    state = make_state(np.full(5, 0.25), np.full(5, 0.15), z)
    nn = find_nearest_nodes(mesh, state.lon, state.lat)
    got = step._layer_arrays(state, np.ones(5, bool), nn, J)
    np.testing.assert_array_equal(got["layer"], [0, 1, 2, 2, 2])
    np.testing.assert_allclose(got["layer_dz"], [5.0, 5.0, 2.0, 2.0, 2.0], rtol=1e-14)
    np.testing.assert_array_equal(step._bed_array(state, np.ones(5, bool), nn, J), [0, 0, 0, 1, 0])


# ---------------------------------------------------------------------------
# icebergs
# ---------------------------------------------------------------------------

def _draughts(folder, J, **berg_kw):
    """Four bergs in still water of 1 C over a bed of 200 m that is stretched by ``J(record)``,
    six hours a record and a step."""
    days = 0.25 * np.arange(len(J))
    sea, streams = berg.nemo(folder, days=days, bed=200.0)
    path = folder / "ocean_T.nc"
    ds = xr.load_dataset(path)
    rest = xr.load_dataset(folder / "mesh.nc")["e3t_0"].values
    ds["e3t"] = ds["temp"].dims, np.asarray(J)[:, None, None, None] * rest, {"units": "m"}
    ds.to_netcdf(path)
    streams["atmos"] = ic.wind(folder, days, 0.0, 0.0)
    seeds = [ic.row(ic.LON0 + 0.6 * k, ic.LAT0 + 0.2, 900.0, 700.0, d / ic.RATIO)
             for k, d in enumerate((133.0, 157.0, 173.0, 187.0))]
    out = ic.run(berg.config(folder, sea, seeds, streams, dt=21600.0, n_steps=len(J) - 1, **berg_kw))
    return out


def test_iceberg_draught_counts_eta_once(tmp_path, plain_drivers):
    """A berg takes the ground where its draught reaches the floor of now: ``J`` times 200 m on the
    bed of the mesh; on a bed map of 170 m, that depth and the rise of the surface, ``(J - 1)``
    times 200 m.  It stays at the surface, and floats again when the water comes back.
    Mutants: the elevation counted twice, or not at all.  ``kelp info`` does not say 0 m."""
    J = np.array([1.0, 1.0, 0.95, 0.9, 0.85, 0.75, 0.7, 0.9, 1.0, 1.1])
    lon, lat = centres(-56.0, -44.0, 0.1), centres(-70.0, -60.0, 0.1)
    bed = write_map(tmp_path / "bed.nc", lon, lat, np.full((lat.size, lon.size), 170.0))
    for tag, more, floor in (("mesh", {}, 200.0 * J[1:]), ("map", {
            "data": {"maps": {"bed": {"path": str(bed), "variable": "z", "positive": "down"}}},
            "berg": {"bed_map": {"map": "bed", "under": "centre"}}}, 170.0 + 200.0 * (J[1:] - 1.0))):
        folder = tmp_path / tag
        out = _draughts(folder, J, **more)
        draught = out["berg_draft"]
        aground = draught > floor
        assert (np.abs(draught - floor) > 0.5).all() and 6 < aground.sum() < aground.size - 6
        np.testing.assert_array_equal(out["status"] == SETTLED, aground)
        assert (out["failure_reason"][aground] == GROUNDED).all() and (out["z"] == 0).all()
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            assert kelp(["info", str(folder / "config.yaml")]) == 0
        assert "the sea surface at its elevation; bergs slide" in text.getvalue()


# ---------------------------------------------------------------------------
# the lift off the bed
# ---------------------------------------------------------------------------

def _lifted(folder, files, x, y, stresses, streams=None, **settings):
    """Two steps of grains with these critical stresses on the bed at ``(x, y)``, a high rate;
    they sink so slowly that a lifted one is still in the water at the end of the step."""
    bed = float(_now(files, np.array([[x]]), np.array([[y]]), dt=0.0)[0, 0]) * H0
    seeds = [(x, y, bed - BED_GAP, 0.0, 1.0, 0.0, tau) for tau in stresses]
    section = lift._section(1.0e-7, lift._resuspend({"source": "seed_column", "column": 7}, 1.0e3,
                                                  **settings))
    out, *_ = _track(_yaml(folder, files, seeds, tag="lift", steps=2, modules={"buoyancy": section},
                           streams=streams))
    assert (out["status"][:, 0] == SETTLED).all()
    return out


def test_waves_feel_the_depth_of_now(tmp_path):
    """The stress of waves is that of the water depth at the end of the step: 13.3 m in an ebb, over
    a floor at 50 m at rest.  Grains with a critical stress 1 % below it leave the bed of that instant,
    those 1 % above stay.  The current is switched off by a tiny drag.
    Mutants: the depth at rest; the ``J`` of the start of the step (14.2 m)."""
    files = _files(tmp_path, stretch=[0.3, 0.2, 0.2])
    x, y = 1.5 * D, 1.5 * D
    streams = lift_waves._waves(tmp_path, 1.0, 5.0, start=T0, grid={
        "lon": np.arange(-1.0, 2.1, 0.5), "lat": np.arange(-1.0, 1.6, 0.5)})
    depth = (0.3 - 0.1 * 1200.0 / HOUR) * H0
    want, before = (lift_waves._tau(h, hs=1.0, tz=5.0) for h in (depth, depth + 0.1 * H0 / 6))
    assert before < 0.97 * want
    out = _lifted(tmp_path, files, x, y, [0.99 * want, 1.01 * want] * 4, streams, drag_coefficient=1e-12,
                  waves={"stream": "waves", "grain_diameter": lift_waves.SAND})
    np.testing.assert_array_equal(out["status"][:, 1], [ALIVE, SETTLED] * 4)
    z, bed = out["z"][:, 1], depth - BED_GAP
    np.testing.assert_allclose(z[1::2], bed, rtol=0, atol=1e-9)
    assert (z[::2] < bed).all() and (z[::2] >= bed - 1.0).all()


def test_the_current_of_the_lowest_layer_now(tmp_path):
    """The stress of the current is that of the speed of the model in the lowest layer, whatever the
    thickness of the layers: here 0.3 times that at rest, with 0.1 times the speed of the layers above.
    Mutants: the transport not divided by ``J``; the layer above."""
    files = _files(tmp_path, stretch=[0.3, 0.3, 0.3])
    speed = 0.0
    for name, var, other in (("U", "uo", (0, -1)), ("V", "vo", (-1, 0))):
        path = files.data.replace("grid_T", f"grid_{name}")
        ds = xr.load_dataset(path)
        ds[var][:, K - 1] *= 0.1
        ds.to_netcdf(path)
        a = ds[var].values[0, K - 1]
        speed += (0.5 * (a[2, 2] + a[2 + other[0], 2 + other[1]])) ** 2         # the centre of T(2, 2)
    want = lift._tau(np.sqrt(speed))
    out = _lifted(tmp_path, files, 1.5 * D, 1.5 * D, [0.99 * want, 1.01 * want] * 4)
    np.testing.assert_array_equal(out["status"][:, 1], [ALIVE, SETTLED] * 4)


# ---------------------------------------------------------------------------
# every module
# ---------------------------------------------------------------------------

def _streams(folder):
    """Wind of 8 m/s, waves and ice over the box."""
    times = T0 + HOUR * np.arange(4)
    grid = {"lon": np.arange(-1.0, 2.1, 0.5), "lat": np.arange(-1.0, 1.6, 0.5)}
    sd.wind_file(folder / "wind.nc", times, 6.4, 4.8, **grid)
    sd.wave_file(folder / "waves.nc", times, 0.08, 0.06, 2.0, 6.0, **grid)
    sd.wave_file(folder / "peak.nc", times, 0.0, 0.0, 6.0, 9.0, period_name="tp", **grid)
    levels = np.zeros((NY, NX), int)
    levels[1:-1, 1:-1] = K
    u, v, a, h = _ice((NY, NX), levels, first=False, speed=0.1)
    xr.Dataset({n: (("time_counter", "y", "x"), np.repeat(f[None], 4, 0), {"units": unit})
                for n, f, unit in zip(NAMES["nemo"], (u, v, a, h), ("m s-1", "m s-1", "%", "m"))},
               coords={"time_counter": ("time_counter", HOUR * np.arange(4.0), {
                   "units": "seconds since 2020-01-01", "calendar": "standard"})}
               ).to_netcdf(folder / "ice.nc")
    return {"atmos": sd.stream(folder / "wind.nc", sd.WIND_ROLES),
            "waves": sd.stream(folder / "waves.nc", sd.WAVE_ROLES),
            "peak": sd.stream(folder / "peak.nc", {"hs": "hs", "tp": "tp"}),
            "ice": sd.stream(folder / "ice.nc", dict(zip(("u", "v", "conc"), NAMES["nemo"])),
                             reader="nemo")}


#: two groups of modules that run together, and the rest one by one
MODULES = {
    "grains": {**_sinking(0.002), "bgc_traits": FIRST_STEPS["bgc_traits"][0],
               "windage": {"stream": "atmos", "wind_factor": 0.03, "depth": 1.0,
                           "stokes_attribution": "fitted_without_stokes"},
               "stokes": {"stream": "waves", "profile": "phillips"}},
    **{name: {name: FIRST_STEPS[name][0]} for name in ("dvm", "biofouling", "regulated_sinking")},
    "oil": {"oil": {"rho_kgm3": 890.0, "mu_pas": 0.08, "sigma_ow": 0.025, "temp_var": "temp",
                    "salt_var": "salt", "evaporation": "none", "atmos_stream": "atmos",
                    "waves_stream": "peak", "seed": 7}},
    "sea_ice": {"sea_ice": {"mode": "two_state", "stream": "ice"}}}


@pytest.fixture(scope="module")
def tide(tmp_path_factory):
    """A box with the fields of all modules under a tide, 1 -> 0.7 -> 1.2 in the west."""
    folder = tmp_path_factory.mktemp("tide")
    files = _files(folder, stretch=[1.0, 0.7, 1.2],
                   **{n: (value, units) for n, (value, units) in FIELDS.items()})
    return folder, files, _streams(folder)


@pytest.mark.filterwarnings("ignore:.*biofilm-depth coupling")
def test_every_module_runs(tide, plain_drivers):
    """A smoke test: every module that runs in 3-D on cell sides goes through nine steps of a tide
    and leaves its particles in the column of now.  By hand: a sinking speed is one in metres, on
    top of the way of the layer.  Mutant of that: the speed in metres at rest."""
    folder, files, streams = tide
    seeds = np.array([[0.05, 0.05, 1.0], [0.12, 0.22, 12.0], [0.23, 0.31, 22.0], [0.15, 0.15, 40.0],
                      [0.55, 0.25, 30.0], [0.72, 0.08, 45.0], [0.31, 0.12, 0.0], [0.62, 0.35, 0.0]])
    for tag, modules in MODULES.items():
        used = {m.get(key) for m in modules.values() for key in m if "stream" in key}
        start = seeds * [1.0, 1.0, tag != "oil"]                        # a slick starts at the surface
        out, _, _ = _track(_yaml(folder, files, start, tag=tag, modules=modules, steps=9,
                                 streams={k: v for k, v in streams.items() if k in used}))
        J = _now(files, out["lon"], out["lat"])
        assert np.isfinite(out["z"]).all() and set(np.unique(out["status"])) <= {ALIVE, SURFACED}, tag
        assert (out["z"] >= 0).all() and (out["z"] <= J * H0 - BED_GAP + 1e-9).all(), tag
        assert (np.abs(out["lon"][:, -1] - out["lon"][:, 0]) > 1e-3).any(), tag
        if tag == "oil":
            assert np.count_nonzero(out["z"]) > 10                      # droplets in the water
        if tag == "grains":
            west = np.arange(1, 4)
            assert (out["lon"][west] < 0.4).all()
            z = out["z"][west]
            want = z[:, :-1] * (J[west, 1:] / J[west, :-1]) + 1.2
            floor = J[west, 1:] * H0 - BED_GAP
            np.testing.assert_allclose(z[:, 1:], np.minimum(want, floor), rtol=1e-9)
            assert np.count_nonzero(want < floor) > 15


def test_substeps_from_the_thinnest_layer(tmp_path):
    """The sub-steps of a swimmer come from the thinnest layer the records show: with ``J`` down to
    0.5 as many as for layers of 5 m at rest.  Where the water between the records that were looked
    at is thinner still by more than 5 %, one warning of the run says so.
    Mutants: the thickness at rest; the warning in every step; no tolerance."""
    swim = {"dvm": {"rule": "fixed_band", "w_down": 0.05, "w_up": 0.05, "band": [10.0, 20.0]}}
    seeds = np.array([[0.05, 0.05, 1.0], [0.15, 0.15, 30.0]])
    n_sub, told = {}, {}
    for name, stretch in (("rest", [1.0] * 3), ("half", [1.0, 0.5, 1.0]),
                          ("low", [1.0, 0.6, 0.9] + [1.0] * 9),
                          ("near", [1.0, 0.88, 0.9] + [1.0] * 9)):
        folder = tmp_path / name
        folder.mkdir()
        files = _files(folder, stretch=stretch)
        _, attrs, texts = _track(_yaml(folder, files, seeds, tag="run", modules=swim, steps=12))
        n_sub[name], told[name] = int(attrs["column_n_sub"]), [t for t in texts if "thinner" in t]
    # half a layer in a sub-step: 600 s * 0.05 m/s / (0.5 * 10 m)
    assert (n_sub["rest"], n_sub["half"], n_sub["low"]) == (6, 12, 7)
    assert [len(told[name]) for name in ("rest", "half", "low", "near")] == [0, 0, 1, 0]
    assert "0.9" in told["low"][0]


def test_the_thinnest_layer_in_a_range():
    """The layers of the depths a module asks for are those of the thinnest column of the records:
    thickness and depth of every layer times that ``J``; the depths of the context stay at rest.
    Mutant: the thicknesses stretched and the depths not."""
    mesh = _box(*_uneven())[0]
    assert pre._dz_min_sides(mesh, 33.0, 60.0) == 7.0 and pre._dz_min_sides(mesh, 0.0, 60.0) == 2.5
    moving = dataclasses.replace(mesh, sides=dataclasses.replace(
        mesh.sides, moving=MovingLayers("files", 0.5, 1.2)))
    assert pre._dz_min_sides(moving, 0.0, 60.0) == 1.25
    # at rest 4 m from 20 to 24 m, 2.5 m from 30 to 32.5 m and 7 m from 40 m
    assert pre._dz_min_sides(moving, 16.5, 60.0) == 3.5 and pre._dz_min_sides(moving, 0.0, 14.0) == 2.0


# ---------------------------------------------------------------------------
# the generated text
# ---------------------------------------------------------------------------

def test_drivers_at_rest_keep_their_text():
    """The column drivers of runs without moving layers have the text, so the fingerprint and the
    file, they had before layers could move; with them one argument and the kick differ.
    Mutant: the argument in every driver."""
    for name, (kernels, hook, kind) in _existing_drivers().items():
        source = pre._render(kernels, hook, kind)[0]
        assert hashlib.sha256(source.encode()).hexdigest() == TEXT_SHA256[name] and "stretch" not in source
        if kind == "column":
            new = pre._render(kernels, hook, kind, stretch=True)[0]
            assert "stretch" in new.split("def drive(")[1].split(")")[0] and new != source
