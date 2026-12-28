"""Lift off the bed where the layers follow the bottom (``modules.buoyancy.resuspend`` on cells with
velocities on their sides).

Every cell has a lowest layer of its own thickness, here 0.2 to 25 m, that moves with the sea
surface.  With ``resuspend.roughness`` ``z0`` the stress is that of a logarithmic profile, ``tau =
rho (0.4 U / ln(1 + z_b/z0))**2`` (Soulsby 1997), ``U`` the speed in the lowest layer at the start of
the step and ``z_b`` half the thickness of that layer, in the cell of the grain, at the end of it.

The grids and the reader are those of ``tests/_terrain_case.py``: ponds of three cells, each flat
and with its own depth, tide and current; one run reads files of the kind of
``tests/_roms_files.py``.  The numbers are worked out here, with none of the functions of the
package but its random draws.  Each test names a mutant of the source that turns it red; before the
feature every run here was refused."""
import math

import numpy as np
import pytest
import xarray as xr

from kelp.api import KernelSpec, ops
from kelp.engine import registry
from kelp.modules import buoyancy as bu
from kelp.numerics import side_velocity as sv
from kelp.numerics.side_velocity import BED_GAP
from kelp.writers import load_trajectories
from tests._info_refusal import refusal
from tests import _column_runs as cr, _surface_drift_synth as sd
from tests import test_buoyancy_resuspend as base, test_buoyancy_resuspend_waves as wave
from tests._shelf_case import kelp
from tests._terrain_case import D, grid, mesh_of, write
from tests.test_terrain_modules import AREA, T0, _path, _run, slope  # noqa: F401 - a fixture

ALIVE, SETTLED = base.ALIVE, base.SETTLED
SAND = 4.0e-4                       # roughness length of flat sand, m
K = 5
SHEAR = np.array([0.9, 0.8, 0.7, 0.6, 0.3])         # m/s, the top layer first
COLUMN = {"source": "seed_column", "column": 7}


def _tau(u, z_b, z0=SAND):
    """The stress on the bed (N m-2) of the speed ``u`` at the height ``z_b``."""
    return 1025.0 * (0.4 * u / math.log(1.0 + z_b / z0)) ** 2


def _with_waves(current, waves):
    """The stress of both together (Soulsby 1995)."""
    return current * (1.0 + 1.2 * (waves / (current + waves)) ** 3.2) + waves


class Ponds:
    """Ponds of 1 x 3 flat cells one behind the other, ``depths`` (m) deep, with the stretch ``J
    (time, pond)`` and the eastward speeds ``u (K,)`` or ``(K, pond)``, the same at every time."""

    def __init__(self, folder, depths, u, J=None, every=600.0, **scalars):
        folder.mkdir(parents=True, exist_ok=True)
        self.folder, self.depths = folder, np.asarray(depths, float)
        h = np.concatenate([[d, d, d, 0.0] for d in depths])[None]
        self.g = g = grid(h)
        self.J = np.ones((3, len(depths))) if J is None else np.asarray(J, float)
        n, pond = len(self.J), np.minimum(np.maximum(np.arange(g.wet.shape[1]) - 1, 0) // 4, len(depths) - 1)
        u = np.reshape(u, (K, -1)) * np.ones(len(depths))
        speed = np.where(g.wet & np.roll(g.wet, 1, axis=1), u[:, None, pond], 0.0)
        fields = {"U": speed, **{k: np.asarray(a, float)[:, None, None] * g.wet for k, a in scalars.items()}}
        fields = {k: np.broadcast_to(a, (n, *a.shape)) for k, a in fields.items()}
        write(folder, g, fields.pop("U"), np.zeros((n, *g.h_u.shape)), seconds=every, **fields,
              stretch=None if J is None else np.where(g.wet, self.J[:, None, pond], 1.0))
        #: thickness of the lowest layer at rest, m
        self.lowest = g.cell_h[-1, 1, 1 + 4 * np.arange(len(depths))]
        self.south = -D * g.wet.shape[0] / 2

    def seeds(self, pond, *columns, at=1.5, lift=0.0):
        """Grains on the bed of the first record, ``at`` cells from the west end of their ponds."""
        pond = np.asarray(pond)
        n = pond.size
        z = self.J[0, pond] * self.depths[pond] - lift
        return np.column_stack([(1 + 4 * pond + at) * D, np.full(n, self.south + 1.5 * D), z,
                                np.zeros((n, 3)), *columns])


def _block(critical_stress=COLUMN, rate=1.0e4, **more):
    out = base._resuspend(critical_stress, rate, **more)
    return out if {"roughness", "drag_coefficient"} & set(out) else {**out, "roughness": SAND}


def _module(block, w_sink=base.TINY):
    return {"modules": {"buoyancy": base._section(w_sink, block, seed=5)}}


def _around(*stresses):
    """Critical stresses 1 % below and 1 % above each of ``stresses``."""
    return np.ravel([[0.99 * s, 1.01 * s] for s in stresses])


def _assert_bracketed(status):
    """All settle in the first step; in the next one every second grain leaves the bed."""
    assert (status[:, 0] == SETTLED).all(), status
    assert (status[::2, 1] == ALIVE).all() and (status[1::2] == SETTLED).all(), status


def _waves(folder, hs, seconds=(0.0, 6 * 3600.0)):
    """The section ``data`` with waves of 4 s and the heights ``hs`` at ``seconds`` of the run."""
    t = T0 + np.asarray(seconds)
    heights = np.broadcast_to(np.asarray(hs, float), t.shape)
    path = sd._latlon_file(folder / "waves.nc", t, {
        "hs": lambda at, lon, lat: np.interp(at, t, heights), "tm02": 4.0}, {"hs": "m", "tm02": "s"}, **AREA)
    return {"data": {"aux_streams": {"waves": sd.stream(path, {"hs": "hs", "tm02": "tm02"})}}}


def _wave_block(critical_stress=COLUMN, rate=1.0e4, **more):
    return _block(critical_stress, rate, waves={"stream": "waves", "grain_diameter": 2.0e-4}, **more)


# ---------------------------------------------------------------------------
# the stress
# ---------------------------------------------------------------------------

def test_the_stress_in_three_cells(tmp_path):
    """The lowest layers are 0.21, 1.0 and 25 m thick and carry the same 0.3 m/s: the stresses are
    0.47, 0.29 and 0.14 N/m2.
    Mutants: the thickness of one cell for every cell; ``z_b`` the whole thickness; the layer above
    the lowest."""
    ponds = Ponds(tmp_path, [1.0, 4.0, 60.0], SHEAR)
    np.testing.assert_allclose(ponds.lowest, [0.214, 0.998, 25.4], rtol=5e-3)
    want = [_tau(0.3, 0.5 * thick) for thick in ponds.lowest]
    np.testing.assert_allclose(want, [0.47, 0.29, 0.137], rtol=0.02)
    seeds = ponds.seeds(np.repeat([0, 1, 2], 2), _around(*want))
    _assert_bracketed(_run(tmp_path, seeds, steps=3, dt=600.0, **_module(_block()))["status"])


def test_one_current_lifts_here_and_not_there(tmp_path):
    """Under one current grains of one kind leave the bed in 4 m of water and stay in 60 m; with a
    drag coefficient, which knows no thickness, they leave in both.
    Mutant: the thickness of one cell for the whole mesh."""
    ponds = Ponds(tmp_path, [4.0, 60.0], SHEAR)
    seeds = ponds.seeds(np.repeat([0, 1], 10))
    rough = _run(tmp_path, seeds, "rough", steps=3, dt=600.0, **_module(_block(0.2)))["status"]
    assert (rough[:10, 1] == ALIVE).all() and (rough[10:] == SETTLED).all()
    drag = _run(tmp_path, seeds, "drag", steps=3, dt=600.0,
                **_module(_block(0.2, drag_coefficient=0.0025)))["status"]
    assert (drag[:, 1] == ALIVE).all()


def test_the_layer_at_the_end_of_the_step(tmp_path):
    """The sea rises in the second step, to twice the depth in one pond and by a half in the other.
    The lowest layer grows with it; a grain at rest lies on the bed of the moment.
    Mutants: the thickness at rest; that at the start of the step."""
    ponds = Ponds(tmp_path, [1.0, 4.0], SHEAR, J=[[1.0, 1.0], [1.0, 1.0], [2.0, 1.5], [2.0, 1.5]])
    want = [_tau(0.3, 0.5 * 2.0 * ponds.lowest[0]), _tau(0.3, 0.5 * 1.5 * ponds.lowest[1])]
    assert _tau(0.3, 0.5 * ponds.lowest[0]) > 1.2 * want[0] and _tau(0.3, 0.5 * ponds.lowest[1]) > 1.1 * want[1]
    out = _run(tmp_path, ponds.seeds([0, 0, 1, 1], _around(*want)), steps=3, dt=600.0, **_module(_block()))
    _assert_bracketed(out["status"])
    np.testing.assert_allclose(out["z"][1::2, 2], np.array([2.0, 6.0]) - BED_GAP, atol=1e-9)


@pytest.mark.parametrize("uv_vertical", ["layer", "linear"])
def test_a_drag_coefficient(uv_vertical, tmp_path):
    """``drag_coefficient`` in place of the roughness: ``rho C_d U**2`` with the speed of the lowest
    layer in every cell, also where the tracks read the velocity linear in depth."""
    ponds = Ponds(tmp_path, [1.0, 60.0], SHEAR)
    want = 1025.0 * 0.004 * 0.09
    _assert_bracketed(_run(tmp_path, ponds.seeds([0, 0, 1, 1], _around(want, want)), steps=3, dt=600.0,
                           mode={"uv_vertical": uv_vertical},
                           **_module(_block(drag_coefficient=0.004)))["status"])


def test_waves_see_the_water_of_the_moment(tmp_path):
    """Breaking waves over 1 m of water that becomes 1.5 m in the step of the lift, and waves of 1 m
    in 8 m that become 6 m: the depth is that at the end of the step, and the current adds the
    stress of its roughness.
    Mutants: the depth of the water less the lowest layer; the current with the drag 0.0025."""
    ponds = Ponds(tmp_path, [1.0, 8.0], SHEAR, J=[[1.0, 1.0], [1.0, 1.0], [1.5, 0.75], [1.5, 0.75]])
    want = [_with_waves(_tau(0.3, 0.5 * J * thick), wave._tau(J * h, hs=1.0))
            for J, h, thick in zip((1.5, 0.75), ponds.depths, ponds.lowest)]
    _assert_bracketed(_run(tmp_path, ponds.seeds([0, 0, 1, 1], _around(*want)), steps=3, dt=600.0,
                           **_waves(tmp_path, 1.0), **_module(_wave_block()))["status"])


def test_files_of_an_ocean_model(tmp_path, capsys):
    """History files of a model with layers that follow the bottom, 10 and 160 m deep, with the sea
    1.5 m higher at the end of the second step: the thickness is that of the ``h``, the transform and
    the surface of the files."""
    from tests._roms_files import Case, make
    from tests.test_roms_reader import _yaml
    h = np.tile(np.r_[np.full(5, 10.0), np.full(5, 160.0)], (4, 1))
    c = Case(h=h, mask=np.ones((4, 10), int), K=K, south=0.0)
    c.mask[[0, -1]] = 0
    c.mask[:, [0, 4, 9]] = 0
    zeta = np.array([0.0, 0.0, 1.5, 1.5])[:, None, None] * np.ones(h.shape)
    u = np.broadcast_to(SHEAR[:, None, None], (4, K, 4, 9))
    make(tmp_path / "a.nc", c, u, np.zeros((4, K, 3, 10)), zeta, times=600.0 * np.arange(4))
    cells = [2, 2, 7, 7]
    thick = c.Hz(zeta[2])[0][1, cells[::2]]
    assert thick[1] > 10.0 * thick[0] and thick[0] > 1.1 * c.Hz()[0][1, 2]
    want = [_tau(0.3, 0.5 * a) for a in thick]
    seeds = [[c.west + c.d[0] * (i - 0.5), 0.005, h[1, i], 0, 0, 0, s] for i, s in zip(cells, _around(*want))]
    path = _yaml(tmp_path, seeds, n_steps=3, **_module(_block()))
    told, ran = kelp("info", path), kelp("run", path)
    assert told.code == 0 and ran.code == 0, (told, ran)
    assert "resuspend: grains leave the bed" in told.out
    _assert_bracketed(dict(load_trajectories(str(tmp_path / "run.zarr")))["status"])


# ---------------------------------------------------------------------------
# with everything else: every lift from the hand
# ---------------------------------------------------------------------------

EVERY, DT, STEPS, PONDS = 1200.0, 300.0, 40, 3
TIDES = np.array([[1.0, 1.2, 0.8], [0.6, 1.0, 1.1], [1.4, 0.7, 1.0], [0.8, 1.3, 0.9]])
SPEEDS = np.array([0.22, 0.30, 0.34])               # m/s, one per pond
HEIGHTS, AT = np.array([0.5, 1.2, 0.0, 0.9, 0.5]), EVERY * np.arange(5)          # m, s
FALL, RATE, HIGH, CRITICAL = 2.0e-3, 2.0e-3, 0.5, 0.12


def _everything(folder, waves, output="run.nc"):
    """Ponds with tides of their own over 2.5 periods of a cycled forcing, a field of ``A_z``, a
    temperature along the tracks and, with ``waves``, a sea that rises and calms down."""
    ponds = Ponds(folder, [1.5, 6.0, 40.0], np.ones((K, 1)) * SPEEDS, J=TIDES, every=EVERY,
                  akt=1.0e-3 * np.array([0.0, 1, 2, 2, 1, 0.0]), temp=20.0 - np.arange(K))
    rng, n = np.random.default_rng(8), 240
    seeds = ponds.seeds(np.arange(n) % PONDS, at=rng.uniform(0.3, 2.7, n), lift=0.2)
    block = (_wave_block if waves else _block)(CRITICAL, RATE, height=HIGH)
    more = _waves(folder, HEIGHTS, AT) if waves else {"data": {}}
    more["data"]["output_path"] = output
    path = _path(folder, seeds, "run", steps=STEPS, dt=DT, integrator="rk2",
                 time={"on_exhausted": "cycle"}, mode={"sample_vars": ["temp"], "uv_vertical": "linear"},
                 numerics={"output_float32": False, "diffusion": {
                     "enabled": True, "scheme": "uniform", "seed": 1, "kh_zonal": 0.0, "kh_meridional": 0.0,
                     "az_enabled": True, "var_az": "akt"}}, **more, **_module(block, FALL))
    return ponds, seeds, path


@pytest.mark.parametrize("waves", [False, True], ids=["current", "waves"])
def test_every_lift_from_the_hand(tmp_path, waves):
    """Grains that settle, rest and are lifted again and again, with vertical mixing from a field, a
    sampled temperature, cycled records and layers that move: which grain leaves in which step, and
    to which depth, follows from its two random numbers and the stress in its cell.
    Mutants: the thickness of one cell for the mesh; the draws of another stream."""
    ponds, seeds, path = _everything(tmp_path, waves)
    ran = kelp("run", path)
    assert ran.code == 0, ran
    out = load_trajectories(str(tmp_path / "run.nc"))
    status = out["status"]
    lon = np.column_stack([seeds[:, 0], out["lon"]])
    n, pond = len(seeds), np.arange(len(seeds)) % PONDS
    t = DT * np.arange(STEPS + 1)
    k, part = (t / EVERY).astype(int), (t / EVERY) % 1.0
    J = ((1.0 - part)[:, None] * TIDES[k % 4] + part[:, None] * TIDES[(k + 1) % 4])[:, pond].T
    # the speed falls to 0 across the first and the last cell of a pond
    along = lon / D - 1.0 - 4.0 * pond[:, None]
    assert (along > 0.0).all() and (along < 3.0).all()
    speed = SPEEDS[pond][:, None] * np.minimum(1.0, np.minimum(along, 3.0 - along))
    assert np.nanmin(out["temp"]) < 17.0 < 18.0 < np.nanmax(out["temp"])
    lifts = rests = 0
    for i in range(n):
        for g in range(1, STEPS):
            if status[i, g - 1] != SETTLED:
                assert status[i, g - 1] == ALIVE
                continue
            tau = _tau(speed[i, g], 0.5 * J[i, g + 1] * ponds.lowest[pond[i]])
            bed = J[i, g + 1] * ponds.depths[pond[i]] - BED_GAP
            # the sea repeats with the records of the ocean
            hs = np.interp(t[g] % (4 * EVERY), AT, HEIGHTS)
            if waves and hs > 0.0:
                tau = _with_waves(tau, wave._tau(bed, hs=hs))
            r = RATE * max(tau / CRITICAL - 1.0, 0.0)
            u1, u2 = ops.rng_uniform_pair(5, 0, i, g, ops.comp_code(0, 2, 32))
            z = math.inf
            if u1 < 1.0 - math.exp(-DT * r):
                z = max(bed - HIGH * u2, 0.0) - FALL * math.log(1.0 - u1) / r
            leaves = z < bed
            assert status[i, g] == (ALIVE if leaves else SETTLED), (i, g, tau)
            assert out["z"][i, g] == pytest.approx(min(z, bed), rel=0, abs=1e-9)
            lifts, rests = lifts + leaves, rests + (not leaves)
    assert lifts > 300 and rests > 300
    with xr.open_dataset(tmp_path / "run.nc", decode_times=False) as ds:
        assert int(ds["buoyancy_n_lifts"].sum()) == lifts
        assert ds.attrs["buoyancy_resuspend_roughness_m"] == SAND


def test_a_cut_run_equals_the_whole(tmp_path):
    """The run of the test above in pieces of 15 steps, byte for byte, the restart files too."""
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    from tests import _resume_helpers as rh
    whole = cr.run(_everything(tmp_path / "whole", True, "run.zarr")[2])
    path = _everything(tmp_path / "legs", True, "run.zarr")[2]
    codes = [main(["run", str(path), "--resume", "--stop-every", "15"]) for _ in range(3)]
    assert codes == [EXIT_BUDGET, EXIT_BUDGET, 0]
    traj, _stats, restart = rh._discover_outputs(tmp_path / "legs")
    rh.assert_stores_bitwise(traj, whole["traj"], skip_attrs=("kelp_run_record",), label="cut")
    cr.assert_same(cr.restart_arrays(restart), cr.restart_arrays(whole["restart"]), "restart")


def test_below_the_threshold_nothing_changes(tmp_path):
    """With the threshold just above the largest stress and an enormous rate every record equals the
    run without the block.  Mutant: ``abs(tau/tau_c - 1)``."""
    ponds = Ponds(tmp_path, [1.0, 60.0], SHEAR, J=[[1.0, 1.0], [0.6, 1.2], [1.3, 0.8]], every=1200.0)
    seeds = ponds.seeds([0, 0, 1, 1], lift=np.array([0.0, 0.5, 0.0, 2.0]))
    most = 1.001 * _tau(0.3, 0.5 * 0.6 * ponds.lowest[0])
    off, on = (_run(tmp_path, seeds, name, steps=8, dt=300.0, **_module(block, 2.0e-3))
               for name, block in (("off", None), ("on", _block(most))))
    assert (off["status"][:, -1] == SETTLED).all()
    for name in ("lon", "lat", "z", "status", "vel_u", "vel_w"):
        np.testing.assert_array_equal(on[name], off[name], err_msg=name)


# ---------------------------------------------------------------------------
# the declaration, the input of the kernel, the refusals, the log
# ---------------------------------------------------------------------------

def _load(tmp_path, mesh="roms", **kw):
    return base._load(tmp_path, base._section(resuspend=base._resuspend(**kw)), mesh=mesh)


def test_declaration(tmp_path):
    """The velocity is that of ``column_bottom`` and no depth is carried for it; only a run with
    ``roughness`` reads the thickness.
    Mutants: the depth of the z-level run declared too; one kernel for both keys."""
    def load(**kw):
        return registry.resolve_config(_load(tmp_path, **kw)).modules[0]
    m = load(roughness=SAND)
    assert m.capability.row_id == "side_terrain" and m.capability.allowed
    assert [p.name for p in m.properties] == ["buoyancy_n_lifts", "w_sink"]
    assert m.kernels[-1].function is bu.resuspend_terrain and "bed_layer_dz" in m.kernels[-1].inputs
    assert m.config["resuspend"] == {"critical_stress": 0.12, "rate": 1.0e-3, "height": 1.0, "roughness": SAND}
    m = load(drag_coefficient=0.004)
    assert m.kernels[-1].function is bu.resuspend and "bed_layer_dz" not in m.kernels[-1].inputs


def test_the_thickness_a_kernel_gets(tmp_path):
    """That of the lowest layer of the cell a particle is in, times the stretch of this cell; 0 on
    land, outside the mesh and for a particle no kernel runs for.
    Mutants: the topmost layer; the mask left out."""
    from kelp.core.mesh import find_nearest_nodes
    g = grid([[1.0, 4.0, 60.0, 0.0]])
    mesh, ids = mesh_of(g)
    lon = D * np.array([1.5, 2.5, 3.5, 4.5, 30.0, 2.5])
    lat = np.full(6, float(g.lat[1, 0]) + 0.5 * D)
    near, mask = find_nearest_nodes(mesh, lon, lat), np.array([1, 1, 1, 1, 1, 0], bool)
    thick = np.r_[g.cell_h[-1, 1, 1:4], 0.0, 0.0, 0.0]
    np.testing.assert_allclose(sv.module_bed_layer(mesh, lon, lat, near, mask), thick, rtol=1e-12)
    J = np.ones(mesh.n_elements)
    J[:3] = np.array([9.0, 0.5, 1.4, 2.0])[ids.cells[:3] % g.wet.shape[1]]
    np.testing.assert_allclose(sv.module_bed_layer(mesh, lon, lat, near, mask, J),
                               thick * [0.5, 1.4, 2.0, 1.0, 1.0, 1.0], rtol=1e-12)


def _reads_thickness(status0, bed_layer_dz):
    """No status change."""
    return 0, 0


def test_the_input_needs_cells_with_sides(tmp_path, monkeypatch):
    """A kernel that reads ``bed_layer_dz`` on a mesh without speeds on the cell sides is refused.
    Mutant: the check dropped (the driver would find no thickness)."""
    spec = KernelSpec("post_step", _reads_thickness, ("status0", "bed_layer_dz"), ("status", "reason"))
    monkeypatch.setattr(bu.Buoyancy, "_lift_kernels", lambda self: (spec,))
    monkeypatch.setattr(bu.Buoyancy, "required_fields", lambda self: ())
    text = "reads bed_layer_dz, which needs a 3-D run with velocities on the cell sides"
    registry.resolve_config(_load(tmp_path, drag_coefficient=0.004))
    for mesh in ("fesom2", "fesomc"):
        with pytest.raises(ValueError, match=text):
            registry.resolve_config(_load(tmp_path, mesh, drag_coefficient=0.004))


@pytest.mark.parametrize("block, more, text", [
    ({}, {}, "resuspend: on layers that follow the bottom the lowest layer is thick or thin with the depth "
             "of the water, so no drag coefficient is assumed; valid: resuspend.roughness (m), or "
             "resuspend.drag_coefficient"),
    ({"roughness": SAND, "drag_coefficient": 0.0025}, {}, "two ways to get the stress"),
    ({"roughness": -1.0}, {}, "resuspend.roughness: -1.0; valid: a finite number > 0"),
    ({"roughness": SAND}, {"mode": {"time_dir": -1}}, "backward"),
    ({"roughness": SAND, "waves": {"stream": "sea", "grain_diameter": 2e-4}}, {}, "sea")],
    ids=["neither", "both", "negative", "backward", "no stream"])
def test_what_is_refused(tmp_path, block, more, text):
    """In ``kelp info`` and before a run writes anything, with the same words.
    Mutant: the check of the two keys on these layers dropped."""
    ponds = Ponds(tmp_path, [1.0, 4.0], SHEAR)
    path = _path(tmp_path, ponds.seeds([0, 1]), "no", steps=2, dt=600.0, **more,
                 **_module(base._resuspend(0.12, **block)))
    with refusal(ValueError) as stopped:
        kelp("run", path)
    told = kelp("info", path)
    assert told.code != 0 and text in str(stopped.value)
    assert " ".join(str(stopped.value).split()) in " ".join((told.out + told.err).split())
    assert not path.with_suffix(".nc").exists()


@pytest.mark.parametrize("depths, warned", [([1.0, 4.0, 60.0], False), ([1.0, 60.0, 60.0], True)])
def test_the_threshold_in_the_log(depths, warned, tmp_path):
    """``kelp info`` and the run give the speed of the lowest layer at the threshold in the median
    cell and the range of the drag over the mesh, and warn where the middle of the layer is more than
    5 m above the bed in the median cell; the store names the roughness.
    Mutants: the default drag in the line; the thickness for its half."""
    ponds = Ponds(tmp_path, depths, SHEAR)
    path = _path(tmp_path, ponds.seeds([0, 1]), "log", steps=1, dt=600.0, **_module(_block(0.12)))
    half = 0.5 * np.sort(ponds.lowest)
    cd = [(0.4 / math.log(1.0 + z / SAND)) ** 2 for z in half]
    told, ran = kelp("info", path), kelp("run", path)
    assert told.code == 0 and ran.code == 0
    said = f"the middle of the lowest layer is {half[1]:.3g} m above the bed in the median cell"
    for text, warnings in ((told.out + told.err, told.out + told.err), (ran.out + ran.err, " ".join(ran.warned))):
        line = [x for x in text.splitlines() if "resuspend: grains leave" in x]
        assert len(line) == 1 and "counts as dry" not in line[0]
        for part in (f"exceeds {100.0 * math.sqrt(0.12 / (1025.0 * cd[1])):.3g} cm/s",
                     f"drag coefficient {cd[1]:.3g} in the median cell", f"{half[1]:.3g} m above the bed;",
                     f"{cd[2]:.3g} to {cd[0]:.3g} over the cells", f"{half[2]:.3g} to {half[0]:.3g} m above it"):
            assert part in line[0], (part, line[0])
        assert (said in warnings) == warned, warnings
    with xr.open_dataset(tmp_path / "log.nc", decode_times=False) as ds:
        assert ds.attrs["buoyancy_resuspend_roughness_m"] == SAND
        assert "buoyancy_resuspend_drag_coefficient" not in ds.attrs
