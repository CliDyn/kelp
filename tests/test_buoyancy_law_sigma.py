"""Settling laws on a sigma mesh (``modules.buoyancy.law`` on FESOM-C).

``w_sink`` follows at the start of every step from the temperature and the salinity at the particle
and from its depth.  In still water a sigma column whose layers lie where those of a z-level column
lie gives the same speeds and the same tracks.  Where the surface moves, the layer of a particle
and its thickness are those of the column at the start of the step, and so is its water.

The runs go through the configured entry on ``tests/_sigma_column.py`` and, for the comparison, on
the flat z-level column of ``tests/_column_mesh.py``; single speeds come from
``tests/_seawater_reference.py``.  Only synthetic data in ``tmp_path``.  Each test names a mutant
of the source that turns it red; before sigma meshes had a settling law every one is red (the
configuration is refused).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from kelp.engine import registry
from tests import _column_mesh as cm
from tests import _column_runs as cr
from tests import _sigma_column as sc
from tests import test_buoyancy_resuspend as base
from tests import test_buoyancy_v3_runs as v3

CROSS, INVALID = "buoyancy_layer_cross_steps", "buoyancy_invalid_ts_steps"
#: sand of 50 um: about 1.5 to 2 mm/s
GRAIN = {"a": 5.0e-5, "b": 5.0e-5, "c": 5.0e-5, "rho_p": 2650.0}


def _water(depth, sigma=sc.EVEN):
    """The temperature (degC) and the salinity of the layers of a column ``depth`` m deep."""
    mids = depth * (1.0 - 0.5 * (sigma[:-1] + sigma[1:]))
    return 18.0 - 12.0 * mids / 20.0, 25.0 + 9.0 * mids / 20.0


def _scalars(temp, salt, units="grad C"):
    return {"temp": (temp, units), "salt": (salt, "psu")}


def _section(water=v3.FIELDS, law="stokes", **settings) -> dict:
    return v3._buoyancy(law, GRAIN, water, **settings)["buoyancy"]


def _run(cfg) -> dict:
    return v3._run(cfg)


def _speed(temp, salt, z):
    return v3._speed("stokes", GRAIN, temp, salt, z)


@pytest.mark.parametrize("water", [v3.FIELDS, v3.FIXED], ids=["sampled", "fixed"])
def test_the_same_water_on_z_levels(water, tmp_path):
    """Still water of 20 m with ten layers of 2 m on a sigma and on a z-level mesh: the same
    ``w_sink``, depths and counts at every step down to near the bed, and the speed of the first
    step is that of the reference.  ``grad C`` is the unit FESOM-C writes.
    Mutants: the capability row dropped -> red (refused); the thickness of a layer as a share of
    the depth -> red (every step counted)."""
    temp, salt = _water(20.0)
    seeds, got = [0.4, 3.0, 9.1, 11.5], {}
    data = sc.sigma_file(tmp_path / "c.nc", 20.0, [0.0, 0.0], scalars=_scalars(temp, salt),
                         record_dt=7200.0)
    got["sigma"] = _run(sc.sigma_config(tmp_path / "sigma", data, sc.seed_rows(seeds),
                                        _section(water), steps=8))
    files = cm.column_files(tmp_path / "z", np.linspace(0.0, 20.0, 11), n_time=2, record_dt=7200.0,
                            scalars={"temp": (lambda _m: temp, "degC"), "salt": (lambda _m: salt,
                                                                                 "psu")})
    got["z"] = _run(cm.column_config(tmp_path / "zlev", *files, cm.seed_rows(seeds), dt=600.0,
                                     n_steps=8, modules={"buoyancy": _section(water)},
                                     numerics={"output_float32": False}))
    s, z = got["sigma"], got["z"]
    assert s["z"].shape == (4, 8) and s["z"].max() < 19.5 and (s["w_sink"] > 1.0e-3).all()
    np.testing.assert_allclose(s["w_sink"], z["w_sink"], rtol=1e-12, atol=0)
    np.testing.assert_allclose(s["z"], z["z"], rtol=0, atol=1e-10)
    if water is v3.FIXED:
        return
    mids = np.arange(1.0, 20.0, 2.0)
    first = _speed(np.interp(seeds, mids, temp), np.interp(seeds, mids, salt), seeds)
    np.testing.assert_allclose(s["w_sink"][:, 0], first, rtol=1e-12, atol=0)
    assert np.ptp(s["w_sink"]) > 2.0e-4                       # the water does change the speed
    for name in (CROSS, INVALID):
        np.testing.assert_array_equal(s[name], z[name], err_msg=name)


def test_the_layer_under_a_moving_surface(tmp_path):
    """Over a bed at 4 m the surface stands at 0 or at 4 m at the start of a step, so a layer is
    0.4 m or 0.8 m thick.  A grain falls 0.3 m in a step, above half of 0.4 and below half of 0.8:
    the steps that begin at low water are counted, those at high water are not.
    Mutants: the column at the end of the step -> red; the depth at rest -> red."""
    eta = [0.0, 4.0, 4.0, 0.0, 4.0, 0.0]
    w = float(_speed(10.0, 35.0, 0.0))
    dt = round(0.3 / w)
    data = sc.sigma_file(tmp_path / "c.nc", 4.0, eta, record_dt=dt,
                         scalars=_scalars([10.0] * 10, [35.0] * 10))
    got = {}
    for steps in (1, 2, 3, 4, 5):
        t = _run(sc.sigma_config(tmp_path / f"n{steps}", data, sc.seed_rows([0.2]), _section(),
                                 dt=dt, steps=steps))
        got[steps] = int(t[CROSS][0])
        assert 0.29 < t["w_sink"][0, 0] * dt < 0.31
    assert got == {1: 1, 2: 1, 3: 1, 4: 2, 5: 2}


def test_layer_and_thickness_in_an_uneven_column(tmp_path):
    """The layer that holds a depth and its thickness, in a column of 6 m (bed 4 m, surface 2 m)
    with thin layers at the top and at the bed, and in one of ``Dmin``; a particle that no kernel
    runs on has no column.  Mutants: the depth at rest -> red; the thickness of the layer above ->
    red; ``Dmin`` left out -> red."""
    from kelp.core.particles import ParticleStatus, make_state
    from kelp.engine.column import UpdateStep
    from kelp.readers import get_reader
    data = sc.sigma_file(tmp_path / "c.nc", 4.0, [0.0], sigma=sc.UNEVEN)
    mesh = get_reader("fesomc").load_mesh(SimpleNamespace(type="fesomc", meshpath=str(data)))
    step = SimpleNamespace(_mesh=mesh, _codes=(int(ParticleStatus.ALIVE),),
                           _numerics=SimpleNamespace(Dmin=0.5, w_interp="nearest"))
    z = np.array([0.0, 0.29, 0.31, 2.9, 5.6, 5.71, 9.0])
    state = make_state(np.full(z.size, 5.6), np.full(z.size, 0.2), z)
    mask, nn = UpdateStep._columns(step, state)
    for eta, H in ((2.0, 6.0), (-5.0, 0.5)):
        got = UpdateStep._layer_arrays(step, state, mask, nn, None, np.full(9, eta))
        below = H * (1.0 - sc.UNEVEN)
        want = np.clip(np.searchsorted(below, z, side="right") - 1, 0, 5)
        np.testing.assert_array_equal(got["layer"], want)
        np.testing.assert_allclose(got["layer_dz"], np.diff(below)[want], rtol=1e-12)
    assert set(want) != {5} and got["layer"].dtype == got["layer_dz"].dtype == np.float64


def test_the_water_under_a_moving_surface(tmp_path):
    """The layers rise and sink with the surface and keep their water: at the start of each step
    ``w_sink`` is the speed in the water of the particle's place among the layers of that moment.
    Mutant: the water at the depth in the column at rest -> red."""
    temp, salt = _water(20.0)
    eta = np.array([0.0, 3.0, -3.0, 2.0, 0.0])
    data = sc.sigma_file(tmp_path / "c.nc", 20.0, eta, scalars=_scalars(temp, salt))
    seeds = np.array([3.0, 9.1, 12.0])
    t = _run(sc.sigma_config(tmp_path / "run", data, sc.seed_rows(seeds), _section(), steps=4))
    z = np.column_stack([seeds, t["z"]])[:, :4]               # the depths the steps start from
    mids = 0.5 * (sc.EVEN[:-1] + sc.EVEN[1:])
    share = 1.0 - z / (20.0 + eta[:4])
    want = _speed(np.interp(share, mids[::-1], temp[::-1]), np.interp(share, mids[::-1],
                                                                      salt[::-1]), z)
    at_rest = _speed(np.interp(1.0 - z / 20.0, mids[::-1], temp[::-1]),
                     np.interp(1.0 - z / 20.0, mids[::-1], salt[::-1]), z)
    assert (np.abs(at_rest - want)[:, 1:3] > 1.0e-3 * want[:, 1:3]).all()
    np.testing.assert_allclose(t["w_sink"], want, rtol=1e-12, atol=0)


def test_the_water_of_a_grain_at_rest(tmp_path):
    """A grain on the bed takes the water of the lowest layer at every step, also between two
    records whose surfaces stand 2 m apart: the depth of the bed at that moment lies above the
    lowest layer of the record with the higher surface.
    Mutant: both records read at the depth of the grain -> red."""
    temp, salt = np.where(np.arange(10) == 9, 0.0, 30.0), np.full(10, 34.0)
    eta = np.array([0.0, 2.0, 0.0, 2.0, 0.0])
    data = sc.sigma_file(tmp_path / "c.nc", 6.0, eta, scalars=_scalars(temp, salt))
    lift = base._resuspend(50.0, 1.0e-3, roughness=4.0e-4)              # never lifted
    t = _run(sc.sigma_config(tmp_path / "run", data, sc.seed_rows([5.999] * 3),
                             _section(bed_outcome="to_settled", resuspend=lift), dt=150.0, steps=16))
    rest = t["status"][:, 3:-1] == 7
    assert rest.all()
    z = t["z"][:, 3:-1]
    want = _speed(np.zeros_like(z), np.full_like(z, 34.0), z)
    np.testing.assert_allclose(t["w_sink"][:, 4:], want, rtol=2e-4, atol=0)


def test_a_law_with_a_lift_in_a_cut_run(tmp_path):
    """Sand whose speed follows the water settles, is lifted and settles again under a tide; a run
    cut in the middle equals the run in one piece byte for byte, the counts and the restart too.
    Mutant: the ``post_step`` kernels called with the step of the leg -> red."""
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    from tests import _resume_helpers as rh
    temp, salt = _water(6.0)
    data = sc.sigma_file(tmp_path / "c.nc", 6.0, np.sin(np.arange(21) / 3.0), u=[0.3] * 10,
                         scalars=_scalars(temp, salt))
    lift = base._resuspend(0.12, 1.0e-3, height=3.0, roughness=4.0e-4)

    def config(name):
        return sc.sigma_config(tmp_path / name, data, sc.seed_rows([5.5] * 40),
                               _section(bed_outcome="to_settled", resuspend=lift, seed=5),
                               dt=300.0, steps=40, output="out.zarr")
    whole = cr.run(config("whole"))
    back = base._back(cr.traj_arrays(whole["traj"])["status"])
    np.testing.assert_array_equal(base._lifts(whole["traj"]), back.sum(axis=1))
    assert back[:, :20].any() and back[:, 20:].any()
    with xr.open_dataset(whole["traj"], engine="zarr", consolidated=False,
                         decode_times=False) as ds:
        assert np.asarray(ds[CROSS]).any() and not np.asarray(ds[INVALID]).any()
    cfg = config("legs")
    assert [main(["run", str(cfg), "--resume", "--stop-every", "20"]) for _ in range(2)] == [
        EXIT_BUDGET, 0]
    traj, _stats, restart = rh._discover_outputs(tmp_path / "legs")
    rh.assert_stores_bitwise(traj, whole["traj"], skip_attrs=("kelp_run_record",), label="cut")
    cr.assert_same(cr.restart_arrays(restart), cr.restart_arrays(whole["restart"]), "restart")


def test_capability(tmp_path):
    """Both waters have their row on sigma; a module without one is still refused there.
    Mutant: the row placed after ``fesomc_sigma`` -> red."""
    for water in (v3.FIELDS, v3.FIXED):
        m = registry.resolve_config(base._load(tmp_path, _section(water), mesh="fesomc")).modules[0]
        assert m.capability.row_id == "buoyancy_v3_sigma" and m.capability.allowed
