"""Lift off the bed on a sigma mesh (``modules.buoyancy.resuspend`` on FESOM-C).

The lowest layer of a sigma mesh is a share of the water depth: 5 cm above the bed in one place and
metres above it in another.  With ``resuspend.roughness`` ``z0`` the stress is that of a
logarithmic profile, ``tau = rho (0.4 U / ln(1 + z_b/z0))**2`` (Soulsby 1997), ``U`` the speed in
the lowest layer and ``z_b`` half its thickness at the end of the step, in the column ``H =
max(depth + eta, Dmin)``.  A grain rests at ``H - z0b_min``; in a column of ``Dmin`` nothing moves.

The runs go through the configured entry on ``tests/_sigma_column.py`` (quadrilaterals and
triangles, velocities on the cells).  Most of them measure the stress of the kernel with grains
whose critical stress is 1 % below and 1 % above the one of the hand calculation: the first are
lifted in the second step, the others stay.  Only synthetic data in ``tmp_path``.  Each test names
a mutant of the source that turns it red; before sigma meshes had the block every one is red (the
configuration is refused).
"""
from __future__ import annotations

import copy
import math
import sys

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.api import ops
from kelp.engine import registry
from kelp.modules import buoyancy as bu
from tests import _column_runs as cr
from tests import _sigma_column as sc
from tests import _surface_drift_synth as sd
from tests import test_buoyancy_resuspend as base
from tests import test_buoyancy_resuspend_waves as wave

ALIVE, SETTLED = base.ALIVE, base.SETTLED
#: the roughness length of flat sand, m (Whitehouse and Chesher 1994)
SAND = 4.0e-4
Z0B_MIN, DMIN = 0.1, 0.5
COLUMN = {"source": "seed_column", "column": 7}


def _profile(ustar, z, z0=SAND):
    """The logarithmic profile with the friction velocity ``ustar`` at the height ``z``, m/s."""
    return ustar / 0.4 * np.log(1.0 + np.asarray(z) / z0)


def _tau(u, z_b, z0=SAND):
    """The stress on the bed (N m-2) of the speed ``u`` at the height ``z_b``."""
    return 1025.0 * (0.4 * u / math.log(1.0 + z_b / z0)) ** 2


def _heights(depth, sigma=sc.EVEN):
    """The heights of the middles of the layers above the bed, m."""
    return depth * 0.5 * (sigma[:-1] + sigma[1:])


def _block(critical_stress=COLUMN, rate=1.0e4, **more) -> dict:
    out = base._resuspend(critical_stress, rate, **more)
    return out if {"roughness", "drag_coefficient"} & set(out) else {**out, "roughness": SAND}


def _run(folder, data, seeds, block, *, w_sink=base.TINY, seed=5, **kw):
    """Run the case; its store."""
    base._run(sc.sigma_config(folder, data, seeds, base._section(w_sink, block, seed=seed), **kw))
    return folder / "out.nc"


def _assert_stress(folder, want, data, depth, block=None, *, at=sc.IN_TRIANGLE, **kw) -> None:
    """The stress of a run on the bed at ``depth`` is ``want``, to 1 %."""
    seeds = sc.seed_rows([depth] * 8, at=at, columns=[[0.99 * want, 1.01 * want] * 4])
    base._assert_bracketed(_run(folder / "run", data, seeds, block or _block(), **kw))


# ---------------------------------------------------------------------------
# the stress
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("depth", [2.0, 30.0])
def test_the_stress_of_a_logarithmic_profile(depth, tmp_path):
    """A profile of the friction velocity 1.5 cm/s gives its own stress, 0.23 N/m2, in water of
    2 m and of 30 m, in a triangle and in a quadrilateral, though the current of the lowest layer
    is 0.21 m/s in one and 0.31 m/s in the other.
    Mutants: ``z_b`` the whole thickness -> red; the layer above the lowest -> red."""
    data = sc.sigma_file(tmp_path / "c.nc", depth, [0.0] * 3, u=_profile(0.015, _heights(depth)))
    want = 1025.0 * 0.015 ** 2
    seeds = [sc.IN_TRIANGLE] * 4 + [sc.IN_QUAD] * 4
    _assert_stress(tmp_path, want, data, depth, at=seeds)


def test_the_lowest_layer_of_an_uneven_column(tmp_path):
    """The lowest layer has 5 % of the depth, not the mean share.
    Mutant: the share of the topmost pair but one (0.15) in place of the lowest -> red."""
    data = sc.sigma_file(tmp_path / "c.nc", 10.0, [0.0] * 3, sigma=sc.UNEVEN,
                         u=[0.9, 0.8, 0.7, 0.6, 0.5, 0.2])
    _assert_stress(tmp_path, _tau(0.2, 0.25), data, 10.0)


def test_the_column_at_the_end_of_the_step(tmp_path):
    """The surface rises from 0 to 2 m in the second step over a bed at 2 m: ``z_b`` is 5 % of 4 m,
    not of 2 m (a stress 27 % larger).  Mutant: ``z_b`` of the depth at rest -> red."""
    data = sc.sigma_file(tmp_path / "c.nc", 2.0, [0.0, 0.0, 2.0], u=[0.3] * 10)
    assert _tau(0.3, 0.1) > 1.25 * _tau(0.3, 0.2)
    _assert_stress(tmp_path, _tau(0.3, 0.2), data, 2.0)


@pytest.mark.parametrize("uv_vertical", ["layer", "linear"])
def test_a_drag_coefficient_on_sigma(uv_vertical, tmp_path):
    """``drag_coefficient`` in place of the roughness: ``rho C_d U**2`` with the speed of the
    lowest layer, 0.3 m/s below 0.6 m/s, also where the tracks read the velocity linear in depth.
    Mutant: the drag of a roughness of 0 -> red."""
    data = sc.sigma_file(tmp_path / "c.nc", 10.0, [0.0] * 3, u=[0.6] * 9 + [0.3])
    _assert_stress(tmp_path, 1025.0 * 0.004 * 0.09, data, 10.0, _block(drag_coefficient=0.004),
                   mode={"uv_vertical": uv_vertical})


# ---------------------------------------------------------------------------
# rate, height, rest
# ---------------------------------------------------------------------------

def test_decay_and_rest_under_a_rising_surface(tmp_path):
    """2000 grains rest under 0.3 m/s while the water rises from 2 m to 4 m; none comes back.  After
    each step ``N0 exp(-sum r dt)`` still rest, within 4 standard deviations, with ``r`` of the
    column at the end of the step; those at rest lie at ``H - z0b_min``; those just lifted at the
    height of the second uniform above it.
    Mutants: ``z_b`` of the depth at rest -> red; the height taken from ``H`` -> red."""
    n, eta, rate = 2000, np.linspace(-1.0, 1.0, 13), 3.0e-4
    data = sc.sigma_file(tmp_path / "c.nc", 3.0, eta, u=[0.3] * 10)
    t = base._records(_run(tmp_path / "run", data, sc.seed_rows([3.0] * n),
                           _block(0.12, rate), seed=11, steps=12))
    st, H = t["status"], 3.0 + eta[1:]
    assert (st[:, 0] == SETTLED).all()
    r = np.array([rate * (_tau(0.3, 0.05 * h) / 0.12 - 1.0) for h in H])
    assert (r > 0.0).all() and r.max() > 1.3 * r.min()
    p = np.exp(-600.0 * np.concatenate([[0.0], np.cumsum(r[1:])]))
    resting = (st == SETTLED).sum(axis=0)
    assert (np.abs(resting - n * p) <= 4.0 * np.sqrt(n * p * (1.0 - p))).all(), (resting, n * p)
    bed = np.broadcast_to(H - Z0B_MIN, st.shape)
    np.testing.assert_allclose(t["z"][st == SETTLED], bed[st == SETTLED], rtol=0, atol=1e-12)
    back = base._back(st)
    assert back.any()
    for i, k in np.argwhere(back)[::20]:
        _u1, u2 = ops.rng_uniform_pair(11, 0, int(i), int(k), ops.comp_code(0, 2, 32))
        assert t["z"][i, k] == pytest.approx(max(bed[i, k] - u2, 0.0), rel=0, abs=1e-6)


@pytest.mark.parametrize("lifts", [False, True])
def test_a_resting_grain_under_a_tide_in_the_crossings(lifts, tmp_path):
    """Grains rest at 9.9 m and 11.9 m in turn as the surface rises and falls by 2 m.  In a run
    whose grains may be lifted the way of a grain with its bed through 11 m counts in
    ``horizon_crossings`` and ``face_transports``, as its lift would; without ``resuspend`` a grain
    at rest is in no crossing, as in every release before the key existed.
    Mutant: a step begun at rest counted in every run -> red."""
    from kelp.statistics.read import open_statistics
    items = {"grids": {"g": {"lonlat": {"lon": [0.0, 10.0, 10.0], "lat": [-5.0, 5.0, 10.0]}}},
             "depth_bins": {"layers": [0.0, 11.0, 60.0]},
             "items": [{"name": "faces", "type": "face_transports", "grid": "g", "by": [],
                        "faces": ["down"], "vertical": {"depth_bins": "layers"}},
                       {"name": "horizon", "type": "horizon_crossings", "depth": 11.0,
                        "by": ["direction"]}]}
    data = sc.sigma_file(tmp_path / "c.nc", 10.0, [0.0, 0.0, 2.0, 0.0, 2.0], u=[0.3] * 10)
    section = base._section(1.0e-3, _block(1.0e6) if lifts else None)
    cfg = sc.sigma_config(tmp_path / "run", data, sc.seed_rows([9.9] * 3), section, steps=4,
                          output="out.zarr")
    doc = yaml.safe_load(cfg.read_text())
    doc["statistics"] = items
    cfg.write_text(yaml.safe_dump(doc))
    base._run(cfg)
    t = base._records(cfg.parent / "out.zarr")
    assert (t["status"] == SETTLED).all()
    np.testing.assert_allclose(t["z"][0], [9.9, 11.9, 9.9, 11.9], rtol=0, atol=1e-9)
    store = open_statistics(str(cfg.parent / "out_stats.zarr"))
    assert store.items["horizon"]["count"].values.tolist() == ([6, 3] if lifts else [0, 0])
    down = store.items["faces"]["down"].sum(["lat", "lon"]).values.tolist()
    assert down == ([0, 3, 0] if lifts else [0, 0, 0])


def test_a_dry_column_lifts_nothing(tmp_path):
    """The surface falls below the bed for three records and rises again: at ``H = Dmin`` no grain
    leaves, whatever the current; at 0.6 m the first ones do.  Both ways to the stress.
    Mutant: ``wet`` always true -> red."""
    eta = [0.0, 0.0, -1.8, -2.5, -1.5, -1.4, -1.4]         # depth 2 m: H 2, 2, Dmin x 3, 0.6, 0.6
    data = sc.sigma_file(tmp_path / "c.nc", 2.0, eta, u=[1.0] * 10)
    for name, way in (("rough", {"roughness": SAND}), ("drag", {"drag_coefficient": 0.0025})):
        still = _run(tmp_path / f"{name}_still", data, sc.seed_rows([2.0] * 40),
                     _block(1.0e6, **way), steps=6)
        assert (base._records(still)["status"] == SETTLED).all()
        # the first step settles; every later wet one lifts all that rest
        t = base._records(_run(tmp_path / name, data, sc.seed_rows([2.0] * 40), _block(0.12, **way),
                               steps=6, time_={"start_time_idx": 1, "n_steps": 5}))
        st = t["status"]
        assert (st[:, :3] == SETTLED).all() and (st[:, 3] == ALIVE).all(), st[0]
        np.testing.assert_allclose(t["z"][:, :3], DMIN - Z0B_MIN, rtol=0, atol=1e-12)


def test_below_the_threshold_nothing_changes(tmp_path):
    """With the threshold 0.1 % above the stress and an enormous rate every record equals the run
    without the block, and no lift is counted.  Mutant: ``abs(tau/tau_c - 1)`` -> red."""
    data = sc.sigma_file(tmp_path / "c.nc", 10.0, [0.0, 0.5, 0.0, -0.5] * 4, u=[0.3] * 10)
    seeds, got = sc.seed_rows([7.0, 9.0, 9.8, 10.0]), {}
    most = 1.001 * _tau(0.3, 0.05 * 9.5)
    for name, block in (("off", None), ("on", _block(most))):
        got[name] = _run(tmp_path / name, data, seeds, block, w_sink=5.0e-3, steps=12)
    off, on = (base._records(got[k]) for k in ("off", "on"))
    assert (off["status"][:, -1] == SETTLED).all()
    for k, want in off.items():
        np.testing.assert_array_equal(on[k], want, err_msg=k)
    assert (base._lifts(got["on"]) == 0).all()


# ---------------------------------------------------------------------------
# waves
# ---------------------------------------------------------------------------

def _waves(folder, hs, tz=4.0):
    path = sd._latlon_file(folder / "waves.nc", 3600.0 * np.arange(2), {"hs": hs, "tm02": tz},
                           {"hs": "m", "tm02": "s"}, lon=np.arange(3.0, 7.1, 0.5),
                           lat=np.arange(-2.0, 2.1, 0.5))
    return {"waves": sd.stream(path, {"hs": "hs", "tm02": "tm02"})}


def _wave_block(critical_stress=COLUMN, **more):
    return _block(critical_stress, waves={"stream": "waves", "grain_diameter": 2.0e-4}, **more)


def test_waves_see_the_whole_depth(tmp_path):
    """Breaking waves over a bed at 1 m with the surface at 0.5 m: the height is 0.6 of the depth
    of the water, 1.5 m, not of the 1.4 m down to where the grain rests (a stress 5 % smaller).
    The current adds the stress of its roughness.
    Mutants: the depth of the waves ``z_bot`` -> red; the current with the drag 0.0025 -> red."""
    data = sc.sigma_file(tmp_path / "c.nc", 1.0, [0.5] * 3, u=[0.4] * 10, t0="2005-01-01 00:00:00")
    waves, current = wave._tau(1.5, hs=2.0), _tau(0.4, 0.075)
    assert waves > 1.03 * wave._tau(1.4, hs=2.0)
    want = current * (1.0 + 1.2 * (waves / (current + waves)) ** 3.2) + waves
    _assert_stress(tmp_path, want, data, 1.5, _wave_block(), streams=_waves(tmp_path, 2.0))


def test_a_calm_sea_is_a_run_without_waves(tmp_path):
    """Waves of height 0 give the records of the run without the block ``waves``, draw for draw.
    Mutant: another stream of draws in one of the two kernels -> red."""
    data = sc.sigma_file(tmp_path / "c.nc", 5.0, [0.0, 1.0] * 6, u=[0.3] * 10,
                         t0="2005-01-01 00:00:00", record_dt=300.0)
    seeds, got = sc.seed_rows([5.0] * 60), {}
    for name, block, streams in (("waves", _wave_block(0.12, rate=1.0e-3), _waves(tmp_path, 0.0)),
                                 ("current", _block(0.12, 1.0e-3), None)):
        got[name] = base._records(_run(tmp_path / name, data, seeds, block, w_sink=2.0e-3, dt=300.0,
                                       steps=11, streams=streams))
    assert base._back(got["waves"]["status"]).any()
    for k, want in got["current"].items():
        np.testing.assert_array_equal(got["waves"][k], want, err_msg=k)


# ---------------------------------------------------------------------------
# cut runs, shards, threads
# ---------------------------------------------------------------------------

def _cycle(folder, data):
    """60 grains that rest and are lifted several times in 40 steps under a tide."""
    at = [sc.IN_TRIANGLE, sc.IN_QUAD] * 30
    return sc.sigma_config(folder, data, sc.seed_rows([4.0] * 60, at=at),
                           base._section(2.0e-3, _block(0.12, 1.0e-3, height=3.0), seed=5),
                           dt=300.0, steps=40, output="out.zarr")


def _tide(tmp_path):
    return sc.sigma_file(tmp_path / "c.nc", 4.0, np.sin(np.arange(21) / 3.0), u=[0.3] * 10)


def test_a_cut_run_equals_the_whole(tmp_path):
    """A run cut in the middle equals the run in one piece byte for byte, the restart files too.
    Mutant: the ``post_step`` kernels called with the step of the leg -> red."""
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    from tests import _resume_helpers as rh
    data = _tide(tmp_path)
    whole = cr.run(_cycle(tmp_path / "whole", data))
    back = base._back(cr.traj_arrays(whole["traj"])["status"])
    np.testing.assert_array_equal(base._lifts(whole["traj"]), back.sum(axis=1))
    assert back[:, :20].any() and back[:, 20:].any()
    cfg = _cycle(tmp_path / "legs", data)
    assert [main(["run", str(cfg), "--resume", "--stop-every", "20"]) for _ in range(2)] == [
        EXIT_BUDGET, 0]
    traj, _stats, restart = rh._discover_outputs(tmp_path / "legs")
    rh.assert_stores_bitwise(traj, whole["traj"], skip_attrs=("kelp_run_record",), label="cut")
    cr.assert_same(cr.restart_arrays(restart), cr.restart_arrays(whole["restart"]), "restart")


@pytest.mark.chain
def test_shards_and_threads_equal_the_whole(tmp_path):
    """Two shards merged, and a run on one thread, equal the whole run byte for byte.
    Mutant: the ``post_step`` kernels called without the particle offset -> red."""
    import numba
    if str(base.REPO / "utils") not in sys.path:
        sys.path.insert(0, str(base.REPO / "utils"))
    import concat_trajectories
    import split_seeds
    from tests import _resume_helpers as rh
    data, before = _tide(tmp_path), numba.get_num_threads()
    try:
        numba.set_num_threads(min(4, numba.config.NUMBA_NUM_THREADS))
        whole = cr.run(_cycle(tmp_path / "whole", data))["traj"]
        numba.set_num_threads(1)
        one = cr.run(_cycle(tmp_path / "one", data))["traj"]
    finally:
        numba.set_num_threads(before)
    rh.assert_stores_bitwise(one, whole, skip_attrs=("kelp_run_record",), label="threads")
    doc = yaml.safe_load((tmp_path / "whole" / "config.yaml").read_text())
    (tmp_path / "shards").mkdir()
    split_seeds.main([str(tmp_path / "whole" / "seeds.dat"), "--shards", "2",
                      "--outdir", str(tmp_path / "shards")])
    parts = []
    for k, seeds in enumerate(sorted((tmp_path / "shards").glob("seeds_shard*.dat"))):
        part, folder = copy.deepcopy(doc), tmp_path / f"shard_{k}"
        folder.mkdir()
        part["data"].update(inicloud=str(seeds), output_path=str(folder / "out.zarr"))
        (folder / "config.yaml").write_text(yaml.safe_dump(part))
        parts.append(cr.run(folder / "config.yaml")["traj"])
        assert base._lifts(parts[-1]).any()
    merged = tmp_path / "merged.zarr"
    concat_trajectories.main([str(merged), *map(str, parts)])
    rh.assert_stores_bitwise(merged, whole, skip_attrs=("kelp_run_record", "sharded_from"),
                             label="shards")


# ---------------------------------------------------------------------------
# the declaration, the refusals, the log
# ---------------------------------------------------------------------------

def test_declaration(tmp_path):
    """On sigma the velocity is that of ``column_bottom`` and no depth is carried for it; the
    canonical block holds the one key given.
    Mutant: the depth of the z-level run declared too -> red."""
    load = lambda **kw: registry.resolve_config(base._load(    # noqa: E731
        tmp_path, base._section(resuspend=base._resuspend(**kw)), mesh="fesomc")).modules[0]
    m = load(roughness=SAND)
    assert m.capability.row_id == "buoyancy_resuspend_sigma" and m.capability.allowed
    assert [p.name for p in m.properties] == ["buoyancy_n_lifts", "w_sink"]
    assert m.kernels[-1].function is bu.resuspend_sigma
    assert m.config["resuspend"] == {"critical_stress": 0.12, "rate": 1.0e-3, "height": 1.0,
                                     "roughness": SAND}
    assert load(drag_coefficient=0.004).config["resuspend"] == {
        "critical_stress": 0.12, "rate": 1.0e-3, "height": 1.0, "drag_coefficient": 0.004}


@pytest.mark.parametrize("mesh, block, text", [
    ("fesomc", {}, "resuspend: on a sigma mesh .* valid: resuspend.roughness .*, or "
                   "resuspend.drag_coefficient"),
    ("fesom2", {"roughness": SAND}, "resuspend.roughness: .* only on sigma meshes and on layers that follow .* valid: "
                                    "resuspend.drag_coefficient"),
    ("fesomc", {"roughness": SAND, "drag_coefficient": 0.0025},
     "resuspend: drag_coefficient and roughness are two ways .* valid: one of the two"),
    ("fesomc", {"roughness": 0.0}, "resuspend.roughness: 0.0; valid: a finite number > 0"),
])
def test_refused(mesh, block, text, tmp_path):
    """The way to the stress is one key, given where the mesh needs it, at the load of the
    configuration (so in ``kelp info`` too).  Mutant: any of the checks dropped -> red."""
    with pytest.raises(ValueError, match=f"^modules.buoyancy: {text}"):
        base._load(tmp_path, base._section(resuspend=base._resuspend(**block)), mesh=mesh)


def test_a_cut_lowest_layer_is_refused(tmp_path):
    """``mode.max_levels`` that leaves out the lowest layer stops the run and ``kelp info`` before
    any output; one that keeps it does not.
    Mutant: the check dropped -> red (the velocity of a layer in the water taken for the bed)."""
    from tests._info_refusal import info_error
    data = sc.sigma_file(tmp_path / "c.nc", 10.0, [0.0] * 3, u=[0.3] * 10)
    for levels in (10, 11):
        cfg = sc.sigma_config(tmp_path / str(levels), data, sc.seed_rows([10.0]),
                              base._section(resuspend=_block(0.12)), mode={"max_levels": levels})
        if levels == 11:
            base._run(cfg)
            continue
        with pytest.raises(ValueError, match="resuspend: needs the velocity of the lowest layer, "
                                             "which mode.max_levels cuts off; valid: "
                                             "mode.max_levels: null"):
            base._run(cfg)
        assert "mode.max_levels cuts off" in info_error(cfg)
        assert sorted(p.name for p in cfg.parent.iterdir()) == ["config.yaml", "seeds.dat"]


@pytest.mark.parametrize("depth, warned", [(80.0, False), (120.0, True)])
def test_the_threshold_in_the_log(depth, warned, tmp_path, capfd):
    """``kelp info`` gives the speed of the lowest layer at the threshold, the drag and the height
    at the median depth, and warns where that height is above 5 m; the store names the roughness.
    Mutants: the default drag in the line -> red; the limit on the thickness -> red (80 m)."""
    from kelp.cli.main import main
    data = sc.sigma_file(tmp_path / "c.nc", depth, [0.0] * 3, u=[0.3] * 10)
    cfg = sc.sigma_config(tmp_path / "run", data, sc.seed_rows([depth]),
                          base._section(resuspend=_block(0.12)))
    z_b = 0.05 * depth
    cd = (0.4 / math.log(1.0 + z_b / SAND)) ** 2
    assert main(["info", str(cfg)]) == 0
    text = capfd.readouterr().out
    line = [x for x in text.splitlines() if "resuspend: grains leave" in x]
    assert len(line) == 1
    for part in (f"exceeds {100.0 * math.sqrt(0.12 / (1025.0 * cd)):.3g} cm/s",
                 f"drag coefficient {cd:.3g}", f"median depth {depth:.3g} m", f"{z_b:.3g} m above",
                 "m counts as dry"):
        assert part in line[0], (part, line[0])
    said = f"the middle of the lowest layer is {z_b:.3g} m above the bed at the median depth"
    assert (said in text) == warned
    assert any(said in w for w in base._run(cfg)) == warned
    with xr.open_dataset(tmp_path / "run" / "out.nc", decode_times=False) as ds:
        assert ds.attrs["buoyancy_resuspend_roughness_m"] == SAND
        assert "buoyancy_resuspend_drag_coefficient" not in ds.attrs


# ---------------------------------------------------------------------------
# what a user is told before the run
# ---------------------------------------------------------------------------

def _told(folder, capfd, block, *, kv=None, w_sink=2.0e-3, columns=((0.0,),), **numerics):
    """What ``kelp info`` prints and warns of a run in 10 m of water; ``kv``: its field, m2/s;
    ``columns``: the seed columns from 7 on, one value per grain."""
    from kelp.cli.main import main
    folder.mkdir()
    data = sc.sigma_file(folder / "c.nc", 10.0, [0.0] * 3, u=[0.3] * 10)
    if kv is not None:
        ds = xr.load_dataset(data, decode_times=False)
        ds["Kv"] = ("time", "node", "sigma"), np.broadcast_to(kv, (3, 9, 11)).copy()
        data.unlink()
        ds.to_netcdf(data)
        numerics["diffusion"] = {"enabled": True, "az_enabled": True, "var_az": "Kv"}
    seeds = sc.seed_rows([10.0] * len(columns[0]), columns=columns)
    cfg = sc.sigma_config(folder / "run", data, seeds,
                          base._section(w_sink, resuspend=block), numerics=numerics)
    assert main(["info", str(cfg)]) == 0
    return " ".join("".join(capfd.readouterr()).split())


def test_a_roughness_in_millimetres_is_named(tmp_path, capfd):
    """0.4 is taken for millimetres, the 6 mm of rippled sand are not.
    Mutant: the limit at 1 m."""
    said = "it is in metres, not millimetres"
    assert "resuspend.roughness 0.4 m is more than that of any sand" in _told(
        tmp_path / "mm", capfd, _block(0.12, roughness=0.4))
    assert said not in _told(tmp_path / "ripples", capfd, _block(0.12, roughness=6.0e-3))


def test_the_plane_under_the_grains_is_named(tmp_path, capfd):
    """Every way to the depth of the water at a grain but ``barycentric`` gives a warning that
    names it, the default among them.
    Mutants: the context without the option of the run; the warning for ``leastsq`` only."""
    said = "grains rest above or below the bed of the mesh"
    text = _told(tmp_path / "plane", capfd, _block(0.12))
    assert said in text and "w_interp: leastsq" in text
    for way in ("nearest", "idw"):
        text = _told(tmp_path / way, capfd, _block(0.12), w_interp=way)
        assert said in text and f"w_interp: {way}" in text
    assert said not in _told(tmp_path / "bed", capfd, _block(0.12), w_interp="barycentric")


def test_the_size_of_the_mixing_is_told(tmp_path, capfd):
    """The median and the largest value of the field; a field that lifts a grain of 2 mm/s by less
    than 10 cm (largest value below 2e-4 m2/s) gives a warning.
    Mutants: the median with the zeros at the surface and the bed; the speed left out."""
    shape = np.array([0.0, 1, 2, 3, 4, 5, 4, 3, 2, 1, 0]) / 5
    said = "as good as no vertical mixing"
    text = _told(tmp_path / "mixed", capfd, _block(0.12), kv=0.02 * shape)
    assert "vertical mixing: Kv in the first record: median 0.012, largest 0.02 m2/s" in text
    assert said not in text
    assert said in _told(tmp_path / "still", capfd, _block(0.12), kv=1.9e-4 * shape)
    assert said not in _told(tmp_path / "slow", capfd, _block(0.12), kv=1.9e-4 * shape, w_sink=1.0e-3)


def test_the_grains_that_the_mixing_cannot_hold_are_counted(tmp_path, capfd):
    """Sand (15 mm/s), silt and mud in one seed file: the field holds all but the sand.
    Mutant: only the slowest grain looked at."""
    text = _told(tmp_path / "classes", capfd, _block(0.12), kv=np.full(11, 1.9e-4), w_sink=COLUMN,
                 columns=[[0.015, 1.8e-3, 5.0e-4]])
    assert "as good as no vertical mixing for 1 of 3 particles" in text
