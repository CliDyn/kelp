"""The pure-ice step in a configured run: dispatch, the loop, the post-step
evaluation and the preflight of the ice data.

- ``euler_step`` / ``rk2_step`` / ``rk4_step`` with ``ice=`` run the masked
  ice step (2-D, node layout, barycentric, no PCHIP bundle, no diffusion;
  anything else refused); ``rk45_step`` has none; ``ice=None`` changes
  nothing.
- The loop of a run with a masked primary field: the ice step, the beaching
  hook, the end-of-step evaluation (concentration, ice speed, coastal flag at
  the post-hook position and the step-end time), then the ``post_step``
  kernels with the eight pure-ice inputs and the resolver.  Discrete mode
  keeps the step's record pair even when a record is a little shorter than
  ``dt``.
- The preflight of every realization's own window, before any output and in
  ``kelp info``: node-layout velocities, the cadence on the source stamps and
  the bounds, the cumulative discrete clock (in place of the whole-axis check
  of ocean runs), the units, the frame, and the step-length warning read on
  the start record with the concentration.

The test module ``masked`` (``tests/_module_masked.py``) proposes ``RETIRED``
with the reason ``ICE_ABSENT`` on an all-masked step and keeps the last valid
end-of-step concentration in ``seen_conc``.  Only synthetic files in
``tmp_path``: FESOM2 node stores on a lon/lat patch at 70-72 N (0.5 degree
nodes), HEALPix nside-16 stores.
"""
from __future__ import annotations

import copy
import io
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from kelp.engine import registry
from tests._interval_warning import interval_warnings
from tests._module_masked import Masked
from tests._sea_ice_meshes import lonlat_mesh
from tests._sea_ice_synth import (healpix_ice_seeds, healpix_ice_set, pixel_field,
                                  sea_ice_yaml, write_fesom2_mesh, write_seeds)

DAY = 86400.0
#: the stamp of a daily mean in the synthetic stores (23:15)
STAMP = 83700.0


@pytest.fixture
def masked(monkeypatch):
    """The test module ``masked`` registered for the test only."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(Masked)
    return monkeypatch


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


class _Stop(Exception):
    pass


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

#: ``on_failure`` beaching with every anchor in coastal context
_BEACH = {"enabled": True, "criteria": ["on_failure"], "zone_depth": 5000.0}


def _patch():
    """A 5 x 5 node patch, 0-2 E, 70-72 N."""
    return lonlat_mesh(0.0, 2.0, 70.0, 72.0, 0.5)


def _field_rows(value, n_records, n_nodes):
    out = np.empty((n_records, n_nodes), dtype=np.float64)
    for k in range(n_records):
        row = value(k) if callable(value) else value
        out[k] = np.broadcast_to(np.asarray(row, dtype=np.float64), (n_nodes,))
    return out


def _stamped_file(path, mesh, stamps, fields, *, epoch="2005-01-01 00:00:00",
                  dims=None, bounds=None):
    """One FESOM2 file (float64) on the record times ``stamps`` (s since
    ``epoch``); ``fields`` maps a name to a number, an array or ``f(k)``;
    ``dims`` maps a name to its space dimension (default ``nod2``)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = len(stamps)
    data = {}
    for name, value in fields.items():
        dim = (dims or {}).get(name, "nod2")
        size = mesh.n_elements if dim == "elem" else mesh.n_nodes
        data[name] = (("time", dim), _field_rows(value, n, size))
    tattrs = {"units": f"seconds since {epoch}", "calendar": "standard"}
    coords = {"time": ("time", np.asarray(stamps, dtype=np.float64), tattrs)}
    ds = xr.Dataset(data, coords=coords)
    if bounds is not None:
        ds["time_bnds"] = (("time", "nbnd"), np.asarray(bounds, dtype=np.float64))
        ds["time"].attrs["bounds"] = "time_bnds"
    ds.to_netcdf(p)
    return p


def _case(tmp_path, mesh, stamps, fields, *, seeds, dims=None, bounds=None,
          name="data.nc", **sections):
    """A FESOM2 single-file pure-ice case: the mesh diagnostic, one data file,
    the seeds and the configuration (module ``masked``)."""
    tmp = Path(tmp_path)
    mesh_path = write_fesom2_mesh(tmp / "mesh", mesh)
    data = _stamped_file(tmp / name, mesh, stamps, fields, dims=dims, bounds=bounds)
    seed_path = write_seeds(tmp / "seeds.dat", seeds)
    sec = {"mesh": {"type": "fesom2", "meshpath": str(mesh_path)},
           "data": {"ncinput": str(data), "inicloud": str(seed_path)},
           "modules": {"masked": {"conc_var": "a_ice"}}}
    for key, value in sections.items():
        if key in sec and key != "modules" and isinstance(value, dict):
            merged = dict(sec[key])
            merged.update(value)
            sec[key] = merged
        else:
            sec[key] = value
    return sea_ice_yaml(tmp, **sec)


def _daily(n, first=0):
    return (np.arange(n, dtype=np.float64) + first) * DAY + STAMP


def _load(path):
    from kelp.core.config import load_config
    return load_config(str(path))


def _run(path):
    import kelp.tracking as tracking
    return tracking.run_tracking(_load(path))


def _out(tmp_path):
    with xr.open_dataset(Path(tmp_path) / "out.nc") as ds:
        return ds.load()


def _info(cfg_path):
    from kelp.cli.main import main
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = main(["info", str(cfg_path)])
    return rc, out.getvalue(), err.getvalue()


def _quiet():
    """Warnings of the synthetic stores that do not matter here."""
    warnings.filterwarnings("ignore", message=".*the ice moves more than half.*")


# ---------------------------------------------------------------------------
# 1. the step functions
# ---------------------------------------------------------------------------

def _node_field(mesh, u, v, a, *, layout="node"):
    from kelp.core.io import VelocityField
    n = mesh.n_nodes if layout == "node" else mesh.n_elements
    return VelocityField(u=np.full(n, float(u)), v=np.full(n, float(v)), eta=np.zeros(n),
                         uv_layout=layout, scalars={"a_ice": np.full(mesh.n_nodes, float(a))})


def _state(lons, lats, mesh):
    from kelp.core.mesh import find_nearest_nodes
    from kelp.core.particles import make_state
    st = make_state(np.asarray(lons, dtype=np.float64), np.asarray(lats, dtype=np.float64))
    return st.replace(failure_reason=np.zeros(st.n_particles, dtype=np.int8),
                      nearest_node=find_nearest_nodes(mesh, st.lon, st.lat))


def test_step_functions_validate_ice():
    """Direct calls of the step functions with ``ice=`` on the 0-2 E,
    70-72 N patch (uniform 0.1, 0.05 m/s, concentration 0.9, two particles):
    a 3-D field, element-layout velocities, ``uv_interp="leastsq"``, a PCHIP
    bundle and diffusion arguments are each refused naming the condition;
    ``rk45_step`` has no pure-ice step.  ``rk2_step(..., ice=args)`` returns
    exactly what ``ice_step_2d(..., order=2)`` returns; ``ice=None`` returns
    the same arrays (byte for byte) as the call without the keyword.

    Mutant: the ``uv_interp`` refusal dropped -> red (``DID NOT RAISE``)."""
    from kelp.core.io import VelocityField
    from kelp.numerics.ice_drift import IceStepArgs, ice_step_2d
    from kelp.numerics.integrators import euler_step, rk2_step, rk4_step, rk45_step
    mesh = _patch()
    a = _node_field(mesh, 0.1, 0.05, 0.9)
    b = _node_field(mesh, 0.1, 0.05, 0.9)
    st = _state([1.0, 0.7], [71.0, 70.6], mesh)
    ice = IceStepArgs.make(2, "a_ice", 0.01, 1.0, False)
    kw = dict(uv_interp="barycentric", vel_next=b, dt_to_next=DAY)

    three_d = VelocityField(u=np.full((2, mesh.n_nodes), 0.1), v=np.zeros((2, mesh.n_nodes)),
                            eta=np.zeros(mesh.n_nodes), w=np.zeros((3, mesh.n_nodes)),
                            uv_layout="node", scalars={"a_ice": np.full(mesh.n_nodes, 0.9)})
    cases = [
        ((three_d,), {}, "2-D only"),
        ((_node_field(mesh, 0.1, 0.0, 0.9, layout="element"),), {}, "node-layout"),
        ((a,), {"uv_interp": "leastsq"}, "uv_interp='leastsq'"),
        ((a,), {"recon": ("bundle",)}, "PCHIP"),
        ((a,), {"diffusion": object()}, "diffusion"),
    ]
    for fn in (euler_step, rk2_step, rk4_step):
        for (vel,), extra, text in cases:
            args = dict(kw)
            args.update(extra)
            with pytest.raises(ValueError, match=r"ice: .*" + text.replace("(", r"\(")
                               .replace(")", r"\)")):
                fn(st, vel, mesh, 3600.0, 1.0, ice=ice, **args)
    with pytest.raises(ValueError, match="rk45 has no pure-ice step"):
        rk45_step(st, a, mesh, 3600.0, 1.0, ice=ice, uv_interp="barycentric")

    got = rk2_step(st, a, mesh, 3600.0, 1.0, ice=ice, **kw)
    ref_ice = IceStepArgs.make(2, "a_ice", 0.01, 1.0, False)
    ref = ice_step_2d(st, a, b, DAY, mesh, 3600.0, 1.0, ref_ice, 2)
    for name in ("lon", "lat", "status", "nearest_node", "u", "v", "failure_reason"):
        np.testing.assert_array_equal(getattr(got, name), getattr(ref, name), err_msg=name)
    np.testing.assert_array_equal(ice.conc0, ref_ice.conc0)

    for fn in (euler_step, rk2_step, rk4_step):
        plain = fn(st, a, mesh, 3600.0, 1.0, **kw)
        none = fn(st, a, mesh, 3600.0, 1.0, ice=None, **kw)
        for name in ("lon", "lat", "status", "nearest_node", "u", "v"):
            assert getattr(plain, name).tobytes() == getattr(none, name).tobytes(), name


# ---------------------------------------------------------------------------
# 2-5, 9: the loop
# ---------------------------------------------------------------------------

def _run_mesh(config):
    """The mesh and the opened dataset of a configured run, built as the run
    builds them (the exact nearest-node anchor, the grid-hash cell rule)."""
    from kelp.core.mesh import apply_grid_hash_cell_rule, set_exact_nearest
    from kelp.readers import _open_run_dataset, get_reader
    reader = get_reader(config.mesh.type)
    mesh = reader.load_mesh(config.mesh)
    set_exact_nearest(mesh, bool(getattr(config.mesh, "exact_nearest", False)))
    apply_grid_hash_cell_rule(mesh, getattr(config.mesh, "grid_hash_cell_rule", "occupancy"))
    ds = _open_run_dataset(reader, mesh, config, extra_vars=("a_ice",))
    return reader, mesh, ds


def test_masked_run_moves_with_ice(tmp_path, masked):
    """A configured RK2 run (daily records, ``dt`` one day, temporal
    interpolation, ``time_averaging: mean``) on ice drifting east and north
    (``uice = 0.02 + 0.01 lon``, ``vice`` 0.01 m/s) with the concentration
    0.9 except 0.005 (below the floor) on the node column at 1.5 E, two
    particles: every recorded position equals a loop of ``ice_step_2d`` over
    the same records (record ``k`` to ``k + 1``, ``dt_to_next`` one day; bit
    for bit), ``vel_u``, ``vel_v`` are the stage-1 masked velocity of each
    step, the particles stay ``ALIVE``; ``seen_conc`` is the concentration
    at the end point: 0.9 for the second particle, between 0.005 and 0.9 for
    the first (its element touches the masked column).

    Mutant: the loop without ``ice=`` (the ocean barycentric step) -> red
    (the masked column moves the first particle differently)."""
    from kelp.core.particles import ParticleStatus
    from kelp.numerics.ice_drift import IceStepArgs, ice_step_2d
    mesh0 = _patch()
    seeds = [(1.2, 71.1), (0.7, 70.6)]
    stamps = _daily(6)
    lon = np.asarray(mesh0.nodes_lon)
    conc = np.where(np.abs(lon - 1.5) < 1e-9, 0.005, 0.9)
    cfg = _case(tmp_path, mesh0, stamps, {"uice": 0.02 + 0.01 * lon, "vice": 0.01,
                                          "a_ice": conc},
                seeds=seeds, time={"start_time_idx": 0, "n_steps": 3})
    _run(cfg)
    out = _out(tmp_path)
    config = _load(cfg)
    reader, mesh, ds = _run_mesh(config)
    try:
        st = _state([s[0] for s in seeds], [s[1] for s in seeds], mesh)
        ice = IceStepArgs.make(2, "a_ice", 0.01, 1.0, False)
        for k in range(3):
            a = reader.read_velocities(ds, k, mesh, config.mode, sample_vars=["a_ice"])
            b = reader.read_velocities(ds, k + 1, mesh, config.mode, sample_vars=["a_ice"])
            st = ice_step_2d(st, a, b, DAY, mesh, DAY, 1.0, ice, 2)
            np.testing.assert_array_equal(out["lon"].values[:, k], st.lon)
            np.testing.assert_array_equal(out["lat"].values[:, k], st.lat)
            np.testing.assert_array_equal(out["vel_u"].values[:, k], st.u)
            np.testing.assert_array_equal(out["vel_v"].values[:, k], st.v)
    finally:
        ds.close()
    assert (out["status"].values == int(ParticleStatus.ALIVE)).all()
    seen = out["seen_conc"].values
    assert seen[1] == 0.9 and 0.005 < seen[0] < 0.9


def _conc_steps(k_end_low):
    """A concentration of 0.9 up to record ``k_end_low - 1`` and 0.005 from
    record ``k_end_low`` on (below the floor 0.01)."""
    return lambda k: 0.9 if k < k_end_low else 0.005


def test_discrete_end_record_rule(tmp_path, masked):
    """Daily records, the concentration 0.9 at record 0 and 0.005 from
    record 1 on (uniform), ``uice`` 0.02 m/s.  Discrete mode (``dt`` one day,
    RK2): every stage reads the end-of-step record, so the first step is
    all-masked: the particle ends as ``RETIRED`` with the reason
    ``ICE_ABSENT`` at its start position, with ``seen_conc`` never written
    (NaN), through the test module's proposal.  The same field with temporal
    interpolation and ``dt = 3600`` s (three steps): the stage masks blend
    0.9 towards 0.005 over the day, so the particle moves east under the
    mask, stays ``ALIVE`` and ``seen_conc`` is the blended concentration at
    the end of the third step, 0.9 - 0.895 * 3/24.

    Mutant: discrete stages reading the step's own record -> red (the
    particle moves)."""
    from kelp.core.particles import ParticleStatus, StatusReason
    mesh = _patch()
    fields = {"uice": 0.02, "vice": 0.0, "a_ice": _conc_steps(1)}
    seeds = [(1.0, 71.0)]
    d = tmp_path / "discrete"
    cfg = _case(d, mesh, _daily(5), fields, seeds=seeds,
                numerics={"temporal_interp": False}, time={"start_time_idx": 0, "n_steps": 2})
    _run(cfg)
    out = _out(d)
    assert out["status"].values[0, 0] == int(ParticleStatus.RETIRED)
    assert out["failure_reason"].values[0, 0] == int(StatusReason.ICE_ABSENT)
    assert out["lon"].values[0, 0] == 1.0 and out["lat"].values[0, 0] == 71.0
    assert np.isnan(out["seen_conc"].values[0])

    i = tmp_path / "interp"
    cfg = _case(i, mesh, _daily(5), fields, seeds=seeds,
                numerics={"temporal_interp": True, "dt": 3600.0},
                time={"start_time_idx": 0, "n_steps": 3})
    _run(cfg)
    out = _out(i)
    assert (out["status"].values[0] == int(ParticleStatus.ALIVE)).all()
    assert out["lon"].values[0, -1] > 1.0
    want = 0.9 + (0.005 - 0.9) * 3.0 / 24.0
    assert abs(out["seen_conc"].values[0] - want) < 1e-12


def test_post_eval_inputs_reach_kernel(tmp_path, masked):
    """A concentration linear in longitude, latitude and time (node values
    ``0.3 + 0.02 lon + 0.03 (lat - 70) + 0.04 k`` at record ``k``, float64
    store), uniform ice (0.05, 0.02 m/s), RK2 with temporal interpolation,
    ``dt = 5000`` s, four steps from record 0: ``seen_conc`` equals that
    function at the recorded end position and the end time
    ``k = 4 * 5000 / 86400`` (the barycentric weights of the affine element
    projection reproduce an affine field; 1e-12).

    Mutant: the end-of-step evaluation at the step-start time (``alpha``
    0) -> red (off by ``0.04 * 5000 / 86400``)."""
    mesh = _patch()
    lon = np.asarray(mesh.nodes_lon)
    lat = np.asarray(mesh.nodes_lat)
    fields = {"uice": 0.05, "vice": 0.02,
              "a_ice": lambda k: 0.3 + 0.02 * lon + 0.03 * (lat - 70.0) + 0.04 * k}
    cfg = _case(tmp_path, mesh, _daily(4), fields, seeds=[(0.8, 70.9)],
                numerics={"dt": 5000.0}, time={"start_time_idx": 0, "n_steps": 4})
    _run(cfg)
    out = _out(tmp_path)
    x, y = out["lon"].values[0, -1], out["lat"].values[0, -1]
    want = 0.3 + 0.02 * x + 0.03 * (y - 70.0) + 0.04 * (4 * 5000.0 / DAY)
    assert abs(out["seen_conc"].values[0] - want) < 1e-12


def test_arrival_outside_remapped_by_beaching(tmp_path, masked):
    """``beaching: {enabled: true, criteria: [on_failure], zone_depth: 5000}``
    (every anchor in coastal context) and uniform ice of 0.3 m/s east: one
    RK2 day from 1.6 E at 71 N moves 25.9 km, the midpoint (13 km) is inside
    the patch (14.5 km to its eastern edge), the arrival is not.  The ice step marks the particle ``OUTSIDE`` with
    ``OUT_OF_BOUNDS`` at its start position, the beaching layer's
    ``on_failure`` remap makes it ``BEACHED`` and clears the reason to
    ``NONE`` (0), as in an ocean run; the test module proposes nothing (the
    step was not all-masked), so it never becomes ``RETIRED``.

    Mutant: the beaching hook skipped in pure-ice runs -> red (``OUTSIDE``
    with ``OUT_OF_BOUNDS``)."""
    from kelp.core.particles import ParticleStatus, StatusReason
    _quiet()
    mesh = _patch()
    cfg = _case(tmp_path, mesh, _daily(4), {"uice": 0.3, "vice": 0.0, "a_ice": 0.9},
                seeds=[(1.6, 71.0)], time={"start_time_idx": 0, "n_steps": 2},
                numerics={"beaching": _BEACH})
    _run(cfg)
    out = _out(tmp_path)
    assert out["status"].values[0, 0] == int(ParticleStatus.BEACHED)
    assert out["failure_reason"].values[0, 0] == int(StatusReason.NONE)
    assert out["lon"].values[0, 0] == 1.6
    assert int(ParticleStatus.RETIRED) not in out["status"].values


def test_scratch_zeroed_every_step(tmp_path, masked):
    """Two particles, ``on_failure`` beaching, discrete RK2 days on uniform
    0.3 m/s east ice whose concentration drops to 0.005 at record 3:
    particle 1 starts 14.5 km from the eastern edge and is stranded
    (``BEACHED``) in the first step; particle 0 drifts in the ice until the third step, which is
    all-masked, and ends ``RETIRED`` there.  In the fourth step no particle
    is alive, so the step function returns at once; the ``post_step`` kernels
    still run for the stranded particle, and every pure-ice input they get
    is zero: the all-masked flag of particle 0 from the third step is gone.

    Mutant: the scratch not zeroed when nothing is alive -> red
    (``ice_all_masked[0] == 1`` in the fourth step)."""
    from kelp.core.particles import ParticleStatus
    from kelp.engine.column import PostStep
    _quiet()
    mesh = lonlat_mesh(0.0, 6.0, 70.0, 72.0, 0.5)
    seeds = [(0.2, 71.0), (5.6, 71.0)]
    cfg = _case(tmp_path, mesh, _daily(6),
                {"uice": 0.3, "vice": 0.0, "a_ice": _conc_steps(3)}, seeds=seeds,
                time={"start_time_idx": 0, "n_steps": 4},
                numerics={"beaching": _BEACH, "temporal_interp": False})
    seen = []
    real = PostStep.step

    def spy(self, state, *args, **kwargs):
        ice = kwargs.get("ice")
        seen.append((np.asarray(state.status).copy(),
                     {k: np.asarray(v).copy() for k, v in (ice or {}).items()}))
        return real(self, state, *args, **kwargs)

    masked.setattr(PostStep, "step", spy)
    _run(cfg)
    assert len(seen) == 4
    status3, ice3 = seen[2]
    assert ice3["ice_all_masked"][0] == 1.0
    status4, ice4 = seen[3]
    assert status4.tolist() == [int(ParticleStatus.RETIRED), int(ParticleStatus.BEACHED)]
    assert sorted(ice4) == sorted(["ice_conc", "ice_conc_ok", "ice_speed", "coastal",
                                   "ice_conc0", "ice_conc0_ok", "ice_all_masked",
                                   "ice_outside"])
    for name in ("ice_all_masked", "ice_outside", "ice_conc0", "ice_conc0_ok"):
        assert (ice4[name] == 0.0).all(), name


# ---------------------------------------------------------------------------
# 6-8: the preflight
# ---------------------------------------------------------------------------

def _written(tmp_path):
    root = Path(tmp_path)
    return sorted(p.name for p in root.iterdir()
                  if p.name.startswith("out") or p.name == "kelp_generated")


def _refused_before_output(cfg, tmp_path, match):
    import kelp.tracking as tracking
    with pytest.raises(ValueError, match=match) as exc:
        tracking.run_tracking(_load(cfg))
    assert _written(tmp_path) == []
    rc, out, err = _info(cfg)
    assert rc == 1, out + err
    assert "error:" in err
    return str(exc.value), err


def test_monthly_means_run_with_a_warning(tmp_path, masked):
    """Means of January to April stamped at the month ends, with their bounds: one warning in the
    run and in ``kelp info``, and a floe that goes with the constant 0.02 m/s.  Mutants: the refusal
    of more than a day -> red; the months refused as uneven -> red."""
    ends = np.cumsum([0, 31, 28, 31, 30]) * DAY
    cfg = _case(tmp_path, _patch(), ends[1:], {"uice": 0.02, "vice": 0.0, "a_ice": 0.9},
                seeds=[(0.5, 71.0)], bounds=np.stack([ends[:-1], ends[1:]], axis=1),
                data={"time_averaging": "mean"},
                time={"start_date": "2005-02-14", "n_steps": 10},
                numerics={"integrator": "euler", "dt": DAY, "temporal_interp": True})
    (text,) = interval_warnings(cfg)
    assert "up to 31 days (2678400 s) apart, more than a day; means over longer" in text
    (store,) = [p for p in tmp_path.glob("*.nc") if p.name != "data.nc"]
    with xr.open_dataset(store) as t:
        way = float(t["lon"][0, -1]) - 0.5
    assert way == pytest.approx(0.02 * 10 * DAY / (111120.0 * np.cos(np.deg2rad(71.0))), rel=1e-3)


def test_preflight_refusals_before_output(tmp_path, masked):
    """Each refused before any file is written, and by ``kelp info`` with
    exit 1: a HEALPix pure-ice run without ``mesh.wet_mask_vars`` (also when
    ``mesh.meshpath`` is an ocean store without ``uice``); element-layout
    ``uice``, ``vice``; discrete mode with
    ``dt = 43200`` on daily records (record 1 is 43200 s off the step grid at
    boundary 1).

    Mutant: the layout check dropped -> red (a later, other refusal)."""
    from kelp.core.config import load_config
    hp = tmp_path / "hp"
    hp.mkdir()
    st = healpix_ice_set(hp)
    seeds = write_seeds(hp / "seeds.dat", healpix_ice_seeds())
    for meshpath in (st.uice, st.ocean):
        cfg = sea_ice_yaml(hp, mesh={"type": "healpix", "meshpath": str(meshpath)},
                           data={"ncinput": str(st.uice), "ncinput_v": str(st.vice),
                                 "ncinput_scalars": [str(st.a_ice)], "inicloud": str(seeds)},
                           modules={"masked": {"conc_var": "a_ice"}})
        with pytest.raises(ValueError, match="wet_mask_vars"):
            load_config(str(cfg))
        rc, out, err = _info(cfg)
        assert rc == 1 and "wet_mask_vars" in err
        assert _written(hp) == []

    mesh = _patch()
    el = tmp_path / "elem"
    cfg = _case(el, mesh, _daily(4), {"uice": 0.02, "vice": 0.0, "a_ice": 0.9},
                seeds=[(1.0, 71.0)], dims={"uice": "elem", "vice": "elem"})
    _refused_before_output(cfg, el, "element u, v are refused: the speeds of the ice are read at the nodes")

    di = tmp_path / "discrete"
    cfg = _case(di, mesh, _daily(6), {"uice": 0.02, "vice": 0.0, "a_ice": 0.9},
                seeds=[(1.0, 71.0)], numerics={"temporal_interp": False, "dt": 43200.0})
    _refused_before_output(cfg, di, "discrete mode advances one record per step: record 1 "
                                     r"\(2005-01-02T23:15:00\) is 43200 s off the step grid at "
                                     "boundary 1")


def _gap_stamps(n, gap_after):
    """Daily stamps with one missing day after record ``gap_after``."""
    s = _daily(n)
    s[gap_after + 1:] += DAY
    return s


def test_preflight_runs_per_realization_window(tmp_path, masked):
    """``time.num_runs: 2``, ``time.run_interval: 4`` records, two RK2 days
    per realization on instant daily stamps with one missing day: with the
    gap between records 5 and 6, realization 1 (records 4-6) reads it and the
    run is refused naming realization 1, by ``run_tracking`` before any file
    and by ``kelp info`` (exit 1, the same text); with the gap after record 7,
    outside both windows (records 0-2 and 4-6), both accept.  ``data.fill_gaps``, which lets
    the currents pass, does not help the ice.

    Mutant: ``kelp info`` preflighting realization 0 only -> red (exit 0)."""
    mesh = _patch()
    fields = {"uice": 0.02, "vice": 0.0, "a_ice": 0.9}
    sections = dict(data={"time_averaging": "instant", "fill_gaps": True},
                    time={"start_time_idx": 0, "n_steps": 2, "num_runs": 2,
                          "run_interval": 4})
    bad = tmp_path / "bad"
    cfg = _case(bad, mesh, _gap_stamps(10, 5), fields, seeds=[(1.0, 71.0)], **sections)
    text, err = _refused_before_output(
        cfg, bad, "modules.masked: realization 1: the ice velocity records are not evenly "
                  "spaced")
    assert "record 5 (2005-01-06T23:15:00) and record 6 (2005-01-08T23:15:00)" in text
    assert text in err

    good = tmp_path / "good"
    cfg = _case(good, mesh, _gap_stamps(10, 7), fields, seeds=[(1.0, 71.0)], **sections)
    rc, out, err = _info(cfg)
    assert rc == 0, err
    _run(cfg)
    assert (good / "out_r0.nc").exists() and (good / "out_r1.nc").exists()


def test_direct_call_without_preflight_refused(tmp_path, masked):
    """``run_single_realization`` with ``modules=resolve_config(config)`` (the
    masked primary field resolved, no preflight): refused by
    ``check_preflighted`` before any step, naming the pure-ice decisions.

    Mutant: the check dropped -> red (the run gets past the check)."""
    from contextlib import ExitStack
    from kelp.core.particles import make_state
    from kelp.engine.registry import resolve_config
    from kelp.tracking import run_single_realization
    mesh0 = _patch()
    cfg = _case(tmp_path, mesh0, _daily(4), {"uice": 0.02, "vice": 0.0, "a_ice": 0.9},
                seeds=[(1.0, 71.0)])
    config = _load(cfg)
    reader, mesh, ds = _run_mesh(config)
    with ExitStack() as stack:
        stack.callback(ds.close)
        st = make_state(np.array([1.0]), np.array([71.0]))
        st = st.replace(failure_reason=np.zeros(1, dtype=np.int8))
        with pytest.raises(ValueError, match="modules.masked: the pure-ice decisions come "
                                             "from the run's preflight"):
            run_single_realization(mesh, ds, reader, st, config.mode, config.numerics, 0,
                                   n_steps=1, modules=resolve_config(config))


# ---------------------------------------------------------------------------
# 10-12: the clock
# ---------------------------------------------------------------------------

def test_pure_ice_discrete_clock_replaces_legacy_check(tmp_path, masked):
    """Discrete mode (``temporal_interp: false``), instant daily stamps.

    - A 2-day gap after record 4, a two-step run from record 0 (records 0-2):
      the pure-ice run is accepted; the same axis in an ocean run (no
      modules) is refused by the whole-axis check ("the record times are
      irregular (86400..172800 s between records) ...").
    - ``dt: 86399`` over 200 steps on 202 daily records: the labels drift
      1 s per boundary, past the tolerance ``max(0.1, 1e-3 dt)`` = 86.4 s at
      boundary 87: refused before any output, naming record 87 and boundary
      87; with ``dt: 86400`` the preflight accepts it, and
      ``run_single_realization`` with those preflighted modules but
      ``numerics.dt = 86399`` is refused by the backstop with the same text.

    Mutants: the legacy whole-axis check kept in pure-ice runs -> red (the
    gap run refused); the cumulative check dropped (only the per-interval
    cadence left) -> red (86 399 accepted)."""
    import kelp.tracking as tracking
    mesh = _patch()
    fields = {"uice": 0.02, "vice": 0.0, "a_ice": 0.9}
    disc = {"temporal_interp": False}
    gap = tmp_path / "gap"
    cfg = _case(gap, mesh, _gap_stamps(8, 4), fields, seeds=[(1.0, 71.0)],
                data={"time_averaging": "instant"}, numerics=disc)
    _run(cfg)
    assert (gap / "out.nc").exists()
    ocean = tmp_path / "ocean"
    cfg = _case(ocean, mesh, _gap_stamps(8, 4), fields, seeds=[(1.0, 71.0)],
                data={"time_averaging": "instant"}, numerics=disc, modules={})
    with pytest.raises(ValueError, match=r"the record times are irregular \(86400\.\.172800 s "
                                         "between records\\)"):
        _run(cfg)

    drift = tmp_path / "drift"
    long_fields = {"uice": 0.0, "vice": 0.0, "a_ice": 0.9}
    cfg = _case(drift, mesh, _daily(202), long_fields, seeds=[(1.0, 71.0)],
                data={"time_averaging": "instant"},
                numerics={"temporal_interp": False, "dt": 86399.0},
                time={"start_time_idx": 0, "n_steps": 200})
    text, _err = _refused_before_output(
        cfg, drift, r"discrete mode advances one record per step: record 87 "
                    r"\(2005-03-29T23:15:00\) is 87 s off the step grid at boundary 87")

    ok = tmp_path / "ok"
    cfg = _case(ok, mesh, _daily(202), long_fields, seeds=[(1.0, 71.0)],
                data={"time_averaging": "instant"},
                numerics={"temporal_interp": False, "dt": 86400.0},
                time={"start_time_idx": 0, "n_steps": 200})
    seen = []
    real = tracking.run_single_realization

    def spy(**kwargs):
        numerics = copy.deepcopy(kwargs["numerics"])
        numerics.dt = 86399.0
        kw = dict(kwargs, numerics=numerics, writer=None)
        with pytest.raises(ValueError) as exc:
            real(**kw)
        seen.append(str(exc.value))
        raise _Stop

    masked.setattr(tracking, "run_single_realization", spy)
    with pytest.raises(_Stop):
        _run(cfg)
    assert seen and seen[0].startswith("discrete mode advances one record per step: record 87 ")
    assert "87 s off the step grid at boundary 87" in seen[0]


def test_discrete_clock_of_a_resumed_run_keeps_the_run_origin(tmp_path):
    """Discrete mode, ``dt`` 86 400 s, six Euler steps on instant stamps whose
    intervals are 86 429, 86 429, 86 371, 86 371, 86 371, 86 371 s: every
    record lies within the tolerance (86.4 s) of the grid of the run's start
    (off by 0, 29, 58, 29, 0, -29, -58 s), so the uncut run is accepted.  The
    same run cut by ``kelp run --resume --stop-every 1`` and finished by
    ``--resume`` is checked on the original start record and the global
    boundaries (not re-anchored on the record it resumes from, where record 5
    would be 87 s off), and its store equals the uncut store bit for bit.

    Red on the old source: the resumed leg refused ("record 5 (...) is 87 s
    off the step grid at boundary 3")."""
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    from tests import _resume_helpers as rh
    stamps = np.r_[0.0, np.cumsum([86429.0, 86429.0, 86371.0, 86371.0, 86371.0, 86371.0])]
    cfgs = {}
    for label in ("whole", "cut"):
        cfgs[label] = _case(tmp_path / label, _patch(), stamps,
                            {"uice": 0.02, "vice": 0.0, "a_ice": 0.9}, seeds=[(1.0, 71.0)],
                            data={"time_averaging": "instant"},
                            numerics={"integrator": "euler", "dt": DAY,
                                      "temporal_interp": False},
                            time={"start_time_idx": 0, "n_steps": 6},
                            modules={"sea_ice": {"conc_var": "a_ice"}})
    with warnings.catch_warnings(), redirect_stdout(io.StringIO()), \
            redirect_stderr(io.StringIO()):
        _quiet()
        assert main(["run", str(cfgs["whole"]), "--resume"]) == 0
        assert main(["run", str(cfgs["cut"]), "--resume", "--stop-every", "1"]) == EXIT_BUDGET
        traj = rh._discover_outputs(tmp_path / "cut")[0]
        with xr.open_dataset(traj) as ds:
            assert 0 < ds["time"].size < 6
        assert main(["run", str(cfgs["cut"]), "--resume"]) == 0
    want = rh._discover_outputs(tmp_path / "whole")[0]
    with xr.open_dataset(traj) as ds:
        assert ds["time"].size == 6
    # the two attributes that name the run's folder
    rh.assert_stores_bitwise(traj, want, skip_attrs=("kelp_run_record", "ice_conc_units_decision"),
                             label="resumed")


def test_info_refuses_the_run_step_grid(tmp_path, masked):
    """``kelp info`` refuses what ``kelp run`` refuses on the step grid of a
    time-interpolated RK run with a masked primary field, for every
    realization start:

    - RK4, ``dt`` 1.5 days on daily records: the run refuses before any file
      ("numerics.dt = 129600 s does not land on the records ..."), ``kelp
      info`` exits 1 with the same text;
    - RK2, ``dt`` one day, ``time.num_runs: 2``, ``run_interval: 3`` on daily
      stamps with record 4 shifted by 20 s (the cadence passes, 86 420 /
      86 380 s): realization 0 (records 0-2) is on the step grid, realization
      1 (records 3-5) is not: both refuse with the same text;
    - the 1.5-day RK4 configuration without modules (an ocean run): refused
      by ``kelp info`` in the same words."""
    mesh = _patch()
    fields = {"uice": 0.02, "vice": 0.0, "a_ice": 0.9}
    inst = {"time_averaging": "instant"}
    long_ = tmp_path / "long"
    cfg = _case(long_, mesh, _daily(6), fields, seeds=[(1.0, 71.0)], data=inst,
                numerics={"integrator": "rk4", "dt": 1.5 * DAY},
                time={"start_time_idx": 0, "n_steps": 2})
    text, err = _refused_before_output(cfg, long_, r"numerics\.dt = 129600 s does not land "
                                                   "on the records")
    assert text in err

    later = tmp_path / "later"
    stamps = _daily(8)
    stamps[4] += 20.0
    cfg = _case(later, mesh, stamps, fields, seeds=[(1.0, 71.0)], data=inst,
                numerics={"integrator": "rk2", "dt": DAY},
                time={"start_time_idx": 0, "n_steps": 2, "num_runs": 2, "run_interval": 3})
    text, err = _refused_before_output(cfg, later, "does not land on the records")
    assert text in err

    ocean = tmp_path / "ocean"
    cfg = _case(ocean, mesh, _daily(6), fields, seeds=[(1.0, 71.0)], data=inst,
                numerics={"integrator": "rk4", "dt": 1.5 * DAY},
                time={"start_time_idx": 0, "n_steps": 2}, modules={})
    rc, out, err = _info(cfg)
    assert rc == 1 and "numerics.dt = 129600 s does not land on the records" in err, err


def _decision_of(cfg, monkeypatch):
    """The pure-ice decision the run hands to its realization (the run is
    stopped there)."""
    import kelp.tracking as tracking
    got = []

    def spy(**kwargs):
        got.append(kwargs["modules"].primary_ice)
        raise _Stop

    monkeypatch.setattr(tracking, "run_single_realization", spy)
    with pytest.raises(_Stop):
        _run(cfg)
    return got[0]


def test_cadence_on_source_stamps_configured(tmp_path, masked):
    """Six-hourly means stamped at the window end, one of them three hours late:
    source hours 0, 6, 15, 21 (``time_averaging: mean`` moves them to -3, 3,
    10.5, 18 h).  A two-step RK2 run from record 1 (hour 3) with
    ``dt = 27000`` s reads records 1-3: the ocean run of the same
    configuration runs (the shifted axis passes the step-grid check), the
    pure-ice run is refused on the source stamps, naming records 1 and 2 and
    their stamps (9 h against 6 h).

    Mutant: the cadence on the shifted axis -> red (7.5 h, 7.5 h: accepted)."""
    mesh = _patch()
    stamps = np.array([0.0, 6.0, 15.0, 21.0]) * 3600.0
    fields = {"uice": 0.0, "vice": 0.0, "a_ice": 0.9}
    sec = dict(numerics={"dt": 27000.0}, time={"start_time_idx": 1, "n_steps": 2})
    ocean = tmp_path / "ocean"
    cfg = _case(ocean, mesh, stamps, fields, seeds=[(1.0, 71.0)], modules={}, **sec)
    _run(cfg)
    assert (ocean / "out.nc").exists()
    ice = tmp_path / "ice"
    cfg = _case(ice, mesh, stamps, fields, seeds=[(1.0, 71.0)], **sec)
    text, _err = _refused_before_output(cfg, ice, "not evenly spaced")
    assert ("the largest interval is 32400 s between record 1 (2005-01-01T06:00:00) and "
            "record 2 (2005-01-01T15:00:00)") in text


def test_cadence_under_stamp_options(tmp_path, masked):
    """Daily means stamped at the window start (00:00), ``time_stamp:
    start``, ``time_window: calendar_day`` (records placed at noon): the run
    is accepted with a cadence of 86400 s over the records it reads, the
    clock text names the stamp options; the same stamps 6 h early (18:00)
    with ``data.time_offset: 6 h`` give the same cadence.

    Mutant: ``time_offset`` left out of the clock text -> red (the second
    case)."""
    mesh = _patch()
    fields = {"uice": 0.0, "vice": 0.0, "a_ice": 0.9}
    for k, extra in enumerate(({}, {"time_offset": "6 h"})):
        d = tmp_path / f"c{k}"
        data = {"time_averaging": None, "time_stamp": "start", "time_window": "calendar_day"}
        data.update(extra)
        stamps = np.arange(5) * DAY + (18 * 3600.0 if extra else 0.0)
        cfg = _case(d, mesh, stamps, fields, seeds=[(1.0, 71.0)], data=data)
        decision = _decision_of(cfg, masked)
        assert decision.cadence_s == DAY
        assert decision.n_records == 3
        assert "time_stamp: start, time_window: calendar_day" in decision.clock_text
        assert ("time_offset: 6 h" in decision.clock_text) == bool(extra)


# ---------------------------------------------------------------------------
# 13-15
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spacing", [86399.0, 86400.0])
def test_discrete_step_keeps_end_record(tmp_path, masked, spacing):
    """Discrete mode, RK2, ``dt = 86400`` s, three steps on records
    ``spacing`` apart (86 399 s: accepted by the cadence and the cumulative
    clock, but a step is longer than its record interval).

    - The concentration 0.6, 0.7, 0.8, 0.9 at records 0-3 (uniform):
      ``seen_conc`` after the third step is the end record's 0.9 (1e-12),
      and no "dt exceeds dt_to_next" warning is given.
    - The concentration 0.9, 0.9, 0.9, 0.005: the third step reads its end
      record (below the floor) at every stage and is all-masked: the
      particle ends ``RETIRED`` with ``ICE_ABSENT`` at record 2's position.

    Mutant: the steady fallback kept for pure ice -> red (at 86 399 s:
    ``seen_conc`` 0.8 from the start record, the all-masked end not seen)."""
    from kelp.core.particles import ParticleStatus, StatusReason
    mesh = _patch()
    stamps = STAMP + np.arange(5) * spacing
    sec = dict(numerics={"temporal_interp": False}, time={"start_time_idx": 0, "n_steps": 3})
    a = tmp_path / "a"
    cfg = _case(a, mesh, stamps, {"uice": 0.02, "vice": 0.0, "a_ice": lambda k: 0.6 + 0.1 * k},
                seeds=[(1.0, 71.0)], **sec)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _run(cfg)
    assert not [w for w in rec if "exceeds dt_to_next" in str(w.message)]
    out = _out(a)
    assert abs(out["seen_conc"].values[0] - 0.9) < 1e-12

    b = tmp_path / "b"
    cfg = _case(b, mesh, stamps, {"uice": 0.02, "vice": 0.0, "a_ice": _conc_steps(3)},
                seeds=[(1.0, 71.0)], **sec)
    _run(cfg)
    out = _out(b)
    assert out["status"].values[0].tolist() == [1, 1, int(ParticleStatus.RETIRED)]
    assert out["failure_reason"].values[0, 2] == int(StatusReason.ICE_ABSENT)
    assert out["lon"].values[0, 2] == out["lon"].values[0, 1]


def test_snapped_step_ends_on_record(tmp_path, masked):
    """Temporal interpolation, RK2, ``dt = 86400.1728`` s on daily records:
    within the loop's snap band (1e-5 dt = 0.864 s) of the record interval,
    so every step ends exactly on its record (its length is the distance to
    the record); the stage fraction of the end-of-step evaluation (a spy on
    ``ice_post_eval``) is exactly 1.0 in both steps.

    Mutant: ``alpha_end = dt / dt_to_next`` with the configured ``dt`` ->
    red (1.000002)."""
    import kelp.numerics.ice_drift as ice_drift
    mesh = _patch()
    cfg = _case(tmp_path, mesh, _daily(5), {"uice": 0.02, "vice": 0.0, "a_ice": 0.9},
                seeds=[(1.0, 71.0)], numerics={"dt": 86400.1728},
                time={"start_time_idx": 0, "n_steps": 2})
    alphas = []
    real = ice_drift.ice_post_eval

    def spy(*args):
        alphas.append((args[19], args[20]))
        return real(*args)

    masked.setattr(ice_drift, "ice_post_eval", spy)
    _run(cfg)
    assert [a for _a0, a in alphas] == [1.0, 1.0]


def test_speed_warning_reads_concentration(tmp_path, masked):
    """A HEALPix pure-ice run (nside 16) whose start record has open water
    over 80 of the 105 ocean nodes (``uice`` NaN there) and fast ice (10 m/s
    east on the 25 ice nodes): the preflight reads the start record with the
    concentration and the pure-ice read (the 5 % guard counts the ice nodes
    only, open water is no refusal), and the step-length warning, computed
    over the ice nodes, is given once.

    Mutant: the start record read as an ocean run reads it (no
    concentration, no ``ice=``) -> red (the 5 % guard refuses 76 % of the
    wet nodes, or the concentration is missing)."""
    hp = tmp_path / "hp"
    hp.mkdir()
    st = healpix_ice_set(hp, fields={"uice": pixel_field({"ice": 10.0})})
    seeds = write_seeds(hp / "seeds.dat", healpix_ice_seeds())
    cfg = sea_ice_yaml(hp, mesh={"type": "healpix", "meshpath": str(st.ocean),
                                 "wet_mask_vars": ["uo", "vo"]},
                       data={"ncinput": str(st.uice), "ncinput_v": str(st.vice),
                             "ncinput_scalars": [str(st.a_ice)], "inicloud": str(seeds)},
                       modules={"masked": {"conc_var": "a_ice"}})
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        decision = _decision_of(cfg, masked)
    fast = [w for w in rec if "the ice moves more than half the shortest incident edge"
            in str(w.message)]
    assert len(fast) == 1
    assert decision.scale == 1.0
    assert decision.wet_mask_text == f"uo, vo at record 0 of {st.ocean}"
