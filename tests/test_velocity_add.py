"""Velocity terms in a configured run (the ``velocity_add`` hook).

A module that writes ``velocity.add`` adds, at every integrator stage, a
velocity to the primary flow: ``U_eff = U + S`` with ``U`` the signed primary
sample (``time_dir·U_phys``) and ``S`` the term the module returns (also
``time_dir·ΔU_phys``).  The run hands the step function a ``VelocityTerms``
each step (the generic RK driver), logs the integrator family per step (never
persisted), writes ``velocity_add_modules`` and refuses the configurations
this version does not define: meshes other than FESOM2 and HEALPix, the
HEALPix pixel geometry, ``rk45``, the PCHIP reconstruction, depth-linear u/v,
the combined diffusion composition, a masked primary beside a velocity term,
and every statistics item that reads ``u`` / ``v`` (the primary sample, not
the particle's velocity).

Only synthetic files in ``tmp_path``.  Expected displacements are computed by
the tests' own plain-Python code from the stage clock the design pins
(``t_k = t_start + time_dir·c_k·step_len``, stage age ``age0 +
c_k·step_len``, ``age0 = (g − release step)·dt``, RK weights 1/2, 1/2 and
1/6, 1/3, 1/3, 1/6), never by calling the code under test.  Each test names
the mutant that turns it red.
"""
from __future__ import annotations

import io
import json
import math
import re
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.core.geometry import METERS_PER_DEG_LAT
from kelp.core.particles import FailureReason, ParticleStatus
from tests._info_refusal import refusal

H = 3600.0
ORIGIN = "seconds since 2005-01-01 00:00:00"
TOL_DEG = 1e-9


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


@pytest.fixture
def probe(monkeypatch):
    """A registry holding only the ``stage_probe`` test module (and the masked-primary one)."""
    from kelp.engine import registry
    from tests._module_masked import Masked
    from tests._stage_probe import StageProbe
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(StageProbe)
    registry.register_module(Masked)
    return monkeypatch


# ---------------------------------------------------------------------------
# the case: a FESOM2 patch on the equator, a latitude-longitude wind stream
# ---------------------------------------------------------------------------

def _mesh(lon=(-3.0, 3.0), lat=(-2.0, 2.0), step=0.5):
    from tests._sea_ice_meshes import lonlat_mesh
    return lonlat_mesh(lon[0], lon[1], lat[0], lat[1], step)


def _wind(path, seconds, u10, v10=None, *, lat=(-10.0, 10.0), lon=(-10.0, 10.0), step=1.0):
    """A ``cf_latlon`` file of ``u10``, ``v10`` (m s-1) at ``seconds`` since the epoch;
    ``u10(k, LAT, LON)`` / ``v10`` give record ``k`` on the grid (numbers: constant)."""
    la = np.arange(lat[0], lat[1] + step / 2, step)
    lo = np.arange(lon[0], lon[1] + step / 2, step)
    LA, LO = np.meshgrid(la, lo, indexing="ij")

    def rows(fn):
        out = np.empty((len(seconds), la.size, lo.size))
        for k in range(len(seconds)):
            out[k] = fn(k, LA, LO) if callable(fn) else fn
        return out

    ds = xr.Dataset(
        {"u10": (("time", "lat", "lon"), rows(u10), {"units": "m s-1"}),
         "v10": (("time", "lat", "lon"), rows(0.0 if v10 is None else v10), {"units": "m s-1"})},
        coords={"time": ("time", np.asarray(seconds, dtype=np.float64),
                         {"units": ORIGIN, "calendar": "standard"}),
                "lat": ("lat", la, {"units": "degrees_north"}),
                "lon": ("lon", lo, {"units": "degrees_east"})})
    ds.to_netcdf(path)
    return Path(path)


def _case(tmp, *, n_rec=12, step=H, u0=0.0, v0=0.0, layout="node", seeds=((0.0, 0.0),),
          numerics=None, mode=None, time=None, modules=None, streams=None, beaching=None,
          out="out.nc", name="config.yaml", mesh=None):
    """A 2-D FESOM2 run on the equator patch: ocean ``u0``, ``v0`` (m/s, numbers or
    ``fn(k, lon, lat)`` per record) on the nodes (``layout='node'``, barycentric) or the
    elements (``'elem'``, leastsq), records every ``step`` s from the epoch."""
    from tests._sea_ice_synth import sea_ice_yaml, write_fesom2_mesh
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    mesh = mesh or _mesh()
    mp = write_fesom2_mesh(tmp / "mesh", mesh)
    if layout == "node":
        lon, lat, dim = np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat), "nod2"
    else:
        lon, lat, dim = np.asarray(mesh.elem_center_lon), np.asarray(mesh.elem_center_lat), "elem"

    def rows(val):
        out = np.empty((n_rec, lon.size))
        for k in range(n_rec):
            out[k] = val(k, lon, lat) if callable(val) else val
        return out

    t = np.arange(n_rec, dtype=np.float64) * step
    ds = xr.Dataset({"u": (("time", dim), rows(u0)), "v": (("time", dim), rows(v0))},
                    coords={"time": ("time", t, {"units": ORIGIN, "calendar": "standard"})})
    data = tmp / "uv.nc"
    ds.to_netcdf(data)
    sp = tmp / "seeds.dat"
    sp.write_text("".join(" ".join(f"{x:.9f}" for x in r) + "\n" for r in seeds))
    num = {"integrator": "rk4", "dt": step, "temporal_interp": True,
           "uv_interp": "barycentric" if layout == "node" else "leastsq"}
    num.update(numerics or {})
    if beaching is not None:
        num["beaching"] = beaching
    md = {"var_u": "u", "var_v": "v"}
    md.update(mode or {})
    dat = {"ncinput": str(data), "inicloud": str(sp), "time_averaging": "instant",
           "output_path": str(tmp / out)}
    if streams:
        dat["aux_streams"] = streams
    tm = {"start_time_idx": 0, "n_steps": 4}
    tm.update(time or {})
    return sea_ice_yaml(tmp, name=name, mesh={"type": "fesom2", "meshpath": str(mp)}, data=dat,
                        mode=md, numerics=num, time=tm, modules=dict(modules or {}))


def _atmos(path):
    return {"atmos": {"reader": "cf_latlon", "path": str(path),
                      "variables": {"u10": "u10", "v10": "v10"}, "time_averaging": "instant"}}


def _edit(cfg, fn):
    doc = yaml.safe_load(Path(cfg).read_text())
    fn(doc)
    Path(cfg).write_text(yaml.safe_dump(doc, sort_keys=False))
    return cfg


def _run(cfg):
    """Run the configuration; return the printed log."""
    import kelp.tracking as T
    from kelp.core.config import load_config
    out = io.StringIO()
    with redirect_stdout(out), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        T.run_tracking(load_config(str(cfg)))
    return out.getvalue()


def _out(path):
    with xr.open_dataset(str(path), decode_times=False) as ds:
        return ds.load()


def _info(cfg):
    from kelp.cli.main import main
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rc = main(["info", str(cfg)])
    return rc, out.getvalue(), err.getvalue()


def _cli_run(cfg):
    from kelp.cli.main import main
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            rc = main(["run", str(cfg)])
        except Exception as exc:   # the CLI run raises the refusal
            return None, out.getvalue(), str(exc)
    return rc, out.getvalue(), err.getvalue()


def _track(ds, name=("lon", "lat")):
    """``(lon, lat)`` of every particle: the release position, then every record."""
    return tuple(np.concatenate([ds[f"release_{v}"].values[:, None], ds[v].values], axis=1)
                 for v in name)


def _deg(metres):
    return metres / METERS_PER_DEG_LAT


_WEIGHTS = {"euler": (1.0,), "rk2": (0.0, 1.0), "rk4": (1 / 6, 1 / 3, 1 / 3, 1 / 6)}
_C = {"euler": (0.0,), "rk2": (0.0, 0.5), "rk4": (0.0, 0.5, 0.5, 1.0)}


def _rk_weights(integrator):
    """The weights of the stage velocities in the step (RK2: the midpoint rule)."""
    return _WEIGHTS[integrator]


# ---------------------------------------------------------------------------
# 1. a constant term on the equator
# ---------------------------------------------------------------------------

_ROWS = [  # (integrator, layout, uv_interp)
    ("euler", "elem", "leastsq"), ("rk2", "elem", "leastsq"), ("rk4", "elem", "leastsq"),
    ("rk4", "node", "barycentric"), ("euler", "node", "barycentric"),
    ("rk2", "elem", "edge_leastsq")]


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("integrator,layout,interp", _ROWS)
def test_constant_term_equator(tmp_path, probe, integrator, layout, interp, direction):
    """Zero ocean, ``const_u = 0.25`` m/s, latitude 0: every step moves the particle by
    ``time_dir·0.25·dt / 111 120`` degrees east, to 1e-9 degrees, through the fused
    families (Euler / RK2 / RK4 leastsq, RK4 barycentric) and the unfused rows (2-D
    barycentric Euler, ``edge_leastsq`` RK2).  Mutants: the stage hook skipped in RK2's
    stage 1 or in the Euler stage -> red."""
    n_rec, n_steps = 8, 4
    cfg = _case(tmp_path, n_rec=n_rec, layout=layout, seeds=((0.0, 0.0), (0.4, 0.0)),
                numerics={"integrator": integrator, "uv_interp": interp},
                mode={"time_dir": float(direction)},
                time={"start_time_idx": 0 if direction > 0 else n_rec - 1, "n_steps": n_steps},
                modules={"stage_probe": {"const_u": 0.25}})
    log = _run(cfg)
    assert "velocity terms: step" in log
    ds = _out(tmp_path / "out.nc")
    lon, lat = _track(ds)
    assert lon.shape[1] == n_steps + 1
    want = direction * _deg(0.25 * H)
    np.testing.assert_allclose(np.diff(lon, axis=1), want, rtol=0, atol=TOL_DEG)
    np.testing.assert_array_equal(lat, 0.0)
    assert ds.attrs["velocity_add_modules"] == "stage_probe"


_K_WIND = 2.0      # m/s per degree of longitude


@pytest.mark.parametrize("integrator", ["rk2", "rk4"])
def test_term_moves_the_stages(tmp_path, probe, integrator):
    """Zero ocean, the wind ``u10 = 5 + 2·lon`` (m/s, lon in degrees; bilinear sampling of
    a field linear in lon is exact), the term ``0.1·u10``: each stage is evaluated where the
    earlier stages' velocities, terms included, put it, so a step is the RK step of
    ``dx/dt = 0.1·(5 + 2·x) / 111 120`` (midpoint rule for RK2, classical RK4), computed
    here in plain Python.  Mutant: the term skipped in RK2's stage 1 (its midpoint taken
    from the ocean alone) -> red."""
    n_rec, n_steps = 6, 4
    wind = _wind(tmp_path / "wind.nc", np.arange(n_rec) * H,
                 lambda k, la, lo: 5.0 + _K_WIND * lo)
    cfg = _case(tmp_path, n_rec=n_rec, layout="elem", streams=_atmos(wind),
                numerics={"integrator": integrator, "uv_interp": "leastsq"},
                time={"n_steps": n_steps}, modules={"stage_probe": {"stream": "atmos",
                                                                    "alpha": 0.1}})
    _run(cfg)
    lon, _lat = _track(_out(tmp_path / "out.nc"))

    def f(x):                                   # degrees per second
        return _deg(0.1 * (5.0 + _K_WIND * x))

    x = 0.0
    for g in range(n_steps):
        if integrator == "rk2":
            x = x + H * f(x + 0.5 * H * f(x))
        else:
            k1 = f(x)
            k2 = f(x + 0.5 * H * k1)
            k3 = f(x + 0.5 * H * k2)
            k4 = f(x + H * k3)
            x = x + H * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        assert abs(lon[0, g + 1] - x) <= TOL_DEG, (g, lon[0, g + 1], x)


# ---------------------------------------------------------------------------
# 2. a relative term: the physical ocean velocity as u_base
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("integrator", ["euler", "rk4"])
def test_relative_term_physical_u_base(tmp_path, probe, integrator, direction):
    """Uniform ocean ``U0 = 0.5`` m/s east, wind ``u10 = 10`` m/s east, ``alpha = 0.03``,
    ``relative: true``: the particle moves at ``alpha·(u10 − U0) + U0 = 0.785`` m/s east in
    physical time, so forward ``+0.785·dt`` and backward ``−0.785·dt`` per step (the term
    ``time_dir·0.285``).  Mutant: ``u_base`` handed to the kernel signed (``time_dir·U0``)
    -> red (backward term −0.315, speed 0.815)."""
    n_rec, n_steps = 8, 4
    wind = _wind(tmp_path / "wind.nc", np.arange(n_rec) * H, 10.0)
    cfg = _case(tmp_path, n_rec=n_rec, u0=0.5, layout="elem",
                numerics={"integrator": integrator, "uv_interp": "leastsq"},
                mode={"time_dir": float(direction)}, streams=_atmos(wind),
                time={"start_time_idx": 0 if direction > 0 else n_rec - 1, "n_steps": n_steps},
                modules={"stage_probe": {"stream": "atmos", "alpha": 0.03, "relative": True}})
    _run(cfg)
    lon, lat = _track(_out(tmp_path / "out.nc"))
    speed = 0.03 * (10.0 - 0.5) + 0.5
    np.testing.assert_allclose(np.diff(lon, axis=1), direction * _deg(speed * H),
                               rtol=0, atol=TOL_DEG)
    np.testing.assert_allclose(lat, 0.0, rtol=0, atol=TOL_DEG)


# ---------------------------------------------------------------------------
# 4. the stage clock: a wind linear in time
# ---------------------------------------------------------------------------

A_WIND, B_WIND, ALPHA = 2.0, 1e-4, 0.1


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("dt_h", [1, 3])
@pytest.mark.parametrize("integrator", ["rk2", "rk4"])
def test_stage_time_linear_wind(tmp_path, probe, integrator, dt_h, direction):
    """``u10(t) = a + b·t`` on hourly stream records (constant in space), zero ocean on
    3-hourly records, the term ``alpha·u10``: every step moves the particle by
    ``alpha·∫ u10 dt`` over the step (``a·(t1 − t0) + b·(t1² − t0²)/2``), which RK2 and
    RK4 integrate exactly when each stage reads the wind at ``t_start + time_dir·c_k·L``.
    Mutants: every stage at ``t_start`` -> red (off by ``alpha·b·dt²/2``); ``c_k`` without
    ``time_dir`` -> red backward."""
    n_rec = 6                                    # 0 .. 15 h
    secs = np.arange(0.0, (n_rec - 1) * 3 * H + 1.0, H)
    wind = _wind(tmp_path / "wind.nc", secs, lambda k, la, lo: A_WIND + B_WIND * secs[k])
    dt = dt_h * H
    n_steps = int(9 * H / dt)
    t0 = 0.0 if direction > 0 else (n_rec - 1) * 3 * H
    cfg = _case(tmp_path, n_rec=n_rec, step=3 * H, layout="elem",
                numerics={"integrator": integrator, "uv_interp": "leastsq", "dt": dt},
                mode={"time_dir": float(direction)}, streams=_atmos(wind),
                time={"start_time_idx": 0 if direction > 0 else n_rec - 1, "n_steps": n_steps},
                modules={"stage_probe": {"stream": "atmos", "alpha": ALPHA}})
    _run(cfg)
    lon, _lat = _track(_out(tmp_path / "out.nc"))
    want = []
    for g in range(n_steps):
        ta = t0 + direction * g * dt
        tb = ta + direction * dt
        want.append(ALPHA * (A_WIND * (tb - ta) + B_WIND * (tb * tb - ta * ta) / 2.0))
    np.testing.assert_allclose(np.diff(lon, axis=1), _deg(np.array(want))[None, :],
                               rtol=0, atol=TOL_DEG)


# ---------------------------------------------------------------------------
# 6. the stage age
# ---------------------------------------------------------------------------

BETA = 1e-6


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("integrator", ["euler", "rk2", "rk4"])
def test_stage_age_term(tmp_path, probe, integrator, direction):
    """``age_beta = 1e-6``, zero ocean on the equator, releases at step 0 and step 5:
    step ``g`` of a particle released at step ``r`` moves it by ``time_dir·β·(age0·dt +
    dt²/2)`` (RK2, RK4: the age at each stage ``age0 + c_k·dt``) or ``time_dir·β·age0·dt``
    (Euler), ``age0 = (g − r)·dt``; the late particle's first step has ``age0 = 0``.
    Mutant: the stage age taken at the step start -> red (RK2, RK4)."""
    n_rec, n_steps, r_late = 12, 9, 5
    cfg = _case(tmp_path, n_rec=n_rec, layout="elem",
                seeds=((0.0, 0.0, 0.0, 0.0), (0.2, 0.0, 0.0, r_late * H)),
                numerics={"integrator": integrator, "uv_interp": "leastsq"},
                mode={"time_dir": float(direction)},
                time={"start_time_idx": 0 if direction > 0 else n_rec - 1, "n_steps": n_steps},
                modules={"stage_probe": {"age_beta": BETA}})
    _run(cfg)
    ds = _out(tmp_path / "out.nc")
    lon = ds["lon"].values
    seeds = (0.0, 0.2)
    for p, r in enumerate((0, r_late)):
        x = seeds[p]
        for g in range(n_steps):
            if g < r:
                assert np.isnan(lon[p, g]), (p, g)
                continue
            age0 = (g - r) * H
            step = (BETA * age0 * H if integrator == "euler"
                    else BETA * (age0 * H + H * H / 2.0))
            x = x + direction * _deg(step)
            assert abs(lon[p, g] - x) <= TOL_DEG, (p, g, lon[p, g], x)


# ---------------------------------------------------------------------------
# 3. a forcing failure: the outcomes of a failed primary interpolation
# ---------------------------------------------------------------------------

_OUTCOMES = {
    "outside": None,
    "beached": {"enabled": True, "criteria": ["on_failure"], "zone_depth": 5000.0,
                "resuspension": "never"},
    "resuspended": {"enabled": True, "criteria": ["on_failure"], "zone_depth": 5000.0,
                    "resuspension": "auto", "min_wet_steps": 1},
}


def _failing_run(tmp, outcome, *, twin, track=True):
    """One RK4 step of one particle that fails in its last stage: through the term
    (``fail_on_missing`` over a wind with a NaN node at (0°, 0°), zero ocean,
    ``const_u = 5`` m/s; the particle at −1.05° E, 0.3° N) or, the ``twin``, through the
    primary field (ocean 5 m/s east, a zero term, the particle 0.1° inside the eastern
    edge of the mesh: the last stage lies off the mesh, where the barycentric
    interpolation finds no element).  Node velocities, barycentric.  Returns the first record's
    ``(lon, status, failure_reason or None)`` and the start longitude."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    n_rec = 4
    if twin:
        x0, u0, modules, streams = 2.9, 5.0, {"stage_probe": {"const_u": 0.0}}, None
    else:
        def u10(k, la, lo):
            return np.where((la == 0.0) & (lo == 0.0), np.nan, 1.0)
        wind = _wind(tmp / "wind.nc", np.arange(n_rec) * H, u10)
        x0, u0, streams = -1.05, 0.0, _atmos(wind)
        modules = {"stage_probe": {"stream": "atmos", "const_u": 5.0, "alpha": 0.0,
                                   "fail_on_missing": True}}
    cfg = _case(tmp, n_rec=n_rec, u0=u0, layout="node", seeds=((x0, 0.3),),
                numerics={"integrator": "rk4", "uv_interp": "barycentric"},
                mode={"track_failure_reason": track}, beaching=_OUTCOMES[outcome],
                streams=streams, time={"n_steps": 1}, modules=modules)
    _run(cfg)
    ds = _out(tmp / "out.nc")
    reason = (int(ds["failure_reason"].values[0, 0]) if "failure_reason" in ds.variables
              else None)
    return float(ds["lon"].values[0, 0]), int(ds["status"].values[0, 0]), reason, x0


@pytest.mark.parametrize("outcome,status,reason", [
    ("outside", ParticleStatus.OUTSIDE, FailureReason.INTERPOLATION_FAILED),
    ("beached", ParticleStatus.BEACHED, FailureReason.NONE),
    ("resuspended", ParticleStatus.ALIVE, FailureReason.NONE)])
def test_forcing_failure_outcomes(tmp_path, probe, outcome, status, reason):
    """A term that fails (``fail = 1``: the wind sample is missing in RK4's last stage)
    ends the step as a failed primary interpolation does: (i) no beaching -> ``OUTSIDE``,
    ``INTERPOLATION_FAILED``, reverted; (ii) ``on_failure`` beaching, ``resuspension:
    never`` -> ``BEACHED``, reason cleared; (iii) ``resuspension: auto``, ``min_wet_steps:
    1`` -> ``ALIVE`` in the same step, reason cleared, reverted.  Each outcome equals the
    twin's, whose last stage leaves the mesh.  The reason variable is written with
    ``mode.track_failure_reason: true`` and absent without it.  Mutant: the failure flag
    dropped (``ok`` kept) -> red; the resuspension skipped after the remap -> red (iii)."""
    lon, st, rs, x0 = _failing_run(tmp_path / "term", outcome, twin=False)
    tlon, tst, trs, tx0 = _failing_run(tmp_path / "twin", outcome, twin=True)
    assert (st, rs) == (int(status), int(reason))
    assert lon == x0
    assert (tst, trs) == (st, rs)
    assert tlon == tx0
    lon_off, st_off, rs_off, _ = _failing_run(tmp_path / "untracked", outcome, twin=False,
                                              track=False)
    assert (lon_off, st_off, rs_off) == (lon, st, None)


# ---------------------------------------------------------------------------
# 7. a resume across a change of the integrator family
# ---------------------------------------------------------------------------

def _cli(args):
    """``kelp <args>``; returns ``(exit code, printed log)``."""
    from kelp.cli.main import main
    out = io.StringIO()
    with redirect_stdout(out), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rc = main([str(a) for a in args])
    return rc, out.getvalue()


def test_resume_across_family_change_bytes_equal(tmp_path, probe):
    """A zero term on a 2-D Euler leastsq run, element velocities on hourly records,
    ``dt = 1800 s``: the steps on a record take ``euler_2d_ls``, the steps between two
    records ``euler_2d_ls_pair``, and the log names each change.  Legs of one step
    (``--stop-every 1 --resume``) change the family at every resume; they are accepted
    and the stores equal the uncut run's bytes (the family is logged, never persisted).
    The cuts come from ``tests/_resume_helpers.jobs`` (a wall-budget stop after every step).
    Mutants: a family attribute written and compared at reopen -> red; the family cached
    from the first step of a run -> red."""
    import tests._resume_helpers as rh
    n_steps = 6
    cfg = _case(tmp_path, n_rec=6, u0=lambda k, lo, la: 0.1 + 0.02 * k + 0.01 * la,
                v0=lambda k, lo, la: 0.03 * lo, layout="elem",
                seeds=((0.1, 0.2), (-0.7, -0.4)),
                numerics={"integrator": "euler", "uv_interp": "leastsq", "dt": 1800.0},
                time={"n_steps": n_steps}, modules={"stage_probe": {"const_u": 0.0}})
    rc, log = _cli(["run", cfg, "--resume"])
    assert rc == 0
    fams = re.findall(r"velocity terms: step \d+: family (\w+)", log)
    assert fams == ["euler_2d_ls", "euler_2d_ls_pair"] * (n_steps // 2), log
    assert "velocity terms: steps per family: euler_2d_ls 3, euler_2d_ls_pair 3" in log
    ref = tmp_path / "ref"
    rh.move_outputs(tmp_path, ref)
    out = io.StringIO()
    with redirect_stdout(out), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rcs = rh.jobs(cfg, range(n_steps - 1))          # a cut after every step
    assert rcs == [75] * (n_steps - 1) + [0]
    log = out.getvalue()
    # every leg starts with its family line: the families alternate across the resumes
    got = re.findall(r"velocity terms: step (\d+): family (\w+)", log)
    assert got == [(str(g), "euler_2d_ls" if g % 2 == 0 else "euler_2d_ls_pair")
                   for g in range(n_steps)], log
    rh.assert_runs_equal(tmp_path, ref, label="family")
    ds = _out(tmp_path / "out.nc")
    assert not any("family" in k for k in ds.attrs)


# ---------------------------------------------------------------------------
# 8. the scope refusals
# ---------------------------------------------------------------------------

_SCOPE = {
    "fesom14": (lambda d: d["mesh"].update(type="fesom14"),
                "modules.stage_probe: velocity terms run on FESOM2 and HEALPix meshes and with "
                "velocities on the cell sides in this version (mesh fesom14, vertical 2d); "
                "valid: mesh.type fesom2 or healpix, or a mesh with velocities on the cell "
                "sides"),
    "fesomc": (lambda d: d["mesh"].update(type="fesomc"),
               "modules.stage_probe: velocity terms run on FESOM2 and HEALPix meshes and with "
               "velocities on the cell sides in this version (mesh fesomc, vertical 2d); "
               "valid: mesh.type fesom2 or healpix, or a mesh with velocities on the cell "
               "sides"),
    "pixel": (lambda d: d["mesh"].update(type="healpix", healpix_geometry="pixel"),
              "modules.stage_probe: velocity terms on a HEALPix mesh need the dual geometry "
              "(mesh.healpix_geometry pixel); valid: mesh.healpix_geometry: dual"),
    # rk45 is refused for every module by the capability matrix, before this check
    "rk45": (lambda d: d["numerics"].update(integrator="rk45"),
             "modules: module 'stage_probe' is not supported with backend numba, mesh fesom2, "
             "vertical 2d, integrator rk45, diffusion off: row 'rk45': the adaptive RK45 step has "
             "no module hooks"),
    "pchip": (lambda d: d["numerics"].update(temporal_reconstruction="pchip"),
              "modules.stage_probe: the PCHIP reconstruction is not supported with velocity terms "
              "in this version; valid: numerics.temporal_reconstruction: linear"),
    "uv_linear": (lambda d: d["mode"].update(Fdrift2D=False, Fdrift3D=True, uv_vertical="linear"),
                  "modules.stage_probe: depth-linear u/v is not supported with velocity terms in "
                  "this version; valid: mode.uv_vertical: layer"),
    "combined": (lambda d: d["numerics"].update(
        integrator="euler", diffusion={"enabled": True, "scheme": "em",
                                       "composition": "combined"}),
                 "modules.stage_probe: the combined composition adds the diffusion kick inside the "
                 "Euler step, where velocity terms are not composed in this version; valid: "
                 "numerics.diffusion.composition split or split_rk, or the uniform scheme"),
    "masked_primary": (lambda d: d["modules"].update(masked={}),
                       "modules: rule 'masked_primary_add': the module holding the masked "
                       "primary field (masked) and module 'stage_probe' writes velocity.add: "
                       "velocity terms would be added to a masked ice velocity, a combination "
                       "this version does not define"),
}


def _refused_everywhere(cfg, message):
    """``kelp info`` exits 1 with ``error: <message>``; ``kelp run`` refuses with the same
    text; no output file exists."""
    rc, _out, err = _info(cfg)
    assert rc == 1, err
    assert err.strip().splitlines()[-1] in (f"error: {message}",
                                            f"error: {message.split(': ', 1)[1]}"
                                            if message.startswith("modules: ") else ""), err
    assert message in err
    with refusal(ValueError) as exc:
        _cli_raise(["run", cfg])
    assert message in str(exc.value)
    assert not (Path(cfg).parent / "out.nc").exists()


def _cli_raise(args):
    from kelp.cli.main import main
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
            warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return main([str(a) for a in args])


@pytest.mark.parametrize("row", sorted(_SCOPE))
def test_scope_refusals(tmp_path, probe, row):
    """Each row of the refusal table, in ``kelp info`` and ``kelp run``, with the exact
    message and no output: a mesh other than FESOM2 and HEALPix, the HEALPix pixel geometry,
    ``rk45`` (the capability matrix), the PCHIP reconstruction, depth-linear u/v, the
    combined composition, and a module holding the masked primary beside a velocity term
    (the pair rule ``masked_primary_add``).  Red on the old source: every row but rk45
    accepted.  Mutant: a row dropped from ``_check_velocity_terms`` -> red."""
    edit, message = _SCOPE[row]
    cfg = _case(tmp_path, modules={"stage_probe": {"const_u": 0.1}})
    _edit(cfg, edit)
    _refused_everywhere(cfg, message)


def test_masked_stream_beside_probe_not_the_pair_rule(tmp_path, probe):
    """A ``masked_uv`` requirement on a STREAM (not the primary) beside the probe is not
    matched by the pair rule ``masked_primary_add``: ``kelp info`` accepts the run (the
    stream evaluators are the core's).
    Mutant: the pair rule's selector matching any ``masked_uv`` requirement -> red."""
    import dataclasses
    from kelp.engine import registry
    from tests._module_probe import make_module
    from tests.test_update_state_contract import _ICE_MASKED
    req = dataclasses.replace(_ICE_MASKED, stream="ice")
    registry.register_module(make_module("ice_mod", 94, fields=(req,)))
    ice = tmp_path / "ice.nc"
    cfg = _case(tmp_path, modules={"stage_probe": {"const_u": 0.1}, "ice_mod": {}},
                streams={"ice": {"reader": "fesom2", "path": str(ice), "time_averaging": "instant",
                                 "variables": {"u": "u", "v": "v", "a_ice": "a_ice"}}})
    # a concentration with ice over the whole run, so its units are decided from the values
    xr.Dataset({k: (("time", "nod2"), np.full((5, _mesh().n_nodes), 0.9 if k == "a_ice" else 0.0))
                for k in ("u", "v", "a_ice")},
               coords={"time": ("time", np.arange(5) * H,
                                {"units": ORIGIN, "calendar": "standard"})}).to_netcdf(ice)
    rc, _out, err = _info(cfg)
    assert rc == 0, err
    assert "masked_primary_add" not in err


# ---------------------------------------------------------------------------
# 9. a velocity_lock writer is a velocity writer too
# ---------------------------------------------------------------------------

def _lock_kernel(time_dir):
    return time_dir * 0.0


def test_velocity_lock_writer_covered(tmp_path, probe):
    """A module whose only velocity kernel is a ``velocity_lock`` one (kind ``state``, output
    ``alpha``, beside its ``masked_uv`` requirement on an ice stream) gets the scope refusals
    and the statistics refusal, naming it (the scope refusal comes before the last check of
    the resolution, which refuses stream evaluators; the statistics part lifts that check).
    Mutants: the writers taken from ``velocity_add`` kernels only -> red; the PCHIP refusal
    dropped -> red."""
    import dataclasses
    from kelp.api import KernelSpec
    from kelp.engine import registry
    from tests._module_probe import make_module
    from tests.test_update_state_contract import _ICE_MASKED
    masked = dataclasses.replace(_ICE_MASKED, stream="ice")
    lock = make_module("locker", 98, writes=("velocity.lock",), fields=(masked,),
                       kernels=(KernelSpec("velocity_lock", _lock_kernel, ("time_dir",),
                                           ("alpha",), vel_lock_kind="state"),))
    registry.register_module(lock)
    from kelp.core.config import load_config

    def case(tmp, name):
        ice = Path(tmp) / "ice.nc"
        cfg = _case(tmp, modules={"locker": {}}, name=name,
                    streams={"ice": {"reader": "fesom2", "path": str(ice),
                                     "time_averaging": "instant",
                                     "variables": {"u": "u", "v": "v", "a_ice": "a_ice"}}})
        xr.Dataset({k: (("time", "nod2"), np.zeros((2, _mesh().n_nodes)))
                    for k in ("u", "v", "a_ice")},
                   coords={"time": ("time", np.array([0.0, H]),
                                    {"units": ORIGIN, "calendar": "standard"})}).to_netcdf(ice)
        return cfg

    cfg = case(tmp_path, "config.yaml")
    _edit(cfg, _SCOPE["pchip"][0])
    with pytest.raises(ValueError) as exc:
        load_config(str(cfg))
    assert str(exc.value) == _SCOPE["pchip"][1].replace("stage_probe", "locker")
    # the statistics refusal comes after the resolution: lift its last check (gone once
    # stream evaluators run) so the resolution reaches the statistics section
    probe.setattr(registry, "_refuse_stream_evaluators", lambda *a, **k: None, raising=False)
    cfg2 = case(tmp_path / "s", "config.yaml")
    _edit(cfg2, lambda d: d.update(statistics={
        "grids": {"g": {"lonlat": {"lon": [-3, 3, 0.5], "lat": [-2, 2, 0.5]}}},
        "items": [{"name": "s", "type": "sums", "by": ["cell"], "grid": "g",
                   "quantities": ["u"]}]}))
    with pytest.raises(ValueError) as exc:
        load_config(str(cfg2))
    assert "(modules: locker)" in str(exc.value)


# ---------------------------------------------------------------------------
# 10. the statistics that read u and v
# ---------------------------------------------------------------------------

_SAMPLE = "the primary velocity sample, not the particle's velocity, in a run with velocity terms"
_GRID = {"g": {"lonlat": {"lon": [-3, 3, 0.5], "lat": [-2, 2, 0.5]}}}


def _item(type_, **options):
    from types import SimpleNamespace
    return SimpleNamespace(type=type_, options=options)


def _stats(*items, references=(), quantities=()):
    from types import SimpleNamespace
    return SimpleNamespace(items=list(items), references={r: None for r in references},
                           quantities={q: None for q in quantities})


_SCAN = [  # (statistics, the path of the first use, the name)
    (_stats(_item("sums", quantities=["age", "u"])), "statistics.items[0].quantities", "u"),
    (_stats(_item("sums", quantities=["u_eddy"])), "statistics.items[0].quantities", "u_eddy"),
    (_stats(_item("sums", quantities=["delta_v"])), "statistics.items[0].quantities", "delta_v"),
    (_stats(references=["r"]), "statistics.references.r", "u and v"),
    (_stats(_item("age_moments", velocity=True)), "statistics.items[0].velocity", "u and v"),
    (_stats(_item("age_moments", davis=True)), "statistics.items[0].davis", "u and v"),
    (_stats(_item("crossings", log_properties=["u", "v"])),
     "statistics.items[0].log_properties", "u"),
    (_stats(_item("horizon_crossings", log_properties=["thetao", "v"])),
     "statistics.items[0].log_properties", "v"),
    (_stats(_item("field_events", log_properties=["v"])),
     "statistics.items[0].log_properties", "v"),
    (_stats(_item("regions", log_properties=["v"])), "statistics.items[0].log_properties", "v"),
    (_stats(_item("along_path", extrema=["z", "u"])), "statistics.items[0].extrema", "u"),
    (_stats(quantities=["change_u"]), "statistics.quantities.change_u", "u"),
]


@pytest.mark.parametrize("k", range(len(_SCAN)))
def test_statistics_scan(k):
    """Every key that reads the horizontal velocity sample is found and refused, naming
    the key: ``sums`` quantities ``u`` / ``u_eddy`` / ``delta_v``, a reference,
    ``age_moments`` ``velocity`` / ``davis``, ``log_properties`` of ``crossings``,
    ``horizon_crossings``, ``field_events`` and ``regions``, ``along_path`` ``extrema``, the
    bound ``change_u``.  Mutant: ``log_properties`` not scanned -> red."""
    from kelp.statistics.config import check_velocity_terms, horizontal_velocity_uses
    stats, path, name = _SCAN[k]
    assert horizontal_velocity_uses(stats)[0] == path
    verb = "are" if name == "u and v" else "is"
    with pytest.raises(ValueError) as exc:
        check_velocity_terms(stats, ("stage_probe",))
    assert str(exc.value) == (f"{path}: {name} {verb} the primary velocity sample, not the "
                              "particle's velocity, in a run with velocity terms (modules: "
                              "stage_probe); remove u and v here")
    check_velocity_terms(stats, ())                    # no velocity terms: nothing refused


def test_statistics_scan_more_uses_and_w():
    """Three uses name the first and ``2 more uses`` with their paths, in configuration
    order; ``field_events.change_sums`` of ``u`` is a use of its own; ``w`` (in
    ``log_properties`` and in ``sums``) is not a use."""
    from kelp.statistics.config import check_velocity_terms, horizontal_velocity_uses
    stats = _stats(_item("sums", quantities=["w", "u"]),
                   _item("field_events", log_properties=["u"], change_sums={"by": ["hold"]}),
                   references=["r"])
    assert horizontal_velocity_uses(stats) == (
        "statistics.items[0].quantities", "statistics.items[1].log_properties",
        "statistics.items[1].change_sums", "statistics.references.r")
    with pytest.raises(ValueError) as exc:
        check_velocity_terms(stats, ("stage_probe",))
    assert str(exc.value).endswith(
        "remove u and v here; 3 more uses: statistics.items[1].log_properties, "
        "statistics.items[1].change_sums, statistics.references.r")
    check_velocity_terms(_stats(_item("sums", quantities=["w", "z"]),
                                _item("crossings", log_properties=["w"])), ("stage_probe",))


_SECTIONS = {
    "sums_u": ({"grids": _GRID, "items": [{"name": "s", "type": "sums", "by": ["cell"],
                                           "grid": "g", "quantities": ["age", "u"]}]},
               "statistics.items[0].quantities: u is "),
    "crossings_log": ({"items": [{"name": "c", "type": "crossings", "by": ["line"],
                                  "lines": {"inline": [{"name": "m",
                                                        "coords": [[0.5, -1.0], [0.5, 1.0]]}]},
                                  "log": True, "log_properties": ["u", "v"]}]},
                      "statistics.items[0].log_properties: u is "),
    "along_path": ({"items": [{"name": "p", "type": "along_path", "extrema": ["u"]}]},
                   "statistics.items[0].extrema: u is "),
    "age_moments": ({"items": [{"name": "m", "type": "age_moments", "ages_days": [0.125],
                                "velocity": True}]},
                    "statistics.items[0].velocity: u and v are "),
    "three_uses": ({"grids": _GRID, "items": [
        {"name": "s", "type": "sums", "by": ["cell"], "grid": "g", "quantities": ["u"]},
        {"name": "t", "type": "sums", "by": ["cell"], "grid": "g", "quantities": ["v_eddy"],
         "reference": "r"}],
        "references": {"r": {"grid": "g", "file": "ref.nc", "u": "u", "v": "v"}}},
        "statistics.items[0].quantities: u is "),
}


@pytest.mark.parametrize("case", sorted(_SECTIONS))
def test_statistics_refusals(tmp_path, probe, case):
    """A statistics section that reads ``u`` / ``v`` beside a velocity term: refused by
    ``load_config`` (fail fast), by ``kelp info`` (exit 1) and by a run of a configuration
    built in Python (``run_tracking``, before any output), with one text naming the key and
    the writer; three uses name the first and ``2 more uses``.  The same section without
    the term loads.  ``FlowSampler`` refuses the configuration.  Red on the old source
    (accepted).  Mutant: the refusal only in the run preflight -> red (``load_config``)."""
    import dataclasses
    from kelp.core.config import load_config
    from kelp.statistics.config import parse_statistics
    from kelp.tracking import run_tracking
    section, where = _SECTIONS[case]
    tmp = tmp_path / "a"
    tmp.mkdir()
    xr.Dataset({"u": (("lat", "lon"), np.zeros((8, 12))), "v": (("lat", "lon"), np.zeros((8, 12)))},
               coords={"lat": np.arange(8) * 0.5 - 1.75,
                       "lon": np.arange(12) * 0.5 - 2.75}).to_netcdf(tmp / "ref.nc")
    cfg = _case(tmp, modules={"stage_probe": {"const_u": 0.1}})
    _edit(cfg, lambda d: d.update(statistics=section))
    with pytest.raises(ValueError) as exc:
        load_config(str(cfg))
    msg = str(exc.value)
    assert msg.startswith(where) and _SAMPLE in msg and "(modules: stage_probe)" in msg, msg
    if case == "three_uses":
        assert msg.endswith("; 2 more uses: statistics.items[1].quantities, "
                            "statistics.references.r"), msg
    rc, _out, err = _info(cfg)
    assert rc == 1 and msg in err, err
    plain = _edit(Path(cfg), lambda d: d.pop("statistics"))
    config = dataclasses.replace(load_config(str(plain)),
                                 statistics=parse_statistics(section, tmp))
    with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError) as exc:
            run_tracking(config)
    assert str(exc.value) == msg
    assert not (tmp / "out.nc").exists()
    # without the term the section loads
    free = _case(tmp_path / "b", modules={})
    (tmp_path / "b" / "ref.nc").write_bytes((tmp / "ref.nc").read_bytes())
    _edit(free, lambda d: d.update(statistics=section))
    load_config(str(free))


def test_flow_sampler_refused(tmp_path, probe):
    """``FlowSampler`` / ``sample_velocity`` refuse a configuration with a velocity term
    (u and v are the primary sample, not the particle's velocity) before opening data.
    Mutant: the ``FlowSampler`` check removed -> red."""
    from kelp.statistics import FlowSampler, sample_velocity
    cfg = _case(tmp_path, modules={"stage_probe": {"const_u": 0.1}})
    for call in (lambda: FlowSampler(str(cfg)), lambda: sample_velocity(str(cfg), [0.0], [0.0])):
        with pytest.raises(ValueError, match=r"FlowSampler: u and v are the primary velocity "
                                             r"sample.*\(modules: stage_probe\)"):
            call()


# ---------------------------------------------------------------------------
# 11. the global attributes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("module,attr", [("restart", "restart_x"), ("aux", "aux_stream_x")])
def test_reserved_attribute_prefixes(tmp_path, monkeypatch, capsys, module, attr):
    """A module attribute named with a reserved prefix (``restart_``, ``aux_stream_``) is
    refused as a name the core writes, before any output by ``run_tracking`` and by
    ``kelp info`` (the modules ``restart`` and ``aux``, so the name has the module's own
    prefix and only the reserved prefix refuses it).  Mutant: the old ``restart_``-only
    check -> red (``aux_stream_x``)."""
    from kelp.core.config import load_config
    from kelp.engine import registry
    from kelp.tracking import run_tracking
    from tests import _column_runs as cr
    from tests.test_column_step_runs import _attribute_module
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    registry.register_module(_attribute_module(module, 48, {attr: 1.0}))
    mesh, data = cr.zlevel_case(tmp_path / "data")
    cfg = cr.config(tmp_path / "run", mesh, data, modules={module: {}}, n_steps=2)
    text = (f"modules.{module}: attribute '{attr}' is a global attribute the core writes; "
            "valid: another name <module>_<name>")
    with pytest.raises(ValueError) as exc:
        run_tracking(load_config(str(cfg)))
    assert str(exc.value) == text
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["config.yaml", "seeds.dat"]
    rc, _out, err = _info(cfg)
    assert rc == 1 and text in err, err


def test_velocity_add_modules_attribute(tmp_path, probe):
    """``velocity_add_modules`` names the modules with a ``velocity_add`` kernel; a run
    without one has no such attribute, and the ``kelp info`` line names the writers."""
    cfg = _case(tmp_path / "a", modules={"stage_probe": {"const_u": 0.1}}, time={"n_steps": 1})
    _run(cfg)
    assert _out(tmp_path / "a" / "out.nc").attrs["velocity_add_modules"] == "stage_probe"
    rc, out, _err = _info(cfg)
    assert rc == 0
    assert re.search(r"Velocity terms: +stage_probe through the generic RK driver", out), out
    free = _case(tmp_path / "b", modules={}, time={"n_steps": 1})
    _run(free)
    assert "velocity_add_modules" not in _out(tmp_path / "b" / "out.nc").attrs
    assert "Velocity terms:" not in _info(free)[1]


# ---------------------------------------------------------------------------
# 5. the stage clock of a snapped step
# ---------------------------------------------------------------------------

DT_SNAP = 3599.999
OFFSET = 0.0355


def _band_value(s, T, W, band):
    """The wind of records ``(T, W)`` at the sample time ``s``: the record alone within
    ``band`` of it, else the linear blend of the two around ``s`` (the design's rule)."""
    k = int(np.argmin(np.abs(T - s)))
    if abs(s - T[k]) <= band:
        return W[k]
    a = int(np.searchsorted(T, s)) - 1
    f = (s - T[a]) / (T[a + 1] - T[a])
    return W[a] + f * (W[a + 1] - W[a])


def test_stage_clock_snapped_step_reads_record_alone(tmp_path, probe, monkeypatch):
    """Time-interpolated RK4 on hourly primary records with ``dt = 3599.999 s``: every step
    ends on a record (within ``1e-5·dt = 0.036 s``), so its length is the snapped hour.  An
    hourly wind stream 0.0355 s after the primary's records: the last stage of each step
    lies 0.0355 s before a stream record, inside the band, and reads it alone.  A spy on the sampler shows the stage times
    equal ``planned_sample_times`` of the loop's steps; ``age0`` is ``g·dt``; the
    displacement is ``L·Σ b_k·(alpha·u10(t_k) + beta·(age0 + c_k·L))`` with the wind of the
    band rule.  Mutant: the nominal ``dt`` in the stage times -> red (the last stage
    0.0365 s before the record, outside the band: a blend of two records).  No record is
    read by only one of the two clocks, so the values, not a NaN record, tell them apart."""
    import kelp.engine.velocity_terms as vt
    import kelp.tracking as tr
    from kelp.engine.streams import planned_sample_times
    n_rec, n_steps, alpha, beta = 8, 5, 1.0, 1e-6
    T = np.arange(n_rec + 1) * H + OFFSET
    W = 3.0 + 10.0 * np.sin(np.arange(n_rec + 1, dtype=np.float64))
    wind = _wind(tmp_path / "wind.nc", T, lambda k, la, lo: W[k])
    cfg = _case(tmp_path, n_rec=n_rec, layout="elem", streams=_atmos(wind),
                numerics={"integrator": "rk4", "uv_interp": "leastsq", "dt": DT_SNAP},
                time={"start_time_idx": 0, "n_steps": n_steps},
                modules={"stage_probe": {"stream": "atmos", "alpha": alpha, "age_beta": beta}})
    seen_t, steps, ages = [], [], []
    real_sample, real_direct = vt._sample_source, tr._step_direct

    def spy_sample(src, t_k, *a, **k):
        seen_t.append(float(t_k))
        return real_sample(src, t_k, *a, **k)

    def spy_direct(step_fn, state, vel, mesh, step_len, *a, **k):
        terms = k.get("terms")
        steps.append((float(terms.t_start), float(step_len)))
        ages.append(np.asarray(terms.age0, dtype=np.float64).copy())
        return real_direct(step_fn, state, vel, mesh, step_len, *a, **k)

    monkeypatch.setattr(vt, "_sample_source", spy_sample)
    monkeypatch.setattr(tr, "_step_direct", spy_direct)
    _run(cfg)
    assert len(steps) == n_steps
    # the steps end on the records: their length is the hour, not the nominal dt
    for g, (t0, L) in enumerate(steps):
        assert t0 == g * H and L == H, (g, t0, L)
        np.testing.assert_array_equal(ages[g], g * DT_SNAP)
    planned = planned_sample_times(np.array(steps), (0.0, 0.5, 0.5, 1.0), passive=False,
                                   active=True, plan_end=False, time_dir=1.0)
    np.testing.assert_array_equal(np.unique(seen_t), planned)
    lon, _lat = _track(_out(tmp_path / "out.nc"))
    band = 1e-5 * DT_SNAP
    x = lon[0, 0]
    for g, (t0, L) in enumerate(steps):
        vel = 0.0
        for b, c in zip((1 / 6, 1 / 3, 1 / 3, 1 / 6), (0.0, 0.5, 0.5, 1.0)):
            s = t0 + c * L
            vel += b * (alpha * _band_value(s, T, W, band) + beta * (g * DT_SNAP + c * L))
        x = x + _deg(L * vel)
        assert abs(lon[0, g + 1] - x) <= TOL_DEG, (g, lon[0, g + 1], x)


# ---------------------------------------------------------------------------
# 12. the stream attributes: file names, not folders
# ---------------------------------------------------------------------------

def _concat(shards, out):
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "utils"))
    try:
        from concat_trajectories import concat_trajectories
    finally:
        sys.path.pop(0)
    concat_trajectories([str(s) for s in shards], str(out))
    return out


def _stream_shard(tmp, lo, wind_name):
    """Shard ``lo`` (one particle of two, ``data.particle_offset: lo``) of an RK4 run
    with the term ``0.1·u10`` of a wind file ``wind_name`` in the shard's own folder."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    seeds = ((0.0, 0.0), (0.4, 0.2))
    wind = _wind(tmp / wind_name, np.arange(6) * H, lambda k, la, lo_: 5.0 + 0.5 * k)
    cfg = _case(tmp, n_rec=6, layout="elem", seeds=(seeds[lo],), out="out.zarr",
                numerics={"integrator": "rk4", "uv_interp": "leastsq"},
                streams=_atmos(wind), time={"n_steps": 3},
                modules={"stage_probe": {"stream": "atmos", "alpha": 0.1}})
    _edit(cfg, lambda d: d["data"].update(particle_offset=lo))
    _run(cfg)
    return tmp / "out.zarr"


def test_stream_attributes_folders_concat(tmp_path, probe):
    """``aux_stream_<name>`` holds the stream's canonical settings with each path reduced
    to its file name: two shards whose stream files sit in different folders under the
    same name merge, and the merged store keeps the name.  Mutant: the full path kept in
    the attribute -> red (the shards differ)."""
    import zarr
    a = _stream_shard(tmp_path / "a", 0, "wind.nc")
    b = _stream_shard(tmp_path / "b", 1, "wind.nc")
    attrs = dict(zarr.open_group(str(a), mode="r").attrs)
    canonical = json.loads(attrs["aux_stream_atmos"])
    assert canonical["path"] == ["wind.nc"]
    assert " .. " in attrs["aux_stream_atmos_time"]            # "<clock>; <first> .. <last>; ..."
    merged = _concat([a, b], tmp_path / "merged.zarr")
    got = dict(zarr.open_group(str(merged), mode="r").attrs)
    assert got["aux_stream_atmos"] == attrs["aux_stream_atmos"]


def test_stream_attributes_other_file_name_refused(tmp_path, probe):
    """Two shards whose stream files have different names are refused by the merge,
    naming the attribute."""
    a = _stream_shard(tmp_path / "a", 0, "wind.nc")
    b = _stream_shard(tmp_path / "b", 1, "wind_b.nc")
    with pytest.raises(ValueError, match=r"attr 'aux_stream_atmos' = .*wind_b\.nc.* differs "
                                         r"from the first shard's .*wind\.nc"):
        _concat([a, b], tmp_path / "merged.zarr")
