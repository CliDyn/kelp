"""Configured pure-ice runs (``modules.sea_ice``) against independently
computed numbers: uniform ice on the sphere, the masked stop at an ice edge,
the stop over a moving edge forward and backward, open-water noise and a
smeared remap, the HEALPix wet mask, the preflight rows of the run modes,
the clock rows, a HEALPix run that starts in open water, a separate FESOM2
``vice`` file and a percent store exactly at the thresholds.

Plane strip cases are put on the equator: node columns at longitude
``x / 111 120`` degrees, three element rows between -0.02 and +0.02 degrees,
the particle on latitude 0 with ``v = 0``, so a step moves it ``U * dt``
metres (``cos 0 = 1``) and the barycentric weights equal the plane ones;
positions are compared in metres, ``x = lon * 111 120``.  The cases on the
sphere use 1-degree lon/lat patches.  The stores are float64 FESOM2 node
files with instantaneous records at 00:00 (``data.time_averaging:
instant``, temporal interpolation), so a step shorter than a day blends the
two records around it.  Only synthetic files in ``tmp_path``.
"""
from __future__ import annotations

import io
import math
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from kelp.core.geometry import METERS_PER_DEG_LAT as M
from kelp.core.particles import ParticleStatus, StatusReason
from kelp.engine import registry
from tests._sea_ice_meshes import equator_strip_mesh, lonlat_mesh, strip_column
from tests._sea_ice_synth import (NPIX, OCEAN_PIX, pixel_field, sea_ice_yaml, write_fesom2_mesh,
                                  write_healpix_store)

DAY = 86400.0
EPOCH = "2005-01-01 00:00:00"
ALIVE = int(ParticleStatus.ALIVE)
OUTSIDE = int(ParticleStatus.OUTSIDE)
RETIRED = int(ParticleStatus.RETIRED)
ICE_ABSENT = int(StatusReason.ICE_ABSENT)
#: ``ice_end_kind`` values
KIND_THRESHOLD, KIND_ALL_MASKED = 1, 2

#: the four uniform-ice cases on the sphere: (patch, start lon, start lat, u, v, end lon, end lat)
UNIFORM_CASES = {
    "u_only": ("north", 0.0, 75.0, 0.10, 0.0, 9.0125260682, 75.0),
    "v_only": ("north", 0.0, 75.0, 0.0, 0.05, 0.0, 76.1663066955),
    "uv_north": ("north", -10.0, 70.0, 0.10, 0.05, -2.9812502464, 71.1663066955),
    "uv_south": ("south", 0.0, -65.0, -0.08, 0.03, -4.3588173566, -64.3002159827),
}
#: integrator order -> (dt in s, tolerance in degrees) of the uniform-ice ends
UNIFORM_TOL = {4: (10800.0, 1e-9), 2: (3600.0, 5e-8)}
#: the same for the backward, time-varying field
BACKWARD_TOL = {4: (10800.0, 1e-9), 2: (3600.0, 1e-6)}
INTEGRATOR = {4: "rk4", 2: "rk2"}

#: the open-water noise magnitudes (m/s)
NOISE = (1.2e-7, 1.1e-5, 2.5e-5)


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


@pytest.fixture
def fresh_warnings(monkeypatch):
    """The HEALPix reader's once-per-process warnings, emptied for the test."""
    import kelp.readers.healpix as hpx
    monkeypatch.setattr(hpx, "_WARNED", set())


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _patch(name):
    """The 1-degree lon/lat patches: 40 W - 40 E over 60 - 88 N or 80 - 50 S."""
    if name == "north":
        return lonlat_mesh(-40.0, 40.0, 60.0, 88.0, 1.0)
    return lonlat_mesh(-40.0, 40.0, -80.0, -50.0, 1.0)


def _rows(value, n_records, size):
    """``(n_records, size)`` float64: a number, an array or ``value(k)``."""
    out = np.empty((n_records, size), dtype=np.float64)
    for k in range(n_records):
        row = value(k) if callable(value) else value
        out[k] = np.broadcast_to(np.asarray(row, dtype=np.float64), (size,))
    return out


def _node_file(path, n_nodes, fields, *, n_records, times=None, epoch=EPOCH, attrs=None,
               var_attrs=None, bounds=None):
    """One FESOM2 file of float64 node variables on ``(time, nod2)``; the
    record times (s since ``epoch``) default to 00:00 of each day."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    secs = np.arange(n_records) * DAY if times is None else np.asarray(times, dtype=np.float64)
    ds = xr.Dataset({nm: (("time", "nod2"), _rows(v, n_records, n_nodes))
                     for nm, v in fields.items()},
                    coords={"time": ("time", secs, {"units": f"seconds since {epoch}",
                                                    "calendar": "standard"})})
    for nm, at in (var_attrs or {}).items():
        ds[nm].attrs.update(at)
    if bounds is not None:
        ds["time_bnds"] = (("time", "nbnd"), np.asarray(bounds, dtype=np.float64))
        ds["time"].attrs["bounds"] = "time_bnds"
    ds.attrs.update(dict(attrs or {}))
    ds.to_netcdf(p)
    return p


def _write_seeds(path, rows):
    """A seed file of ``lon lat`` rows at full precision."""
    p = Path(path)
    p.write_text("".join(" ".join(repr(float(v)) for v in row) + "\n" for row in rows))
    return p


def _merge(base, sections):
    for key, value in sections.items():
        if key in base and key != "modules" and isinstance(value, dict):
            merged = dict(base[key])
            merged.update(value)
            base[key] = merged
        else:
            base[key] = value
    return base


def _fesom2_case(tmp, mesh, fields, seeds, *, n_records, times=None, attrs=None,
                 var_attrs=None, bounds=None, v_file=None, **sections):
    """The mesh diagnostic, ``data.nc`` with ``fields`` (and, with
    ``v_file``, ``data_v.nc`` with those fields as ``data.ncinput_v``), the
    seed file and the configuration: RK4, instantaneous records,
    ``modules.sea_ice`` with ``conc_var: a_ice``.  Returns its path."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    mesh_path = write_fesom2_mesh(tmp / "mesh", mesh)
    data = _node_file(tmp / "data.nc", mesh.n_nodes, fields, n_records=n_records,
                      times=times, attrs=attrs, var_attrs=var_attrs, bounds=bounds)
    sec = {"mesh": {"type": "fesom2", "meshpath": str(mesh_path)},
           "data": {"ncinput": str(data), "inicloud": str(_write_seeds(tmp / "seeds.dat", seeds)),
                    "time_averaging": "instant"},
           "numerics": {"integrator": "rk4"},
           "modules": {"sea_ice": {"conc_var": "a_ice"}}}
    if v_file is not None:
        vp = _node_file(tmp / "data_v.nc", mesh.n_nodes, v_file, n_records=n_records,
                        times=times)
        sec["data"]["ncinput_v"] = str(vp)
    return sea_ice_yaml(tmp, **_merge(sec, sections))


def _run(cfg):
    """Run the configuration; returns the loaded output and the warning texts."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    out, err = io.StringIO(), io.StringIO()
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        with redirect_stdout(out), redirect_stderr(err):
            run_tracking(load_config(str(cfg)))
    with xr.open_dataset(Path(cfg).parent / "out.nc", decode_times=False) as ds:
        return ds.load(), [str(w.message) for w in got]


def _refused(cfg):
    """The message of the refusal of the configuration; no output written."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    out, err = io.StringIO(), io.StringIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with redirect_stdout(out), redirect_stderr(err):
            with pytest.raises(ValueError) as exc:
                run_tracking(load_config(str(cfg)))
    assert not (Path(cfg).parent / "out.nc").exists()
    return str(exc.value)


def _x(out):
    """Positions along the equator strip in metres, ``(trajectory, record)``."""
    return out["lon"].values * M


def _at_time(out, t):
    """The record index of the step ending at ``t`` s after the epoch."""
    hit = np.flatnonzero(out["time"].values == t)
    assert hit.size == 1, t
    return int(hit[0])


def _end(out, p=0):
    return (int(out["status"].values[p, -1]), int(out["failure_reason"].values[p, -1]),
            int(out["ice_end_n"].values[p]), float(out["ice_end_conc"].values[p]),
            int(out["ice_end_kind"].values[p]))


def _strip(x_last_m, dx_m, x_first_m=0.0):
    xs = np.arange(x_first_m, x_last_m + 0.5 * dx_m, dx_m)
    mesh = equator_strip_mesh(xs)
    return mesh, xs, strip_column(mesh, xs), mesh.nodes_lon * M


# ---------------------------------------------------------------------------
# 1-4. uniform ice on the sphere; units, frame, backward
# ---------------------------------------------------------------------------

def _uniform_case(tmp, name, order, *, a=0.9, var_attrs=None, attrs=None):
    patch, lon0, lat0, u, v, _, _ = UNIFORM_CASES[name]
    mesh = _patch(patch)
    dt, _ = UNIFORM_TOL[order]
    return _fesom2_case(tmp, mesh, {"uice": u, "vice": v, "a_ice": a}, [(lon0, lat0)],
                        n_records=31, var_attrs=var_attrs, attrs=attrs,
                        numerics={"integrator": INTEGRATOR[order], "dt": dt},
                        time={"start_time_idx": 0, "n_steps": int(round(30 * DAY / dt))})


@pytest.mark.parametrize("order", [4, 2], ids=["rk4", "rk2"])
@pytest.mark.parametrize("name", list(UNIFORM_CASES))
def test_uniform_ice_analytic_ends_configured(tmp_path, name, order):
    """Uniform ice (``A = 0.9`` at every node and daily record) on the
    1-degree patches, 30 days: u only from 0E 75N ``(0.10, 0)`` ends at
    ``9.0125260682, 75``; v only ``(0, 0.05)`` at ``0, 76.1663066955``; from
    10W 70N ``(0.10, 0.05)`` at ``-2.9812502464, 71.1663066955`` (the rhumb
    line); from 0E 65S ``(-0.08, 0.03)`` at ``-4.3588173566,
    -64.3002159827``.  RK4 with ``dt = 10 800 s`` within 1e-9 degrees, RK2
    with ``dt = 3 600 s`` within 5e-8; every particle ends ``ALIVE`` with
    reason 0 and no ice end.

    Red on the source before the module (``modules: unknown module
    'sea_ice'``)."""
    out, _ = _run(_uniform_case(tmp_path, name, order))
    _, _, _, _, _, lon_e, lat_e = UNIFORM_CASES[name]
    tol = UNIFORM_TOL[order][1]
    assert int(out["status"].values[0, -1]) == ALIVE
    assert int(out["failure_reason"].values[0, -1]) == 0
    assert int(out["ice_end_n"].values[0]) == -1 and int(out["ice_end_kind"].values[0]) == 0
    assert abs(out["lon"].values[0, -1] - lon_e) <= tol
    assert abs(out["lat"].values[0, -1] - lat_e) <= tol


def test_units_in_runs(tmp_path):
    """The units from the values (particle "u only", RK4): fractions (0.9,
    the record maximum 1.0 at a far node) under ``units: "%"`` are decided a
    fraction with the warning, and the particle reaches the analytic end
    ``9.0125260682`` (1e-9 degrees); percent values (10 at the particle, the
    record maximum 95) under ``"%"`` are decided percent and the particle
    ends ``RETIRED`` / ``ICE_ABSENT`` after step 1 at lon ``0.0375521920``
    with ``ice_end_conc`` 0.10.

    Mutant: the units taken from the attribute -> red (the fraction store
    divided by 100 is masked everywhere: ``RETIRED`` in step 1 at the
    release point)."""
    mesh = _patch("north")
    far = (np.asarray(mesh.nodes_lon) == 40.0) & (np.asarray(mesh.nodes_lat) == 88.0)
    pct = {"a_ice": {"units": "%"}}
    frac, msgs = _run(_uniform_case(tmp_path / "frac", "u_only", 4,
                                    a=np.where(far, 1.0, 0.9), var_attrs=pct))
    assert any(m.startswith("the units attribute '%' of a_ice disagrees with the values")
               for m in msgs)
    assert int(frac["status"].values[0, -1]) == ALIVE
    assert abs(frac["lon"].values[0, -1] - 9.0125260682) <= 1e-9

    perc, msgs = _run(_uniform_case(tmp_path / "pct", "u_only", 4,
                                    a=np.where(far, 95.0, 10.0), var_attrs=pct))
    assert not any("units attribute" in m for m in msgs)
    status, reason, n_end, conc, kind = _end(perc)
    assert (status, reason, n_end, kind) == (RETIRED, ICE_ABSENT, 1, KIND_THRESHOLD)
    assert int(perc["status"].values[0, 0]) == RETIRED
    assert abs(perc["lon"].values[0, 0] - 0.0375521920) <= 1e-9
    assert abs(perc["lon"].values[0, -1] - 0.0375521920) <= 1e-9
    assert abs(conc - 0.10) <= 1e-12


def test_frame_in_runs(tmp_path):
    """The FESOM2 vector frame (particle "u only", RK4): a store with
    ``FESOM_autorotate_back_to_geo = 0`` and ``FESOM_force_rotation = -1``
    holds vectors in the model's rotated frame and is refused before any
    output; with ``(-1, -1)`` (the CORE2 attributes) the particle reaches
    the analytic end ``9.0125260682`` (1e-9 degrees).

    Red on the source before the frame rule (the rotated store runs)."""
    rot = {"FESOM_autorotate_back_to_geo": 0, "FESOM_force_rotation": -1}
    msg = _refused(_uniform_case(tmp_path / "rot", "u_only", 4, attrs=rot))
    assert "FESOM_autorotate_back_to_geo = 0 and FESOM_force_rotation = -1" in msg
    assert "rotated frame" in msg
    geo = {"FESOM_autorotate_back_to_geo": -1, "FESOM_force_rotation": -1}
    out, _ = _run(_uniform_case(tmp_path / "geo", "u_only", 4, attrs=geo))
    assert int(out["status"].values[0, -1]) == ALIVE
    assert abs(out["lon"].values[0, -1] - 9.0125260682) <= 1e-9


@pytest.mark.parametrize("order", [4, 2], ids=["rk4", "rk2"])
def test_backward_time_varying_configured(tmp_path, order):
    """Velocity ``s(t) (0.10, 0.05)`` m/s with ``s = 0.5 + t / T``, ``T = 30
    d``, on daily records (the linear time blend reproduces it); release at
    5E 74N at record 30 (``t = T``), tracked backward (``time_dir = -1``)
    to ``t = 0``: ``∫ s dt = T``, so the end is ``-3.1762748261,
    72.8336933045``; RK4 ``dt = 10 800 s`` within 1e-9 degrees, RK2 ``dt =
    3 600 s`` within 1e-6.

    Mutant: the stage times dropped (every stage at the step start) -> red
    (the end longitude off by 1.6e-2 degrees with RK4)."""
    dt, tol = BACKWARD_TOL[order]

    def s(k):
        return 0.5 + k / 30.0
    cfg = _fesom2_case(tmp_path, _patch("north"),
                       {"uice": lambda k: s(k) * 0.10, "vice": lambda k: s(k) * 0.05,
                        "a_ice": 0.9}, [(5.0, 74.0)], n_records=31,
                       mode={"time_dir": -1.0},
                       numerics={"integrator": INTEGRATOR[order], "dt": dt},
                       time={"start_time_idx": 30, "n_steps": int(round(30 * DAY / dt))})
    out, _ = _run(cfg)
    assert out["time"].values[-1] == 0.0
    assert int(out["status"].values[0, -1]) == ALIVE
    assert abs(out["lon"].values[0, -1] - (-3.1762748261)) <= tol
    assert abs(out["lat"].values[0, -1] - 72.8336933045) <= tol


# ---------------------------------------------------------------------------
# 5. the masked stop at an ice edge
# ---------------------------------------------------------------------------

def test_edge_stop_masked_rk4(tmp_path):
    """The edge row: 25 km node columns, ice (``A = 0.9``, ``u0 = 0.10``
    m/s eastward) on columns 0-4 (0 - 100 km), open water (``A = 0``, ``u =
    v = 0``, the sea-ice model's zeros) beyond; the 15 % contour at 120.833
    km, the 1 % contour at 124.722 km, both in the edge element 100 - 125 km.
    Release at 87.5 km, RK4 ``dt = 600 s``: the masked velocity stays
    ``u0`` in the edge element, so the particle reaches the 15 % contour at
    333 333.3 s and ends ``RETIRED`` / ``ICE_ABSENT`` at step 556 (``t`` =
    333 600 s) at x = 120 860 m (0.01 m) with ``ice_end_conc`` 0.14904
    (``0.9 * 4 140 / 25 000``; 3.6e-7, the position tolerance times the
    gradient); at ``t = 300 000 s`` it is at 117 500 m.

    Mutant: no concentration mask -> red (the unmasked velocity slows to
    ``(1 - f) u0`` in the edge element: 112 585.37 m at 300 000 s, the stop
    at step 955)."""
    mesh, _, col, _ = _strip(200000.0, 25000.0)
    ice = col <= 4
    cfg = _fesom2_case(tmp_path, mesh,
                       {"uice": np.where(ice, 0.10, 0.0), "vice": 0.0,
                        "a_ice": np.where(ice, 0.9, 0.0)},
                       [(87500.0 / M, 0.0)], n_records=6,
                       numerics={"dt": 600.0}, time={"start_time_idx": 0, "n_steps": 600})
    out, _ = _run(cfg)
    x = _x(out)[0]
    status, reason, n_end, conc, kind = _end(out)
    assert (status, reason, n_end, kind) == (RETIRED, ICE_ABSENT, 556, KIND_THRESHOLD)
    k = _at_time(out, 333600.0)
    assert int(out["status"].values[0, k - 1]) == ALIVE
    assert int(out["status"].values[0, k]) == RETIRED
    assert abs(x[k] - 120860.0) <= 0.01
    assert abs(conc - 0.14904) <= 3.6e-7
    assert abs(x[_at_time(out, 300000.0)] - 117500.0) <= 0.01
    assert np.all(x[k:] == x[k])


# ---------------------------------------------------------------------------
# 6-7. the stop over a moving edge
# ---------------------------------------------------------------------------

G = 3e-6            # concentration gradient (1/m)
U0 = 0.10           # ice speed (m/s) where A >= 0.01


def _moving_edge_case(tmp, conc, *, time_dir, start, n_steps, n_records):
    """10 km node columns, x from -300 to 300 km; ``A(x, t)`` clipped to
    [0, 1] per daily record, ``u = u0`` where ``A >= 0.01`` and 0 below;
    release at x = 0."""
    mesh, _, _, xn = _strip(300000.0, 10000.0, -300000.0)

    def a(k):
        return np.clip(conc(xn, k * DAY), 0.0, 1.0)

    def u(k):
        return np.where(a(k) >= 0.01, U0, 0.0)
    return _fesom2_case(tmp, mesh, {"uice": u, "vice": 0.0, "a_ice": a}, [(0.0, 0.0)],
                        n_records=n_records, mode={"time_dir": time_dir},
                        numerics={"dt": 3600.0},
                        time={"start_time_idx": start, "n_steps": n_steps})


def test_moving_edge_forward_melt(tmp_path):
    """A retreating edge: ``A = 0.6 - g x - r t`` with ``g = 3e-6`` per m and
    ``r = g * 0.05`` m/s (the edge retreats at 5 cm/s), RK4 ``dt = 3 600
    s``, release at x = 0, t = 0.  Along the path ``A_p = 0.6 - (g u0 + r)
    t`` falls to 0.15 at 1 000 000 s: ``RETIRED`` / ``ICE_ABSENT`` at step
    278 (``t`` = 1 000 800 s) at x = 100 080 m (1e-6 m; the end-of-step
    position kept) with ``ice_end_conc`` 0.14964 (1e-12).

    Mutants: the stop test on the step-start concentration -> red (one step
    late: step 279); ``A`` not blended in time (the step's first record) ->
    red (the record's stale concentration delays the stop by about a
    day)."""
    r = G * 0.05
    out, _ = _run(_moving_edge_case(tmp_path, lambda x, t: 0.6 - G * x - r * t, time_dir=1.0,
                                    start=0, n_steps=300, n_records=14))
    status, reason, n_end, conc, kind = _end(out)
    assert (status, reason, n_end, kind) == (RETIRED, ICE_ABSENT, 278, KIND_THRESHOLD)
    k = _at_time(out, 1000800.0)
    assert k == 277 and int(out["status"].values[0, k]) == RETIRED
    assert int(out["status"].values[0, k - 1]) == ALIVE
    assert abs(_x(out)[0, k] - 100080.0) <= 1e-6
    assert abs(conc - 0.14964) <= 1e-12


def test_moving_edge_backward_formation(tmp_path):
    """An advancing edge tracked backward to its formation: ``A = a0 + g x +
    r' t`` with ``r' = 2e-7`` per s and ``a0 = 0.9 - r' * 30 d``; release at
    x = 0 at ``t_R = 30 d`` (``A = 0.9``), ``time_dir = -1``, RK4 ``dt = 3
    600 s``.  Along the path ``A_p = 0.9 - (g u0 + r') (t_R - t)`` reaches
    0.15 at ``t_R - t = 1 500 000 s``: ``RETIRED`` / ``ICE_ABSENT`` at step
    417, ``t`` = 1 090 800 s (12.625 d), x = -150 120 m (1e-6 m),
    ``ice_end_conc`` 0.1494 (1e-12); the ice age at release is 17.375 d.

    Mutant: the stop test on the step-start concentration -> red (step
    418)."""
    rp = 2e-7
    t_r = 30 * DAY
    a0 = 0.9 - rp * t_r
    out, _ = _run(_moving_edge_case(tmp_path, lambda x, t: a0 + G * x + rp * t, time_dir=-1.0,
                                    start=30, n_steps=450, n_records=31))
    status, reason, n_end, conc, kind = _end(out)
    assert (status, reason, n_end, kind) == (RETIRED, ICE_ABSENT, 417, KIND_THRESHOLD)
    k = _at_time(out, 1090800.0)
    assert k == 416 and int(out["status"].values[0, k]) == RETIRED
    assert int(out["status"].values[0, k - 1]) == ALIVE
    assert abs(_x(out)[0, k] - (-150120.0)) <= 1e-6
    assert abs(conc - 0.1494) <= 1e-12
    assert (t_r - out["time"].values[k]) / DAY == 17.375


# ---------------------------------------------------------------------------
# 8-10. open-water noise and a smeared remap
# ---------------------------------------------------------------------------

def _noise(seed, magnitude, n_records, n_nodes):
    """Velocity rows of ``magnitude`` with a seeded random direction per
    node and record."""
    rng = np.random.default_rng(seed)
    th = rng.uniform(0.0, 2.0 * math.pi, size=(n_records, n_nodes))
    return magnitude * np.cos(th), magnitude * np.sin(th)


@pytest.mark.parametrize("level", range(3), ids=["1.2e-7", "1.1e-5", "2.5e-5"])
def test_open_water_noise_ends_at_once(tmp_path, level):
    """A release in open water (``A = 0``) under velocity noise of 1.2e-7,
    1.1e-5 or 2.5e-5 m/s (the median open-water speeds of three coupled
    models' ice output) with a seeded random direction per node and record;
    10 km node columns, RK4 ``dt = 3 600 s``, release at 150 km.  Every
    stage of step 1 is all-masked, so the particle ends ``RETIRED`` /
    ``ICE_ABSENT`` in step 1 at its release point (displacement exactly 0),
    with ``ice_end_n`` 0 (the step start), ``ice_end_conc`` 0 and
    ``ice_end_kind`` 2 (all-masked).  (The node column at x = 0, far from the
    particle, holds ice, so the units can be decided.)

    Mutant: the all-masked end as ``OUTSIDE`` -> red (status 2)."""
    mesh, _, col, _ = _strip(200000.0, 10000.0)
    n_rec = 4
    nu, nv = _noise(1000 + level, NOISE[level], n_rec, mesh.n_nodes)
    x0 = 150000.0
    cfg = _fesom2_case(tmp_path, mesh,
                       {"uice": lambda k: nu[k], "vice": lambda k: nv[k],
                        "a_ice": np.where(col == 0, 0.9, 0.0)},
                       [(x0 / M, 0.0)], n_records=n_rec,
                       numerics={"dt": 3600.0}, time={"start_time_idx": 0, "n_steps": 48})
    out, _ = _run(cfg)
    assert _end(out) == (RETIRED, ICE_ABSENT, 0, 0.0, KIND_ALL_MASKED)
    assert int(out["status"].values[0, 0]) == RETIRED
    assert np.all(out["lon"].values[0] == x0 / M) and np.all(out["lat"].values[0] == 0.0)


def test_ice_into_noise_stops(tmp_path):
    """Ice (``A = 0.9``, 0.05 m/s eastward) on node columns 0-4 (0 - 40 km),
    open water with 2.5e-5 m/s noise beyond; release at 35 km, RK4 ``dt =
    3 600 s``.  The 15 % contour lies at 48.333 km: the particle ends
    ``RETIRED`` / ``ICE_ABSENT`` at step 75 at 48 500 m (1e-6 m) and its
    position does not change in the 20 days that follow."""
    mesh, _, col, _ = _strip(200000.0, 10000.0)
    n_rec = 25
    nu, nv = _noise(2000, NOISE[2], n_rec, mesh.n_nodes)
    ice = col <= 4
    cfg = _fesom2_case(tmp_path, mesh,
                       {"uice": lambda k: np.where(ice, 0.05, nu[k]),
                        "vice": lambda k: np.where(ice, 0.0, nv[k]),
                        "a_ice": np.where(ice, 0.9, 0.0)},
                       [(35000.0 / M, 0.0)], n_records=n_rec,
                       numerics={"dt": 3600.0}, time={"start_time_idx": 0, "n_steps": 75 + 20 * 24})
    out, _ = _run(cfg)
    status, reason, n_end, _, kind = _end(out)
    assert (status, reason, n_end, kind) == (RETIRED, ICE_ABSENT, 75, KIND_THRESHOLD)
    x = _x(out)[0]
    assert int(out["status"].values[0, 73]) == ALIVE and int(out["status"].values[0, 74]) == RETIRED
    assert abs(x[74] - 48500.0) <= 1e-6
    assert out["time"].values[-1] - out["time"].values[74] >= 20 * DAY
    assert np.all(x[74:] == x[74])
    assert np.all(out["lat"].values[0] == 0.0)


def test_smeared_remap_ends_at_once(tmp_path):
    """A smeared remap: ``A = 0.005`` (below the floor 0.01) and ``|u| =
    0.01`` m/s with a seeded random direction at every node and record; RK4
    ``dt = 3 600 s``, release at 150 km: ``RETIRED`` / ``ICE_ABSENT`` in step 1
    at the release point (displacement 0), ``ice_end_kind`` 2.

    Mutant: no concentration mask (a finite velocity counts as ice) -> red
    (the particle moves)."""
    mesh, _, col, _ = _strip(200000.0, 10000.0)
    n_rec = 4
    su, sv = _noise(3000, 0.01, n_rec, mesh.n_nodes)
    x0 = 150000.0
    cfg = _fesom2_case(tmp_path, mesh,
                       {"uice": lambda k: su[k], "vice": lambda k: sv[k], "a_ice": 0.005},
                       [(x0 / M, 0.0)], n_records=n_rec,
                       numerics={"dt": 3600.0}, time={"start_time_idx": 0, "n_steps": 48})
    out, _ = _run(cfg)
    status, reason, n_end, conc, kind = _end(out)
    assert (status, reason, n_end, kind) == (RETIRED, ICE_ABSENT, 0, KIND_ALL_MASKED)
    assert abs(conc - 0.005) <= 1e-15
    assert np.all(out["lon"].values[0] == x0 / M) and np.all(out["lat"].values[0] == 0.0)


# ---------------------------------------------------------------------------
# 11. the HEALPix wet mask from the ocean store
# ---------------------------------------------------------------------------

def _face_xy(pix):
    """Face coordinates ``(x, y)`` of NEST pixels (nside 16)."""
    import healpy
    x, y, _ = healpy.pix2xyf(16, np.asarray(pix), nest=True)
    return np.asarray(x), np.asarray(y)


def _healpix_paths(tmp, n_records, *, wet_store_ice=True, crs=True):
    """The stores of the advancing-edge case: per daily record ``k`` ice
    (``A = 0.9``, ``uice = 0.05`` m/s east, ``vice = 0``) on the ocean
    pixels of face columns ``x <= 4 + k`` and rows 5-9, open water elsewhere
    on the ocean (``A = 0``, ``uice``, ``vice`` NaN), land NaN.  The mesh
    store holds the ocean velocity ``uo``, ``vo`` (finite on the ocean) and,
    with ``wet_store_ice``, the ice velocity of record 0 as well."""
    d = Path(tmp)
    fx, fy = _face_xy(OCEAN_PIX)

    def ice_pix(k):
        return OCEAN_PIX[(fx <= 4 + k) & (fy >= 5) & (fy <= 9)]

    def field(k, ice_value, water_value):
        out = np.full(NPIX, np.nan)
        out[OCEAN_PIX] = water_value
        out[ice_pix(k)] = ice_value
        return out
    kw = dict(n_records=n_records, crs=crs)
    mesh_fields = {"uo": pixel_field({"ocean": 0.1}), "vo": pixel_field({"ocean": 0.0})}
    if wet_store_ice:
        mesh_fields.update({"uice": field(0, 0.05, np.nan), "vice": field(0, 0.0, np.nan)})
    return dict(
        mesh=write_healpix_store(d / "ocean.nc", mesh_fields, **kw),
        uice=write_healpix_store(d / "uice.nc", {"uice": lambda k: field(k, 0.05, np.nan)}, **kw),
        vice=write_healpix_store(d / "vice.nc", {"vice": lambda k: field(k, 0.0, np.nan)}, **kw),
        a_ice=write_healpix_store(d / "a_ice.nc", {"a_ice": lambda k: field(k, 0.9, 0.0)}, **kw))


def _healpix_case(tmp, paths, seeds, *, wet_mask_vars=("uo", "vo"), **sections):
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    mesh = {"type": "healpix", "meshpath": str(paths["mesh"])}
    if wet_mask_vars is not None:
        mesh["wet_mask_vars"] = list(wet_mask_vars)
    sec = {"mesh": mesh,
           "data": {"ncinput": str(paths["uice"]), "ncinput_v": str(paths["vice"]),
                    "ncinput_scalars": [str(paths["a_ice"])],
                    "inicloud": str(_write_seeds(tmp / "seeds.dat", seeds)),
                    "time_averaging": "instant"},
           "numerics": {"integrator": "rk4", "dt": 3600.0},
           "modules": {"sea_ice": {"conc_var": "a_ice"}}}
    return sea_ice_yaml(tmp, **_merge(sec, sections))


def test_healpix_ocean_wet_mask_keeps_particle(tmp_path, fresh_warnings):
    """HEALPix stores (nside 16): the ice edge advances one face column per
    day, the ice velocity is NaN in open water and the mesh comes from the
    ocean velocity (``mesh.wet_mask_vars: [uo, vo]``, 105 dual-mesh nodes).
    The particle starts on the parallel of the pixel centre at face column
    4, row 7 (the eastern corner of the first day's ice), 5 000 m west of
    it, and drifts east at 0.05 m/s (RK4 ``dt = 3 600 s``); with x the
    distance east along the parallel, the node at x = 40 000 m: after 4 d
    it is ``ALIVE`` at x = 52 280 m (1e-6 m).  The same run on the mesh
    built from the ice velocity of the first record (``wet_mask_vars:
    [uice, vice]``, 25 nodes) leaves that mesh at the node: ``OUTSIDE`` at
    step 28 at x = 39 860 m (the end stage of step 28 reaches 40 040 m; the
    step start is kept).

    Mutant: ``mesh.wet_mask_vars`` ignored (the mask from the mesh store's
    ice velocity) -> red (``OUTSIDE`` at step 28)."""
    import healpy
    paths = _healpix_paths(tmp_path / "stores", 6)
    pix = healpy.xyf2pix(16, 4, 7, 5, nest=True)
    lon_n, lat_n = (float(v) for v in healpy.pix2ang(16, pix, nest=True, lonlat=True))
    scale = M * math.cos(math.radians(lat_n))
    lon0 = lon_n - 5000.0 / scale
    run = {"time": {"start_time_idx": 0, "n_steps": 96}}
    ocean, _ = _run(_healpix_case(tmp_path / "ocean", paths, [(lon0, lat_n)], **run))
    x = (ocean["lon"].values[0] - lon_n) * scale + 40000.0
    assert int(ocean["status"].values[0, -1]) == ALIVE
    assert ocean["time"].values[-1] - ocean["time"].values[0] == 95 * 3600.0
    assert abs(x[-1] - 52280.0) <= 1e-6
    assert np.all(np.abs(ocean["lat"].values[0] - lat_n) <= 1e-12)

    ice, _ = _run(_healpix_case(tmp_path / "ice", paths, [(lon0, lat_n)],
                                wet_mask_vars=("uice", "vice"), **run))
    st = ice["status"].values[0]
    first_out = int(np.flatnonzero(st == OUTSIDE)[0]) + 1
    assert first_out == 28 and np.all(st[:27] == ALIVE)
    xi = (ice["lon"].values[0] - lon_n) * scale + 40000.0
    assert abs(xi[27] - 39860.0) <= 1e-6


# ---------------------------------------------------------------------------
# 12. the preflight rows of the run modes
# ---------------------------------------------------------------------------

def _hook_module(hook):
    """A module whose one kernel is on ``hook``."""
    from kelp.api import BackwardPolicy, KernelSpec, Resources

    def kick(z):
        return (z + 0.0,)

    class HookModule:
        name = "hooked"
        version = "1.0"
        module_id = 72

        @classmethod
        def parse_config(cls, raw):
            return cls()

        def canonical_config(self):
            return {}

        def properties(self):
            return ()

        def required_fields(self):
            return ()

        def resources(self):
            return Resources()

        def backward_policy(self):
            return BackwardPolicy.ALLOW

        def rng_streams(self):
            return {}

        def kernels(self):
            return (KernelSpec(hook, kick, ("z",), ("z",)),)
    return HookModule


def _patch_case(tmp, *, a=0.9, mesh_sections=None, module=None, **sections):
    """A small FESOM2 pure-ice case: a 5 x 5 node patch at 70-72 N, ice 0.1
    m/s east, two RK2 steps of 1 h."""
    mesh = lonlat_mesh(0.0, 2.0, 70.0, 72.0, 0.5)
    mod = {"conc_var": "a_ice"}
    mod.update(module or {})
    sections.setdefault("modules", {"sea_ice": mod})
    sections.setdefault("numerics", {"integrator": "rk2", "dt": 3600.0})
    return _fesom2_case(tmp, mesh, {"uice": 0.1, "vice": 0.0, "a_ice": a}, [(1.0, 71.0)],
                        n_records=3, **sections)


#: rows refused before any output: (id, case keywords, text in the message)
_REFUSED_ROWS = [
    ("conc_var_missing", dict(module={"conc_var": "siconc"}),
     "siconc is not in the dataset"),
    ("diffusion", dict(numerics={"integrator": "rk2", "dt": 3600.0,
                                 "diffusion": {"enabled": True, "kh_zonal": 10.0,
                                               "kh_meridional": 10.0}}),
     "pure-ice mode runs 2-D on fesom2, on healpix or on meshes with velocities on the cell "
     "sides, with horizontal diffusion off"),
    ("floor_above_min", dict(module={"conc_floor": 0.2, "conc_min": 0.15}),
     "conc_floor: 0.2 with conc_min 0.15; valid: 0 < conc_floor <= conc_min"),
    ("floor_zero", dict(module={"conc_floor": 0.0}),
     "conc_floor: 0.0 with conc_min 0.15; valid: 0 < conc_floor <= conc_min"),
    ("ice_free_steps_zero", dict(module={"min_ice_free_steps": 0}),
     "min_ice_free_steps: 0; valid: an integer >= 1"),
    ("sigma_layer_3", dict(mode={"sigma_layer": 3}),
     "pure ice tracks the surface field; mode.sigma_layer must be null or 0 (got 3)"),
    ("sigma_layer_1", dict(mode={"sigma_layer": 1}),
     "pure ice tracks the surface field; mode.sigma_layer must be null or 0 (got 1)"),
]


@pytest.mark.parametrize("row,case,text", _REFUSED_ROWS, ids=[r[0] for r in _REFUSED_ROWS])
def test_mode_rows_refused(tmp_path, row, case, text):
    """The run modes pure ice refuses, each before any output: the
    concentration variable missing, horizontal diffusion (the capability
    row), ``conc_floor`` above ``conc_min``, ``conc_floor: 0``,
    ``min_ice_free_steps: 0``, ``mode.sigma_layer`` 3 or 1 (pure ice tracks
    the surface field)."""
    assert text in _refused(_patch_case(tmp_path, **case))


@pytest.mark.parametrize("hook", ["base_velocity"])
def test_mode_rows_velocity_hooks_refused(tmp_path, monkeypatch, hook):
    """A module with a ``base_velocity`` (icebergs) or ``velocity_lock``
    (two-state ice) kernel next to ``sea_ice`` is refused before any output:
    the hook is not driven by this version (``velocity_add`` is driven)."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(_hook_module(hook))
    cfg = _patch_case(tmp_path, modules={"sea_ice": {"conc_var": "a_ice"}, "hooked": {}})
    assert _refused(cfg) == (f"modules.hooked: hook {hook!r} is not driven by this version "
                             "of KELP")


def test_mode_rows_velocity_add_refused(tmp_path, monkeypatch):
    """A module with a ``velocity_add`` kernel (windage) next to ``sea_ice``
    is refused before any output by the pair rule ``masked_primary_add``:
    velocity terms are not added to a masked ice velocity in this version.

    Mutant: the rule dropped from ``PAIR_RULES`` -> red (the run starts)."""
    from tests._velocity_add_bare import BareAdd
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(BareAdd)
    cfg = _patch_case(tmp_path, modules={"sea_ice": {"conc_var": "a_ice"}, "bare_add": {}})
    assert _refused(cfg) == ("modules: rule 'masked_primary_add': the module holding the "
                             "masked primary field (sea_ice) and module 'bare_add' writes "
                             "velocity.add: velocity terms would be added to a masked ice "
                             "velocity, a combination this version does not define")


def test_mode_rows_accepted(tmp_path):
    """The defaults, ``conc_min: 0.4`` with ``conc_floor: 0.01`` (the
    satellite-ice threshold), ``mode.sigma_layer: 0`` and the LANDFAST depth
    gate on a FESOM2 mesh with depths run; the depth gate on a HEALPix 2-D
    store (no bathymetry: every mesh depth 0) is refused before any output.

    Mutant: the depth-gate refusal dropped -> red (the HEALPix run
    starts)."""
    for name, case in (("defaults", {}), ("conc_min", dict(module={"conc_min": 0.4})),
                       ("sigma0", dict(mode={"sigma_layer": 0})),
                       ("depth_gate", dict(module={"landfast": True, "landfast_gate": "depth"}))):
        out, _ = _run(_patch_case(tmp_path / name, **case))
        assert int(out["status"].values[0, -1]) == ALIVE, name
        assert out["lon"].values[0, -1] > 1.0, name
    paths = _healpix_paths(tmp_path / "stores", 3)
    lon, lat = _ice_centre()
    msg = _refused(_healpix_case(tmp_path / "hp_depth", paths, [(lon, lat)],
                                 modules={"sea_ice": {"conc_var": "a_ice", "landfast": True,
                                                      "landfast_gate": "depth"}},
                                 time={"start_time_idx": 0, "n_steps": 2}))
    assert "landfast_gate: depth needs the bed depth of the mesh" in msg


def _ice_centre():
    """The pixel centre at face column 2, row 7 (inside the first day's ice)."""
    import healpy
    pix = healpy.xyf2pix(16, 2, 7, 5, nest=True)
    lon, lat = healpy.pix2ang(16, pix, nest=True, lonlat=True)
    return float(lon), float(lat)


def test_healpix_store_rows(tmp_path, fresh_warnings):
    """The HEALPix store rows: stores with a ``crs`` and the wet mask from
    the ocean-velocity store run; stores without a ``crs`` run with
    ``mesh.healpix_zoom: 4`` and are refused without it, naming the store;
    a pure-ice run without ``mesh.wet_mask_vars`` (the mask would come from
    the ice store) is refused before any output."""
    lon, lat = _ice_centre()
    short = {"time": {"start_time_idx": 0, "n_steps": 2}}
    crs = _healpix_paths(tmp_path / "crs", 3)
    out, _ = _run(_healpix_case(tmp_path / "with_crs", crs, [(lon, lat)], **short))
    assert int(out["status"].values[0, -1]) == ALIVE
    bare = _healpix_paths(tmp_path / "nocrs", 3, crs=False)
    out, _ = _run(_healpix_case(tmp_path / "zoom", bare, [(lon, lat)],
                                mesh={"type": "healpix", "meshpath": str(bare["mesh"]),
                                      "wet_mask_vars": ["uo", "vo"], "healpix_zoom": 4},
                                **short))
    assert int(out["status"].values[0, -1]) == ALIVE
    msg = _refused(_healpix_case(tmp_path / "no_zoom", bare, [(lon, lat)], **short))
    assert str(bare["mesh"]) in msg and "set mesh.healpix_zoom explicitly" in msg
    msg = _refused(_healpix_case(tmp_path / "no_wet_mask", crs, [(lon, lat)], wet_mask_vars=None,
                                 **short))
    assert msg == ("modules.sea_ice: the wet mask must come from an ocean-velocity store: set "
                   "mesh.wet_mask_vars")


# ---------------------------------------------------------------------------
# 13. the clock rows
# ---------------------------------------------------------------------------

def _clock_case(tmp, *, times, data, bounds=None, modules=None):
    sections = {"data": data, "numerics": {"integrator": "rk2", "dt": 3600.0},
                "time": {"start_time_idx": 0, "n_steps": 2}}
    if modules is not None:
        sections["modules"] = modules
    return _fesom2_case(tmp, lonlat_mesh(0.0, 2.0, 70.0, 72.0, 0.5),
                        {"uice": 0.1, "vice": 0.0, "a_ice": 0.9}, [(1.0, 71.0)],
                        n_records=len(times), times=times, bounds=bounds, **sections)


def test_clock_rows(tmp_path):
    """The declared clock of pure ice: a store stamped at the end of each
    day (23:15) with ``time_averaging: mean`` runs; a store stamped at the
    window start (00:00) with ``time_stamp: start`` and ``time_window:
    calendar_day`` runs; ``time_stamp`` alone is refused; no clock at all is
    refused for pure ice and accepted with the ``time_averaging`` warning
    for an ocean run on the same store; a store whose CF time bounds give
    the first record a 12 h window among daily windows is refused before
    any output, naming record 0 and its bounds, and the same store without
    bounds runs (the first record counts as a full window)."""
    end = np.arange(5) * DAY + 83700.0
    start = np.arange(5) * DAY
    no_clock = {"time_averaging": None}
    out, _ = _run(_clock_case(tmp_path / "end", times=end, data={"time_averaging": "mean"}))
    assert int(out["status"].values[0, -1]) == ALIVE
    out, _ = _run(_clock_case(tmp_path / "start", times=start,
                              data={"time_averaging": None, "time_stamp": "start",
                                    "time_window": "calendar_day"}))
    assert int(out["status"].values[0, -1]) == ALIVE
    cfg = _clock_case(tmp_path / "stamp", times=start,
                      data={"time_averaging": None, "time_stamp": "start"})
    assert _refused(cfg).startswith("data.time_stamp is set but data.time_window is not")
    msg = _refused(_clock_case(tmp_path / "none", times=end, data=no_clock))
    assert msg.startswith("modules.sea_ice: pure ice needs a declared clock")
    out, msgs = _run(_clock_case(tmp_path / "ocean", times=end, data=no_clock, modules={}))
    assert any(m.startswith("data.time_averaging is not set.") for m in msgs)
    assert int(out["status"].values[0, -1]) == ALIVE

    bounds = np.stack([start, start + DAY], axis=1)
    bounds[0, 0] = 0.5 * DAY
    msg = _refused(_clock_case(tmp_path / "bounds", times=end, bounds=bounds,
                               data={"time_averaging": "mean"}))
    assert "the averaging window of record 0 (2005-01-01" in msg
    assert "is 43200 s long (time bounds 2005-01-01T12:00:00 to 2005-01-02T00:00:00)" in msg
    out, _ = _run(_clock_case(tmp_path / "no_bounds", times=end, data={"time_averaging": "mean"}))
    assert int(out["status"].values[0, -1]) == ALIVE


# ---------------------------------------------------------------------------
# 13b-13c. a HEALPix run starting in open water; a separate FESOM2 vice file
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("where", ["sample_vars", "statistics"])
def test_healpix_start_in_open_water_samples_concentration(tmp_path, fresh_warnings, where):
    """A HEALPix pure-ice run that starts in an ice-free crop: the ice
    velocity and the concentration of the joined stores are NaN at every
    node in records 0 and 1, and the ice appears in record 2.  With
    ``a_ice`` in ``mode.sample_vars``, and again in
    ``statistics.variables``, the startup probes pass and the run ends (the
    particle ``RETIRED`` / ``ICE_ABSENT`` in step 1, all-masked), with one
    open-water warning for the concentration.

    Mutant: the startup probes refusing an all-NaN concentration -> red
    ("has no finite value")."""
    nan = np.full(NPIX, np.nan)

    def later(field):
        return lambda k: nan if k < 2 else field
    d = tmp_path / "stores"
    kw = dict(n_records=4)
    paths = dict(
        mesh=write_healpix_store(d / "ocean.nc", {"uo": pixel_field({"ocean": 0.1}),
                                                  "vo": pixel_field({"ocean": 0.0})}, **kw),
        uice=write_healpix_store(d / "uice.nc", {"uice": later(pixel_field({"ice": 0.05}))},
                                 **kw),
        vice=write_healpix_store(d / "vice.nc", {"vice": later(pixel_field({"ice": 0.0}))},
                                 **kw),
        a_ice=write_healpix_store(d / "a_ice.nc",
                                  {"a_ice": later(pixel_field({"ocean": 0.0, "ice": 0.9}))},
                                  **kw))
    lon, lat = _ice_centre()
    stats = {"grids": {"ll": {"lonlat": {"lon": [60.0, 120.0, 10.0],
                                         "lat": [-30.0, 30.0, 10.0]}}}}
    if where == "sample_vars":
        mode = {"sample_vars": ["a_ice"]}
        stats["items"] = [{"name": "n", "type": "counts", "grid": "ll", "by": ["cell"]}]
    else:
        mode = {}
        stats.update({"variables": ["a_ice"],
                      "quantities": {"a_ice": {"quantum": 0.001, "max": 1.0}},
                      "items": [{"name": "conc", "type": "sums", "grid": "ll",
                                 "by": ["cell"], "quantities": ["a_ice"]}]})
    cfg = _healpix_case(tmp_path / "run", paths, [(lon, lat)], mode=mode, statistics=stats,
                        numerics={"integrator": "rk4", "dt": 3600.0},
                        time={"start_time_idx": 0, "n_steps": 6})
    out, msgs = _run(cfg)
    open_water = [m for m in msgs if "treated as open water" in m and "'a_ice'" in m]
    assert len(open_water) == 1
    assert _end(out)[:3] == (RETIRED, ICE_ABSENT, 0) and _end(out)[4] == KIND_ALL_MASKED
    assert np.all(out["lon"].values[0] == lon)
    if where == "sample_vars":
        assert np.isnan(out["a_ice"].values[0, 0])
    assert (tmp_path / "run" / "out_stats.zarr").exists()


def test_fesom2_separate_vice_file(tmp_path):
    """A native-like FESOM2 pure-ice run: ``uice`` (0) and ``a_ice`` (0.9)
    in one file, ``vice`` (0.05 m/s) in ``data.ncinput_v``; the particle
    moves with ``vice``: from 0E 75N after 30 days (RK4 ``dt = 10 800 s``)
    at ``0, 76.1663066955`` (1e-9 degrees), the analytic end of the
    northward case.

    Mutant: the separate file attached as ``v`` -> red (the run looks for
    ``vice`` and is refused)."""
    cfg = _fesom2_case(tmp_path, _patch("north"), {"uice": 0.0, "a_ice": 0.9}, [(0.0, 75.0)],
                       n_records=31, v_file={"vice": 0.05},
                       numerics={"integrator": "rk4", "dt": 10800.0},
                       time={"start_time_idx": 0, "n_steps": 240})
    out, _ = _run(cfg)
    assert int(out["status"].values[0, -1]) == ALIVE
    assert abs(out["lon"].values[0, -1] - 0.0) <= 1e-9
    assert abs(out["lat"].values[0, -1] - 76.1663066955) <= 1e-9


# ---------------------------------------------------------------------------
# 14. a percent store exactly at the thresholds
# ---------------------------------------------------------------------------

def test_percent_store_thresholds_match_fraction(tmp_path):
    """A percent store with values exactly at the thresholds against its
    fraction copy.  10 km node columns on the equator, ice 0.10 m/s east,
    release at 52 km, RK4 ``dt = 3 600 s``, daily records.  One node of the
    row north of the particle's path, at x = 60 km, holds 1 % (0.01:
    exactly the floor, so valid) with 0.02 m/s at every record; the
    particle passes the elements around it on days 0-1, where the masked
    velocity counts it.  Every other node holds 90 % (0.9) on days 0-2,
    15 % (0.15: exactly ``conc_min``, ice) at the records of days 3 and 4
    and 10 % (0.10) from day 5.  The mask and the stop test only compare
    values, so both stores give the same statuses and positions bit for
    bit and the same ``ice_end_n``, with ``ice_end_conc`` within 1e-15; the
    1 % node is counted: the fraction store with 0.01 - 1e-12 there
    (masked) moves the particle otherwise.

    Mutants: the floor exclusive -> red (the 1 % node masked: the run of
    the masked store); the scale dropped -> red (the percent run never
    stops)."""
    mesh, _, col, _ = _strip(300000.0, 10000.0)
    lat = np.asarray(mesh.nodes_lat)
    north = np.isclose(lat, 0.02 / 3.0, rtol=0.0, atol=1e-12)
    vertex = north & (col == 6)

    def store(unit, at_vertex):
        def a(k):
            base = 0.9 if k <= 2 else (0.15 if k <= 4 else 0.10)
            return np.where(vertex, at_vertex, base * unit)
        return a
    u = np.where(vertex, 0.02, 0.10)
    run = dict(numerics={"dt": 3600.0}, time={"start_time_idx": 0, "n_steps": 24 * 6})
    seeds = [(52000.0 / M, 0.0)]
    res = {}
    for name, unit, at in (("frac", 1.0, 0.01), ("pct", 100.0, 1.0),
                           ("masked", 1.0, 0.01 - 1e-12)):
        res[name], _ = _run(_fesom2_case(tmp_path / name, mesh,
                                         {"uice": u, "vice": 0.0, "a_ice": store(unit, at)},
                                         seeds, n_records=7, **run))
    frac, pct, masked = res["frac"], res["pct"], res["masked"]
    for name in ("lon", "lat", "status", "failure_reason"):
        np.testing.assert_array_equal(pct[name].values, frac[name].values, err_msg=name)
    end_f, end_p = _end(frac), _end(pct)
    assert end_f[:3] == (RETIRED, ICE_ABSENT, end_p[2]) and end_f[4] == end_p[4] == KIND_THRESHOLD
    assert abs(end_p[3] - end_f[3]) <= 1e-15
    assert end_f[2] > 2 * 24
    assert not np.array_equal(masked["lon"].values, frac["lon"].values)
