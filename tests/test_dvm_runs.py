"""Configured runs of the diel vertical migration module (``kelp.modules.dvm``) on synthetic
one-column cases, against exact event solutions of the same physics.

Every case but the last is a configured run (``run_tracking`` on a YAML config written into
``tmp_path``) on the flat column of ``tests/_column_mesh.py`` (FESOM2 z-levels, no flow) or on
the FESOM-C sigma file of ``tests/test_buoyancy_runs.py``: a particle's depth changes only in
the vertical column step, by its swimming velocity (and a buoyancy module's ``w_sink`` where
one is configured).  The ``A_z`` kick is off, ``dt = 60 s`` with one sub-step, and every step
is recorded (record ``g`` is the state after step ``g``, at ``(g + 1)·dt``).

* A deterministic column at 60° N, 5° E from 2009-05-01 for three days: the day/night switch
  instants of the low-precision solar formulas, the arrivals at the band edges and the hours
  spent in each band, against the exact piecewise-linear solution (switches as roots of
  ``sin h = sin h_c``).
* Polar day at 75° N and polar night at 79° N: no switch, the band hours and the final depth;
  a threshold ``h_c`` below the noon elevation of the polar night switches twice a day.
* Isolume following (Richards et al. 1996, Table I, with the solar source): the starts of
  the chases and the catches from the saturation of the limiter, and the depth at noon.
* Asymmetric speeds, a band below the bed (z-levels and sigma, with a settling outcome
  configured and not firing), reverse migration accepted, backward and a reversed band
  refused.
* With a buoyancy module: the outcome fires where the band is clipped to a column boundary
  and buoyancy pushes across it, and not otherwise; on the column driver of the two terms,
  the steady offset ``w_sink·dt_sub`` beyond the held edge, a band that cannot be held, and
  the two orders of the terms equal bit for bit.

Only synthetic data written into ``tmp_path``.  Each test names in its docstring the mutant
of the source that turns it red.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from kelp.core.config import load_config
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason as R
from kelp.engine.solar_time import days_since_j2000
from kelp.modules import dvm
from tests import _column_mesh as cm

ALIVE, SURFACED, SETTLED = int(S.ALIVE), int(S.SURFACED), int(S.SETTLED)
SURFACE_HIT, BOTTOM_HIT = int(R.SURFACE_HIT), int(R.BOTTOM_HIT)
DT = 60.0
#: band membership tolerance (an edge is reached to round-off)
EPS_EDGE = 1.0e-6
NIGHT, DAY = (0.0, 30.0), (100.0, 150.0)
#: interfaces every 10 m to 300 m: one sub-step of 60 s at 10 mm/s
Z_300 = tuple(float(z) for z in range(0, 301, 10))


@pytest.fixture(scope="module")
def generated_root(tmp_path_factory):
    return tmp_path_factory.mktemp("generated")


@pytest.fixture(autouse=True)
def generated(generated_root, monkeypatch):
    """The drivers of every run of this file go into one folder of the test session."""
    monkeypatch.setenv("KELP_GENERATED_DIR", str(generated_root))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _solar(**settings) -> dict:
    return {"dvm": {"rule": "solar_switch", "w_down": 0.01, "day_band": list(DAY),
                    "night_band": list(NIGHT), **settings}}


def _fixed(band, **settings) -> dict:
    return {"dvm": {"rule": "fixed_band", "w_down": 0.01, "band": list(band), **settings}}


def _buoyancy(surface="clamp_alive", bed="clamp_alive", w_sink=None) -> dict:
    source = ({"source": "seed_column", "column": 7} if w_sink is None
              else {"source": "constant", "value": float(w_sink)})
    return {"buoyancy": {"w_sink": source, "surface_outcome": surface, "bed_outcome": bed}}


def _case(tmp_path, name, *, lon, lat, z0, modules, n_steps, t0="2009-05-01 00:00:00",
          z_levels=Z_300, depth=None, columns=None, dt=DT):
    """The YAML of a run on the flat column whose seeds lie exactly at ``(lon, lat)``."""
    hours = int(math.ceil(n_steps * dt / 3600.0)) + 2
    data_dir = tmp_path / f"{name}_data"
    mesh, data = cm.column_files(data_dir, z_levels, depth=depth, n_time=hours,
                                 center=(lon - 0.05, lat + 0.05), t0=t0)
    rows = []
    for i, z in enumerate(z0):
        row = (float(lon), float(lat), float(z))
        if columns is not None:
            row += (0.0, 1.0, 0.0) + tuple(float(c[i]) for c in columns)
        rows.append(row)
    return cm.column_config(tmp_path / name, mesh, data, rows, dt=dt, n_steps=n_steps,
                            modules=modules, diffusion={"az_enabled": False})


def _run(cfg) -> dict:
    """Run ``cfg`` through ``run_tracking``; its trajectory store."""
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(load_config(str(cfg)))
    return _traj(Path(cfg).parent / "out.nc")


def _traj(path: Path) -> dict:
    """``z``, ``status``, ``reason`` ``(particle, record)``, the record times, the release
    depths and ``states``: the release depth followed by every record (the state at the
    start of step ``g`` is ``states[:, g]``)."""
    import xarray as xr
    with xr.open_dataset(str(path), decode_times=False) as ds:
        out = {k: np.asarray(ds[k].values) for k in ("z", "status", "release_z", "time")}
        out["reason"] = (np.asarray(ds["failure_reason"].values)
                         if "failure_reason" in ds else None)
        out["attrs"] = dict(ds.attrs)
    out["states"] = np.concatenate([out["release_z"][:, None], out["z"]], axis=1)
    return out


def _day_flags(t0, lon, lat, h_c, n_steps, dt=DT):
    """The day flag ``sin h > sin h_c`` at the start of every step, from the solar time of
    the run clock (``seconds since t0``, proleptic Gregorian)."""
    n = days_since_j2000(np.arange(n_steps, dtype=np.float64) * dt, f"seconds since {t0}",
                         "proleptic_gregorian")
    sin_h_c = math.sin(h_c * dvm.D2R)
    return np.array([dvm.sin_solar_elevation(float(v), lon, lat) > sin_h_c for v in n])


def _band_hours(states, band, n_steps, dt=DT):
    """Hours inside ``band``: the left sum over the states at the step starts."""
    z = states[:n_steps]
    inside = (z >= band[0] - EPS_EDGE) & (z <= band[1] + EPS_EDGE)
    return float(np.count_nonzero(inside)) * dt / 3600.0


def _arrivals(states, flags, *, column=(0.0, 300.0), dt=DT):
    """``(time, edge)`` of every arrival at the edge of the active band: a step that moved
    the particle towards the band and ended it on the edge (the event rule of the exact
    solution's sub-stepped check)."""
    out = []
    for g, day in enumerate(flags):
        zt, zb = DAY if day else NIGHT
        zt, zb = min(max(zt, column[0]), column[1]), min(max(zb, column[0]), column[1])
        step = states[g + 1] - states[g]
        if step > 1e-9 and abs(states[g + 1] - zt) < EPS_EDGE:
            out.append(((g + 1) * dt, zt))
        elif step < -1e-9 and abs(states[g + 1] - zb) < EPS_EDGE:
            out.append(((g + 1) * dt, zb))
    return out


# ---------------------------------------------------------------------------
# 1. the deterministic column
# ---------------------------------------------------------------------------

#: the exact switch instants, s after 2009-05-01 00:00 UTC (03:45:40, 19:30:08 on 1 May;
#: 03:43:02, 19:32:33; 03:40:24, 19:34:58), and whether each turns to day
SWITCHES_60N = [(13540.8, True), (70208.6, False), (99782.1, True), (156753.7, False),
                (186024.7, True), (243298.6, False)]
#: start depth -> exact arrivals at the band edges (s), hours in the day and the night band,
#: and the band-hour tolerances (3 dt_sub per entry or exit of the exact path, h)
COLUMN_60N = {
    15.0: ([22040.8, 77208.6, 106782.1, 163753.7, 193024.7, 250298.6],
           [100.0, 30.0, 100.0, 30.0, 100.0, 30.0], 41.2259, 19.1074, 0.30, 0.30),
    250.0: ([78667.8, 106782.1, 163753.7, 193024.7, 250298.6],
            [30.0, 100.0, 30.0, 100.0, 30.0], 44.9759, 14.5241, 0.30, 0.25),
    125.0: ([9500.0, 20540.8, 77208.6, 106782.1, 163753.7, 193024.7, 250298.6],
            [30.0, 100.0, 30.0, 100.0, 30.0, 100.0, 30.0], 42.3370, 16.0519, 0.35, 0.35),
}


def test_deterministic_column(tmp_path):
    """60° N, 5° E from 2009-05-01 00:00 UTC for 72 h on a 300 m column, night band [0, 30]
    m, day band [100, 150] m, 10 mm/s both ways, ``h_c = 0``; particles from 15, 250 and 125
    m.  The day flag of the solar formulas at the step starts turns at the six exact switch
    instants within one ``dt_sub``; every arrival at a band edge (read from the records)
    lies ``0 … 2·dt_sub`` after the exact one; the hours in the day and the night band equal
    the exact ones within ``3·dt_sub`` per entry or exit of the exact path.

    Mutant: the longitude east-negative in the kernel (``sin_solar_elevation(n_j2000,
    -lon_geo, lat_geo)`` in ``w_solar_switch``) -> red (the switches move by ~40 min)."""
    n_steps = 72 * 60
    lon, lat, t0 = 5.0, 60.0, "2009-05-01 00:00:00"
    flags = _day_flags(t0, lon, lat, 0.0, n_steps)
    turns = np.flatnonzero(flags[1:] != flags[:-1]) + 1
    assert not flags[0] and len(turns) == len(SWITCHES_60N)
    for g, (t_exact, to_day) in zip(turns, SWITCHES_60N):
        assert bool(flags[g]) is to_day
        assert 0.0 <= g * DT - t_exact < DT, (g, t_exact)

    z0 = list(COLUMN_60N)
    t = _run(_case(tmp_path, "run", lon=lon, lat=lat, z0=z0, modules=_solar(),
                   n_steps=n_steps, t0=t0))
    assert t["z"].shape == (3, n_steps) and (t["status"] == ALIVE).all()
    assert int(t["attrs"]["column_n_sub"]) == 1 and int(t["attrs"]["dvm_n_sub"]) == 1
    np.testing.assert_array_equal(t["time"], (np.arange(n_steps) + 1) * DT)
    for i, start in enumerate(z0):
        times, edges, h_day, h_night, tol_day, tol_night = COLUMN_60N[start]
        got = _arrivals(t["states"][i], flags)
        assert [e for _, e in got] == edges, (start, got)
        for (t_got, _), t_exact in zip(got, times):
            assert 0.0 <= t_got - t_exact <= 2.0 * DT + 1e-6, (start, t_got, t_exact)
        assert abs(_band_hours(t["states"][i], DAY, n_steps) - h_day) <= tol_day, start
        assert abs(_band_hours(t["states"][i], NIGHT, n_steps) - h_night) <= tol_night, start


# ---------------------------------------------------------------------------
# 2. polar day and polar night
# ---------------------------------------------------------------------------

#: (lon, lat, start, h_c, start depth, hours, hours in the day band, in the night band, end)
POLAR = {
    "polar_day_75n": (15.0, 75.0, "2009-06-20 00:00:00", 0.0, 15.0, 72, 69.6389, 0.4167,
                      100.0),
    "polar_night_79n": (12.0, 79.0, "2009-12-20 00:00:00", -12.0, 125.0, 72, 0.6944, 69.3611,
                        30.0),
    "threshold_below_noon_79n": (12.0, 79.0, "2009-12-20 00:00:00", -13.0, 15.0, 24, None,
                                 None, None),
}


@pytest.mark.parametrize("case", list(POLAR))
def test_polar_day_and_night(case, tmp_path):
    """Polar day at 75° N, 15° E from 2009-06-20 (72 h, ``h_c = 0``, start 15 m): no switch,
    69.6389 h in the day band, 0.4167 h in the night band, final depth 100 m; polar night at
    79° N, 12° E from 2009-12-20 (72 h, ``h_c = -12°``, the strictest documented threshold:
    the noon elevation is -12.431°, start 125 m): no switch, 0.6944 h and 69.3611 h, final
    depth 30 m (hours within ``2·dt_sub``, depths within 1e-9 m).  The same polar night with
    ``h_c = -13°`` (below the noon elevation) switches twice in 24 h, and the particle starts
    its descent at the first day step.

    Mutants: ``sin_h_c`` ignored (``day = sin_h > 0``) -> red on the ``h_c = -13°`` run; the
    bands swapped (``select(day, night_t, day_t)``) -> red on the polar day and night."""
    lon, lat, t0, h_c, start, hours, h_day, h_night, z_end = POLAR[case]
    n_steps = hours * 60
    flags = _day_flags(t0, lon, lat, h_c, n_steps)
    t = _run(_case(tmp_path, "run", lon=lon, lat=lat, z0=[start], modules=_solar(h_c=h_c),
                   n_steps=n_steps, t0=t0))
    states = t["states"][0]
    assert (t["status"] == ALIVE).all()
    if h_day is None:
        turns = np.flatnonzero(flags[1:] != flags[:-1]) + 1
        assert len(turns) == 2 and not flags[0] and flags[turns[0]], turns
        moved = np.flatnonzero(np.abs(np.diff(states)) > 1e-9)
        assert moved.size and moved[0] == turns[0], (moved[:3], turns)
        assert states[turns[0] + 1] > start and states.max() > NIGHT[1] + 1.0
        return
    assert np.all(flags) if case.startswith("polar_day") else not np.any(flags)
    tol = 2.0 * DT / 3600.0
    assert abs(_band_hours(states, DAY, n_steps) - h_day) <= tol
    assert abs(_band_hours(states, NIGHT, n_steps) - h_night) <= tol
    assert abs(states[-1] - z_end) <= 1e-9, states[-1]


# ---------------------------------------------------------------------------
# 3. isolume following
# ---------------------------------------------------------------------------

#: event, exact time (s after 2009-05-01 00:00 UTC) and tolerance (s): 2 dt_sub at the start
#: of a chase, dt_sub (1 + 2 w / (w - |dz*/dt|)) at a catch
ISOLUME_EVENTS = [("chase_down", 12801.3, 120.0), ("catch", 15421.2, 366.3),
                  ("chase_up", 69427.2, 120.0), ("catch", 71746.1, 180.0)]
#: solar noon (s) and the exact depth there (m)
ISOLUME_NOON, ISOLUME_Z_NOON = 41842.0, 12.3883


def test_isolume_following(tmp_path):
    """Richards et al. (1996, Table I) with the solar source at 60° N, 5° E on 2009-05-01,
    their smoothing at the horizon set by hand (``epsilon = 1e-3``):
    a 20 m column, ``k_c = 0.4`` /m, ``I_pref = 5e-3·I_zen``, ``w = 2`` mm/s, no deadband,
    start at the surface, 24 h.  From consecutive records, a chase starts where the limiter
    saturates (``|w| ≥ w(1 - 1e-12)``) and a catch where it stops saturating: the four events
    within their tolerances of the exact track-and-chase solution; the depth at the start of
    the step nearest solar noon 12.3883 m within ``w·dt_sub``.

    Mutants: ``tau`` with ``+ sqrt(eps + 1)`` -> red; the logarithm of ``i_pref / i0`` (the
    sign of the isolume depth) -> red."""
    n_steps, w = 24 * 60, 2.0e-3
    modules = {"dvm": {"rule": "isolume", "w_down": w, "i_pref": 5.0e-3,
                       "light": {"source": "solar", "i_zen": 1.0, "epsilon": 1.0e-3},
                       "attenuation": {"kind": "constant", "k_c": 0.4}}}
    t = _run(_case(tmp_path, "run", lon=5.0, lat=60.0, z0=[0.0], modules=modules,
                   n_steps=n_steps, z_levels=(0.0, 5.0, 10.0, 15.0, 20.0)))
    assert int(t["attrs"]["column_n_sub"]) == 1 and (t["status"] == ALIVE).all()
    states = t["states"][0]
    speed = np.diff(states) / DT
    saturated = np.abs(speed) >= w * (1.0 - 1e-12)
    events = []
    for g in range(n_steps):
        before = saturated[g - 1] if g else False
        if saturated[g] and not before:
            events.append(("chase_down" if speed[g] > 0 else "chase_up", g * DT))
        elif before and not saturated[g]:
            events.append(("catch", g * DT))
    assert [e for e, _ in events] == [e for e, _, _ in ISOLUME_EVENTS], events
    for (_, t_got), (name, t_exact, tol) in zip(events, ISOLUME_EVENTS):
        assert abs(t_got - t_exact) <= tol, (name, t_got, t_exact)
    j_noon = int(round(ISOLUME_NOON / DT))
    assert abs(states[j_noon] - ISOLUME_Z_NOON) <= w * DT, states[j_noon]


# ---------------------------------------------------------------------------
# 4. asymmetric speeds
# ---------------------------------------------------------------------------

def test_asymmetric_speeds(tmp_path):
    """``fixed_band`` [100, 150] m, ``w_down = 0.02``, ``w_up = 0.005`` m/s, ``dt = 60 s``:
    from 10 m the band top is reached after 75 sub-steps, from 200 m the band bottom after
    167 (positions to 1e-9 m), not one sub-step earlier.

    Mutant: the speeds swapped in the band velocity -> red (300 and 42 sub-steps)."""
    t = _run(_case(tmp_path, "run", lon=5.0, lat=60.0, z0=[10.0, 200.0], n_steps=200,
                   modules=_fixed(DAY, w_down=0.02, w_up=0.005)))
    states = t["states"]
    assert int(t["attrs"]["column_n_sub"]) == 1
    assert abs(states[0, 75] - 100.0) <= 1e-9 and states[0, 74] < 100.0 - 1.0
    assert abs(states[0, 74] - 98.8) <= 1e-9
    assert abs(states[1, 167] - 150.0) <= 1e-9 and states[1, 166] > 150.0 + 0.1
    assert abs(states[1, 166] - 150.2) <= 1e-9
    np.testing.assert_allclose(states[0, 75:], 100.0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(states[1, 167:], 150.0, rtol=0, atol=1e-9)


# ---------------------------------------------------------------------------
# 5. a band below the bed
# ---------------------------------------------------------------------------

def test_band_clipped_to_the_column(tmp_path):
    """A band below the bed collapses onto the bed: ``solar_switch`` by day (60° N, 5° E,
    10:00-13:20 UTC) with the day band [100, 150] m on a 40 m z-level column ends on 40 m,
    and ``fixed_band`` [100, 150] m on FESOM-C sigma columns ends on their beds, 21.4 m (20 m
    under a surface 1.5 m high, ``H - z0b_min``) and 0.4 m (0.3 m under a surface 0.1 m low:
    ``Dmin - z0b_min``); every particle ``ALIVE`` with no reason in 200 steps although a
    buoyancy module (``w_sink = 0``) sets the bed outcome ``to_settled``.

    Mutant: no column clip of the band -> red (the particle crosses the bed and settles)."""
    from tests.test_buoyancy_runs import _sigma_config, _sigma_file
    n_steps = 200
    modules = {**_buoyancy(bed="to_settled", w_sink=0.0), **_solar()}
    t0 = "2009-05-01 10:00:00"
    assert np.all(_day_flags(t0, 5.0, 60.0, 0.0, n_steps))
    t = _run(_case(tmp_path, "zlevel", lon=5.0, lat=60.0, z0=[10.0], modules=modules,
                   n_steps=n_steps, t0=t0, z_levels=(0.0, 10.0, 20.0, 30.0, 40.0)))
    assert (t["status"] == ALIVE).all() and (t["reason"] == 0).all()
    assert t["z"].max() <= 40.0 and abs(t["z"][0, -1] - 40.0) <= 1e-9
    assert abs(t["z"][0, 49] - 40.0) <= 1e-9 and abs(t["z"][0, 48] - 39.4) <= 1e-9  # 0.6 m/step

    modules = {**_buoyancy(bed="to_settled", w_sink=0.0), **_fixed(DAY)}
    for name, depth, eta, z0, bed in (("deep", 20.0, 1.5, 5.0, 21.4),
                                      ("shallow", 0.3, -0.1, 0.1, 0.4)):
        data = _sigma_file(tmp_path / f"{name}.nc", [eta] * 22, depth=depth)
        cfg = _sigma_config(tmp_path / name, data, [(4.9, 0.1, z0)], dt=DT,
                            n_steps=n_steps, modules=modules,
                            diffusion={"az_enabled": False})
        t = _run(cfg)
        assert (t["status"] == ALIVE).all() and (t["reason"] == 0).all(), name
        assert t["z"].max() <= bed + 1e-12, (name, t["z"].max())
        assert abs(t["z"][0, -1] - bed) <= 1e-9, (name, t["z"][0, -1])


# ---------------------------------------------------------------------------
# 6. the preflight answers
# ---------------------------------------------------------------------------

def test_preflight_answers(tmp_path):
    """Forward runs with the classical bands (day [100, 150], night [0, 30] m) and with
    reverse migration (day [0, 20], night [50, 80] m: by night the particle from 10 m
    descends) are accepted; a backward run and a band ``[150, 100]`` are refused by
    ``run_tracking`` and ``kelp run`` before anything is written.

    Mutant: the band order check dropped -> red (the reversed band runs)."""
    from kelp.cli.main import main
    from kelp.tracking import run_tracking
    t = _run(_case(tmp_path, "classic", lon=5.0, lat=60.0, z0=[10.0], modules=_solar(),
                   n_steps=3))
    assert t["attrs"]["dvm_rule"] == "solar_switch"
    np.testing.assert_allclose(t["z"][0], [10.0, 10.0, 10.0], rtol=0, atol=0)   # night band
    reverse = _solar(day_band=[0.0, 20.0], night_band=[50.0, 80.0])
    t = _run(_case(tmp_path, "reverse", lon=5.0, lat=60.0, z0=[10.0], modules=reverse,
                   n_steps=3))
    np.testing.assert_allclose(t["z"][0], [10.6, 11.2, 11.8], rtol=0, atol=1e-12)

    for name, kwargs, want in (
            ("backward", {"modules": _solar()},
             "modules.dvm: backward tracking refused by the module (backward policy refuse)"),
            ("reversed", {"modules": _solar(day_band=[150.0, 100.0])},
             "day_band")):
        cfg = _case(tmp_path, name, lon=5.0, lat=60.0, z0=[10.0], n_steps=3, **kwargs)
        if name == "backward":
            import yaml
            doc = yaml.safe_load(cfg.read_text())
            doc["mode"]["time_dir"] = -1.0
            doc["time"]["start_time_idx"] = 2
            cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
        for call in (lambda: run_tracking(load_config(str(cfg))),
                     lambda: main(["run", str(cfg)])):
            with pytest.raises(ValueError) as exc:
                call()
            assert want in str(exc.value), str(exc.value)
        assert sorted(p.name for p in cfg.parent.iterdir()) == ["config.yaml", "seeds.dat"]


# ---------------------------------------------------------------------------
# 7. with a buoyancy module: the outcomes
# ---------------------------------------------------------------------------

#: w_sink (m/s) of the three particles of each pair run
W_PAIR = (1.0e-3, 0.0, -1.0e-3)


def _info_lines(cfg, capsys):
    from kelp.cli.main import main
    capsys.readouterr()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rc = main(["info", str(cfg)])
    out = capsys.readouterr()
    assert rc == 0, out.err
    return out.out.splitlines()


def test_pair_with_buoyancy_outcomes(tmp_path, capsys):
    """``fixed_band`` (10 mm/s both ways) with a buoyancy module (``w_sink`` per particle:
    +1, 0, -1 mm/s), ``dt = 60 s``.  A band [100, 150] m on a 40 m column (clipped to [40,
    40]) from 10 m with the bed outcome ``to_settled``: the sinker is ``SETTLED`` /
    ``BOTTOM_HIT`` on 40 m at the record ``t = 2760 s`` (sub-step 45, the first in which the
    limiter engages), the neutral one ``ALIVE`` with ``0 ≤ 40 - z ≤ 1e-12``, the riser
    ``ALIVE`` at 39.94 m.  A band [0, 0] on a 50 m column from 5 m with the surface outcome
    ``to_surfaced``: the riser is ``SURFACED`` / ``SURFACE_HIT`` at 0 at ``t = 480 s``, the
    neutral one ``ALIVE`` with ``0 ≤ z ≤ 2e-15``, the sinker ``ALIVE`` at 0.06 m.  The run
    order is ``buoyancy, dvm`` (``kelp info``).

    Mutants: the terms multiplied instead of summed -> red; the limiter applied to the sum
    of the terms -> red on the settling sinker."""
    columns = [list(W_PAIR)]
    bed = _case(tmp_path, "bed", lon=5.0, lat=60.0, z0=[10.0] * 3, n_steps=100,
                modules={**_buoyancy(bed="to_settled"), **_fixed(DAY)},
                z_levels=(0.0, 10.0, 20.0, 30.0, 40.0), columns=columns)
    lines = _info_lines(bed, capsys)
    order = [line.strip().split()[0] for line in lines
             if line.startswith("    ") and not line.startswith("     ")
             and "(id " in line]
    assert order == ["buoyancy", "dvm"], lines
    assert "  Column step:       N_sub 1, dt_sub 60 s, 2 vertical velocity terms" in lines
    t = _run(bed)
    assert t["status"][0, 44] == ALIVE and t["status"][0, 45] == SETTLED
    assert t["time"][45] == 2760.0 and t["z"][0, 45] == 40.0
    assert (t["reason"][0, 45:] == BOTTOM_HIT).all() and (t["reason"][0, :45] == 0).all()
    assert (t["status"][1:] == ALIVE).all() and (t["reason"][1:] == 0).all()
    assert 0.0 <= 40.0 - t["z"][1, -1] <= 1e-12
    assert abs(t["z"][2, -1] - 39.94) <= 1e-9

    top = _case(tmp_path, "top", lon=5.0, lat=60.0, z0=[5.0] * 3, n_steps=30,
                modules={**_buoyancy(surface="to_surfaced"), **_fixed((0.0, 0.0))},
                z_levels=(0.0, 10.0, 20.0, 30.0, 40.0, 50.0), columns=columns)
    t = _run(top)
    assert t["status"][2, 6] == ALIVE and t["status"][2, 7] == SURFACED
    assert t["time"][7] == 480.0 and t["z"][2, 7] == 0.0
    assert (t["reason"][2, 7:] == SURFACE_HIT).all() and (t["reason"][2, :7] == 0).all()
    assert (t["status"][:2] == ALIVE).all() and (t["reason"][:2] == 0).all()
    assert 0.0 <= t["z"][1, -1] <= 2e-15
    assert abs(t["z"][0, -1] - 0.06) <= 1e-9


# ---------------------------------------------------------------------------
# 8. the column driver of the two terms
# ---------------------------------------------------------------------------

def _pair_driver(band, folder, *, w_up=0.01, dvm_first=False):
    """The column driver of buoyancy's ``w_term`` and ``fixed_band`` (in run order unless
    ``dvm_first``) and its constants array."""
    from kelp.backends.numba import hook_drivers as hd
    from kelp.backends.numba.driver_gen import bind_kernel
    from kelp.modules import buoyancy as bu
    b_mod = bu.Buoyancy.parse_config({"w_sink": {"source": "seed_column", "column": 7},
                                      "surface_outcome": "clamp_alive",
                                      "bed_outcome": "clamp_alive"})
    b_spec = [k for k in b_mod.kernels() if k.hook == "vertical_velocity"][0]
    d_mod = dvm.DielMigration.parse_config({"rule": "fixed_band", "w_down": 0.01,
                                            "w_up": w_up, "band": list(band)})
    d_spec, = d_mod.kernels()
    terms = (bind_kernel(b_spec, bu.MODULE_ID), bind_kernel(d_spec, dvm.MODULE_ID))
    if dvm_first:
        terms = terms[::-1]
    layout = hd.layout_of(terms, "vertical_velocity")
    driver = hd.ColumnDriver(terms, layout, folder=folder)
    values = {hd.constant_key(dvm.MODULE_ID, k): v for k, v in d_mod._constants().items()}
    values.update({hd.constant_key(bu.MODULE_ID, k): v for k, v in b_mod._constants().items()})
    consts = np.array([values[k] for k in layout.constants], dtype=np.float64)
    return driver, consts


def _drive(driver, consts, z, w_sink, *, z_bot, dt, n_sub, g=0):
    n = z.shape[0]
    return driver(np.ones(n, bool), np.ascontiguousarray(z, dtype=np.float64),
                  np.full(n, float(z_bot)), np.zeros(n, np.int32), np.zeros(n, np.uint64),
                  pid_offset=0, seed=11, real_id=0, g=g, t_n=g * dt, time_dir=1.0, dt=dt,
                  dt_sub=dt / n_sub, n_sub=n_sub, kick=False, zlevel=True, has_field=False,
                  az_field=None, az_const=0.0, z_levels=None, node_depth=None, z_top=0.0,
                  top=(1, 0, False), bottom=(1, 0, False), consts=consts,
                  particle={"w_sink": np.ascontiguousarray(w_sink, dtype=np.float64)})


def _hold(driver, consts, z0, w_sink, *, hours, dt_sub, z_bot):
    """The depths after ``hours`` of steps of 3600 s with sub-steps of ``dt_sub``; also the
    depths after every step."""
    z = np.array(z0, dtype=np.float64)
    history = []
    for g in range(hours):
        z, status, _ = _drive(driver, consts, z, w_sink, z_bot=z_bot, dt=3600.0,
                              n_sub=int(round(3600.0 / dt_sub)), g=g)
        assert (status == 0).all()
        history.append(z.copy())
    return z, history


def test_pair_terms_commute_and_hold_offsets(tmp_path):
    """On the column driver of buoyancy's term and ``fixed_band`` [100, 150] m (10 mm/s, kick
    off): a swimmer holding the band against ``w_sink`` = +1, +0.5 mm/s (from 10 m) and -1
    mm/s (from 250 m) for 72 h ends ``w_sink·dt_sub`` beyond the edge buoyancy pushes towards
    (150.06, 150.03, 99.94 m at ``dt_sub = 60 s``; halved with each halving of ``dt_sub`` to
    15 s) to 1e-9 m; with ``w_sink = 12 mm/s > w_up`` the band cannot be held and the
    particle sinks at ``w_sink - w_up`` = 2 mm/s between 12 h and 24 h (to 1e-12 m/s); the
    terms in both orders give identical bytes on 100 000 random particles.

    Mutant: one term dropped from the sum -> red."""
    driver, consts = _pair_driver(DAY, tmp_path / "gen")
    w_sink = np.array([1.0e-3, 5.0e-4, -1.0e-3])
    z0 = np.array([10.0, 10.0, 250.0])
    edge = np.array([150.0, 150.0, 100.0])
    for dt_sub in (60.0, 30.0, 15.0):
        z, _ = _hold(driver, consts, z0, w_sink, hours=72, dt_sub=dt_sub, z_bot=300.0)
        np.testing.assert_allclose(z - edge, w_sink * dt_sub, rtol=0, atol=1e-9)

    z, history = _hold(driver, consts, [10.0], np.array([0.012]), hours=24, dt_sub=60.0,
                       z_bot=1000.0)
    rate = (history[23][0] - history[11][0]) / (12 * 3600.0)
    assert abs(rate - 0.002) <= 1e-12, rate
    assert history[11][0] > DAY[1]                    # below the band from 12 h on

    rng = np.random.default_rng(20261219)
    n = 100_000
    z = rng.uniform(0.0, 300.0, n)
    w = rng.uniform(-0.012, 0.012, n)
    swapped, consts_s = _pair_driver(DAY, tmp_path / "gen_swapped", dvm_first=True)
    assert swapped.layout.constants == driver.layout.constants
    a = _drive(driver, consts, z, w, z_bot=300.0, dt=600.0, n_sub=10)
    b = _drive(swapped, consts_s, z, w, z_bot=300.0, dt=600.0, n_sub=10)
    assert a[0].tobytes() == b[0].tobytes()
    assert a[1].tobytes() == b[1].tobytes() and a[2].tobytes() == b[2].tobytes()
    assert not np.array_equal(a[0], z)
