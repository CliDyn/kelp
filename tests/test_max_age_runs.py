"""``time.max_age_days`` in the tracking loop (synthetic 2-D case only).

A particle released at global step ``r`` moves in the steps ``r .. r+N-1``
and becomes EXPIRED (status 5) at the start of step ``e = r + N``, before the
integrator call: the record after step ``e`` shows status 5 at the position
the particle reached at the end of step ``e - 1``, with NaN velocities and
sampled values; every later record is NaN (status kept).  A run without the
key is unchanged; the expiry of one particle leaves every other particle bit
for bit as in the run without the key, diffusion included.
"""
from __future__ import annotations

import dataclasses
import glob
import os
import warnings

import numpy as np
import pytest

from tests import _stats_synth as synth

#: One step of the 2-D case at lat 5 (u = 0.3 m/s, dt = 3600 s), in degrees.
STEP_DEG = 0.3 * 3600.0 / (111120.0 * np.cos(np.radians(5.0)))


def _nc(path):
    """``(variables, attributes)`` of a trajectory file (times not decoded)."""
    import xarray as xr
    with xr.open_dataset(path, decode_times=False) as ds:
        ds = ds.load()
        out = {k: np.asarray(ds[k].values) for k in ds.variables}
        vattrs = {k: dict(ds[k].attrs) for k in ds.variables}
        return out, vattrs, dict(ds.attrs)


def _run(cfg, **kw):
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(cfg, **kw)
    return _nc(cfg.data.output_path)


def _same(a, b):
    """Bit-equal arrays, NaN in the same places."""
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype.kind != "f" or b.dtype.kind != "f":
        return a.shape == b.shape and np.array_equal(a, b)
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


# ---------------------------------------------------------------------------
# Records near the expiry
# ---------------------------------------------------------------------------

def test_expiry_status_and_final_position(tmp_path):
    """N = 3, output every step: records 0..2 (after steps 0..2) are the
    no-key records, status 1; the record after step 3 has status 5, the lon
    of the no-key run after step 2, NaN ``vel_u`` and NaN sampled ``thetao``;
    every later record has status 5 and NaN positions.

    Red on the source without the key (TypeError / no status 5); mutant
    "expiry after the integrator call" moves the particle in step 3 too, so
    the lon after step 3 is the no-key lon after step 3: red."""
    kw = dict(n_steps=8, scalars=True, sample_vars=["thetao"])
    base, _, _ = _run(synth.case_2d_config(tmp_path / "b", **kw))
    got, va, attrs = _run(synth.case_2d_config(tmp_path / "a", max_age_days=3 / 24, **kw))

    st = got["status"]                                      # (trajectory, time)
    assert np.all(st[:, :3] == 1)
    assert np.all(st[:, 3:] == 5)
    for k in ("lon", "lat", "thetao", "vel_u"):
        assert _same(got[k][:, :3], base[k][:, :3]), k
    assert np.all(np.isfinite(got["lon"][:, 3]))
    assert _same(got["lon"][:, 3], base["lon"][:, 2])
    assert _same(got["lat"][:, 3], base["lat"][:, 2])
    assert np.all(np.isnan(got["vel_u"][:, 3]))
    assert np.all(np.isnan(got["thetao"][:, 3]))
    for k in ("lon", "lat", "vel_u", "thetao"):
        assert np.all(np.isnan(got[k][:, 4:])), k
    assert int(attrs["max_age_steps"]) == 3
    assert float(attrs["max_age_days"]) == 0.125
    assert list(np.asarray(va["status"]["flag_values"])) == [1, 2, 3, 4, 5]
    assert va["status"]["flag_meanings"].endswith(" expired")


def test_without_key_unchanged(tmp_path):
    """Without the key: no ``max_age_steps`` / ``max_age_days`` attribute,
    status flags ``[1, 2, 3, 4]``.  A max age longer than the run (24 steps,
    8 run) changes no array: the run without the key and the one with it
    differ only in the expiry attributes."""
    base, va0, a0 = _run(synth.case_2d_config(tmp_path / "b", n_steps=8))
    assert "max_age_steps" not in a0 and "max_age_days" not in a0
    assert "release_dates" not in a0
    assert list(np.asarray(va0["status"]["flag_values"])) == [1, 2, 3, 4]
    long_, va1, a1 = _run(synth.case_2d_config(tmp_path / "a", n_steps=8, max_age_days=1.0))
    assert int(a1["max_age_steps"]) == 24
    assert sorted(base) == sorted(long_)
    for k in base:
        assert _same(base[k], long_[k]), k
    extra = set(a1) - set(a0)
    assert extra == {"max_age_steps", "max_age_days"}
    for k in a0:
        if k != "kelp_version":
            assert _same(a0[k], a1[k]), k


def test_unexpired_particles_bitwise(tmp_path):
    """Two pulses three steps apart, N = 4, uniform diffusion with a fixed
    seed: wherever a particle is ALIVE in the expiry run, lon and lat equal
    the no-key run bit for bit; at the record after its retirement step
    ``e = r + 4`` it sits at the no-key position after step ``e - 1``.

    Mutant "expiry after the integrator call": the particle moves in step
    ``e`` too, so its lon at record ``e`` is the no-key lon at ``e``: red."""
    from kelp.core.config import DiffusionConfig
    diff = DiffusionConfig(enabled=True, scheme="uniform", kh_zonal=40.0,
                           kh_meridional=25.0, seed=11)
    kw = dict(n_steps=10, n_particles=5, n_pulses=2, pulse_interval=3 * 3600.0,
              diffusion=diff)
    base, _, _ = _run(synth.case_2d_config(tmp_path / "b", **kw))
    got, _, _ = _run(synth.case_2d_config(tmp_path / "a", max_age_days=4 / 24, **kw))
    st = got["status"]
    alive = st == 1
    assert alive.any() and (st == 5).any()
    assert np.array_equal(got["lon"][alive], base["lon"][alive])
    assert np.array_equal(got["lat"][alive], base["lat"][alive])
    rs = np.repeat([0, 3], 5)
    for p in range(10):
        e = rs[p] + 4
        assert np.all(st[p, rs[p]:e] == 1), p
        assert np.all(st[p, e:] == 5), p
        assert got["lon"][p, e] == base["lon"][p, e - 1], p
        assert got["lat"][p, e] == base["lat"][p, e - 1], p
        assert np.all(np.isnan(got["lon"][p, e + 1:])), p


def test_output_freq_two(tmp_path):
    """``output_freq = 2``, N = 3: records after steps 1, 3, 5, 7.  The record
    after step 3 shows status 5 and the lon the ``output_freq = 1`` no-key run
    has after step 2; the records after steps 5 and 7 are NaN.

    Mutant ``g - e >= 0`` in the record mask hides the record after step 3:
    red."""
    base, _, _ = _run(synth.case_2d_config(tmp_path / "b", n_steps=8))
    got, _, _ = _run(synth.case_2d_config(tmp_path / "a", n_steps=8, max_age_days=3 / 24,
                                          output_freq=2))
    assert np.array_equal(got["time"], [7200.0, 14400.0, 21600.0, 28800.0])
    assert np.all(got["status"][:, 0] == 1)
    assert _same(got["lon"][:, 0], base["lon"][:, 1])
    assert np.all(got["status"][:, 1] == 5)
    assert _same(got["lon"][:, 1], base["lon"][:, 2])
    assert np.all(got["status"][:, 2:] == 5)
    assert np.all(np.isnan(got["lon"][:, 2:]))


# ---------------------------------------------------------------------------
# Beaching interplay
# ---------------------------------------------------------------------------

def _beach_numerics(resuspension, criteria=("depth",), depth_min=60.0):
    from kelp.core.config import BeachingConfig, NumericsConfig
    b = BeachingConfig(enabled=True, criteria=list(criteria), depth_min=depth_min,
                       resuspension=resuspension,
                       t_resuspend=(1e12 if resuspension != "never" else None))
    return NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True, beaching=b)


def _statuses(case, lon, lat, numerics, *, n_steps, max_age_steps=None):
    from kelp.core.particles import make_state
    out = synth.run(case, make_state(np.asarray(lon, float), np.asarray(lat, float)),
                    numerics, n_steps=n_steps, max_age_steps=max_age_steps)
    return out["record"].to_arrays()


def test_beached_expires_only_with_resuspension():
    """Every particle strands in step 0 (``depth``, ``depth_min`` 60 m on the
    50 m mesh), N = 3.  ``resuspension: never``: BEACHED is final (status 2
    to the end).  ``resuspension: stochastic`` (``t_resuspend`` 1e12 s): BEACHED
    until the record after step 2, EXPIRED from the record after step 3.

    Mutant ``include_beached`` always False: the second case stays 2: red."""
    case = synth.case_2d(n_time=10)
    lon, lat = [4.5, 5.0, 5.5], [5.0, 5.0, 5.0]
    never = _statuses(case, lon, lat, _beach_numerics("never"), n_steps=6, max_age_steps=3)
    assert np.all(never["status"] == 2)
    stoch = _statuses(case, lon, lat, _beach_numerics("stochastic"), n_steps=6,
                      max_age_steps=3)
    assert np.all(stoch["status"][:3] == 2)
    assert np.all(stoch["status"][3:] == 5)
    assert np.all(np.isfinite(stoch["lon"][3]))
    assert np.all(np.isnan(stoch["lon"][4:]))


def test_last_step_of_motion_stranding_and_exit():
    """N = 3; one particle reaches the east edge in step 2, its last step of
    motion, one stays inside.  On ``on_failure`` (``depth_min`` 30 m: the
    50 m edge is coastal context) the edge particle strands in step 2: with
    resuspension on it is BEACHED at the record after step 2 and EXPIRED from
    the record after step 3; with ``never`` it stays BEACHED.  Without
    beaching it leaves the domain in step 2 and stays OUTSIDE.  The inner
    particle is ALIVE through step 2 and EXPIRED after step 3.

    Mutant "expiry after the beaching hook at ``(g + 1) - r >= N``" (expiry
    within the stranding step) gives status 5 at the record after step 2:
    red; mutant "expiry before the integrator at ``(g + 1) - r >= N``" (one
    step early) keeps the edge particle from reaching the edge: red."""
    from kelp.core.config import NumericsConfig
    case = synth.case_2d(n_time=10)
    lon, lat = [5.0, 7.0 - 2.5 * STEP_DEG], [5.0, 5.0]
    plain = NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True)
    ref = _statuses(case, lon, lat, plain, n_steps=6)
    # the precondition: the edge particle leaves in step 2 without the key
    assert list(ref["status"][:, 1]) == [1, 1, 3, 3, 3, 3]

    out = _statuses(case, lon, lat, plain, n_steps=6, max_age_steps=3)
    assert list(out["status"][:, 0]) == [1, 1, 1, 5, 5, 5]
    assert list(out["status"][:, 1]) == [1, 1, 3, 3, 3, 3]

    res = _statuses(case, lon, lat, _beach_numerics("stochastic", ("on_failure",), 30.0),
                    n_steps=6, max_age_steps=3)
    assert list(res["status"][:, 0]) == [1, 1, 1, 5, 5, 5]
    assert list(res["status"][:, 1]) == [1, 1, 2, 5, 5, 5]

    nev = _statuses(case, lon, lat, _beach_numerics("never", ("on_failure",), 30.0),
                    n_steps=6, max_age_steps=3)
    assert list(nev["status"][:, 0]) == [1, 1, 1, 5, 5, 5]
    assert list(nev["status"][:, 1]) == [1, 1, 2, 2, 2, 2]


# ---------------------------------------------------------------------------
# Restart, entry points, verbose line
# ---------------------------------------------------------------------------

def test_restart_max_age_check():
    """Equal values pass; a different value, or the key added or removed,
    is refused with a message naming ``time.max_age_days``."""
    from kelp.tracking import _validate_restart_max_age
    _validate_restart_max_age(None, None)
    _validate_restart_max_age(24, 24)
    for stored, now in ((24, 48), (None, 24), (24, None)):
        with pytest.raises(ValueError, match="time.max_age_days") as exc:
            _validate_restart_max_age(stored, now)
        if stored is None or now is None:
            assert "off" in str(exc.value)


def test_init_state_with_expired_refused():
    """A state holding status 5 without the key is refused before any step;
    ``max_age_steps`` must be an int >= 1."""
    from kelp.core.config import NumericsConfig
    from kelp.core.particles import make_state
    case = synth.case_2d(n_time=6)
    num = NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True)
    st = make_state(np.array([5.0, 5.5]), np.array([5.0, 5.0]))
    st = st.replace(status=np.array([1, 5], dtype=st.status.dtype))
    with pytest.raises(ValueError, match="EXPIRED"):
        synth.run(case, st, num, n_steps=2)
    ok = make_state(np.array([5.0]), np.array([5.0]))
    for bad in (0, -1, True, 2.5):
        with pytest.raises(ValueError, match="max_age_steps"):
            from kelp.tracking import run_single_realization
            run_single_realization(case.mesh, case.ds, case.reader, ok, case.mode, num,
                                   start_time_idx=0, n_steps=2, temporal_interp=True,
                                   file_times=case.file_times, max_age_steps=bad)
    # with the key a resumed state holding status 5 runs
    out = synth.run(case, st, num, n_steps=2, max_age_steps=3)
    assert list(out["record"].to_arrays()["status"][:, 1]) == [5, 5]


def test_checkpoint_carries_max_age(tmp_path):
    """``checkpoint_freq = 4``: the trajectory store's checkpoint and the
    standalone statistics restart both give ``max_age_steps == 3``."""
    from kelp.writers import load_restart
    section = {"grids": {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}},
               "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
    cfg = synth.case_2d_config(tmp_path, n_steps=8, max_age_days=3 / 24,
                               checkpoint_freq=4, statistics=section)
    _run(cfg)
    assert load_restart(cfg.data.output_path)["max_age_steps"] == 3
    restarts = glob.glob(os.path.join(str(tmp_path), "*restart*.nc"))
    assert len(restarts) == 1, restarts
    assert load_restart(restarts[0])["max_age_steps"] == 3

    cfg0 = synth.case_2d_config(tmp_path / "b", n_steps=8, checkpoint_freq=4,
                                statistics=section)
    _run(cfg0)
    assert load_restart(cfg0.data.output_path)["max_age_steps"] is None
    restarts = glob.glob(os.path.join(str(tmp_path / "b"), "*restart*.nc"))
    assert load_restart(restarts[0])["max_age_steps"] is None


def test_track_particles_max_age():
    """``track_particles(max_age_days=3 dt, dt=900)`` resolves N = 3 with its
    own ``dt``: after 4 steps every particle is EXPIRED."""
    from kelp.tracking import track_particles
    case = synth.case_2d(n_time=4)
    rec = track_particles(case.mesh, case.ds, case.reader, np.array([4.5, 5.0, 5.5]),
                          np.array([5.0, 5.0, 5.0]), n_steps=4, dt=900.0,
                          temporal_interp=True, file_times=case.file_times,
                          max_age_days=3 * 900.0 / 86400.0)
    st = rec.to_arrays()["status"]
    assert np.all(st[:3] == 1)
    assert np.all(st[3] == 5)
    with pytest.raises(ValueError, match="whole number of steps"):
        track_particles(case.mesh, case.ds, case.reader, np.array([5.0]), np.array([5.0]),
                        n_steps=2, dt=900.0, temporal_interp=True,
                        file_times=case.file_times, max_age_days=1000.0 / 86400.0)


def test_verbose_line_counts_expired(capsys):
    """The verbose step line names ``expired=`` only with the key."""
    from kelp.core.config import NumericsConfig
    from kelp.core.particles import make_state
    case = synth.case_2d(n_time=6)
    num = NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True)
    st = make_state(np.array([5.0, 5.5]), np.array([5.0, 5.0]))
    synth.run(case, st, num, n_steps=3, verbose=True)
    out0 = capsys.readouterr().out
    assert "expired=" not in out0
    synth.run(case, st, num, n_steps=3, verbose=True, max_age_steps=2)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("  step ")]
    assert "expired=" not in lines[1]
    assert "expired=2" in lines[2]


def test_multi_realization_max_age(tmp_path):
    """``time.num_runs = 2`` with ``max_age_days``: both realizations receive
    ``max_age_steps``, stamp ``max_age_steps`` / ``max_age_days`` and the five
    status flags, and expire at step N.

    Mutant: ``max_age_steps`` passed only to realization 0 leaves ``out_r1.nc``
    without ``max_age_steps`` and with every status equal to 1: red."""
    from kelp.tracking import run_tracking
    cfg = synth.case_2d_config(tmp_path, n_steps=6, n_time=12, n_particles=3,
                               num_runs=2, run_interval=2, max_age_days=3 / 24)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(cfg)
    for ire in range(2):
        got, va, attrs = _nc(tmp_path / f"out_r{ire}.nc")
        assert int(attrs["max_age_steps"]) == 3, ire
        assert float(attrs["max_age_days"]) == 0.125, ire
        assert list(np.asarray(va["status"]["flag_values"])) == [1, 2, 3, 4, 5], ire
        assert va["status"]["flag_meanings"].endswith(" expired"), ire
        st = got["status"]
        assert np.all(st[:, :3] == 1), ire
        assert np.all(st[:, 3:] == 5), ire
        assert np.all(np.isfinite(got["lon"][:, 3])), ire
        assert np.all(np.isnan(got["lon"][:, 4:])), ire


def test_off_grid_max_age_refused_before_output(tmp_path):
    """An off-grid ``time.max_age_days`` in ``run_tracking`` with a statistics
    section is refused with "whole number of steps" before either the
    trajectory output or the statistics store exists.

    Mutant: resolving ``max_age_days`` after opening the trajectory writer
    leaves the output store on disk: red."""
    from kelp.tracking import run_tracking
    section = {"grids": {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}},
               "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
    cfg = synth.case_2d_config(tmp_path, ext=".zarr", n_steps=6, n_particles=3,
                               max_age_days=1.5 / 24, statistics=section)
    with pytest.raises(ValueError, match="whole number of steps"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_tracking(cfg)
    assert not os.path.exists(cfg.data.output_path)
    assert not os.path.exists(tmp_path / "out_stats.zarr")
