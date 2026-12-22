"""The vertical ``A_z`` kick in runs without a vertical physics module: the warning when its
step is too long for the curvature of ``A_z``, and its sub-steps under
``numerics.diffusion.az_dt_sub_max``.

All runs are small synthetic FESOM2 runs over 400 m of water (``tests/_shelf_case``).
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.numerics.az_substeps import AzRecordMonitor, az_sub_steps, az_warning_text
from tests import _shelf_case as shelf
from tests._shelf_case import LEVELS, kelp, line

#: a mixed layer of 40 m over calm water, m2/s: min 1/|A_z''| = 1071 s, the bound 10.7 s
PROFILE = np.interp(LEVELS, [0, 5, 10, 20, 40, 60, 400], [1e-4, 2e-2, 5e-2, 4e-2, 1e-4, 1e-5, 1e-5])
#: linear in depth: no curvature
LINEAR = 1.0e-3 + 1.0e-6 * LEVELS
AZ = {"enabled": True, "scheme": "uniform", "seed": 5, "az_enabled": True, "var_az": "Av"}
STILL = {"buoyancy": {"w_sink": {"source": "constant", "value": 0.0},
                      "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}}


@pytest.fixture(scope="module")
def mixed(tmp_path_factory):
    return shelf.build(tmp_path_factory.mktemp("mixed"), u=0.0, az=np.tile(PROFILE, (8, 1)))


def _column(n, seed=1):
    """``n`` particles spread evenly over the 400 m."""
    rng = np.random.default_rng(seed)
    return np.c_[rng.uniform(0.3, 1.7, n), rng.uniform(60.1, 60.3, n), rng.uniform(0, 400, n)]


def _diffusion(**kw):
    return {"diffusion": {**AZ, **kw}}


def _kicks(warned):
    return [w for w in warned if "the A_z kick" in w]


def _z(path):
    with xr.open_dataset(path) as ds:
        return ds["z"].values.copy(), dict(ds.attrs)


def test_a_long_step_warns_once_and_the_sub_steps_keep_the_column_mixed(mixed, tmp_path):
    """Five days at ``dt`` 3600 s: without sub-steps three quarters of the upper 20 m are
    empty, and the run says so once, with the key to set; with the key the column stays even.

    Red before: no warning, and the key without effect."""
    seeds = _column(12000)
    share = {}
    for name, keys in (("one", {}), ("sub", {"az_dt_sub_max": 10.0})):
        cfg = shelf.config(mixed, tmp_path / name, seeds, n_steps=120,
                           numerics={**_diffusion(**keys), "output_freq": 24})
        ran = kelp("run", cfg)
        said = _kicks(ran.warned)
        z, attrs = _z(tmp_path / name / "tracks.nc")
        share[name] = (np.histogram(z[:, -1], [0, 20, 40, 60, 100, 400])[0]
                       / (12000 * np.array([20, 20, 20, 40, 300]) / 400))
        if keys:
            assert said == [] and attrs["diffusion_az_n_sub"] == 360
            assert "in 360 sub-steps of 10 s" in line(ran.out, "Diffusion:")
        else:
            assert len(said) == 1 and "numerics.diffusion.az_dt_sub_max: 10 " in said[0]
            assert "of the record of 2010-01-0" in said[0] and "diffusion_az_n_sub" not in attrs
    assert share["one"][0] < 0.5 and share["one"][2] > 1.5
    np.testing.assert_allclose(share["sub"], 1.0, atol=0.1)


def test_the_sub_steps_are_those_of_the_column_step(mixed, tmp_path):
    """The run with ``buoyancy`` at speed 0 (the vertical column step) and the run without
    modules hold the same depths bit for bit, with and without ``az_dt_sub_max``.

    Mutant: the draw of every sub-step under the component of the first -> red."""
    seeds = _column(200)
    for keys in ({}, {"az_dt_sub_max": 700.0}):
        got = []
        for modules in ({}, STILL):
            folder = tmp_path / f"{len(keys)}{bool(modules)}"
            cfg = shelf.config(mixed, folder, seeds, n_steps=10, modules=modules,
                               numerics=_diffusion(**keys))
            assert kelp("run", cfg).code == 0
            got.append(_z(folder / "tracks.nc")[0])
        np.testing.assert_array_equal(got[0], got[1])


def test_constant_a_z_on_the_step_function():
    """One kick, six sub-kicks and the backward run of a constant ``A_z`` on z-levels: the
    variance ``2 A_z dt`` of a cloud far from the boundaries."""
    from tests.test_3d_analytical import _make_mesh, _make_vel_3d
    from tests.test_az_diffusion import _az_args, _state_at
    from kelp.numerics.integrators import _apply_split_az_kick
    mesh = _make_mesh(5.0, 5.0)              # the bed at 200 m
    vel = _make_vel_3d(mesh)
    mid = 100.0
    state = _state_at(mesh, 20000, mid)
    az = (0.05 * mid) ** 2 / (2.0 * 600.0)
    one = _apply_split_az_kick(state, state, mesh, 600.0, _az_args(az_const=az), vel)
    same = _apply_split_az_kick(state, state, mesh, 600.0,
                                _az_args(az_const=az)._replace(az_n_sub=1), vel)
    np.testing.assert_array_equal(one.z, same.z)
    for time_dir in (1.0, -1.0):
        six = _apply_split_az_kick(state, state, mesh, 600.0,
                                   _az_args(az_const=az)._replace(az_n_sub=6), vel,
                                   time_dir=time_dir)
        assert not np.array_equal(six.z, one.z)
        assert six.z.std() == pytest.approx(0.05 * mid, rel=0.03)
        assert six.z.mean() == pytest.approx(mid, abs=0.002 * mid)


def test_jobs_shards_and_the_run_record(mixed, tmp_path):
    """Jobs and shards of a run with sub-steps give its bytes; the key is part of the run
    record, so a resumed job with another value is refused, while ``az_guard_f`` (a factor of
    the warning) and a kick that is off leave the record alone."""
    seeds = _column(40)
    num = _diffusion(az_dt_sub_max=900.0)
    whole = shelf.config(mixed, tmp_path / "w", seeds, n_steps=9, numerics=num)
    assert kelp("run", whole).code == 0
    want, _ = _z(tmp_path / "w" / "tracks.nc")
    legs = shelf.config(mixed, tmp_path / "l", seeds, n_steps=9, numerics=num)
    assert kelp("run", legs, "--resume", "--stop-every", "4").code == 75
    record = json.loads(_z(tmp_path / "l" / "tracks.nc")[1]["kelp_run_record"])
    assert record["run"]["numerics"]["diffusion"]["az_dt_sub_max"] == 900.0
    doc = yaml.safe_load(legs.read_text())
    other, guard = tmp_path / "l" / "other.yaml", tmp_path / "l" / "guard.yaml"
    doc["numerics"]["diffusion"]["az_dt_sub_max"] = 450.0
    other.write_text(yaml.safe_dump(doc))
    doc["numerics"]["diffusion"].update(az_dt_sub_max=900.0, az_guard_f=0.5)
    guard.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="az_dt_sub_max"):
        kelp("run", other, "--resume")
    assert kelp("run", guard, "--resume").code == 0
    np.testing.assert_array_equal(_z(tmp_path / "l" / "tracks.nc")[0], want)
    part = shelf.config(mixed, tmp_path / "s", seeds[15:], n_steps=9, numerics=num,
                        data={"particle_offset": 15})
    assert kelp("run", part).code == 0
    np.testing.assert_array_equal(_z(tmp_path / "s" / "tracks.nc")[0], want[15:])


def test_info_says_what_the_run_says(mixed, tmp_path):
    cfg = shelf.config(mixed, tmp_path, _column(5), numerics=_diffusion(az_dt_sub_max=60.0))
    info = kelp("info", cfg)
    assert info.code == 0
    assert line(info.out, "A_z kick:") == "A_z kick: 60 sub-steps of 60 s in each step"
    assert "az_dt_sub_max: 10 " in line(info.out, "warning: the A_z kick")
    fine = shelf.config(mixed, tmp_path, _column(5), numerics=_diffusion(az_dt_sub_max=10.0))
    assert "warning: the A_z kick" not in kelp("info", fine).out
    bad = shelf.config(mixed, tmp_path, _column(5), numerics=_diffusion(az_dt_sub_max=-5.0))
    text = "numerics.diffusion.az_dt_sub_max: -5.0; valid: a finite number > 0 (s), or null"
    info = kelp("info", bad)
    assert info.code == 1 and info.err.strip().endswith(f"error: {text}")
    with pytest.raises(ValueError, match="az_dt_sub_max: -5.0; valid"):
        kelp("run", bad)
    assert not (tmp_path / "tracks.nc").exists()


@pytest.mark.parametrize("modules", [{}, STILL])
def test_a_later_record_is_told_once_at_the_end(tmp_path, modules):
    """Three days linear in depth, then curved ones, the sixth most: nothing at the start, one
    warning at the end with the date of the worst record.

    Red before: with the module one warning per curved record, without one none."""
    az = np.tile(LINEAR, (8, 1))
    az[3:] = 0.1 * PROFILE
    az[5] = PROFILE
    case = shelf.build(tmp_path / "in", u=0.0, az=az)
    cfg = shelf.config(case, tmp_path / "run", _column(5), dt=7200.0, n_steps=80,
                       modules=modules, numerics=_diffusion())
    ran = kelp("run", cfg)
    said = _kicks(ran.warned)
    assert len(said) == 1 and "of the record of 2010-01-06 12:00" in said[0], said
    assert "at the record of 2010-01-06 12:00" in line(ran.out, "A_z records:")
    assert "warning" not in kelp("info", cfg).out


def test_monitor_and_text():
    """The first records are told at once, later ones not again; the step is rounded down."""
    z, depth = LEVELS, np.array([400.0])

    def rec(profile):
        return SimpleNamespace(az=np.asarray(profile)[:, None])

    mon = AzRecordMonitor(z, depth, dt=3600.0, dt_sub=3600.0, f=None)
    assert "record 0" in mon.visit([(0, rec(0.1 * PROFILE))])
    assert mon.visit([(0, rec(PROFILE)), (1, rec(PROFILE))]) is None and mon.end_warning() is None
    assert "at record 1 (f 0.01)" in mon.summary_line()
    told = AzRecordMonitor(z, depth, dt=3600.0, dt_sub=3600.0, f=None, warned=True)
    assert told.visit([(0, rec(PROFILE))]) is None and told.end_warning() is None
    assert AzRecordMonitor(z, depth, dt=1.0, dt_sub=1.0, f=None).summary_line() is None
    assert [az_sub_steps(3600, m) for m in (None, 1e9, 3600, 3599, 7)] == [1, 1, 1, 2, 515]
    for bound, step in ((10.714, "10"), (0.0999, "0.099"), (2349.0, "2300"), (1.0, "1")):
        assert f"az_dt_sub_max: {step} " in az_warning_text(3600, 3600, bound, 0.01, 0.5, "x")
    assert "its step of 60 s is 0.056 times" in az_warning_text(3600, 60, 10.714, 0.01, 0.5, "x")
