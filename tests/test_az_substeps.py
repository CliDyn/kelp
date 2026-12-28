"""The sub-steps of the vertical ``A_z`` kick in runs: 300 s where a field ``A_z`` is read and
``numerics.diffusion.az_dt_sub_max`` is not set, one kick in each step for a constant ``A_z``.

All runs are small synthetic FESOM2 runs over 400 m of water (``tests/_shelf_case``).  The kick
itself: ``tests/test_az_field_kick.py``.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.numerics.az_substeps import az_dt_sub_max, az_sub_steps, sub_steps_text
from tests._info_refusal import refusal
from tests import _shelf_case as shelf
from tests._shelf_case import LEVELS, kelp, line

#: a mixed layer of 40 m over calm water, m2/s
PROFILE = np.interp(LEVELS, [0, 5, 10, 20, 40, 60, 400], [1e-4, 2e-2, 5e-2, 4e-2, 1e-4, 1e-5, 1e-5])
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


def _z(path):
    with xr.open_dataset(path) as ds:
        return ds["z"].values.copy(), dict(ds.attrs)


def test_the_column_stays_mixed_at_any_step(mixed, tmp_path):
    """Five days at ``dt`` 3600 s: one kick in each step and the 12 sub-steps of the default
    both keep the column even; the run, its output and ``kelp info`` name the sub-steps.

    Red before: with one kick three quarters of the upper 20 m are empty, and that was the
    default."""
    seeds = _column(12000)
    for name, keys, n in (("one", {"az_dt_sub_max": 3600.0}, 1), ("default", {}, 12)):
        cfg = shelf.config(mixed, tmp_path / name, seeds, n_steps=120,
                           numerics={**_diffusion(**keys), "output_freq": 24})
        ran, info = kelp("run", cfg), kelp("info", cfg)
        text = {1: "1 sub-step of 3600 s", 12: "12 sub-steps of 300 s"}[n]
        assert line(ran.out, "Diffusion:").endswith(f" in {text}")
        assert line(info.out, "A_z kick:") == f"A_z kick: {text} in each step, A_z = Av"
        assert not any("A_z" in w for w in ran.warned)
        z, attrs = _z(tmp_path / name / "tracks.nc")
        assert attrs.get("diffusion_az_n_sub", 1) == n
        share = (np.histogram(z[:, -1], [0, 20, 40, 60, 100, 400])[0]
                 / (12000 * np.array([20, 20, 20, 40, 300]) / 400))
        np.testing.assert_allclose(share, 1.0, atol=0.15)


def test_the_sub_steps_are_those_of_the_column_step(mixed, tmp_path):
    """The run with ``buoyancy`` at speed 0 (the vertical column step) and the run without
    modules hold the same depths bit for bit: by default (12 sub-steps), with 6 and with one.

    Mutant: the draw of every sub-step under the component of the first -> red."""
    seeds = _column(200)
    for keys, n in (({}, 12), ({"az_dt_sub_max": 700.0}, 6), ({"az_dt_sub_max": 3600.0}, 1)):
        got = []
        for modules in ({}, STILL):
            folder = tmp_path / f"{n}{bool(modules)}"
            cfg = shelf.config(mixed, folder, seeds, n_steps=10, modules=modules,
                               numerics=_diffusion(**keys))
            assert kelp("run", cfg).code == 0
            z, attrs = _z(folder / "tracks.nc")
            assert attrs.get("column_n_sub" if modules else "diffusion_az_n_sub", 1) == n
            got.append(z)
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
    record, so a resumed job with another value is refused.  ``az_guard_f``, a key of earlier
    versions, is an unknown key: one warning, the same run."""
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
    with refusal(ValueError, match="az_dt_sub_max"):
        kelp("run", other, "--resume")
    ran = kelp("run", guard, "--resume")
    assert ran.code == 0
    assert ["az_guard_f" in w and "has no effect" in w for w in ran.warned].count(True) == 1
    np.testing.assert_array_equal(_z(tmp_path / "l" / "tracks.nc")[0], want)
    part = shelf.config(mixed, tmp_path / "s", seeds[15:], n_steps=9, numerics=num,
                        data={"particle_offset": 15})
    assert kelp("run", part).code == 0
    np.testing.assert_array_equal(_z(tmp_path / "s" / "tracks.nc")[0], want[15:])


def test_the_default_and_the_key(mixed, tmp_path):
    """300 s with a field, one kick with a constant ``A_z``, a set value always; the value in
    effect is in the run record; a bad one is refused by the run and by ``kelp info``."""
    assert [az_dt_sub_max(m, v) for m, v in ((None, "Av"), (None, None), (900.0, "Av"),
                                             (900.0, None))] == [300.0, None, 900.0, 900.0]
    assert [az_sub_steps(3600, m) for m in (None, 1e9, 3600, 3599, 7)] == [1, 1, 1, 2, 515]
    assert [az_sub_steps(-dt, None, "Av") for dt in (100, 300, 301, 3600)] == [1, 1, 2, 12]
    assert sub_steps_text(-600.0, 2) == "2 sub-steps of 300 s"
    seeds = _column(5)
    for name, keys, said, kept in (
            ("field", {}, "A_z kick: 12 sub-steps of 300 s in each step, A_z = Av", 300.0),
            ("set", {"az_dt_sub_max": 60.0}, "A_z kick: 60 sub-steps of 60 s in each step, A_z = Av", 60.0),
            ("const", {"var_az": None, "az_const": 1e-3}, None, None)):
        cfg = shelf.config(mixed, tmp_path / name, seeds, n_steps=1, numerics=_diffusion(**keys))
        out = kelp("info", cfg).out
        assert "A_z kick:" not in out if said is None else line(out, "A_z kick:") == said
        assert kelp("run", cfg, "--resume").code == 0
        record = json.loads(_z(tmp_path / name / "tracks.nc")[1]["kelp_run_record"])
        assert record["run"]["numerics"]["diffusion"].get("az_dt_sub_max") == kept
    bad = shelf.config(mixed, tmp_path, seeds, numerics=_diffusion(az_dt_sub_max=-5.0))
    text = "numerics.diffusion.az_dt_sub_max: -5.0; valid: a finite number > 0 (s), or null"
    info = kelp("info", bad)
    assert info.code == 1 and info.err.strip().endswith(f"error: {text}")
    with refusal(ValueError, match="az_dt_sub_max: -5.0; valid"):
        kelp("run", bad)
    assert not (tmp_path / "tracks.nc").exists()
