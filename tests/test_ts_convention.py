"""The key ``data.ts_convention`` and the records it enters.

``data.ts_convention: eos80 | teos10`` (default ``eos80``) says whether the
model's temperature and salinity are potential temperature and practical
salinity or Conservative Temperature and Absolute Salinity; it changes only
the derived densities of ``statistics.derived``.  Tests cover:

- the values: the default, the two accepted values (exact, case-sensitive),
  everything else refused at load, also from YAML;
- the records: no key and an explicit ``eos80`` give the same compatibility
  record and run record, equal to the record of a source without the key;
  ``teos10`` without ``statistics.derived`` changes no record; with it the
  key enters each ``derived`` entry of the ``statistics`` section (and of
  ``outputs.statistics`` of the run record), never the ``run`` section;
- the merges of ``legs`` / ``shards`` / ``jobs`` and a statistics leg resume
  refuse ``eos80`` against ``teos10`` and accept no key with an explicit
  ``eos80``.
"""
from __future__ import annotations

import dataclasses
import json
import textwrap
from pathlib import Path

import numpy as np
import pytest

from kelp.core.config import DataConfig, NumericsConfig, load_config
from tests import _stats_synth as synth
from tests.test_resume_core import COUNTS, GRID, _compat, _record, _with
from tests.test_statistics_compat_time_keys import _EPOCH, _HAND, _merge
from tests.test_statistics_derived import DERIVED, _case

SECTION_D = {"grids": GRID, "variables": ["thetao", "so"], "derived": DERIVED,
             "items": COUNTS["items"]}
REFUSAL = r"data\.ts_convention must be 'eos80' .* or 'teos10' .*, got "


# ---------------------------------------------------------------------------
# The values
# ---------------------------------------------------------------------------

def test_default_is_eos80():
    assert DataConfig().ts_convention == "eos80"


@pytest.mark.parametrize("value", ["eos80", "teos10"])
def test_values_accepted(value):
    assert DataConfig(ts_convention=value).ts_convention == value


@pytest.mark.parametrize("value", ["EOS80", "TEOS10", "teos-10", "eos-80", "", None, 1],
                         ids=["EOS80", "TEOS10", "teos-10", "eos-80", "empty", "None", "1"])
def test_other_values_refused(value):
    with pytest.raises(ValueError, match=REFUSAL):
        DataConfig(ts_convention=value)


def _yaml(tmp_path, value):
    p = tmp_path / "c.yaml"
    p.write_text(textwrap.dedent(f"""\
        mode:
        numerics:
          dt: 3600
        mesh:
          type: fesomc
          meshpath: m.nc
        data:
          ncinput: d.nc
          ts_convention: {value}
        time:
          n_steps: 4
    """))
    return str(p)


def test_yaml_key_is_read_and_checked_at_load(tmp_path):
    cfg = load_config(_yaml(tmp_path, "teos10"))
    assert cfg.data.ts_convention == "teos10"
    with pytest.raises(ValueError, match=REFUSAL):
        load_config(_yaml(tmp_path, "teos-10"))


# ---------------------------------------------------------------------------
# The compatibility record and the run record
# ---------------------------------------------------------------------------

def test_records_without_key_equal_explicit_eos80_and_the_old_record(tmp_path, monkeypatch):
    """No key and an explicit ``eos80`` give the same records, and the run
    record equals the one built with the field removed from the data
    section (the record of a source without the key).  Mutant: the key
    missing from ``RUN_RECORD_SKIP["data"]`` or ``_COMPAT_SKIP["data"]``
    -> the texts carry ``ts_convention``."""
    import kelp.resume as R

    cfg = synth.case_2d_config(tmp_path, statistics=SECTION_D, scalars=True, n_steps=4)
    cfg80 = _with(cfg, data__ts_convention="eos80")
    c, c80 = _compat(cfg), _compat(cfg80)
    assert c == c80
    text, text80 = _record(cfg), _record(cfg80)
    assert text == text80
    for t in [s["text"] for s in c.values()] + [text]:
        assert "ts_convention" not in t

    real = R.dataclasses.asdict

    def asdict_without(obj):
        d = real(obj)
        d.pop("ts_convention", None)
        return d

    monkeypatch.setattr(R.dataclasses, "asdict", asdict_without)
    base_text = _record(cfg)
    base_compat = _compat(cfg)
    monkeypatch.undo()
    assert text == base_text
    assert c == base_compat


def test_teos10_without_derived_changes_no_record(tmp_path):
    """Without ``statistics.derived`` the key changes no number, so no
    record.  Mutant: ``compat_dict`` adds the key whenever ``teos10`` ->
    the ``statistics`` sections differ."""
    cfg = synth.case_2d_config(tmp_path, statistics=COUNTS, n_steps=4)
    c80 = _with(cfg, data__ts_convention="eos80")
    c10 = _with(cfg, data__ts_convention="teos10")
    assert _compat(c10) == _compat(c80)
    assert _record(c10) == _record(c80)
    assert "ts_convention" not in _record(c10)


def test_teos10_with_derived_enters_both_records(tmp_path):
    from kelp.resume import first_difference

    cfg = synth.case_2d_config(tmp_path, statistics=SECTION_D, scalars=True, n_steps=4)
    c80 = _with(cfg, data__ts_convention="eos80")
    c10 = _with(cfg, data__ts_convention="teos10")
    k80, k10 = _compat(c80), _compat(c10)
    stats10 = json.loads(k10["statistics"]["text"])
    assert stats10["derived"]["sigma2"]["ts_convention"] == "teos10"
    assert "ts_convention" not in json.loads(k80["statistics"]["text"])["derived"]["sigma2"]
    assert k10["run"] == k80["run"]
    assert "ts_convention" not in k10["run"]["text"]
    r80, r10 = _record(c80), _record(c10)
    assert (json.loads(r10)["outputs"]["statistics"]["derived"]["sigma2"]["ts_convention"]
            == "teos10")
    assert "ts_convention" not in json.dumps(json.loads(r10)["run"])
    assert first_difference(r80, r10)[0] == "outputs.statistics.derived.sigma2.ts_convention"


# ---------------------------------------------------------------------------
# Merges and the leg resume
# ---------------------------------------------------------------------------

def _store_derived(tmp_path, name, *, ts, job=None, particle_offset=0, t_g0=0.0,
                   n_steps=4, n_particles=3):
    """A store written by a statistics set driven by hand (counts by cell)
    whose section has ``statistics.derived``, under ``data.ts_convention =
    ts`` (``None``: the data section's default)."""
    import xarray as xr

    from kelp.core.particles import make_state

    case = _case(theta_units="degC", n_time=2)
    ds = case.ds.assign_coords(time=xr.DataArray(
        np.arange(2, dtype=np.float64), dims="time",
        attrs={"units": _EPOCH[0], "calendar": _EPOCH[1]}))
    case = dataclasses.replace(case, ds=ds)
    num = NumericsConfig(dt=3600.0, integrator="euler")
    section = dict(_HAND, variables=["thetao", "so"], derived=DERIVED)
    if job is not None:
        section["job"] = job
    path = tmp_path / name
    data = DataConfig() if ts is None else DataConfig(ts_convention=ts)
    stats = synth.stats_for(section, case, tmp_path, n_particles=n_particles,
                            planned_steps=n_steps, numerics=num, output_path=str(path),
                            particle_offset=particle_offset, data=data)
    lon, lat = np.full(n_particles, 5.0), np.full(n_particles, 5.0)
    stats.begin(mesh=case.mesh, state=make_state(lon, lat), mode=case.mode, numerics=num,
                t_g0=float(t_g0), on_axis=True, epoch=_EPOCH, dt=3600.0, direction=1,
                start_step_i=0, n_steps=n_steps, particle_offset=particle_offset,
                realization_id=0)
    for g in range(n_steps):
        stats.update(make_state(lon, lat), make_state(lon, lat), g)
    stats.commit(n_steps - 1)
    return path


def _pair_derived(tmp_path, kind, ts_a, ts_b):
    """Two stores that differ only in ``data.ts_convention``, laid out as
    two shards, two copies of one leg or two jobs."""
    if kind == "shards":
        a = _store_derived(tmp_path, "a.zarr", ts=ts_a, particle_offset=10)
        b = _store_derived(tmp_path, "b.zarr", ts=ts_b, particle_offset=13)
        return [a, b], {"expected_particles": 6}
    if kind == "legs":
        return [_store_derived(tmp_path, "a.zarr", ts=ts_a),
                _store_derived(tmp_path, "b.zarr", ts=ts_b)], {}
    a = _store_derived(tmp_path, "a.zarr", ts=ts_a, job=0)
    b = _store_derived(tmp_path, "b.zarr", ts=ts_b, job=1, t_g0=4 * 3600.0)
    return [a, b], {}


@pytest.mark.parametrize("kind", ["shards", "legs", "jobs"])
def test_merge_refuses_eos80_against_teos10(tmp_path, kind):
    ins, kw = _pair_derived(tmp_path, kind, "eos80", "teos10")
    out = tmp_path / "m.zarr"
    with pytest.raises(ValueError, match=r"statistics\.derived\.sigma2\.ts_convention"):
        _merge(ins, out, kind, **kw)
    assert not out.exists()


def test_merge_accepts_no_key_with_explicit_eos80(tmp_path):
    ins, kw = _pair_derived(tmp_path, "shards", None, "eos80")
    out = tmp_path / "m.zarr"
    _merge(ins, out, "shards", expected_particles=6)
    assert out.exists()


def test_leg_resume_refuses_eos80_against_teos10(tmp_path, monkeypatch):
    """A statistics leg written under ``eos80`` is not continued under
    ``teos10``: refused in ``preflight``, before any writer exists."""
    from kelp.statistics.collection import StatisticsSet
    from kelp.writers import load_restart
    from tests.test_statistics_restart import SECTION, _config, _init, _leg, _numerics

    case = _case(theta_units="degC", n_time=30)
    section = dict(SECTION, variables=["thetao", "so"], derived=DERIVED)
    cfg = _config(case, _numerics("euler"), tmp_path, section=section, n_steps=16)
    restart = tmp_path / "r.nc"
    _leg(case, cfg, _init(), store=tmp_path / "l1.zarr", restart=restart, n_steps=8)
    r = load_restart(str(restart))
    R, S = r["statistics"], r["step_i"] + 1
    assert S == 8
    cfg2 = dataclasses.replace(cfg, data=DataConfig(ts_convention="teos10"))

    def _begin(self, **k):
        raise AssertionError("begin was reached: the resume was not refused by preflight")

    monkeypatch.setattr(StatisticsSet, "begin", _begin)
    seg = tmp_path / "seg.nc"
    with pytest.raises(ValueError, match=r"statistics\.derived\.sigma2\.ts_convention differs"):
        _leg(case, cfg2, r["state"], store=tmp_path / "l2.zarr", restart=restart,
             n_steps=16 - S, start_step_i=S, R=R, path=seg)
    assert not seg.exists()
    assert not (tmp_path / "l2.zarr").exists()
