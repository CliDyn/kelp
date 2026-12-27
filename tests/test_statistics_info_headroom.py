"""``kelp info`` refuses what the run's int64 headroom check refuses.

The run's preflight bounds every integer accumulator over the headroom scope
(``base.check_headroom``: particles x steps x multiplicity x max term below
``2**63``).  ``kelp info`` evaluates the same bound with the same inputs: the
scope (``statistics.headroom``, else the run's full particle range from the
seed file and its planned steps), the quantities resolved on the scope's
steps, the weight term of the seed file's weights and the items'
``accumulators_for``.  A configuration the bound refuses fails ``kelp info``
with the run's message; one it accepts passes as before.
"""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import xarray as xr
import yaml

from tests._info_refusal import refusal
from tests import test_statistics_info_keys as info_keys

#: A sums item of a drift quantity: ``delta_sigma2`` with the quantum of
#: ``sigma2`` (0.001) and the bound ``max`` (``i_max = max / 0.001``).
_QUANTITIES = {
    "thetao": {"quantum": 0.01, "max": 40.0},
    "so": {"quantum": 0.01, "max": 45.0},
    "sigma2": {"quantum": 0.001, "max": 50.0},
}


def _drift_yaml(tmp_path: Path, *, delta_max: float, headroom=None, products=(),
                sigma2_quantum: float = 0.001):
    """The 3-D case of ``test_statistics_info_keys`` with one ``sums`` item of
    ``delta_sigma2`` (``max = delta_max``) and the optional headroom scope."""
    from kelp.core.config import load_config

    mesh_path, nc, seeds = info_keys._write_3d_case(tmp_path, theta_units="degC")
    fpath = info_keys._write_field(tmp_path / "ssh_mean.nc", (3.0, 8.0, 0.25),
                                   (3.0, 5.5, 0.25))
    items = [{"name": "drift", "type": "sums", "grid": "g", "by": ["cell"],
              "quantities": ["delta_sigma2"], "products": [list(p) for p in products]}]
    section = info_keys._additions_section(fpath, items)
    section["quantities"] = copy.deepcopy(_QUANTITIES)
    section["quantities"]["sigma2"]["quantum"] = float(sigma2_quantum)
    section["quantities"]["delta_sigma2"] = {"max": float(delta_max)}
    if headroom is not None:
        section["headroom"] = dict(headroom)
    doc = info_keys._info_doc(mesh_path, nc, seeds, section, tmp_path / "out.zarr")
    yml = tmp_path / "cfg.yaml"
    yml.write_text(yaml.safe_dump(doc, sort_keys=False))
    return yml, load_config(str(yml))


def _run_refusal(yml: Path) -> str:
    """The message ``kelp run`` refuses the configuration with (its preflight,
    before any output)."""
    from kelp.cli.main import main

    with refusal(ValueError) as exc:
        main(["run", str(yml)])
    return str(exc.value)


def _info_refusal(cfg) -> str:
    """The message ``info_lines`` refuses the configuration with."""
    from kelp.statistics.config import info_lines

    with xr.open_dataset(cfg.data.ncinput) as ds:
        with pytest.raises(ValueError) as exc:
            info_lines(cfg, ds)
    return str(exc.value)


#: A scope of 10**9 particles x 10**7 steps: ``sum_delta_sigma2`` with
#: ``max`` 4 at quantum 0.001 (``i_max`` 4000) could reach 4e19 >= 2**63.
_BIG_SCOPE = {"particles": 10 ** 9, "steps": 10 ** 7}


def test_info_refuses_the_headroom_the_run_refuses(tmp_path, capsys):
    """A drift sum whose int64 bound fails over the declared scope: ``kelp
    info`` exits non-zero with the message of the run's refusal (``could
    reach ... >= 2**63``).  Before the check existed in ``kelp info`` the
    configuration passed it (exit 0)."""
    from kelp.cli.main import main

    yml, _cfg = _drift_yaml(tmp_path, delta_max=4.0, headroom=_BIG_SCOPE)
    capsys.readouterr()
    rc = main(["info", str(yml)])
    err = capsys.readouterr().err
    assert rc == 1, err
    want = ("statistics item 'drift': the accumulator 'sum_delta_sigma2' could reach "
            "1000000000 particles x 10000000 steps x 1 (multiplicity) x 4000 (max term) = "
            "40000000000000000000 >= 2**63, the int64 limit")
    assert want in err, err
    # the run refuses with the same message
    assert err.strip() == "error: statistics: " + _run_refusal(yml), err


def test_info_passes_a_small_max(tmp_path, capsys):
    """The same scope with ``max`` 0.4 (``i_max`` 400: 4e18 < 2**63) passes
    ``kelp info``, which prints the item's quanta line."""
    from kelp.cli.main import main

    yml, _cfg = _drift_yaml(tmp_path, delta_max=0.4, headroom=_BIG_SCOPE)
    capsys.readouterr()
    assert main(["info", str(yml)]) == 0
    out = capsys.readouterr().out
    assert "item drift (sums, by [cell]): " in out, out
    assert "; quanta delta_sigma2 0.001" in out, out


def test_info_refuses_a_run_beyond_the_scope(tmp_path):
    """A declared scope of fewer steps than the run plans is refused by
    ``info_lines`` with the run's ``statistics.headroom.steps`` message."""
    yml, cfg = _drift_yaml(tmp_path, delta_max=0.4, headroom={"particles": 1000, "steps": 2})
    msg = _info_refusal(cfg)
    assert msg.startswith("statistics.headroom.steps: the run plans 4 steps, more than the "
                          "scope of 2 steps"), msg
    assert msg == _run_refusal(yml)


def test_info_default_scope_from_the_seed_file(tmp_path):
    """Without ``statistics.headroom`` the scope is the run's: the seed file's
    2 particles x the 4 planned steps.  A product of the drift quantity with
    itself whose ``i_max**2`` alone reaches ``2**63 / 8`` is refused by
    ``info_lines`` with the run's message (2 x 4 x i_max**2 >= 2**63); one
    just below passes."""
    from kelp.statistics.config import info_lines

    def case(sub, delta_max):
        # sigma2 quantum 1e-9: i_max of delta_sigma2 = max / 1e-9
        return _drift_yaml(tmp_path / sub, delta_max=delta_max, sigma2_quantum=1e-9,
                           products=[("delta_sigma2", "delta_sigma2")])

    # 2 x 4 x (1.1e9)**2 = 9.68e18 >= 2**63 (9.22e18)
    yml, cfg = case("big", 1.1)
    msg = _info_refusal(cfg)
    assert msg.startswith("statistics item 'drift': the accumulator "
                          "'sum_delta_sigma2__delta_sigma2' could reach 2 particles x 4 steps "
                          "x 1 (multiplicity) x 1210000000000000000 (max term)"), msg
    assert msg == _run_refusal(yml)
    # 2 x 4 x (1.0e9)**2 = 8e18 < 2**63
    _yml, cfg = case("small", 1.0)
    with xr.open_dataset(cfg.data.ncinput) as ds:
        info_lines(cfg, ds)


# ---------------------------------------------------------------------------
# The planned steps and dt kelp info checks are the run's
# ---------------------------------------------------------------------------

def _timed_yaml(tmp_path: Path, *, times, units, steps_scope, dt=3600.0, n_steps=None,
                start_date=None, duration_days=None, time_averaging="instant"):
    """The 3-D case on the time axis ``times`` (s since ``units``' epoch) with a
    counts item and the headroom scope of ``steps_scope`` steps."""
    import numpy as np

    from kelp.core.config import load_config

    tmp_path.mkdir(parents=True, exist_ok=True)
    mesh_path, nc, seeds = info_keys._write_3d_case(tmp_path)
    with xr.open_dataset(nc) as ds:
        ds2 = ds.isel(time=[i % ds.sizes["time"] for i in range(len(times))]).load()
    ds2 = ds2.assign_coords(time=("time", np.asarray(times, dtype=np.float64),
                                  {"units": units, "calendar": "proleptic_gregorian"}))
    nc2 = tmp_path / "forcing.nc"
    ds2.to_netcdf(nc2)
    section = {"headroom": {"particles": 1000, "steps": int(steps_scope)},
               "grids": {"g": {"lonlat": {"lon": [3.0, 8.0, 0.5], "lat": [3.0, 6.0, 0.5]}}},
               "items": [{"name": "c", "type": "counts", "grid": "g", "by": ["cell"]}]}
    doc = info_keys._info_doc(mesh_path, nc2, seeds, section, tmp_path / "out.zarr")
    doc["data"]["time_averaging"] = time_averaging
    if dt is None:
        doc["numerics"].pop("dt")
    else:
        doc["numerics"]["dt"] = float(dt)
    doc["time"] = {"start_time_idx": 0}
    for key, value in (("n_steps", n_steps), ("start_date", start_date),
                       ("duration_days", duration_days)):
        if value is not None:
            doc["time"][key] = value
    yml = tmp_path / "cfg.yaml"
    yml.write_text(yaml.safe_dump(doc, sort_keys=False))
    return yml, load_config(str(yml))


def _info_passes(cfg) -> None:
    from kelp.statistics.config import info_lines

    with xr.open_dataset(cfg.data.ncinput) as ds:
        info_lines(cfg, ds)


def _run_passes(yml: Path) -> None:
    from kelp.cli.main import main

    assert main(["run", str(yml)]) == 0


_HOURS = [3600.0 * k for k in range(25)]
_EPOCH_2000 = "seconds since 2000-01-01 00:00:00"


def test_info_takes_duration_days_before_n_steps(tmp_path):
    """With ``time.start_date`` the run plans ``duration_days / dt`` steps
    even when ``time.n_steps`` is set too: 2 steps of duration beside
    ``n_steps: 100`` within a scope of 10 steps pass ``kelp info`` as they
    pass the run."""
    yml, cfg = _timed_yaml(tmp_path, times=_HOURS, units=_EPOCH_2000, steps_scope=10,
                           n_steps=100, start_date="2000-01-01T00:00:00",
                           duration_days=2.0 / 24.0)
    _info_passes(cfg)
    _run_passes(yml)


def test_info_refuses_the_duration_beyond_the_scope_beside_a_small_n_steps(tmp_path):
    """20 steps of ``duration_days`` beside ``n_steps: 2`` within a scope of
    10 steps: ``kelp info`` refuses with the run's message."""
    yml, cfg = _timed_yaml(tmp_path, times=_HOURS, units=_EPOCH_2000, steps_scope=10,
                           n_steps=2, start_date="2000-01-01T00:00:00",
                           duration_days=20.0 / 24.0)
    msg = _info_refusal(cfg)
    assert msg.startswith("statistics.headroom.steps: the run plans 20 steps, more than the "
                          "scope of 10 steps"), msg
    assert msg == _run_refusal(yml)


#: Month ends from 2001-01-31 (days since then): the raw spacing has the
#: median 30 d over six records and 31 d over fourteen, the midpoints of the
#: windows 30.5 d in both.
_MONTH_ENDS_6 = [86400.0 * d for d in (0, 28, 59, 89, 120, 150)]
_MONTH_ENDS_14 = [86400.0 * d for d in (0, 28, 59, 89, 120, 150, 181, 212, 242, 273, 303,
                                         334, 365, 393)]
_EPOCH_2001 = "seconds since 2001-01-31 00:00:00"


def test_info_detects_dt_on_the_window_midpoints(tmp_path):
    """Without ``numerics.dt`` the run takes the step from the record times
    shifted to the window midpoints under ``time_averaging: mean`` (median
    30.5 d for month ends): 152 days in a scope of 4 steps are 4 steps, and
    ``kelp info`` passes as the run does (the raw spacing, 30 d, gives 5)."""
    yml, cfg = _timed_yaml(tmp_path, times=_MONTH_ENDS_6, units=_EPOCH_2001, steps_scope=4,
                           dt=None, start_date="2001-02-01T00:00:00", duration_days=152.0,
                           time_averaging="mean")
    _info_passes(cfg)
    _run_passes(yml)


def test_info_refuses_the_steps_of_the_midpoint_dt(tmp_path):
    """366 days of month ends without ``numerics.dt`` in a scope of 11 steps:
    12 steps of the midpoint median (30.5 d), refused by ``kelp info`` with
    the run's message (the raw spacing, 31 d, gives 11)."""
    yml, cfg = _timed_yaml(tmp_path, times=_MONTH_ENDS_14, units=_EPOCH_2001,
                           steps_scope=11, dt=None, start_date="2001-02-01T00:00:00",
                           duration_days=366.0, time_averaging="mean")
    msg = _info_refusal(cfg)
    assert msg.startswith("statistics.headroom.steps: the run plans 12 steps, more than the "
                          "scope of 11 steps"), msg
    assert msg == _run_refusal(yml)
