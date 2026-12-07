"""Closing every open interval inside a run through ``time.max_age_days``.

``time.max_age_days`` resolves to a whole number ``N`` of steps; a particle
released at step ``r`` becomes EXPIRED at the start of global step ``r + N``,
before the integrator, so it does not move in that step, and the statistics
hook of that step closes everything the particle still holds open: the
pending passes of ``field_events`` (unresolved, cause ``expired``), the open
stays of ``regions`` (exit cause ``expired``) and the intervals of
``field_excursions`` (end ``expired``, the end instant at the end of the
closing step).  This happens only when the step ``r + N`` is a step of the
run: with one release at step 0 a run of ``N + 1`` steps closes everything in
its last step, a run of ``N`` steps leaves everything open at the store end.

The case: the flat synthetic 2-D case (``u = 0.3`` m/s east, ``dt = 3600``
s, RK2), one release at step 0 of six particles on the latitude 5, a static
field equal to the longitude on a 0.01-degree grid, the level 5.0 with the
offset 0.05, two box regions west and east of the longitude 5.0.  Synthetic
data in ``tmp_path`` only.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pytest
import xarray as xr

from kelp.core.release import resolve_max_age_steps
from kelp.statistics.read import open_statistics
from tests import _stats_synth as synth

DT = 3600.0
#: The maximum age in steps of the runs below (one day of 1-h steps).
N = 24
MAX_AGE_DAYS = N * DT / 86400.0
#: Release longitudes on the latitude 5: two stay west of the level 5.0, two
#: cross it (and pass 5.05) during the run, two start east of it.  One step
#: moves a particle about 0.00976 degrees east, ``N`` steps about 0.234.
SEED_LONS = (4.60, 4.70, 4.85, 4.95, 5.20, 5.50)
CROSSERS = (2, 3)
LEVEL = 5.0
OFFSET = 0.05


def _write_lon_field(path: Path) -> Path:
    """A static field equal to the longitude on a 0.01-degree grid."""
    edges = np.arange(3.0, 7.0 + 0.005, 0.01)
    c = 0.5 * (edges[:-1] + edges[1:])
    xx, _ = np.meshgrid(c, c)
    xr.Dataset({"f": (("lat", "lon"), xx)}, coords={"lon": c, "lat": c}).to_netcdf(path)
    return path


def _section(tmp: Path) -> dict:
    """``field_events`` with a hold longer than every run (each pass stays
    pending until the particle ends), ``regions`` with per-particle tables
    and rows, ``field_excursions`` with duration edges half a step around
    ``N + 1`` steps."""
    fpath = _write_lon_field(tmp / "lon_field.nc")
    return {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.01], "lat": [3.0, 7.0, 0.01]}},
                  "boxes": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "fields": {"lon": {"grid": "g", "file": str(fpath), "var": "f"}},
        "labels": {"sectors": {"grid": "boxes",
                               "boxes": {"W": [4.0, 5.0, 3.0, 7.0],
                                         "E": [5.0, 6.0, 3.0, 7.0]}}},
        "items": [
            {"name": "fe", "type": "field_events", "field": "lon", "levels": [LEVEL],
             "holds": [{"offset": OFFSET, "days": 2.0, "hold": "side",
                        "candidate": "first", "log": True}],
             "by": ["hold", "level", "direction"], "log": True},
            {"name": "reg", "type": "regions", "labels": "sectors", "per_particle": True,
             "log": True},
            {"name": "fx", "type": "field_excursions", "field": "lon", "levels": [LEVEL],
             "offsets": [OFFSET],
             "duration_edges_days": [0.0, (N + 0.5) * DT / 86400.0,
                                     (N + 1.5) * DT / 86400.0]},
        ],
    }


def _run(tmp: Path, capsys, *, n_steps: int, max_age_days: Optional[float],
         n_time: Optional[int] = None) -> dict:
    """``run_tracking`` on the case; the trajectory variables, the statistics
    store and the printed number of open ``field_excursions`` intervals."""
    from kelp.tracking import run_tracking

    tmp.mkdir(parents=True, exist_ok=True)
    kw: Dict[str, object] = {}
    if max_age_days is not None:
        kw["max_age_days"] = max_age_days
    if n_time is not None:
        kw["n_time"] = n_time
    cfg = synth.case_2d_config(tmp, n_steps=n_steps, n_particles=len(SEED_LONS),
                               statistics=_section(tmp), **kw)
    Path(cfg.data.inicloud).write_text("".join(f"{x:.6f} 5.000000\n" for x in SEED_LONS))
    capsys.readouterr()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(cfg)
    printed = capsys.readouterr().out
    open_lines = [ln.strip() for ln in printed.splitlines()
                  if ln.strip().startswith("fx: open intervals")]
    assert len(open_lines) == 1, printed
    out = Path(cfg.data.output_path)
    with xr.open_dataset(out, decode_times=False) as ds:
        traj = {k: np.asarray(ds[k].values) for k in ds.variables}
    return dict(traj=traj, res=open_statistics(str(out.with_name(f"{out.stem}_stats.zarr"))),
                fx_open=int(open_lines[0].rsplit(" ", 1)[1]))


def _rows(res, item: str, stream: Optional[str]) -> Dict[str, np.ndarray]:
    blocks = list(res.rows(item, stream=stream))
    if not blocks:
        return {}
    return {c: np.concatenate([b[c] for b in blocks]) for c in blocks[0]}


def _table(res, item: str) -> Dict[str, np.ndarray]:
    t = res.table(item)
    return {k: np.asarray(t[k].values) for k in t.variables}


def _intervals(res, **sel) -> int:
    """The number of ``field_excursions`` intervals in the cells named by ``sel``."""
    return int(res.items["fx"]["intervals"].sel(**sel).sum())


# ---------------------------------------------------------------------------
# One extra step closes everything; without it everything stays open
# ---------------------------------------------------------------------------

def test_one_extra_step_closes_every_open_interval(tmp_path, capsys):
    """``n_steps = N + 1`` with ``max_age_days = N`` steps: every particle is
    EXPIRED in step ``N`` without moving; the ``field_events`` pending table is
    empty and both pending passes are unresolved rows of cause ``expired`` at
    ``at_g = N``; the ``regions`` open-stay table is empty and every stay held
    at the end exits with cause ``expired`` at step ``N``; ``field_excursions``
    holds no open interval, and an interval begun at the release and ended by
    the expiry lasts ``(N + 1) dt`` (the closing step included).

    Mutant "expire at ``r + N - 1``": the rows and exits sit at step
    ``N - 1`` and the release intervals last ``N dt``: red."""
    got = _run(tmp_path, capsys, n_steps=N + 1, max_age_days=MAX_AGE_DAYS)
    st, lon = got["traj"]["status"], got["traj"]["lon"]
    assert np.all(st[:, :N] == 1) and np.all(st[:, N] == 5)
    assert np.array_equal(lon[:, N], lon[:, N - 1])          # no motion in the closing step
    res = got["res"]

    # field_events: nothing pending, the two passes unresolved "expired" at step N
    assert _table(res, "fe")["particle"].size == 0
    rows = _rows(res, "fe", "holds")
    assert sorted(rows["particle"].tolist()) == list(CROSSERS)
    assert rows["kind"].tolist() == [4, 4]                    # unresolved, cause expired
    assert rows["at_g"].tolist() == [N, N]
    assert rows["at_frac"].tolist() == [1.0, 1.0]
    assert np.all(rows["g"] < N)
    unres = res.items["fe"]["unresolved"]
    assert int(unres.sel(cause="expired").sum()) == 2
    assert int(unres.sum()) == 2
    assert int(res.items["fe"]["count"].sum()) == 0

    # regions: no open stay; the stay of every particle exits "expired" at step N
    tab = _table(res, "reg")
    assert np.all(tab["open_region"] == -1)
    exits = res.items["reg"]["exits"]
    assert int(exits.sel(cause="expired").sum()) == len(SEED_LONS)
    assert int(exits.sel(cause="left").sum()) == len(CROSSERS)
    rrows = _rows(res, "reg", None)
    exp_rows = (rrows["kind"] == 1) & (rrows["code"] == 3)    # exit, cause expired
    assert sorted(rrows["particle"][exp_rows].tolist()) == list(range(len(SEED_LONS)))
    assert np.all(rrows["g"][exp_rows] == N)

    # field_excursions: no open interval; release intervals ended by the expiry
    # last (N + 1) dt, the crossers' intervals are shorter
    assert got["fx_open"] == 0
    n_still = len(SEED_LONS) - len(CROSSERS)
    assert _intervals(res, begin="start", end="expired") == n_still
    assert _intervals(res, begin="start", end="expired", duration=1) == n_still
    assert _intervals(res, begin="start", end="crossing", duration=0) == len(CROSSERS)
    assert _intervals(res, begin="crossing", end="expired", duration=0) == len(CROSSERS)
    assert _intervals(res) == n_still + 2 * len(CROSSERS)
    assert int(res.items["fx"]["intervals_outside"]) == 0


def test_without_the_extra_step_nothing_closes(tmp_path, capsys):
    """``n_steps = N`` with ``max_age_days = N`` steps: the expiry step ``N``
    is not a step of the run, no particle expires, and everything stays open:
    two pending passes, an open stay per particle, an open interval per
    particle; every ``expired`` entry is zero."""
    got = _run(tmp_path, capsys, n_steps=N, max_age_days=MAX_AGE_DAYS)
    assert np.all(got["traj"]["status"] == 1)
    res = got["res"]
    pend = _table(res, "fe")
    assert sorted(pend["particle"].tolist()) == list(CROSSERS)
    assert _rows(res, "fe", "holds") == {}
    assert int(res.items["fe"]["unresolved"].sum()) == 0
    assert np.all(_table(res, "reg")["open_region"] >= 0)
    assert int(res.items["reg"]["exits"].sel(cause="expired").sum()) == 0
    assert got["fx_open"] == len(SEED_LONS)
    assert _intervals(res, end="expired") == 0
    assert _intervals(res) == len(CROSSERS)                  # the release intervals they ended


def test_age_not_a_whole_number_of_steps_is_refused():
    """At ``dt = 3600`` s: 425.96 d is 10223.04 steps (144 s off a whole
    step) and is refused; 425.958333 d is 0.029 s off 10223 steps and is
    accepted; 426 d is 10224 steps."""
    with pytest.raises(ValueError, match="max_age_days"):
        resolve_max_age_steps(425.96, DT)
    assert resolve_max_age_steps(425.958333, DT) == 10223
    assert resolve_max_age_steps(426.0, DT) == 10224


# ---------------------------------------------------------------------------
# What the key changes before the expiry step
# ---------------------------------------------------------------------------

def _drop_zero_expired(with_key: xr.DataArray, without: xr.DataArray) -> xr.DataArray:
    """``with_key`` without the ``expired`` entry of every dim whose
    coordinate gains it with the key; the dropped entries must be zero."""
    out = with_key
    for dim in with_key.dims:
        if dim not in with_key.coords or dim not in without.coords:
            continue
        a = [str(x) for x in with_key.coords[dim].values]
        b = [str(x) for x in without.coords[dim].values]
        if a != b and "expired" in a and "expired" not in b:
            assert int(np.count_nonzero(out.sel({dim: "expired"}).values)) == 0, dim
            out = out.drop_sel({dim: "expired"})
    return out


def test_max_age_changes_nothing_before_the_expiry_step(tmp_path, capsys):
    """A run of ``n_steps = N`` with ``max_age_days = N`` steps equals the
    same run without the key: tracks bit for bit, every dense array equal
    after dropping its zero ``expired`` entries, the tables and rows equal.
    The run of ``N + 1`` steps repeats the steps ``0 .. N - 1`` of the run of
    ``N`` steps bit for bit (tracks and the rows of those steps), and its
    closing step moves no particle (the arrays of that step are not compared:
    it adds the closures).

    Mutant "expiry after the integrator": every particle moves in step ``N``
    as well, so the position after the closing step differs from the one
    after step ``N - 1``: red."""
    base = _run(tmp_path / "base", capsys, n_steps=N, max_age_days=None)
    keyed = _run(tmp_path / "keyed", capsys, n_steps=N, max_age_days=MAX_AGE_DAYS)
    extra = _run(tmp_path / "extra", capsys, n_steps=N + 1, max_age_days=MAX_AGE_DAYS)

    # the key alone: nothing changes in a run of N steps
    assert sorted(base["traj"]) == sorted(keyed["traj"])
    for k, v in base["traj"].items():
        assert np.array_equal(v, keyed["traj"][k], equal_nan=v.dtype.kind == "f"), k
    rb, rk = base["res"], keyed["res"]
    assert sorted(rb.items) == sorted(rk.items)
    for name, var, dim in (("fe", "unresolved", "cause"), ("reg", "exits", "cause"),
                           ("fx", "intervals", "end")):   # the key adds a zero entry
        assert "expired" in [str(c) for c in rk.items[name][var].coords[dim].values]
        assert "expired" not in [str(c) for c in rb.items[name][var].coords[dim].values]
    for name in rb.items:
        db, dk = rb.items[name], rk.items[name]
        assert sorted(db.data_vars) == sorted(dk.data_vars), name
        for var in db.data_vars:
            got = _drop_zero_expired(dk[var], db[var])
            assert got.dims == db[var].dims, (name, var)
            np.testing.assert_array_equal(got.values, db[var].values, err_msg=f"{name}.{var}")
    for name in ("fe", "reg"):
        tb, tk = _table(rb, name), _table(rk, name)
        assert sorted(tb) == sorted(tk), name
        for col in tb:
            assert np.array_equal(tb[col], tk[col]), (name, col)
    for name, stream in (("fe", "holds"), ("reg", None)):
        a, b = _rows(rb, name, stream), _rows(rk, name, stream)
        assert sorted(a) == sorted(b), name
        for col in a:
            assert np.array_equal(a[col], b[col]), (name, col)
    assert base["fx_open"] == keyed["fx_open"] == len(SEED_LONS)

    # one extra step: the steps 0 .. N - 1 as in the run of N steps
    for k, v in keyed["traj"].items():
        x = extra["traj"][k]
        if x.shape != v.shape:                                # a record axis: N + 1 records
            assert x.shape[:-1] == v.shape[:-1] and x.shape[-1] == N + 1 == v.shape[-1] + 1, k
            x = x[..., :N]
        assert np.array_equal(v, x, equal_nan=v.dtype.kind == "f"), k
    st, lon, lat = (extra["traj"][k] for k in ("status", "lon", "lat"))
    assert np.all(st[:, N] == 5)
    assert np.array_equal(lon[:, N], keyed["traj"]["lon"][:, N - 1])
    assert np.array_equal(lat[:, N], keyed["traj"]["lat"][:, N - 1])
    rows_n, rows_x = _rows(rk, "reg", None), _rows(extra["res"], "reg", None)
    before = rows_x["g"] < N
    assert int(before.sum()) == rows_n["g"].size > 0
    for col in rows_n:
        if col != "time":
            assert np.array_equal(rows_n[col], rows_x[col][before]), col
    hx = _rows(extra["res"], "fe", "holds")
    assert hx and np.all(hx["at_g"] == N)                     # no hold row before step N


# ---------------------------------------------------------------------------
# A release cut by the store end
# ---------------------------------------------------------------------------

#: Whole days of forcing after the release.
D = 2


@pytest.mark.parametrize("n_time", [24 * (D - 1) + 2, 24 * D + 1],
                         ids=["data-end-at-the-closing-step-end", "data-end-after-d-days"])
def test_per_release_age_closes_a_release_cut_by_the_store_end(tmp_path, capsys, n_time):
    """A release whose forcing ends after ``D`` whole days runs
    ``max_age_days = D - 1`` and ``n_steps = 24 (D - 1) + 1``: the expiry
    step ``24 (D - 1)`` is the run's last step and reads no record beyond
    the end of that step, so it lies inside the data even when the data end
    exactly there; the run makes every step and nothing is open at the
    end."""
    n_age = 24 * (D - 1)
    assert resolve_max_age_steps(D - 1, DT) == n_age
    got = _run(tmp_path, capsys, n_steps=n_age + 1, max_age_days=float(D - 1), n_time=n_time)
    st = got["traj"]["status"]
    assert st.shape[1] == n_age + 1                          # every step made
    assert np.all(st[:, :n_age] == 1) and np.all(st[:, n_age] == 5)
    res = got["res"]
    assert _table(res, "fe")["particle"].size == 0
    rows = _rows(res, "fe", "holds")
    assert rows["kind"].tolist() == [4] * rows["particle"].size
    assert np.all(rows["at_g"] == n_age)
    assert np.all(_table(res, "reg")["open_region"] == -1)
    assert int(res.items["reg"]["exits"].sel(cause="expired").sum()) == len(SEED_LONS)
    assert got["fx_open"] == 0
    assert _intervals(res, end="expired") == len(SEED_LONS)
