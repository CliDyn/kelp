"""Post-run analysis helpers for ``pair_separation`` items and ``pairs`` comparison:
``relative_dispersion``, ``fsle``, ``exit_times``, and ``compare_statistics``.

All tests use synthetic data in ``tmp_path``.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import zarr

from kelp.core.config import NumericsConfig
from kelp.core.geometry import METERS_PER_DEG_LAT
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics import analysis
from kelp.statistics.analysis import compare_statistics
from kelp.statistics.merge import concat_statistics
from kelp.statistics.read import open_statistics
from tests import _stats_synth as synth
from tests._stats_tracks import drive

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)
DT = 3600.0

_DEG2RAD = math.pi / 180.0
_M_PER_DEG = float(METERS_PER_DEG_LAT)
_R_ARC = _M_PER_DEG * 180.0 / math.pi


def _sep(lon_a: float, lat_a: float, lon_b: float, lat_b: float) -> float:
    """Reference scalar haversine distance in metres on the arc sphere."""
    w = lon_b - lon_a
    if w >= 180.0:
        w -= 360.0
    elif w < -180.0:
        w += 360.0
    pa = lat_a * _DEG2RAD
    pb = lat_b * _DEG2RAD
    sp = math.sin(0.5 * (pb - pa))
    sl = math.sin(0.5 * (w * _DEG2RAD))
    h = sp * sp + math.cos(pa) * math.cos(pb) * (sl * sl)
    if h > 1.0:
        h = 1.0
    return 2.0 * _R_ARC * math.asin(math.sqrt(h))


def _comp(lon_a: float, lat_a: float, lon_b: float, lat_b: float) -> Tuple[float, float]:
    """Reference scalar local Cartesian separation components (dx, dy) in metres."""
    w = lon_b - lon_a
    if w >= 180.0:
        w -= 360.0
    elif w < -180.0:
        w += 360.0
    dx = w * math.cos(0.5 * (lat_a + lat_b) * _DEG2RAD) * _M_PER_DEG
    dy = (lat_b - lat_a) * _M_PER_DEG
    return dx, dy


def _hand_run(
    tmp_path: Path,
    section: Dict[str, Any],
    lon0: Sequence[float],
    lat0: Sequence[float],
    release: Sequence[int],
    cluster_ids: Optional[Sequence[int]],
    track: Sequence[Tuple[Any, Any, Any]],
    *,
    output_path: str,
    n_steps: Optional[int] = None,
    planned_steps: Optional[int] = None,
    start_step_i: int = 0,
    t_g0: float = 0.0,
    dt: float = DT,
    direction: int = 1,
    restart: Optional[dict] = None,
    init_status: Optional[Sequence[int]] = None,
):
    """Build, hand-drive along ``track``, commit, and return the restart payload."""
    n_steps = len(track) if n_steps is None else n_steps
    planned_steps = (start_step_i + n_steps) if planned_steps is None else planned_steps
    case = synth.case_2d(n_time=8, calendar="proleptic_gregorian")
    epoch = ("seconds since 2001-01-31 00:00:00", "proleptic_gregorian")
    rs = np.asarray(release, dtype=np.int32)
    init = make_state(np.asarray(lon0, dtype=np.float64), np.asarray(lat0, dtype=np.float64))
    if init_status is None:
        st = np.where(rs > start_step_i, NOT_RELEASED, ALIVE).astype(init.status.dtype)
    else:
        st = np.asarray(init_status, dtype=init.status.dtype)
    init = init.replace(release_step=rs, status=st)
    numerics = NumericsConfig(dt=float(dt), integrator="euler", temporal_interp=True)
    kw: Dict[str, Any] = dict(
        n_particles=init.n_particles,
        planned_steps=planned_steps,
        numerics=numerics,
        output_path=output_path,
        start_step_i=start_step_i,
        restart=restart,
    )
    if cluster_ids is not None:
        kw["particle_pairs"] = np.asarray(cluster_ids, dtype=np.int64)
    stats = synth.stats_for(section, case, tmp_path, **kw)
    if restart is not None:
        stats.preflight(
            state=init,
            mesh=case.mesh,
            mode=case.mode,
            numerics=numerics,
            ds=case.ds,
            sim_time_start=float(t_g0) + start_step_i * float(dt),
            start_time_idx=start_step_i,
            file_times=case.file_times,
            n_time_total=int(case.ds.sizes["time"]),
            on_exhausted="stop",
            temporal_interp=True,
            dt=float(dt),
            direction=direction,
            start_step_i=start_step_i,
            n_steps=n_steps,
            particle_offset=0,
            realization_id=0,
        )
    stats.begin(
        mesh=case.mesh,
        state=init,
        mode=case.mode,
        numerics=numerics,
        t_g0=float(t_g0),
        on_axis=True,
        epoch=epoch,
        dt=float(dt),
        direction=direction,
        start_step_i=start_step_i,
        n_steps=n_steps,
        particle_offset=0,
        realization_id=0,
    )
    drive(stats, init, track, start_step=start_step_i)
    last_g = start_step_i + n_steps - 1 if n_steps > 0 else None
    payload = stats.commit(last_g)
    if payload is not None and "arrays" in payload:
        payload = {
            **payload,
            "arrays": {
                iname: {
                    cname: (val.data.copy() if hasattr(val, "data") else np.asarray(val).copy())
                    for cname, val in cols.items()
                }
                for iname, cols in payload["arrays"].items()
            },
        }
    return stats, init, payload


def _meridian_track(
    ys: Sequence[float],
    statuses: Optional[Sequence[Sequence[int]]] = None,
) -> List[Tuple[List[float], List[float], List[int]]]:
    out = []
    for i, y in enumerate(ys):
        st = [ALIVE, ALIVE] if statuses is None else list(statuses[i])
        out.append(([0.0, 0.0], [0.0, float(y)], st))
    return out


# ---------------------------------------------------------------------------
# relative_dispersion
# ---------------------------------------------------------------------------

def test_relative_dispersion_of_the_three_pairs(tmp_path):
    # Three open pairs whose post-step-1 separations have integer samples
    # d: 17, 22, 25; dx: 0, 22, 22; dy: 17, 0, 11 (quantum 100 m)
    lon_init = [0.0, 0.0, 10.0, 10.04, 0.0, 0.02]
    lat_init = [0.0, 0.005, 60.0, 60.0, 0.0, 0.01]
    lon_s1 = [0.0, 0.0, 10.0, 10.04, 0.0, 0.02]
    lat_s1 = [0.0, 0.015, 60.0, 60.0, 0.0, 0.01]
    alive6 = [ALIVE] * 6
    track = [
        (lon_init, lat_init, alive6),
        (lon_s1, lat_s1, alive6),
    ]
    store = tmp_path / "rd.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps",
            "type": "pair_separation",
            "ages_days": [2.0 / 24.0, 4.0 / 24.0],
            "separation_bins_km": [0.0, 1.0, 2.0, 5.0],
            "moments": True,
        }],
    }
    _hand_run(tmp_path, section, lon_init, lat_init, [0] * 6, [1, 1, 2, 2, 3, 3],
              track, output_path=str(store))
    res = open_statistics(str(store))
    rd = analysis.relative_dispersion(res, "ps")

    assert rd["n"].values.tolist() == [3, 0]
    assert rd["closed"].values.tolist() == [0, 0]
    assert rd["mean_d"].dims == ("pair_age",)
    np.testing.assert_allclose(float(rd["mean_d"][0]), 64.0 * 100.0 / 3.0, rtol=1e-14)
    np.testing.assert_allclose(float(rd["mean_d2"][0]), (289 + 484 + 625) * 1e4 / 3.0, rtol=1e-14)
    np.testing.assert_allclose(float(rd["mean_dx2"][0]), (484 + 484) * 1e4 / 3.0, rtol=1e-14)
    np.testing.assert_allclose(float(rd["mean_dy2"][0]), (289 + 121) * 1e4 / 3.0, rtol=1e-14)
    np.testing.assert_allclose(float(rd["mean_dxdy"][0]), 242 * 1e4 / 3.0, rtol=1e-14)
    assert rd.attrs["rounding_term"] == pytest.approx(100.0 ** 2 / 12.0, rel=0.0, abs=0.0)
    for var in ("mean_d", "mean_d2", "mean_dx2", "mean_dy2", "mean_dxdy"):
        assert np.isnan(float(rd[var][1])), var

    # Closed pairs (both causes) are excluded from means and summed into closed
    store_c = tmp_path / "rd_closed.zarr"
    track_c = [
        (lon_init, lat_init, [ALIVE, ALIVE, ALIVE, BEACHED, ALIVE, OUTSIDE]),
        (lon_s1, lat_s1, [ALIVE, ALIVE, ALIVE, BEACHED, ALIVE, OUTSIDE]),
    ]
    _hand_run(tmp_path, section, lon_init, lat_init, [0] * 6, [1, 1, 2, 2, 3, 3],
              track_c, output_path=str(store_c))
    rd_c = analysis.relative_dispersion(open_statistics(str(store_c)), "ps")
    assert int(rd_c["n"][0]) == 1
    assert int(rd_c["closed"][0]) == 2
    assert float(rd_c["mean_d"][0]) == 1700.0
    assert float(rd_c["mean_d2"][0]) == 289.0 * 1e4

    # Store without moments -> ValueError naming 'moments'
    store_nm = tmp_path / "rd_nomom.zarr"
    sec_nm = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps",
            "type": "pair_separation",
            "ages_days": [2.0 / 24.0],
            "separation_bins_km": [0.0, 1.0, 5.0],
        }],
    }
    _hand_run(tmp_path, sec_nm, lon_init, lat_init, [0] * 6, [1, 1, 2, 2, 3, 3],
              track, output_path=str(store_nm))
    with pytest.raises(ValueError, match="moments"):
        analysis.relative_dispersion(open_statistics(str(store_nm)), "ps")


# ---------------------------------------------------------------------------
# fsle and exit_times
# ---------------------------------------------------------------------------

def test_fsle_of_the_hand_scenario(tmp_path):
    store = tmp_path / "fsle_hand.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps",
            "type": "pair_separation",
            "scales_km": [1.0, 2.0, 4.0, 8.0],
            "log": True,
        }],
    }
    track = _meridian_track([0.015, 0.015, 0.045, 0.045])
    _hand_run(tmp_path, section, [0.0, 0.0], [0.0, 0.005], [0, 0], [1, 1],
              track, output_path=str(store))
    res = open_statistics(str(store))
    f = analysis.fsle(res, "ps")

    np.testing.assert_array_equal(f["scale_km"].values, [1.0, 2.0, 4.0, 8.0])
    np.testing.assert_allclose(f["ratio"].values[:3], [2.0, 2.0, 2.0], rtol=1e-14)
    assert np.isnan(float(f["ratio"][-1]))
    assert f["reached"].values.tolist() == [1, 1, 1, 0]
    assert f["completed"].values.tolist() == [1, 1, 0, 0]
    assert f["censored"].values.tolist() == [0, 0, 1, 0]
    np.testing.assert_allclose(f["mean_tau_s"].values[:2], [6120.0, 2160.0], rtol=1e-14)
    assert np.isnan(f["mean_tau_s"].values[2:]).all()
    np.testing.assert_allclose(
        f["fsle_per_s"].values[:2],
        [np.log(2.0) / 6120.0, np.log(2.0) / 2160.0],
        rtol=1e-12,
    )
    assert np.isnan(f["fsle_per_s"].values[2:]).all()


def test_fsle_estimators_on_three_pairs(tmp_path):
    # Three meridian pairs, scales_km [1, 2, 4, 8], dt 3600, log: true:
    # A: 0.005 | 0.015, 0.015, 0.045, 0.045
    # B: 0.005 | 0.015, 0.005, 0.015, 0.025
    # C: 0.005 | 0.015, 0.015, 0.015, 0.015 (reaches scale 0 only)
    store = tmp_path / "fsle_3.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "pairs",
            "type": "pair_separation",
            "scales_km": [1.0, 2.0, 4.0, 8.0],
            "log": True,
        }],
    }
    lon = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0]
    lat0 = [0.0, 0.005, 0.0, 0.005, 0.0, 0.005]
    ys_a = [0.015, 0.015, 0.045, 0.045]
    ys_b = [0.015, 0.005, 0.015, 0.025]
    ys_c = [0.015, 0.015, 0.015, 0.015]
    track = [
        (lon, [0.0, ya, 0.0, yb, 0.0, yc], [ALIVE] * 6)
        for ya, yb, yc in zip(ys_a, ys_b, ys_c)
    ]
    _hand_run(tmp_path, section, lon, lat0, [0] * 6, [1, 1, 2, 2, 3, 3],
              track, output_path=str(store))
    res = open_statistics(str(store))

    f = analysis.fsle(res, "pairs")
    assert f["reached"].values.tolist() == [3, 2, 1, 0]
    assert f["completed"].values.tolist() == [2, 1, 0, 0]
    assert f["censored"].values.tolist() == [1, 1, 1, 0]
    assert float(f["mean_tau_s"][0]) == 16560.0 / 2.0
    np.testing.assert_allclose(
        f["fsle_per_s"].values[:2],
        [np.log(2.0) / 8280.0, np.log(2.0) / 2160.0],
        rtol=1e-12,
    )
    assert np.isnan(f["fsle_per_s"].values[2:]).all()
    assert np.isnan(float(f["ratio"][-1]))

    g = analysis.fsle(res, "pairs", estimator="mean_inverse_tau")
    d005 = _sep(0.0, 0.0, 0.0, 0.005)
    d015 = _sep(0.0, 0.0, 0.0, 0.015)
    d025 = _sep(0.0, 0.0, 0.0, 0.025)
    d045 = _sep(0.0, 0.0, 0.0, 0.045)
    f0 = (1000.0 - d005) / (d015 - d005)
    f1_a = (2000.0 - d015) / (d045 - d015)
    f1_b = (2000.0 - d015) / (d025 - d015)
    t_a = (2.0 + (f1_a - f0)) * DT
    t_b = (3.0 + (f1_b - f0)) * DT
    np.testing.assert_allclose(
        float(g["fsle_per_s"][0]),
        np.log(2.0) * 0.5 * (1.0 / t_a + 1.0 / t_b),
        rtol=1e-12,
    )
    assert abs(float(g["fsle_per_s"][0]) / float(f["fsle_per_s"][0]) - 1.0) > 0.05
    assert g["reached"].values.tolist() == [3, 2, 1, 0]
    assert g["completed"].values.tolist() == [2, 1, 0, 0]
    assert g["censored"].values.tolist() == [1, 1, 1, 0]
    assert int(g["zero_tau"]) == 0
    assert np.isnan(g["fsle_per_s"].values[2:]).all()

    # Reaching the last scale still gives censored == 0 there (no next scale)
    store_last = tmp_path / "fsle_last.zarr"
    _hand_run(tmp_path, section, [0.0, 0.0], [0.0, 0.005], [0, 0], [1, 1],
              _meridian_track([0.09]), output_path=str(store_last))
    res_last = open_statistics(str(store_last))
    for est in ("mean_tau", "mean_inverse_tau"):
        fl = analysis.fsle(res_last, "pairs", estimator=est)
        assert int(fl["reached"][-1]) == 1
        assert int(fl["completed"][-1]) == 0
        assert int(fl["censored"][-1]) == 0
        assert np.isnan(float(fl["fsle_per_s"][-1]))
        assert np.isnan(float(fl["ratio"][-1]))


def test_mean_exit_time_of_zero_gives_nan_without_a_warning(tmp_path):
    store = tmp_path / "zero_mean.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps",
            "type": "pair_separation",
            "scales_km": [1.0, 1.0000001, 4.0],
            "log": True,
        }],
    }
    _hand_run(tmp_path, section, [0.0, 0.0], [0.0, 0.005], [0, 0], [1, 1],
              _meridian_track([0.015]), output_path=str(store))
    res = open_statistics(str(store))
    assert int(res.items["ps"]["completed"][0]) == 1
    assert int(res.items["ps"]["sum_tau"][0]) == 0

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f = analysis.fsle(res, "ps")
    assert float(f["mean_tau_s"][0]) == 0.0
    assert np.isnan(float(f["fsle_per_s"][0]))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g = analysis.fsle(res, "ps", estimator="mean_inverse_tau")
    assert int(g["zero_tau"]) == 0
    d005 = _sep(0.0, 0.0, 0.0, 0.005)
    d015 = _sep(0.0, 0.0, 0.0, 0.015)
    f0 = (1.0 * 1000.0 - d005) / (d015 - d005)
    f1 = (1.0000001 * 1000.0 - d005) / (d015 - d005)
    tau0 = (f1 - f0) * DT
    assert tau0 > 0.0
    np.testing.assert_allclose(
        float(g["fsle_per_s"][0]),
        np.log(1.0000001 / 1.0) / tau0,
        rtol=1e-12,
    )


def test_counts_of_the_rows_estimator_include_pairs_without_cohort(tmp_path):
    store = tmp_path / "nocoh.zarr"
    section = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "labels": {"reg": {"grid": "g", "boxes": {"box": [3.0, 7.0, 3.0, 7.0]}}},
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "reg"}},
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps",
            "type": "pair_separation",
            "by": ["cohort"],
            "scales_km": [1.0, 2.0, 4.0, 8.0],
            "log": True,
        }],
    }
    lon = [5.0, 5.0, 5.0, 5.0]
    lat0 = [4.0, 4.005, 12.0, 12.005]
    ys = [0.015, 0.015, 0.045, 0.045]
    track = [(lon, [4.0, 4.0 + y, 12.0, 12.0 + y], [ALIVE] * 4) for y in ys]
    _hand_run(tmp_path, section, lon, lat0, [0] * 4, [1, 1, 2, 2],
              track, output_path=str(store))
    res = open_statistics(str(store))
    f = analysis.fsle(res, "ps")
    g = analysis.fsle(res, "ps", estimator="mean_inverse_tau")

    assert "cohort" in f.dims
    assert "cohort" not in g.dims
    assert g["reached"].dims == ("scale",)
    np.testing.assert_array_equal(
        g["reached"].values,
        f["reached"].sum("cohort").values + res.items["ps"]["no_cohort_reached"].values,
    )
    assert g["reached"].values.tolist() == [2, 2, 2, 0]
    assert g["completed"].values.tolist() == [2, 2, 0, 0]
    assert g["censored"].values.tolist() == [0, 0, 2, 0]


def test_helper_refusals(tmp_path):
    store_mom = tmp_path / "mom_only.zarr"
    sec_mom = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "pm",
            "type": "pair_separation",
            "ages_days": [1.0 / 24.0],
            "moments": True,
        }],
    }
    _hand_run(tmp_path, sec_mom, [0.0, 0.0], [0.0, 0.005], [0, 0], [1, 1],
              _meridian_track([0.015]), output_path=str(store_mom))
    res_mom = open_statistics(str(store_mom))

    store_sc = tmp_path / "sc_nolog.zarr"
    sec_sc = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 2.0], "lat": [3.0, 7.0, 2.0]}}},
        "pairs": {"max_cluster": 2},
        "items": [
            {
                "name": "ps",
                "type": "pair_separation",
                "scales_km": [1.0, 2.0, 4.0],
                "log": False,
            },
            {
                "name": "c",
                "type": "counts",
                "grid": "g",
                "by": ["cell"],
            },
        ],
    }
    _hand_run(tmp_path, sec_sc, [0.0, 0.0], [0.0, 0.005], [0, 0], [1, 1],
              _meridian_track([0.015]), output_path=str(store_sc))
    res_sc = open_statistics(str(store_sc))

    with pytest.raises(ValueError, match=r"pm.*scales_km"):
        analysis.fsle(res_mom, "pm")

    with pytest.raises(ValueError, match=r"mean_tau.*mean_inverse_tau"):
        analysis.fsle(res_sc, "ps", estimator="median")

    with pytest.raises(ValueError, match=r"ps.*needs the rows"):
        analysis.fsle(res_sc, "ps", estimator="mean_inverse_tau")

    with pytest.raises(ValueError, match=r"ps.*needs the rows"):
        analysis.exit_times(res_sc, "ps")

    with pytest.raises(ValueError, match=r"ps.*moments"):
        analysis.relative_dispersion(res_sc, "ps")

    for fn in (analysis.relative_dispersion, analysis.fsle, analysis.exit_times):
        with pytest.raises(ValueError, match=r"missing"):
            fn(res_sc, "missing")
        with pytest.raises(ValueError, match=r"pair_separation"):
            fn(res_sc, "c")


def test_exit_times_job_column(tmp_path):
    hr = {"particles": 100, "steps": 100}
    base_items = [{
        "name": "ps",
        "type": "pair_separation",
        "scales_km": [1.0, 2.0, 4.0, 8.0],
        "log": True,
    }]
    track = _meridian_track([0.015, 0.015, 0.045, 0.045])

    # Unmerged store with statistics.job: 3
    s_j3 = tmp_path / "unmerged_j3.zarr"
    sec_j3 = {"job": 3, "headroom": hr, "pairs": {"max_cluster": 2}, "items": base_items}
    _hand_run(tmp_path, sec_j3, [0.0, 0.0], [0.0, 0.005], [0, 0], [1, 1],
              track, output_path=str(s_j3))
    et_u = analysis.exit_times(open_statistics(str(s_j3)), "ps")
    assert et_u["job"].dtype == np.int64
    assert et_u["job"].tolist() == [3, 3]
    assert et_u["scale"].tolist() == [0, 1]

    # Same store split into two legs and merged with kind="legs"
    l0 = tmp_path / "leg0.zarr"
    l1 = tmp_path / "leg1.zarr"
    ml = tmp_path / "merged_legs.zarr"
    _, _, rst0 = _hand_run(
        tmp_path, sec_j3, [0.0, 0.0], [0.0, 0.005], [0, 0], [1, 1],
        track[:2], output_path=str(l0), n_steps=2, planned_steps=4, start_step_i=0,
    )
    _hand_run(
        tmp_path, sec_j3, [0.0, 0.0], [0.0, 0.015], [0, 0], [1, 1],
        track[2:], output_path=str(l1), n_steps=2, planned_steps=4, start_step_i=2,
        restart=rst0,
    )
    concat_statistics([str(l0), str(l1)], str(ml), kind="legs")
    et_l = analysis.exit_times(open_statistics(str(ml)), "ps")
    assert et_l["job"].tolist() == [3, 3]
    np.testing.assert_array_equal(et_l["tau_s"], et_u["tau_s"])

    # Jobs-merged store: job 2 and job 5
    j2 = tmp_path / "job2.zarr"
    j5 = tmp_path / "job5.zarr"
    mj = tmp_path / "merged_jobs.zarr"
    sec_j2 = {"job": 2, "headroom": hr, "pairs": {"max_cluster": 2}, "items": base_items}
    sec_j5 = {"job": 5, "headroom": hr, "pairs": {"max_cluster": 2}, "items": base_items}
    _hand_run(tmp_path, sec_j2, [0.0, 0.0], [0.0, 0.005], [0, 0], [1, 1],
              track, output_path=str(j2), t_g0=0.0)
    _hand_run(tmp_path, sec_j5, [0.0, 0.0], [0.0, 0.005], [0, 0], [1, 1],
              track, output_path=str(j5), t_g0=2.0 * DT)
    concat_statistics([str(j2), str(j5)], str(mj), kind="jobs")
    et_j = analysis.exit_times(open_statistics(str(mj)), "ps")
    assert et_j["job"].tolist() == [2, 2, 5, 5]
    assert et_j["scale"].tolist() == [0, 1, 0, 1]
    np.testing.assert_allclose(et_j["tau_s"][:2], et_u["tau_s"], rtol=1e-14)
    np.testing.assert_allclose(et_j["tau_s"][2:], et_u["tau_s"], rtol=1e-14)


def test_compare_statistics_compares_pairs(tmp_path):
    grids = {"g": {"lonlat": {"lon": [3.0, 7.0, 2.0], "lat": [3.0, 7.0, 2.0]}}}
    cnt = {"name": "c", "type": "counts", "grid": "g", "by": ["cell"]}
    ps = {"name": "ps", "type": "pair_separation", "scales_km": [1.0, 2.0, 4.0]}
    lon = [4.5, 4.5, 5.5, 5.5]
    lat0 = [4.5, 4.505, 5.5, 5.505]
    track = [(lon, [4.5, 4.515, 5.5, 5.515], [ALIVE] * 4)]

    s_m2_a = tmp_path / "m2_a.zarr"
    s_m2_b = tmp_path / "m2_b.zarr"
    s_m4 = tmp_path / "m4.zarr"
    s_none = tmp_path / "no_pairs.zarr"

    sec_m2 = {"grids": grids, "pairs": {"max_cluster": 2}, "items": [cnt, ps]}
    sec_m4 = {"grids": grids, "pairs": {"max_cluster": 4}, "items": [cnt, ps]}
    sec_none = {"grids": grids, "items": [cnt]}

    _hand_run(tmp_path, sec_m2, lon, lat0, [0] * 4, [1, 1, 2, 2], track, output_path=str(s_m2_a))
    _hand_run(tmp_path, sec_m2, lon, lat0, [0] * 4, [1, 2, 1, 2], track, output_path=str(s_m2_b))
    _hand_run(tmp_path, sec_m4, lon, lat0, [0] * 4, [1, 1, 2, 2], track, output_path=str(s_m4))
    _hand_run(tmp_path, sec_none, lon, lat0, [0] * 4, None, track, output_path=str(s_none))

    # Different max_cluster -> refused naming statistics.pairs
    with pytest.raises(ValueError, match=r"statistics\.pairs"):
        compare_statistics([str(s_m2_a), str(s_m4)])

    # With pairs vs without pairs -> refused naming statistics.pairs
    with pytest.raises(ValueError, match=r"statistics\.pairs"):
        compare_statistics([str(s_m2_a), str(s_none)], items=["c"])
    with pytest.raises(ValueError, match=r"statistics\.pairs"):
        compare_statistics([str(s_m2_a), str(s_none)])

    # Equal pairs config with different cluster columns -> succeeds and stacks on run
    out = compare_statistics([str(s_m2_a), str(s_m2_b)], names=["run_a", "run_b"])
    assert set(out) == {"c", "ps"}
    assert out["ps"].coords["run"].values.tolist() == ["run_a", "run_b"]
    assert out["ps"]["reached"].dims == ("run", "scale")


def test_exit_times_equal_the_dense_sums(tmp_path):
    rng = np.random.default_rng(20261206)
    n_pairs = 150
    n_p = 2 * n_pairs
    n_steps = 50
    scales_km = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]

    pair_rel = rng.choice([0, 0, 5, 15, 60], size=n_pairs)
    lon0 = np.empty(n_p, dtype=np.float64)
    lat0 = np.empty(n_p, dtype=np.float64)
    rel = np.empty(n_p, dtype=np.int32)
    ids = np.repeat(np.arange(1, n_pairs + 1, dtype=np.int64), 2)
    for p in range(n_pairs):
        a, b = 2 * p, 2 * p + 1
        rel[a] = rel[b] = int(pair_rel[p])
        base_lon = 179.99 if p % 5 == 0 else float(rng.uniform(-40.0, 40.0))
        base_lat = float(rng.uniform(-50.0, 50.0))
        init_d = float(rng.choice([0.001, 0.004, 0.015, 0.16]))
        lon0[a], lat0[a] = base_lon, base_lat
        lon0[b] = ((base_lon + init_d + 180.0) % 360.0) - 180.0
        lat0[b] = base_lat + init_d * 0.5

    cur_lon, cur_lat = lon0.copy(), lat0.copy()
    cur_st = np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32)
    track = []
    for g in range(n_steps):
        st0 = np.where((cur_st == NOT_RELEASED) & (g >= rel), ALIVE, cur_st)
        step_sd = np.where(rng.random(n_p) < 0.1, 0.04, 0.008)
        nxt_lon = ((cur_lon + rng.normal(0.0, step_sd) + 180.0) % 360.0) - 180.0
        nxt_lat = np.clip(cur_lat + rng.normal(0.0, step_sd), -80.0, 80.0)
        nxt_st = st0.copy()
        for i in range(n_p):
            if st0[i] == ALIVE:
                u = rng.random()
                if u < 0.008:
                    nxt_st[i] = BEACHED
                elif u < 0.014:
                    nxt_st[i] = OUTSIDE
            elif st0[i] == BEACHED and rng.random() < 0.25:
                nxt_st[i] = ALIVE
        track.append((nxt_lon, nxt_lat, nxt_st))
        cur_lon, cur_lat, cur_st = nxt_lon, nxt_lat, nxt_st

    store = tmp_path / "rand_et.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps",
            "type": "pair_separation",
            "scales_km": scales_km,
            "log": True,
        }],
    }
    _hand_run(tmp_path, section, lon0, lat0, rel, ids, track, output_path=str(store))
    res = open_statistics(str(store))
    ds = res.items["ps"]
    et = analysis.exit_times(res, "ps")

    assert int(et["tau_s"].size) > 50
    for k in range(len(scales_km)):
        m = et["scale"] == k
        assert int(np.count_nonzero(m)) == int(ds["completed"][k])
        assert int(np.rint(et["tau_s"][m]).sum()) == int(ds["sum_tau"][k])


def test_mean_inverse_tau_and_zero_exit_times(tmp_path):
    # Three pairs completing interval 0->1; edit pair 0's row part so its two passages
    # share the exact same (g, frac) -> tau == 0.0, while pairs 1 and 2 have positive taus.
    store = tmp_path / "zero_et.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps",
            "type": "pair_separation",
            "scales_km": [1.0, 2.0, 4.0],
            "log": True,
        }],
    }
    lon = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0]
    lat0 = [0.0, 0.005, 0.0, 0.005, 0.0, 0.005]
    track = [
        (lon, [0.0, 0.025, 0.0, 0.015, 0.0, 0.015], [ALIVE] * 6),  # step 0
        (lon, [0.0, 0.025, 0.0, 0.025, 0.0, 0.015], [ALIVE] * 6),  # step 1
        (lon, [0.0, 0.025, 0.0, 0.025, 0.0, 0.025], [ALIVE] * 6),  # step 2
    ]
    _hand_run(tmp_path, section, lon, lat0, [0] * 6, [1, 1, 2, 2, 3, 3],
              track, output_path=str(store))

    # Set pair 0's scale-1 passage frac equal to its scale-0 passage frac (same g=0 -> tau == 0.0)
    part_name = open_statistics(str(store)).record["rows"]["ps"][0][0]
    part_dir = store / "rows" / "ps" / part_name
    grp = zarr.open_group(str(part_dir), mode="r+")
    p_arr = grp["particle"][:]
    sc_arr = grp["scale"][:]
    fr_arr = grp["frac"][:].copy()
    i0 = int(np.flatnonzero((p_arr == 0) & (sc_arr == 0))[0])
    i1 = int(np.flatnonzero((p_arr == 0) & (sc_arr == 1))[0])
    fr_arr[i1] = fr_arr[i0]
    grp["frac"][:] = fr_arr

    res = open_statistics(str(store))
    et = analysis.exit_times(res, "ps")
    taus = et["tau_s"]
    assert taus.size == 3
    assert taus[0] == 0.0
    assert taus[1] > 0.0 and taus[2] > 0.0

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g = analysis.fsle(res, "ps", estimator="mean_inverse_tau")
    assert int(g["zero_tau"]) == 1
    assert g["completed"].values.tolist() == [3, 0, 0]
    assert g["reached"].values.tolist() == [3, 3, 0]
    assert g["censored"].values.tolist() == [0, 3, 0]
    np.testing.assert_allclose(
        float(g["fsle_per_s"][0]),
        np.log(2.0) * 0.5 * (1.0 / taus[1] + 1.0 / taus[2]),
        rtol=1e-12,
    )

    # All intervals at scale 0 have tau == 0 -> fsle_per_s[0] is NaN without warning
    for pid in (2, 4):
        j0 = int(np.flatnonzero((p_arr == pid) & (sc_arr == 0))[0])
        j1 = int(np.flatnonzero((p_arr == pid) & (sc_arr == 1))[0])
        fr_arr[j1] = fr_arr[j0]
    g_arr = grp["g"][:].copy()
    g_arr[:] = 0
    grp["g"][:] = g_arr
    grp["frac"][:] = fr_arr
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g_all0 = analysis.fsle(open_statistics(str(store)), "ps", estimator="mean_inverse_tau")
    assert int(g_all0["zero_tau"]) == 3
    assert np.isnan(float(g_all0["fsle_per_s"][0]))


def test_fsle_on_a_jobs_merged_store(tmp_path):
    # Two jobs whose pairs share (particle, partner) == (0, 1) and (2, 3):
    # Job 0: pair (0, 1) reaches scale 0 only (censored at 0);
    #        pair (2, 3) reaches scale 0 only (censored at 0).
    # Job 1: pair (0, 1) reaches scale 0 at step 0 and scale 1 at step 2;
    #        pair (2, 3) starts above scale 0 (lat 0.015) and reaches scale 1 at step 1 (tau_valid=0).
    # Neither pair may join an interval across jobs.
    hr = {"particles": 100, "steps": 100}
    item = {
        "name": "ps",
        "type": "pair_separation",
        "scales_km": [1.0, 2.0, 4.0],
        "log": True,
    }
    lon = [0.0, 0.0, 1.0, 1.0]

    j0 = tmp_path / "j0.zarr"
    sec0 = {"job": 0, "headroom": hr, "pairs": {"max_cluster": 2}, "items": [item]}
    track0 = [
        (lon, [0.0, 0.015, 0.0, 0.015], [ALIVE] * 4),
        (lon, [0.0, 0.015, 0.0, 0.015], [ALIVE] * 4),
        (lon, [0.0, 0.015, 0.0, 0.015], [ALIVE] * 4),
    ]
    _hand_run(tmp_path, sec0, lon, [0.0, 0.005, 0.0, 0.005], [0] * 4, [1, 1, 2, 2],
              track0, output_path=str(j0), t_g0=0.0)

    j1 = tmp_path / "j1.zarr"
    sec1 = {"job": 1, "headroom": hr, "pairs": {"max_cluster": 2}, "items": [item]}
    track1 = [
        (lon, [0.0, 0.015, 0.0, 0.015], [ALIVE] * 4),
        (lon, [0.0, 0.015, 0.0, 0.025], [ALIVE] * 4),
        (lon, [0.0, 0.025, 0.0, 0.025], [ALIVE] * 4),
    ]
    _hand_run(tmp_path, sec1, lon, [0.0, 0.005, 0.0, 0.015], [0] * 4, [1, 1, 2, 2],
              track1, output_path=str(j1), t_g0=10.0 * DT)

    mj = tmp_path / "merged_jobs.zarr"
    concat_statistics([str(j0), str(j1)], str(mj), kind="jobs")
    res = open_statistics(str(mj))

    et = analysis.exit_times(res, "ps")
    assert et["job"].tolist() == [1]
    assert et["particle"].tolist() == [0]
    assert et["partner"].tolist() == [1]
    assert et["scale"].tolist() == [0]

    d005 = _sep(0.0, 0.0, 0.0, 0.005)
    d015 = _sep(0.0, 0.0, 0.0, 0.015)
    d025 = _sep(0.0, 0.0, 0.0, 0.025)
    f0 = (1000.0 - d005) / (d015 - d005)
    f1 = (2000.0 - d015) / (d025 - d015)
    exp_tau = (2.0 + (f1 - f0)) * DT
    np.testing.assert_allclose(float(et["tau_s"][0]), exp_tau, rtol=1e-14)

    f = analysis.fsle(res, "ps")
    g = analysis.fsle(res, "ps", estimator="mean_inverse_tau")
    assert f["reached"].values.tolist() == [3, 2, 0]
    assert f["completed"].values.tolist() == [1, 0, 0]
    assert f["censored"].values.tolist() == [2, 2, 0]
    assert g["reached"].values.tolist() == [3, 2, 0]
    assert g["completed"].values.tolist() == [1, 0, 0]
    assert g["censored"].values.tolist() == [2, 2, 0]
    np.testing.assert_allclose(float(g["fsle_per_s"][0]), np.log(2.0) / exp_tau, rtol=1e-12)


def test_fsle_of_an_exponential_separation(tmp_path):
    # Meridian pair with d(n) = 700 m * exp(s * n), scales 1 km * 2**j for j = 0 .. 6, dt = 3600.
    # Every interval has exact Lyapunov exponent lambda = s / dt.
    scales_km = [float(2 ** j) for j in range(7)]

    def _run_exp(s: float, tag: str):
        n_steps = int(math.ceil(math.log(80000.0 / 700.0) / s)) + 2
        lat_init = 700.0 / _M_PER_DEG
        ys = [700.0 * math.exp(s * (n + 1)) / _M_PER_DEG for n in range(n_steps)]
        store = tmp_path / f"exp_{tag}.zarr"
        section = {
            "pairs": {"max_cluster": 2},
            "items": [{
                "name": "ps",
                "type": "pair_separation",
                "scales_km": scales_km,
                "log": True,
            }],
        }
        _hand_run(tmp_path, section, [0.0, 0.0], [0.0, lat_init], [0, 0], [1, 1],
                  _meridian_track(ys), output_path=str(store))
        res = open_statistics(str(store))
        f = analysis.fsle(res, "ps")
        g = analysis.fsle(res, "ps", estimator="mean_inverse_tau")
        lam_true = s / DT
        err_f = np.abs(f["fsle_per_s"].values[:6] / lam_true - 1.0)
        err_g = np.abs(g["fsle_per_s"].values[:6] / lam_true - 1.0)
        return f, g, err_f, err_g

    f_fine, g_fine, err_f_fine, err_g_fine = _run_exp(0.05, "fine")
    f_coarse, g_coarse, err_f_coarse, err_g_coarse = _run_exp(0.2, "coarse")

    assert f_fine["completed"].values[:6].tolist() == [1] * 6
    assert g_fine["completed"].values[:6].tolist() == [1] * 6
    assert np.all(err_f_fine < 1e-3), f"max fine rel err (mean_tau): {err_f_fine.max()}"
    assert np.all(err_g_fine < 1e-3), f"max fine rel err (mean_inv): {err_g_fine.max()}"
    assert np.all(err_f_coarse < 1e-2), f"max coarse rel err (mean_tau): {err_f_coarse.max()}"
    assert np.all(err_g_coarse < 1e-2), f"max coarse rel err (mean_inv): {err_g_coarse.max()}"
    # Ordering: a finer step gives a strictly smaller error than a coarser step
    assert float(err_f_fine.max()) < float(err_f_coarse.min())
    assert float(err_g_fine.max()) < float(err_g_coarse.min())


def test_relative_dispersion_and_fsle_with_custom_separation_quantum(tmp_path):
    q_sep = 25.0
    ages_steps = [2, 4]
    scales_km = [0.5, 1.0, 2.0, 4.0, 10.0]
    scales_m = [s * 1000.0 for s in scales_km]

    # Three pairs: pair 0 meridional, pair 1 diagonal (non-zero dx, dy, dx*dy),
    # pair 2 starts above 0.5 km and closes by beaching at step 2.
    lon0 = [4.2, 4.2, 4.3, 4.303, 4.4, 4.4]
    lat0 = [5.0, 5.004, 5.0, 5.002, 5.0, 5.006]
    track = [
        (
            [4.2, 4.2, 4.3, 4.307, 4.4, 4.4],
            [5.0, 5.007, 5.0, 5.005, 5.0, 5.008],
            [ALIVE, ALIVE, ALIVE, ALIVE, ALIVE, ALIVE],
        ),
        (
            [4.2, 4.2, 4.3, 4.313, 4.4, 4.4],
            [5.0, 5.012, 5.0, 5.009, 5.0, 5.014],
            [ALIVE, ALIVE, ALIVE, ALIVE, ALIVE, ALIVE],
        ),
        (
            [4.2, 4.2, 4.3, 4.324, 4.4, 4.4],
            [5.0, 5.020, 5.0, 5.016, 5.0, 5.014],
            [ALIVE, ALIVE, ALIVE, ALIVE, ALIVE, BEACHED],
        ),
        (
            [4.2, 4.2, 4.3, 4.336, 4.4, 4.4],
            [5.0, 5.026, 5.0, 5.024, 5.0, 5.014],
            [ALIVE, ALIVE, ALIVE, ALIVE, ALIVE, BEACHED],
        ),
    ]

    store = tmp_path / "custom_q25.zarr"
    section = {
        "quantities": {"separation": {"quantum": q_sep}},
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps",
            "type": "pair_separation",
            "ages_days": [s / 24.0 for s in ages_steps],
            "moments": True,
            "scales_km": scales_km,
        }],
    }
    _hand_run(
        tmp_path, section, lon0, lat0, [0] * 6, [1, 1, 2, 2, 3, 3],
        track, output_path=str(store),
    )

    # Independent computation directly from the trajectory coordinates
    indep_n = np.zeros(len(ages_steps), dtype=np.int64)
    indep_closed = np.zeros(len(ages_steps), dtype=np.int64)
    indep_sd = np.zeros(len(ages_steps), dtype=np.int64)
    indep_sd2 = np.zeros(len(ages_steps), dtype=np.int64)
    indep_sdx2 = np.zeros(len(ages_steps), dtype=np.int64)
    indep_sdy2 = np.zeros(len(ages_steps), dtype=np.int64)
    indep_sdxdy = np.zeros(len(ages_steps), dtype=np.int64)
    indep_sd_q100 = np.zeros(len(ages_steps), dtype=np.int64)

    indep_reached = np.zeros(len(scales_m), dtype=np.int64)
    indep_completed = np.zeros(len(scales_m), dtype=np.int64)
    indep_sum_tau = np.zeros(len(scales_m), dtype=np.int64)

    for a, b in ((0, 1), (2, 3), (4, 5)):
        closed = False
        k = 0
        last_g = -1
        last_frac = 0.0
        d_rel = _sep(lon0[a], lat0[a], lon0[b], lat0[b])
        while k < len(scales_m) and scales_m[k] <= d_rel:
            k += 1
        prev_lon, prev_lat, prev_st = lon0, lat0, [ALIVE] * 6
        for g, (cur_lon, cur_lat, cur_st) in enumerate(track):
            if not closed:
                if (
                    prev_st[a] == ALIVE
                    and prev_st[b] == ALIVE
                    and cur_st[a] == ALIVE
                    and cur_st[b] == ALIVE
                ):
                    d0 = _sep(prev_lon[a], prev_lat[a], prev_lon[b], prev_lat[b])
                    d1 = _sep(cur_lon[a], cur_lat[a], cur_lon[b], cur_lat[b])
                    while k < len(scales_m) and d1 >= scales_m[k]:
                        s_val = scales_m[k]
                        frac = 0.0 if d0 >= s_val else (s_val - d0) / (d1 - d0)
                        indep_reached[k] += 1
                        if last_g >= 0:
                            tau_s = (float(g - last_g) + (frac - last_frac)) * DT
                            indep_completed[k - 1] += 1
                            indep_sum_tau[k - 1] += int(np.rint(tau_s))
                        last_g, last_frac = g, frac
                        k += 1
                else:
                    closed = True
            age = g + 1
            if age in ages_steps:
                j = ages_steps.index(age)
                if closed:
                    indep_closed[j] += 1
                else:
                    d1 = _sep(cur_lon[a], cur_lat[a], cur_lon[b], cur_lat[b])
                    dx, dy = _comp(cur_lon[a], cur_lat[a], cur_lon[b], cur_lat[b])
                    id_ = int(np.rint(d1 / q_sep))
                    idx_ = int(np.rint(dx / q_sep))
                    idy_ = int(np.rint(dy / q_sep))
                    indep_n[j] += 1
                    indep_sd[j] += id_
                    indep_sd2[j] += id_ * id_
                    indep_sdx2[j] += idx_ * idx_
                    indep_sdy2[j] += idy_ * idy_
                    indep_sdxdy[j] += idx_ * idy_
                    indep_sd_q100[j] += int(np.rint(d1 / 100.0))
            prev_lon, prev_lat, prev_st = cur_lon, cur_lat, cur_st

    assert indep_closed.tolist() == [0, 1]
    assert indep_completed[:3].tolist() == [2, 2, 1]
    assert indep_reached[-1] == 0

    res = open_statistics(str(store))
    rd = analysis.relative_dispersion(res, "ps")
    f = analysis.fsle(res, "ps", estimator="mean_tau")

    assert rd.attrs["rounding_term"] == pytest.approx(q_sep ** 2 / 12.0, rel=0.0, abs=0.0)
    np.testing.assert_array_equal(rd["n"].values, indep_n)
    np.testing.assert_array_equal(rd["closed"].values, indep_closed)
    for var, num, factor in (
        ("mean_d", indep_sd, q_sep),
        ("mean_d2", indep_sd2, q_sep ** 2),
        ("mean_dx2", indep_sdx2, q_sep ** 2),
        ("mean_dy2", indep_sdy2, q_sep ** 2),
        ("mean_dxdy", indep_sdxdy, q_sep ** 2),
    ):
        expected = (num / indep_n) * factor
        np.testing.assert_allclose(rd[var].values, expected, rtol=1e-14)
    # Confirm the 25 m quantum produces a measurably distinct mean_d from default 100 m
    assert not np.allclose(rd["mean_d"].values, (indep_sd_q100 / indep_n) * 100.0)

    exp_cens = indep_reached - indep_completed
    exp_cens[-1] = 0
    np.testing.assert_array_equal(f["reached"].values, indep_reached)
    np.testing.assert_array_equal(f["completed"].values, indep_completed)
    np.testing.assert_array_equal(f["censored"].values, exp_cens)
    for k in range(len(scales_km) - 1):
        r_k = scales_km[k + 1] / scales_km[k]
        np.testing.assert_allclose(float(f["ratio"][k]), r_k, rtol=1e-14)
        if indep_completed[k] > 0:
            exp_mt = indep_sum_tau[k] / indep_completed[k]
            np.testing.assert_allclose(float(f["mean_tau_s"][k]), exp_mt, rtol=1e-14)
            np.testing.assert_allclose(
                float(f["fsle_per_s"][k]), math.log(r_k) / exp_mt, rtol=1e-14
            )
        else:
            assert np.isnan(float(f["mean_tau_s"][k]))
            assert np.isnan(float(f["fsle_per_s"][k]))
    assert np.isnan(float(f["ratio"][-1]))
    assert np.isnan(float(f["mean_tau_s"][-1]))
    assert np.isnan(float(f["fsle_per_s"][-1]))


def test_by_cohort_and_group_transpose_symmetry(tmp_path):
    # 6 pairs across 2 release-label cohorts (south, north) and 3 groups (10, 20, 30);
    # (north, 10) is empty so NaN alignment is checked alongside asymmetric counts/values.
    n_p = 12
    ids = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]
    grp = [10, 10, 10, 10, 20, 20, 20, 20, 30, 30, 30, 30]

    # Base latitudes: south=4.0 (pairs 0, 1, 2, 5), north=6.0 (pairs 3, 4)
    base_lon = [4.0, 4.3, 4.6, 5.0, 5.4, 5.8]
    base_lat = [4.0, 4.0, 4.0, 6.0, 6.0, 4.0]
    init_dlon = [0.000, 0.002, 0.000, 0.003, 0.001, 0.000]
    init_dlat = [0.004, 0.003, 0.004, 0.003, 0.004, 0.004]

    lon0 = [v for x, dx in zip(base_lon, init_dlon) for v in (x, x + dx)]
    lat0 = [v for y, dy in zip(base_lat, init_dlat) for v in (y, y + dy)]

    # Per-step separation offsets (dlon, dlat) for each of the 6 pairs
    step_offsets = [
        [(0.000, 0.012), (0.005, 0.010), (0.000, 0.011), (0.010, 0.008), (0.004, 0.010), (0.000, 0.011)],
        [(0.000, 0.022), (0.012, 0.015), (0.000, 0.016), (0.018, 0.014), (0.009, 0.017), (0.000, 0.013)],
        [(0.000, 0.040), (0.018, 0.020), (0.000, 0.016), (0.032, 0.024), (0.014, 0.022), (0.000, 0.014)],
        [(0.000, 0.044), (0.022, 0.024), (0.000, 0.016), (0.040, 0.030), (0.016, 0.025), (0.000, 0.015)],
    ]
    track = []
    for step_i, offsets in enumerate(step_offsets):
        cur_lon = [v for x, (dx, _) in zip(base_lon, offsets) for v in (x, x + dx)]
        cur_lat = [v for y, (_, dy) in zip(base_lat, offsets) for v in (y, y + dy)]
        st = [ALIVE] * n_p
        if step_i >= 2:
            # Close pair 2 (south, group 20) by beaching
            st[5] = BEACHED
        track.append((cur_lon, cur_lat, st))

    common = {
        "type": "pair_separation",
        "ages_days": [2.0 / 24.0, 4.0 / 24.0],
        "moments": True,
        "scales_km": [1.0, 2.0, 4.0, 8.0],
    }
    base_sec = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "labels": {"reg": {"grid": "g", "boxes": {
            "south": [3.0, 7.0, 3.0, 5.0],
            "north": [3.0, 7.0, 5.0, 7.0],
        }}},
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "reg"}},
        "pairs": {"max_cluster": 2},
    }

    store_plain = tmp_path / "by_plain.zarr"
    _hand_run(
        tmp_path,
        {**base_sec, "items": [{"name": "ps_plain", **common}]},
        lon0, lat0, [0] * n_p, ids, track, output_path=str(store_plain),
    )
    res_plain = open_statistics(str(store_plain))
    gfile = tmp_path / "groups.nc"
    analysis.write_groups(gfile, res_plain, grp)

    store = tmp_path / "by_order.zarr"
    section = {
        **base_sec,
        "groups": {"file": str(gfile), "var": "group"},
        "items": [
            {"name": "ps_cg", "by": ["cohort", "group"], **common},
            {"name": "ps_gc", "by": ["group", "cohort"], **common},
        ],
    }
    _hand_run(tmp_path, section, lon0, lat0, [0] * n_p, ids, track, output_path=str(store))
    res = open_statistics(str(store))

    rd_plain = analysis.relative_dispersion(res_plain, "ps_plain")
    rd_cg = analysis.relative_dispersion(res, "ps_cg")
    rd_gc = analysis.relative_dispersion(res, "ps_gc")

    assert rd_cg.coords["group"].values.tolist() == [10, 20, 30]
    assert rd_gc.coords["group"].values.tolist() == [10, 20, 30]
    assert int(rd_cg["n"].sel(group=10).isel(cohort=1).sum()) == 0
    assert np.isnan(rd_cg["mean_d2"].sel(group=10).isel(cohort=1).values).all()
    assert int(rd_cg["closed"].sum()) == 1

    for var in ("n", "closed", "mean_d", "mean_d2", "mean_dx2", "mean_dy2", "mean_dxdy"):
        assert rd_cg[var].dims == ("pair_age", "cohort", "group")
        assert rd_gc[var].dims == ("pair_age", "group", "cohort")
        assert rd_cg[var].shape == (2, 2, 3)
        assert rd_gc[var].shape == (2, 3, 2)
        np.testing.assert_allclose(
            rd_cg[var].values,
            rd_gc[var].transpose("pair_age", "cohort", "group").values,
            rtol=1e-14,
            equal_nan=True,
        )
    np.testing.assert_array_equal(rd_cg["n"].sum(("cohort", "group")).values, rd_plain["n"].values)
    np.testing.assert_array_equal(
        rd_cg["closed"].sum(("cohort", "group")).values, rd_plain["closed"].values
    )

    f_plain = analysis.fsle(res_plain, "ps_plain", estimator="mean_tau")
    f_cg = analysis.fsle(res, "ps_cg", estimator="mean_tau")
    f_gc = analysis.fsle(res, "ps_gc", estimator="mean_tau")

    assert f_cg["ratio"].dims == ("scale",)
    assert f_gc["ratio"].dims == ("scale",)
    assert int(f_cg["completed"].sum()) > 0
    assert np.isnan(f_cg["fsle_per_s"].sel(group=10).isel(cohort=1).values).all()

    for var in ("reached", "completed", "censored", "mean_tau_s", "fsle_per_s"):
        assert f_cg[var].dims == ("scale", "cohort", "group")
        assert f_gc[var].dims == ("scale", "group", "cohort")
        assert f_cg[var].shape == (4, 2, 3)
        assert f_gc[var].shape == (4, 3, 2)
        np.testing.assert_allclose(
            f_cg[var].values,
            f_gc[var].transpose("scale", "cohort", "group").values,
            rtol=1e-14,
            equal_nan=True,
        )
    for var in ("reached", "completed", "censored"):
        np.testing.assert_array_equal(
            f_cg[var].sum(("cohort", "group")).values, f_plain[var].values
        )


def test_zero_passage_rows_log_true_returns_empty_and_nan_without_warning(tmp_path):
    cases = [
        # No pairs at all (every cluster id is 0)
        ("no_pairs", [0, 0], [1.0, 2.0, 4.0]),
        # One active pair that never reaches the smallest scale
        ("unreached", [1, 1], [100.0, 200.0, 400.0]),
    ]
    track = _meridian_track([0.008, 0.010, 0.012])

    for tag, cids, scales_km in cases:
        store = tmp_path / f"empty_rows_{tag}.zarr"
        section = {
            "pairs": {"max_cluster": 2},
            "items": [{
                "name": "ps",
                "type": "pair_separation",
                "scales_km": scales_km,
                "log": True,
            }],
        }
        _hand_run(
            tmp_path, section, [0.0, 0.0], [0.0, 0.005], [0, 0], cids,
            track, output_path=str(store),
        )
        res = open_statistics(str(store))
        assert sum(int(blk["particle"].size) for blk in res.rows("ps")) == 0

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            et = analysis.exit_times(res, "ps")
            g = analysis.fsle(res, "ps", estimator="mean_inverse_tau")

        assert set(et) == {"job", "particle", "partner", "scale", "tau_s"}
        assert et["job"].dtype == np.int64 and et["job"].size == 0
        assert et["particle"].dtype == np.int64 and et["particle"].size == 0
        assert et["partner"].dtype == np.int64 and et["partner"].size == 0
        assert et["scale"].dtype == np.int16 and et["scale"].size == 0
        assert et["tau_s"].dtype == np.float64 and et["tau_s"].size == 0

        assert g["fsle_per_s"].dims == ("scale",)
        assert g["reached"].values.tolist() == [0, 0, 0]
        assert g["completed"].values.tolist() == [0, 0, 0]
        assert g["censored"].values.tolist() == [0, 0, 0]
        assert int(g["zero_tau"]) == 0
        assert np.isnan(g["fsle_per_s"].values).all()
        np.testing.assert_allclose(g["ratio"].values[:2], [2.0, 2.0], rtol=1e-14)
        assert np.isnan(float(g["ratio"][-1]))
