"""The ``field_excursions`` item: intervals on one side of a level by duration,
largest offset passed, begin kind and end cause.

The exact oracle is ``analysis.excursions`` on the ``values`` and ``status``
streams of a ``field_events`` item over the same particles, levels and
offsets, run in the same set.  Synthetic fields, labels and tracks in
``tmp_path`` only; no external data.  Every test runs both code paths of the
item (the compiled kernels and the NumPy / Python path) through the fixture
``path``.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Optional, Sequence

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import NumericsConfig, TimeConfig
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics import collection, excursions
from kelp.statistics.config import parse_statistics
from kelp.statistics.excursions import FieldExcursions
from kelp.statistics.read import open_statistics
from tests import _stats_synth as synth
from tests._stats_oracle import excursion_rows_with_positions

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
EXPIRED = int(ParticleStatus.EXPIRED)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)

#: Six hours: every duration edge below is a whole number of steps.
DT = 21600.0
#: Cell edges of the field and label grids (cell centres at multiples of 0.25).
EDGES = (2.875, 7.125, 0.25)
OFFSETS = [0.1, 0.2, 0.4]


@pytest.fixture(params=["compiled", "python"])
def path(request, monkeypatch):
    """Both code paths of the item: the compiled kernels at every particle
    count, or the NumPy / Python path at every particle count."""
    if request.param == "compiled" and not excursions.HAS_NUMBA:
        pytest.skip("no numba")
    monkeypatch.setattr(excursions, "FAST_MIN_PARTICLES",
                        0 if request.param == "compiled" else 10 ** 12)
    return request.param


# ---------------------------------------------------------------------------
# Inputs and the driver
# ---------------------------------------------------------------------------

def _centres():
    e = np.arange(EDGES[0], EDGES[1] + 0.5 * EDGES[2], EDGES[2])
    return 0.5 * (e[:-1] + e[1:])


def _write_field(path: Path, *, n_entries: int = 1, nan_east_of: Optional[float] = None,
                 entry_step: float = 0.2) -> Path:
    """A static field equal to the latitude (entry ``k``: ``lat + entry_step * k``),
    NaN in the cells whose centre lies east of ``nan_east_of``."""
    c = _centres()
    xx, yy = np.meshgrid(c, c)
    base = yy.copy()
    if nan_east_of is not None:
        base = np.where(xx > nan_east_of, np.nan, base)
    if n_entries == 1:
        ds = xr.Dataset({"f": (("lat", "lon"), base)}, coords={"lon": c, "lat": c})
    else:
        arr = np.stack([base + entry_step * k for k in range(n_entries)])
        ds = xr.Dataset({"f": (("field", "lat", "lon"), arr)},
                        coords={"field": np.arange(n_entries), "lon": c, "lat": c})
    ds.to_netcdf(path)
    return path


def _write_labels(path: Path, *, n_layers: int = 1, layers_differ: bool = False) -> Path:
    """Label 0 in the cells whose centre lies west of 5.0, else 1; with
    ``layers_differ`` every odd layer carries the opposite labels."""
    c = _centres()
    xx, _ = np.meshgrid(c, c)
    data = np.repeat(np.where(xx < 5.0, 0, 1).astype(np.int32)[None], n_layers, axis=0)
    if layers_differ:
        data[1::2] = 1 - data[1::2]
    xr.Dataset({"label": (("layer", "lat", "lon"), data)},
               coords={"lon": c, "lat": c}).to_netcdf(path)
    return path


def _label_of(lon: float, layer: int = 0, layers_differ: bool = False) -> int:
    """The label of :func:`_write_labels` at a longitude inside the grid."""
    cell = int(np.floor((lon - EDGES[0]) / EDGES[2]))
    lab = 0 if _centres()[cell] < 5.0 else 1
    return 1 - lab if layers_differ and layer % 2 else lab


def _section(tmp_path: Path, items, *, n_entries: int = 1, nan_east_of=None,
             label_layers: int = 1, layers_differ: bool = False, **top) -> dict:
    fpath = _write_field(tmp_path / "lat.nc", n_entries=n_entries, nan_east_of=nan_east_of)
    sec = {
        "grids": {"g": {"lonlat": {"lon": list(EDGES), "lat": list(EDGES)}}},
        "fields": {"lat": {"grid": "g", "file": str(fpath), "var": "f"}},
        "labels": {"zones": {"grid": "g", "file": str(_write_labels(
            tmp_path / "zones.nc", n_layers=label_layers, layers_differ=layers_differ)),
            "var": "label"}},
        "items": list(items),
    }
    sec.update(top)
    return sec


def _fx(**kw) -> dict:
    item = {"name": "fx", "type": "field_excursions", "field": "lat", "levels": [5.0],
            "offsets": OFFSETS, "duration_edges_days": [0.0, 0.25, 0.5, 1.0]}
    item.update(kw)
    return item


def _fe(levels: Sequence[float]) -> dict:
    """The oracle's item: the full streams of the same levels and offsets."""
    return {"name": "fe", "type": "field_events", "field": "lat", "levels": list(levels),
            "stream": {"offsets": OFFSETS}}


def _run(tmp_path: Path, section: dict, lons, lats, statuses, *, zs=None, release=None,
         direction: int = 1, three_d: bool = False, max_age_steps: Optional[int] = None,
         store: str = "run_stats.zarr", particle_weights=None):
    """Drive a set along explicit states (``n_steps + 1`` rows of ``P``):
    row ``t`` is the state after step ``t - 1`` (row 0 the initial state);
    ``NOT_RELEASED`` turns ``ALIVE`` before the step ``g >= release``."""
    lons, lats, statuses = (np.atleast_2d(np.asarray(a, dtype=float)) for a in
                            (lons, lats, statuses))
    n_steps, n_p = lats.shape[0] - 1, lats.shape[1]
    zs = np.zeros_like(lats) if zs is None else np.atleast_2d(np.asarray(zs, dtype=float))
    rel = np.zeros(n_p, dtype=np.int32) if release is None else np.asarray(release, np.int32)
    case = synth.case_2d(n_time=4)
    if three_d:
        case = dataclasses.replace(case, mode=dataclasses.replace(
            case.mode, Fdrift2D=False, Fdrift3D=True))
    num = NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)
    kw: Dict[str, object] = {}
    begin_kw: Dict[str, object] = {}
    if max_age_steps is not None:
        kw["time"] = TimeConfig(max_age_days=max_age_steps * DT / 86400.0)
        begin_kw["max_age_steps"] = int(max_age_steps)
    if particle_weights is not None:
        kw["particle_weights"] = np.asarray(particle_weights, dtype=np.float64)
    sec = dict(section, output_path=str(tmp_path / store))
    stats = synth.stats_for(sec, case, tmp_path, n_particles=n_p, planned_steps=n_steps,
                            numerics=num, **kw)
    states = []
    for t in range(n_steps + 1):
        st = make_state(lons[t].copy(), lats[t].copy(), zs[t].copy())
        states.append(st.replace(status=statuses[t].astype(st.status.dtype),
                                 release_step=rel, failure_reason=None))
    stats.begin(mesh=case.mesh, state=states[0], mode=case.mode, numerics=num, t_g0=0.0,
                on_axis=True, epoch=None, dt=DT, direction=direction, start_step_i=0,
                n_steps=n_steps, particle_offset=0, realization_id=0, **begin_kw)
    for g in range(n_steps):
        prev = states[g]
        act = (prev.status == NOT_RELEASED) & (g >= rel)
        if act.any():
            prev = prev.replace(status=np.where(act, ALIVE, prev.status).astype(
                prev.status.dtype))
        stats.update(prev, states[g + 1], g)
    stats.commit(n_steps - 1)
    return tmp_path / store, stats


def _random_tracks(seed: int, n_p: int, n_steps: int, *, max_age_steps=None, lat0=(4.4, 5.6)):
    """Random walks with releases, strandings, resuspensions, departures from
    the domain and (with ``max_age_steps``) expiry."""
    rng = np.random.default_rng(seed)
    rel = rng.integers(0, 4, n_p).astype(np.int32)
    lon = np.empty((n_steps + 1, n_p))
    lat = np.empty((n_steps + 1, n_p))
    z = np.empty((n_steps + 1, n_p))
    st = np.empty((n_steps + 1, n_p), dtype=np.int64)
    for p in range(n_p):
        lo, la, zz = rng.uniform(3.6, 6.4), rng.uniform(*lat0), rng.uniform(5.0, 400.0)
        status = NOT_RELEASED
        for t in range(n_steps + 1):
            g = t - 1                       # the step this row ends
            if t > 0 and g >= rel[p]:
                if status == NOT_RELEASED:
                    status = ALIVE
                if status in (OUTSIDE, EXPIRED):
                    pass
                elif max_age_steps is not None and g == rel[p] + max_age_steps:
                    status = EXPIRED
                elif status == BEACHED:
                    if rng.random() < 0.3:
                        status = ALIVE
                        lo = float(np.clip(lo + rng.normal(0, 0.05), 3.2, 6.8))
                else:
                    if rng.random() < 0.9:
                        lo = float(np.clip(lo + rng.normal(0, 0.15), 3.2, 6.8))
                        la = float(np.clip(la + rng.normal(0, 0.12), 3.2, 6.8))
                        zz = float(np.clip(zz + rng.normal(0, 60.0), 1.0, 900.0))
                    u = rng.random()
                    status = BEACHED if u < 0.06 else OUTSIDE if u < 0.08 else ALIVE
            lon[t, p], lat[t, p], z[t, p], st[t, p] = lo, la, zz, status
    return lon, lat, z, st, rel


def _expected(res, *, levels, n_entries, by, edges_days, ends, depth_edges=None,
              label_per_entry=False, layers_differ=False, weights_q=None):
    """The in-run arrays from ``analysis.excursions`` of the item ``fe``:
    ``(intervals, intervals_outside)`` with the dims ``by + (begin, end,
    duration, offset)``; entry ``e`` reads label layer ``e`` with
    ``label_per_entry``, else layer 0; with ``weights_q`` (integer quanta per
    particle) the weight sums in quanta instead of the counts."""
    edges_s = np.asarray(edges_days, dtype=np.float64) * 86400.0
    sizes = {"field": n_entries, "level": len(levels), "side": 2, "release_side": 2,
             "label": 2, "depth": None if depth_edges is None else len(depth_edges) - 1}
    shape = tuple(sizes[k] for k in by) + (2, len(ends), len(edges_days) - 1,
                                           len(OFFSETS) + 1)
    out = np.zeros(shape, dtype=np.int64)
    outside = 0
    for e in range(n_entries):
        for k, level in enumerate(levels):
            r = excursion_rows_with_positions(res, "fe", k, e)
            for j in range(r["particle"].size):
                rv = r["release_value"][j]
                keys = {"field": e, "level": k, "side": int(r["side"][j]),
                        "release_side": -1 if not np.isfinite(rv) else int(rv >= level),
                        "label": _label_of(float(r["begin_lon"][j]),
                                           e if label_per_entry else 0, layers_differ)}
                if depth_edges is not None:
                    d = int(np.searchsorted(depth_edges, r["end_z"][j], side="right")) - 1
                    keys["depth"] = d if 0 <= d < len(depth_edges) - 1 else -1
                jd = int(np.searchsorted(edges_s, r["duration_s"][j], side="right")) - 1
                idx = [keys[b] for b in by] + [int(r["begin"][j]), ends.index(
                    str(r["end_kind"][j])), jd, int(r["offset_bin"][j])]
                inc = 1 if weights_q is None else int(weights_q[int(r["particle"][j])])
                if min(idx) < 0 or jd >= len(edges_days) - 1:
                    outside += inc
                else:
                    out[tuple(idx)] += inc
    return out, outside


def _dense(store):
    ds = open_statistics(str(store)).items["fx"]
    return ds["intervals"].values, int(ds["intervals_outside"].values), ds


# ---------------------------------------------------------------------------
# The oracle
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("three_d", [False, True], ids=["2d", "3d"])
@pytest.mark.parametrize("direction", [1, -1], ids=["forward", "backward"])
def test_intervals_equal_the_streamed_excursions(tmp_path, path, three_d, direction):
    levels = [4.8, 5.0, 5.3]
    by = ["field", "level", "side", "release_side", "label"] + (["depth"] if three_d else [])
    depth_edges = [0.0, 100.0, 300.0, 1000.0]
    edges = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0]
    lon, lat, z, st, rel = _random_tracks(11 + int(three_d) + 3 * (direction < 0), 40, 40)
    extra = {"depth_bins": {"layers": depth_edges}} if three_d else {}
    fx = _fx(levels=levels, by=by, labels="zones", duration_edges_days=edges,
             **({"depth_bins": "layers"} if three_d else {}))
    sec = _section(tmp_path, [_fe(levels), fx], n_entries=2, nan_east_of=6.1, **extra)
    store, _ = _run(tmp_path, sec, lon, lat, st, zs=z, release=rel, direction=direction,
                    three_d=three_d)
    got, got_out, ds = _dense(store)
    res = open_statistics(str(store))
    want, want_out = _expected(res, levels=levels, n_entries=2, by=by, edges_days=edges,
                               ends=list(ds.coords["end"].values),
                               depth_edges=depth_edges if three_d else None)
    assert want.sum() > 50 and want_out > 0
    # every begin kind, every end cause and several offset bins occur
    assert all(want.sum(axis=tuple(i for i in range(want.ndim) if i != ax)).min() > 0
               for ax in (want.ndim - 4, want.ndim - 3))
    assert (want.sum(axis=tuple(range(want.ndim - 1))) > 0).sum() >= 3
    np.testing.assert_array_equal(got, want)
    assert got_out == want_out


def test_intervals_with_expiry_equal_the_streamed_excursions(tmp_path, path):
    levels = [5.0]
    by = ["level", "side", "release_side"]
    edges = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0]
    lon, lat, z, st, rel = _random_tracks(5, 40, 30, max_age_steps=12)
    sec = _section(tmp_path, [_fe(levels), _fx(levels=levels, by=by,
                                               duration_edges_days=edges)],
                   nan_east_of=6.1)
    store, _ = _run(tmp_path, sec, lon, lat, st, release=rel, max_age_steps=12)
    got, got_out, ds = _dense(store)
    ends = list(ds.coords["end"].values)
    assert ends == ["crossing", "gap", "beached", "outside", "expired"]
    want, want_out = _expected(open_statistics(str(store)), levels=levels, n_entries=1, by=by,
                               edges_days=edges, ends=ends)
    assert want[..., ends.index("expired"), :, :].sum() > 0
    np.testing.assert_array_equal(got, want)
    assert got_out == want_out


# ---------------------------------------------------------------------------
# Hand tracks
# ---------------------------------------------------------------------------

def _counts(arr, ds, **sel):
    """The sum of ``arr`` over the cells whose named coordinates match ``sel``."""
    dims = ds["intervals"].dims
    index = []
    for d in dims:
        if d in sel:
            v = sel[d]
            if d in ("begin", "end", "side", "release_side"):
                v = list(ds.coords[d].values).index(v)
            index.append(v)
        else:
            index.append(slice(None))
    return int(arr[tuple(index)].sum())


def test_duration_bins_and_edges(tmp_path, path):
    # dt = 0.25 day; edges 0, 0.5, 1.0 day; each particle starts at its release
    # (0, 0.0) above the level and strands, closed at (g + 1, 0.0)
    n_p = 3
    lats = np.full((5, n_p), 5.2)
    lons = np.full((5, n_p), 4.0)
    st = np.full((5, n_p), ALIVE)
    st[1:, 0] = BEACHED                         # 1 step: 0.25 day -> bin 0
    st[2:, 1] = BEACHED                         # 2 steps: 0.5 day, on the edge -> bin 1
    st[4:, 2] = BEACHED                         # 4 steps: 1.0 day, the last edge -> outside
    sec = _section(tmp_path, [_fx(by=["side"], duration_edges_days=[0.0, 0.5, 1.0])])
    store, _ = _run(tmp_path, sec, lons, lats, st)
    got, got_out, ds = _dense(store)
    assert _counts(got, ds, side="above", begin="start", end="beached", duration=0) == 1
    assert _counts(got, ds, side="above", begin="start", end="beached", duration=1) == 1
    assert got.sum() == 2 and got_out == 1


def test_largest_offset_passed_not_reached(tmp_path, path):
    # p0 starts at 5.3, beyond 0.1 and 0.2, and never passes them; p1 passes 0.1 and 0.2
    lats = np.array([[5.3, 5.05], [5.25, 5.15], [5.35, 5.25], [5.35, 5.25]])
    lons = np.full_like(lats, 4.0)
    st = np.full(lats.shape, ALIVE)
    st[3] = BEACHED
    sec = _section(tmp_path, [_fx(duration_edges_days=[0.0, 10.0])])
    store, _ = _run(tmp_path, sec, lons, lats, st)
    got, got_out, ds = _dense(store)
    assert ds["intervals"].dims == ("begin", "end", "duration", "offset")
    assert got[1, 2, 0].tolist() == [1, 0, 1, 0]          # offset bins 0 and 2, begin start
    assert got.sum() == 2 and got_out == 0
    assert ds.coords["offset_lo"].values.tolist() == [0.0] + OFFSETS
    assert ds.coords["offset_hi"].values.tolist() == OFFSETS + [np.inf]


@pytest.mark.parametrize("labelled", [False, True], ids=["plain", "label"])
def test_crossing_then_stranding_in_one_step_counts_two_intervals(tmp_path, path, labelled):
    # released below at lon 4.7 (label 0); the step crosses 5.0 at frac 0.5 at
    # lon 5.0 (label 1) and ends beached at lon 5.3
    lats = np.array([[4.9], [4.9], [5.1], [5.1]])
    lons = np.array([[4.7], [4.7], [5.3], [5.3]])
    st = np.array([[ALIVE], [ALIVE], [BEACHED], [BEACHED]])
    by = ["side"] + (["label"] if labelled else [])
    sec = _section(tmp_path, [_fx(by=by, duration_edges_days=[0.0, 0.25, 0.5, 1.0],
                                  **({"labels": "zones"} if labelled else {}))])
    store, stats = _run(tmp_path, sec, lons, lats, st)
    got, got_out, ds = _dense(store)
    lab = {"label": 0} if labelled else {}
    # (0, 0.0) -> (1, 0.5): 1.5 steps = 0.375 day
    assert _counts(got, ds, side="below", begin="start", end="crossing", duration=1,
                   **lab) == 1
    lab = {"label": 1} if labelled else {}
    # (1, 0.5) -> (2, 0.0): 0.5 step = 0.125 day
    assert _counts(got, ds, side="above", begin="crossing", end="beached", duration=0,
                   **lab) == 1
    assert got.sum() == 2 and got_out == 0
    accs = {a.name: a for a in stats.item("fx").accumulators()}
    assert accs["intervals"].multiplicity == 2
    assert accs["intervals_outside"].multiplicity == 2


def test_expiry_after_stranding_ends_nothing(tmp_path, path):
    # stranded at step 1, still stranded when it expires at step 4
    lats = np.full((7, 1), 5.2)
    lons = np.full((7, 1), 4.0)
    st = np.array([[ALIVE], [ALIVE], [BEACHED], [BEACHED], [BEACHED], [EXPIRED], [EXPIRED]])
    sec = _section(tmp_path, [_fx(duration_edges_days=[0.0, 10.0])])
    store, _ = _run(tmp_path, sec, lons, lats, st, max_age_steps=4)
    got, got_out, ds = _dense(store)
    ends = list(ds.coords["end"].values)
    assert got[:, ends.index("beached")].sum() == 1
    assert got[:, ends.index("expired")].sum() == 0
    assert got.sum() == 1 and got_out == 0


def test_outside_end_keeps_the_side(tmp_path, path):
    lats = np.array([[5.2], [5.25], [5.3], [5.3]])
    lons = np.array([[4.0], [4.1], [4.2], [4.2]])
    st = np.array([[ALIVE], [ALIVE], [OUTSIDE], [OUTSIDE]])
    sec = _section(tmp_path, [_fx(by=["side"], duration_edges_days=[0.0, 10.0])])
    store, _ = _run(tmp_path, sec, lons, lats, st)
    got, got_out, ds = _dense(store)
    assert _counts(got, ds, side="above", end="outside") == 1
    assert _counts(got, ds, side="below") == 0
    assert got_out == 0


def test_release_side_dim_equals_the_home_release_filter(tmp_path, path):
    levels = [4.8, 5.0]
    edges = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0]
    lon, lat, z, st, rel = _random_tracks(23, 40, 30)
    sec = _section(tmp_path, [_fe(levels), _fx(levels=levels, duration_edges_days=edges,
                                               by=["level", "side", "release_side"])],
                   nan_east_of=6.1)
    store, _ = _run(tmp_path, sec, lon, lat, st, release=rel)
    got, _, ds = _dense(store)
    res = open_statistics(str(store))
    from kelp.statistics.analysis import excursions as analysis_excursions
    ends = list(ds.coords["end"].values)
    edges_s = np.asarray(edges) * 86400.0
    offs = sorted(OFFSETS)
    n_cells = 0
    for k in range(len(levels)):
        ex = analysis_excursions(res, "fe", k, home="release")
        want = np.zeros((2,) + got.shape[3:], dtype=np.int64)
        for j in range(ex["particle"].size):
            if ex["end_kind"][j] == "open":
                continue
            jd = int(np.searchsorted(edges_s, ex["duration_s"][j], side="right")) - 1
            if not 0 <= jd < len(edges) - 1:
                continue
            m = float(ex["max_offset"][j])
            want[int(ex["side"][j] > 0), 0 if ex["begin_kind"][j] == "crossing" else 1,
                 ends.index(str(ex["end_kind"][j])), jd, 0 if m == 0.0 else offs.index(m) + 1] += 1
        have = np.stack([got[k, s, 1 - s] for s in (0, 1)])
        np.testing.assert_array_equal(have, want)
        n_cells += int(want.sum())
    assert n_cells > 20


def test_labels_at_the_begin_and_window_at_the_end(tmp_path, path):
    # released above at lon 4.6 (label 0), drifts east to label 1 and crosses
    # down in step 4 (rows 4 -> 5; day 1 with four steps a day): label 0, window of day 1
    lons = np.array([[4.6], [4.8], [5.0], [5.3], [5.5], [5.6], [5.6]])
    lats = np.array([[5.2], [5.2], [5.2], [5.2], [5.2], [4.8], [4.8]])
    st = np.full(lons.shape, ALIVE)
    sec = _section(tmp_path, [_fx(by=["label", "window"], labels="zones", window="d",
                                  duration_edges_days=[0.0, 10.0])],
                   windows={"d": {"every_days": 1}})
    store, _ = _run(tmp_path, sec, lons, lats, st)
    got, got_out, ds = _dense(store)
    t_end = (4 + 0.5) * DT                               # the crossing at frac 0.5
    ws, we = ds.coords["window_start"].values, ds.coords["window_end"].values
    w = int(np.flatnonzero((ws <= t_end) & (t_end < we))[0])
    assert w > 0
    assert got.sum() == 1 and got_out == 0
    assert _counts(got, ds, label=0, window=w, begin="start", end="crossing") == 1


def test_open_intervals_reported_in_the_generation_line(tmp_path, path):
    lats = np.array([[5.2, 4.9, 5.1], [5.2, 5.1, 5.1], [5.2, 5.1, 5.1]])
    lons = np.full_like(lats, 4.0)
    st = np.full(lats.shape, ALIVE)
    st[2, 2] = BEACHED
    sec = _section(tmp_path, [_fx(levels=[5.0, 5.3])])
    _, stats = _run(tmp_path, sec, lons, lats, st)
    # p0: two levels open; p1: two (one begun at its crossing); p2: none (stranded)
    assert stats.item("fx").generation_line() == "    fx: open intervals 4"


@pytest.mark.parametrize("seed", [3])
def test_both_paths_give_the_same_intervals(tmp_path, monkeypatch, seed):
    if not excursions.HAS_NUMBA:
        pytest.skip("no numba")
    levels = [4.8, 5.0, 5.3]
    lon, lat, z, st, rel = _random_tracks(seed, 2500, 10)
    fx = _fx(levels=levels, by=["field", "level", "side", "release_side", "label"],
             labels="zones", duration_edges_days=[0.0, 0.25, 0.5, 1.0, 2.0])
    out = {}
    for name, threshold in (("compiled", excursions.FAST_MIN_PARTICLES), ("python", 10 ** 12)):
        monkeypatch.setattr(excursions, "FAST_MIN_PARTICLES", threshold)
        d = tmp_path / name
        d.mkdir()
        sec = _section(d, [fx], n_entries=2, nan_east_of=6.1)
        store, stats = _run(d, sec, lon, lat, st, release=rel)
        got, got_out, _ = _dense(store)
        out[name] = (got, got_out, {k: v.data for k, v in stats.item("fx").state_out().items()})
    assert out["compiled"][0].sum() > 1000
    np.testing.assert_array_equal(out["compiled"][0], out["python"][0])
    assert out["compiled"][1] == out["python"][1]
    for k in out["compiled"][2]:
        np.testing.assert_array_equal(out["compiled"][2][k], out["python"][2][k], err_msg=k)


def test_array_size_of_the_documented_example(tmp_path):
    raw = {
        "grids": {"g": {"lonlat": {"lon": list(EDGES), "lat": list(EDGES)}}},
        "fields": {"t": {"grid": "g", "file": "theta.nc", "var": "t"}},
        "labels": {"zones": {"grid": "g", "file": "zones.nc", "var": "z"}},
        "items": [{"name": "x", "type": "field_excursions", "field": "t",
                   "offsets": [0.1 * (j + 1) for j in range(9)],
                   "duration_edges_days": [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 430],
                   "by": ["field", "label", "side"], "labels": "zones"}],
    }
    spec = parse_statistics(raw, tmp_path).items[0]
    inputs = SimpleNamespace(fields={"t": SimpleNamespace(n_entries=17)},
                             labels={"zones": SimpleNamespace(n_labels=6, n_layers=1)})
    item = FieldExcursions(spec, inputs)
    item.expiry = True
    sh = item.shapes(windows={}, cohort_table=None, three_d=True, track_reason=False)
    dims, shape = sh["intervals"]
    assert dims == ("field", "label", "side", "begin", "end", "duration", "offset")
    assert shape == (17, 6, 2, 2, 5, 10, 10)
    assert int(np.prod(shape)) == 204000
    assert sh["intervals_outside"] == ((), ())
    assert item.state_bytes(1) == 2 * 17 + 18 * 17 + 4 * 17
    assert item.scratch_bytes(10) == 8 * 17 * 10 + 52 * 2 * 1 * 10


def test_end_buffers_are_sized_by_the_ends_of_the_step(tmp_path, path, monkeypatch):
    n_p, n_e = 2500, 17
    lats = np.full((3, n_p), 4.0)
    lats[2, :3] = 5.3                       # three particles cross 5.0 in every entry
    lats[:2, :3] = 4.7
    lons = np.full_like(lats, 4.0)
    st = np.full(lats.shape, ALIVE)
    sizes = []
    real = excursions._alloc_end_buffers

    def record(n):
        sizes.append(int(n))
        return real(n)

    monkeypatch.setattr(excursions, "_alloc_end_buffers", record)
    fpath = _write_field(tmp_path / "lat17.nc", n_entries=n_e, entry_step=0.01)
    sec = _section(tmp_path, [_fx(duration_edges_days=[0.0, 10.0])])
    sec["fields"]["lat"]["file"] = str(fpath)
    store, _ = _run(tmp_path, sec, lons, lats, st)
    # step 0 (the release) ends nothing; step 1 ends one interval of each of
    # the three particles in every entry
    assert sizes == [0] * n_e + [3] * n_e
    got, _, _ = _dense(store)
    assert got.sum() == 3 * n_e


def test_multi_layer_labels_without_label_per_entry_refused(tmp_path):
    sec = _section(tmp_path, [_fx(by=["label"], labels="zones")], label_layers=2)
    with pytest.raises(ValueError, match=(
            r"field_excursions: label set zones has 2 layers; set label_per_entry: true "
            r"or use a one-layer set")):
        _run(tmp_path, sec, [[4.0], [4.0]], [[5.2], [5.2]], [[ALIVE], [ALIVE]])


def test_label_per_entry_reads_the_layer_of_each_entry(tmp_path, path):
    # two entries, two label layers with opposite labels: entry 1 must read layer 1
    levels = [4.8, 5.0, 5.3]
    by = ["field", "level", "side", "label"]
    edges = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0]
    lon, lat, z, st, rel = _random_tracks(23, 40, 40)
    fx = _fx(levels=levels, by=by, labels="zones", label_per_entry=True,
             duration_edges_days=edges)
    sec = _section(tmp_path, [_fe(levels), fx], n_entries=2, nan_east_of=6.1,
                   label_layers=2, layers_differ=True)
    store, _ = _run(tmp_path, sec, lon, lat, st, zs=z, release=rel)
    got, got_out, ds = _dense(store)
    res = open_statistics(str(store))
    kw = dict(levels=levels, n_entries=2, by=by, edges_days=edges,
              ends=list(ds.coords["end"].values), layers_differ=True)
    want, want_out = _expected(res, label_per_entry=True, **kw)
    layer0, _ = _expected(res, label_per_entry=False, **kw)
    assert want[1].sum() > 20 and want_out > 0
    assert not np.array_equal(want[1], layer0[1])       # the layer choice is visible
    np.testing.assert_array_equal(want[0], layer0[0])
    np.testing.assert_array_equal(got, want)
    assert got_out == want_out


@pytest.mark.parametrize("n_entries", [1, 3])
def test_label_per_entry_with_another_layer_count_refused(tmp_path, n_entries):
    sec = _section(tmp_path, [_fx(by=["label"], labels="zones", label_per_entry=True)],
                   n_entries=n_entries, label_layers=2)
    word = "entry" if n_entries == 1 else "entries"
    with pytest.raises(ValueError, match=(
            rf"labels 'zones' has 2 layers, but field 'lat' has {n_entries} {word}")):
        _run(tmp_path, sec, [[4.0], [4.0]], [[5.2], [5.2]], [[ALIVE], [ALIVE]])


def test_weighted_twins_of_intervals_and_outside(tmp_path, path):
    levels = [4.8, 5.0, 5.3]
    by = ["level", "side", "label"]
    edges = [0.0, 0.25, 0.5, 1.0]
    n_p, quantum = 40, 0.5
    lon, lat, z, st, rel = _random_tracks(31, n_p, 40)
    wq = (np.arange(n_p) * 7) % 11 + 1                  # 1 .. 11 quanta, not uniform
    fx = _fx(levels=levels, by=by, labels="zones", duration_edges_days=edges,
             weighted=True)
    sec = _section(tmp_path, [_fe(levels), fx], nan_east_of=6.1,
                   weights={"quantum": quantum, "units": "kg"})
    store, _ = _run(tmp_path, sec, lon, lat, st, zs=z, release=rel,
                    particle_weights=wq * quantum)
    got, got_out, ds = _dense(store)
    res = open_statistics(str(store))
    kw = dict(levels=levels, n_entries=1, by=by, edges_days=edges,
              ends=list(ds.coords["end"].values))
    want, want_out = _expected(res, **kw)
    want_q, want_out_q = _expected(res, weights_q=wq, **kw)
    np.testing.assert_array_equal(got, want)
    assert got_out == want_out
    assert want_q.sum() > 50 and want_out_q > 0
    # the weights are not uniform where it matters: a uniform weight would differ
    assert not np.array_equal(want_q, want * int(wq.mean()))
    wsum, wout = ds["intervals_weight"], ds["intervals_outside_weight"]
    assert wsum.dims == ds["intervals"].dims
    np.testing.assert_array_equal(wsum.values, want_q * quantum)
    assert float(wout.values) == want_out_q * quantum
    assert wsum.attrs["units"] == "kg" and wout.attrs["units"] == "kg"


def test_horizon_refusal_in_2d_names_field_excursions(tmp_path):
    stats = parse_statistics({"items": [{"name": "h", "type": "horizon_crossings",
                                         "depth": 20.0, "by": ["direction"]}]}, tmp_path)
    with pytest.raises(ValueError) as exc:
        collection._config_refusals(stats, SimpleNamespace(Fdrift3D=False),
                                    SimpleNamespace(periodic_lon=None, periodic_lat=None),
                                    None)
    msg = str(exc.value)
    assert "horizon_crossings needs a 3-D run" in msg
    assert msg.endswith("pair_separation, face_transports, field_excursions"), msg


# ---------------------------------------------------------------------------
# Restart, merges, registration
# ---------------------------------------------------------------------------

def _states(lons, lats, statuses, zs, rel):
    """One ``ParticleState`` per row of the explicit tracks (as :func:`_run`),
    each carrying the release positions (row 0), as a tracker's state and its
    restart do."""
    out = []
    for t in range(lats.shape[0]):
        st = make_state(lons[t].copy(), lats[t].copy(), zs[t].copy())
        out.append(st.replace(status=statuses[t].astype(st.status.dtype),
                              release_step=rel, failure_reason=None,
                              release_lon=lons[0].copy(), release_lat=lats[0].copy(),
                              release_z=zs[0].copy()))
    return out


def _drive(stats, states, rel, g0: int, g1: int) -> None:
    """``stats.update`` of the steps ``g0 ... g1 - 1`` (``NOT_RELEASED`` turns
    ``ALIVE`` before the step ``g >= release``, as :func:`_run`)."""
    for g in range(g0, g1):
        prev = states[g]
        act = (prev.status == NOT_RELEASED) & (g >= rel)
        if act.any():
            prev = prev.replace(status=np.where(act, ALIVE, prev.status).astype(
                prev.status.dtype))
        stats.update(prev, states[g + 1], g)


def _leg1_restart(tmp_path: Path, section: dict, states, rel, cut: int, n_steps: int):
    """Run the steps ``0 ... cut - 1`` into ``leg1.zarr``, write the standalone
    restart of step ``cut - 1`` and load it; ``(leg1 store, loaded statistics
    restart, case, numerics)``."""
    from kelp.writers import load_restart, write_restart_file

    n_p = int(rel.size)
    case = synth.case_2d(n_time=4)
    num = NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)
    leg1 = tmp_path / "leg1.zarr"
    st1 = synth.stats_for(dict(section, output_path=str(leg1)), case, tmp_path, n_particles=n_p,
                          planned_steps=n_steps, numerics=num)
    st1.begin(mesh=case.mesh, state=states[0], mode=case.mode, numerics=num, t_g0=0.0,
              on_axis=True, epoch=None, dt=DT, direction=1, start_step_i=0, n_steps=cut,
              particle_offset=0, realization_id=0)
    _drive(st1, states, rel, 0, cut)
    payload = st1.commit(cut - 1)
    rpath = tmp_path / "leg1_restart.nc"
    write_restart_file(str(rpath), states[cut], cut - 1, 0, statistics=payload)
    return leg1, load_restart(str(rpath))["statistics"], case, num


def _leg2(tmp_path: Path, section: dict, states, rel, cut: int, n_steps: int, restart,
          case, num):
    """Resume from ``restart`` at step ``cut`` and run to the end into
    ``leg2.zarr``; ``(leg2 store, the set)``."""
    n_p = int(rel.size)
    leg2 = tmp_path / "leg2.zarr"
    st2 = synth.stats_for(dict(section, output_path=str(leg2)), case, tmp_path, n_particles=n_p,
                          planned_steps=n_steps, numerics=num, start_step_i=cut,
                          restart=restart)
    st2.preflight(state=states[cut], mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
                  sim_time_start=cut * DT, start_time_idx=0, file_times=case.file_times,
                  n_time_total=int(case.ds.sizes["time"]), on_exhausted="cycle",
                  temporal_interp=True, dt=DT, direction=1, start_step_i=cut,
                  n_steps=n_steps - cut, particle_offset=0, realization_id=0)
    st2.begin(mesh=case.mesh, state=states[cut], mode=case.mode, numerics=num, t_g0=0.0,
              on_axis=True, epoch=None, dt=DT, direction=1, start_step_i=cut,
              n_steps=n_steps - cut, particle_offset=0, realization_id=0)
    _drive(st2, states, rel, cut, n_steps)
    st2.commit(n_steps - 1)
    return leg2, st2


#: The section of the restart and merge tests: two entries, three levels, by
#: field, level, side, release side and label.
_RESTART_LEVELS = [4.8, 5.0, 5.3]


def _restart_section(tmp_path: Path) -> dict:
    fx = _fx(levels=_RESTART_LEVELS, labels="zones",
             by=["field", "level", "side", "release_side", "label"],
             duration_edges_days=[0.0, 0.25, 0.5, 1.0, 2.0, 3.0])
    return _section(tmp_path, [fx], n_entries=2, nan_east_of=6.1)


def _restart_tracks():
    lon, lat, z, st, rel = _random_tracks(31, 40, 30)
    return lon, lat, z, st, rel, _states(lon, lat, st, z, rel)


def test_excursions_restart_round_trip(tmp_path, path):
    from kelp.statistics.merge import concat_statistics

    cut, n_steps = 13, 30
    lon, lat, z, st, rel, states = _restart_tracks()
    sec = _restart_section(tmp_path)
    uncut, st_u = _run(tmp_path, sec, lon, lat, st, zs=z, release=rel, store="uncut.zarr")
    leg1, restart, case, num = _leg1_restart(tmp_path, sec, states, rel, cut, n_steps)
    leg2, st2 = _leg2(tmp_path, sec, states, rel, cut, n_steps, restart, case, num)
    merged = concat_statistics([str(leg2), str(leg1)], str(tmp_path / "merged.zarr"),
                               kind="legs")
    want, want_out, _ = _dense(uncut)
    got, got_out, _ = _dense(merged)
    assert want.sum() > 100
    np.testing.assert_array_equal(got, want)
    assert got_out == want_out
    # the resumed leg holds intervals ended after the cut, and ends in the
    # state of the uncut run
    assert _dense(leg2)[0].sum() > 20
    end_u = st_u.item("fx").state_out()
    end_2 = st2.item("fx").state_out()
    assert sorted(end_2) == sorted(end_u)
    for key in end_u:
        np.testing.assert_array_equal(end_2[key].data, end_u[key].data, err_msg=key)

    # the cut falls inside intervals that have passed an offset
    arrs = restart["arrays"]["fx"]
    assert sorted(arrs) == ["band", "begin_frac", "begin_g", "begin_kind", "begin_label",
                            "max_pass"]
    open_ = arrs["begin_kind"] >= 0
    assert open_.sum() > 20
    assert (arrs["max_pass"][open_] > 0).sum() > 5
    assert (arrs["begin_label"][open_] >= 0).all()
    assert arrs["band"].shape == (40, 2) and arrs["max_pass"].shape == (40, 2, 3)


@pytest.mark.parametrize("key", ["band", "begin_g", "begin_frac", "begin_kind", "max_pass",
                                 "begin_label"])
@pytest.mark.parametrize("defect", ["missing", "shape"])
def test_resume_without_an_excursion_state_array_is_refused(tmp_path, key, defect):
    import copy

    cut, n_steps = 13, 30
    lon, lat, z, st, rel, states = _restart_tracks()
    sec = _restart_section(tmp_path)
    leg1, restart, case, num = _leg1_restart(tmp_path, sec, states, rel, cut, n_steps)
    broken = copy.deepcopy(restart)
    arrs = broken["arrays"]["fx"]
    if defect == "missing":
        del arrs[key]
        match = (rf"statistics item 'fx': the restart state has no '{key}'; valid: band, "
                 r"begin_g, begin_frac, begin_kind, max_pass, begin_label")
    else:
        arrs[key] = arrs[key][:, :1]
        if key == "band":
            match = (r"statistics item 'fx': the restart state's 'band' has the shape "
                     r"\(40, 1\); valid: \(40, 2\) \(particles, entries\)")
        else:
            match = (rf"statistics item 'fx': the restart state's '{key}' has the shape "
                     r"\(40, 1, 3\); valid: \(40, 2, 3\) \(particles, entries, levels\)")
    with pytest.raises(ValueError, match=match):
        _leg2(tmp_path, sec, states, rel, cut, n_steps, broken, case, num)
    assert not (tmp_path / "leg2.zarr").exists()


def test_concat_statistics_knows_field_excursions_in_a_fresh_process(tmp_path):
    import os
    import subprocess
    import sys

    import kelp
    from kelp.statistics.merge import concat_statistics
    from tests._gen_statistics_golden import manifest_of

    cut, n_steps = 13, 30
    lon, lat, z, st, rel, states = _restart_tracks()
    sec = _restart_section(tmp_path)
    leg1, restart, case, num = _leg1_restart(tmp_path, sec, states, rel, cut, n_steps)
    leg2, _ = _leg2(tmp_path, sec, states, rel, cut, n_steps, restart, case, num)
    inproc = concat_statistics([str(leg1), str(leg2)], str(tmp_path / "inproc.zarr"),
                               kind="legs")

    repo = Path(__file__).resolve().parents[1]
    tool = repo / "utils" / "concat_statistics.py"
    cli_out = tmp_path / "cli.zarr"
    env = dict(os.environ)
    src = str(Path(kelp.__file__).resolve().parents[1])
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(k, "1")
    # the tool run as a script in a new interpreter; then that interpreter
    # knows the item type through the tool's own imports
    code = (
        "import runpy, sys\n"
        f"sys.argv = [{str(tool)!r}, '--kind', 'legs', {str(cli_out)!r}, "
        f"{str(leg2)!r}, {str(leg1)!r}]\n"
        "try:\n"
        f"    runpy.run_path({str(tool)!r}, run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    assert exc.code in (0, None), exc.code\n"
        "from kelp.statistics.base import ITEM_TYPES\n"
        "cls = ITEM_TYPES.get('field_excursions')\n"
        "assert cls is not None, 'unknown item type field_excursions; known: ' + "
        "', '.join(sorted(ITEM_TYPES))\n"
        "assert cls.__name__ == 'FieldExcursions', cls\n"
        "assert 'kelp.statistics.collection' not in sys.modules\n"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                         cwd=str(tmp_path))
    assert res.returncode == 0, f"fresh process failed ({res.returncode}):\n{res.stderr}"
    assert manifest_of(cli_out) == manifest_of(inproc)
    got, _, _ = _dense(cli_out)
    assert got.sum() > 100


@pytest.mark.filterwarnings("ignore:statistics.groups:RuntimeWarning")
def test_excursions_with_class_group_and_cohort(tmp_path, path):
    from kelp.statistics.hashing import hash_classes

    levels = [4.8, 5.0]
    edges = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0]
    n_p, seed, k = 40, 20261207, 3
    lon, lat, z, st, rel = _random_tracks(41, n_p, 30)
    grp_vals = np.array([3, 7], dtype=np.int32)
    grp = np.where(np.arange(n_p) % 3 == 0, 3, 7).astype(np.int32)
    gpath = tmp_path / "groups.nc"
    xr.Dataset({"particle": ("row", np.arange(n_p, dtype=np.int64)),
                "job": ("row", np.zeros(n_p, dtype=np.int64)), "group": ("row", grp)},
               attrs={"group_values": grp_vals}).to_netcdf(gpath)
    by = ["cohort", "class", "group", "side"]
    fx = _fx(levels=levels, by=by, duration_edges_days=edges)
    sec = _section(tmp_path, [_fe(levels), fx], nan_east_of=6.1,
                   classes={"count": k, "seed": seed},
                   groups={"file": str(gpath), "var": "group"},
                   cohorts={"by": ["release_time"]})
    store, _ = _run(tmp_path, sec, lon, lat, st, release=rel)
    got, got_out, ds = _dense(store)
    assert ds["intervals"].dims == ("cohort", "class", "group", "side", "begin", "end",
                                    "duration", "offset")
    res = open_statistics(str(store))
    cohort = res.table("_set")["cohort"].values.astype(np.int64)
    n_coh = int(ds.sizes["cohort"])
    assert n_coh == np.unique(rel).size >= 3 and (cohort >= 0).all()
    cls = hash_classes(seed, 0, np.arange(n_p, dtype=np.int64), k)
    assert ds["class"].values.tolist() == list(range(k))
    assert ds["group"].values.tolist() == grp_vals.tolist()
    gidx = np.where(grp == grp_vals[0], 0, 1)

    ends = list(ds.coords["end"].values)
    edges_s = np.asarray(edges) * 86400.0
    want = np.zeros(got.shape, dtype=np.int64)
    want_out = 0
    for kk in range(len(levels)):
        r = excursion_rows_with_positions(res, "fe", kk, 0)
        for j in range(r["particle"].size):
            p = int(r["particle"][j])
            jd = int(np.searchsorted(edges_s, r["duration_s"][j], side="right")) - 1
            if not 0 <= jd < len(edges) - 1:
                want_out += 1
                continue
            want[cohort[p], cls[p], gidx[p], int(r["side"][j]), int(r["begin"][j]),
                 ends.index(str(r["end_kind"][j])), jd, int(r["offset_bin"][j])] += 1
    assert want.sum() > 100
    for ax in range(4):                 # every cohort, class, group and side occurs
        assert want.sum(axis=tuple(i for i in range(want.ndim) if i != ax)).min() > 0
    np.testing.assert_array_equal(got, want)
    assert got_out == want_out
