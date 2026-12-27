"""Change sums of ``field_events`` (``change_sums``): dense fixed-point sums of
the change of each property between the interval's level crossing and the
decision of every confirmed event.

The change of property ``p`` with quantum ``q`` is ``rint(at / q) - rint(x / q)``
of its value ``x`` at the level crossing and ``at`` at the decision; validity
is matched across the properties (invalid wins over beyond), and each event is
binned at its pass by ``change_sums.by``.  The store's arrays are checked
against sums formed in Python integers from the rows of a twin item with
``log_instants`` (its ``x_prop_<p>``, ``at_prop_<p>``, ``x_z``, ``at_z``).
Hand tracks on a field equal to latitude, properties linear in position and
time through a sampler stand-in, random walks, both code paths of
``field_events`` (the fast path of more than 2048 particles without releases,
and the general path).  Synthetic data in ``tmp_path`` only.
"""
from __future__ import annotations

import copy
import dataclasses
import warnings
from pathlib import Path
from typing import Dict

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import AppConfig, MeshConfig, NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics import field_events as fe_mod
from kelp.statistics.collection import build_statistics_set
from kelp.statistics.config import parse_statistics
from kelp.statistics.read import open_statistics
from kelp.statistics.store import complete_generations, read_generation
from tests import _stats_synth as synth
from tests.test_statistics_field_events import _collect_rows, _mk_state, _write_lat_field

_ALIVE = int(ParticleStatus.ALIVE)
_NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)

DT = 3600.0
N_FAST = 2500
PAD_LAT = 3.5
_EDGES = (2.875, 7.125, 0.25)
_GRID = {"g": {"lonlat": {"lon": [2.875, 7.125, 0.25], "lat": [2.875, 7.125, 0.25]}}}
DERIVED = {"sigma2": {"formula": "sigma2_teos10", "theta": "thetao", "salinity": "so"}}
CONFIRMED = fe_mod.HOLD_KIND_CONFIRMED
KEYS = ("hold", "level", "direction")

#: Holds of the random walks: side and offset holds with and without a
#: duration, a pass hold with ``days: 0`` (immediate decisions), ``candidate: any``.
WALK_HOLDS = [
    {"offset": 0.25, "days": 2.0 / 24.0, "hold": "side", "candidate": "first", "log": True},
    {"offset": 0.25, "days": 3.0 / 24.0, "hold": "offset", "candidate": "any", "log": True},
    {"offset": 0.0, "days": 1.5 / 24.0, "hold": "side", "candidate": "first", "log": True},
    {"offset": 0.125, "days": 0.0, "hold": "side", "candidate": "first", "log": True},
]
WALK_LEVELS = (4.75, 5.25)

#: Two hand tracks after one resting step, level 5.0, a side hold of offset 0.5
#: and 1.25 steps.  A: crossing (1, 0.5), pass (3, 0.5), decision at the scan
#: (4, 1.0).  B: crossing (1, 0.5), pass (2, 0.875), decision at the level
#: crossing of step 4; the interval begun there passes at (4, 0.68) and is
#: decided at the scan (5, 1.0).
HAND_A = [4.75, 4.75, 5.25, 5.375, 5.625, 5.5625, 5.5625]
HAND_B = [4.9375, 4.9375, 5.0625, 5.5625, 5.5625, 4.0, 4.25]
HAND_HOLDS = [{"offset": 0.5, "days": 1.25 / 24.0, "hold": "side", "candidate": "first",
               "log": True}]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _LinearSampler:
    """Stand-in for the set's endpoint sampler: the fields of
    :data:`tests._stats_synth.LINEAR` at the state's positions and the end's
    instant (``g * dt`` at the start, ``(g + 1) * dt`` at the end)."""

    def __init__(self, dt: float) -> None:
        self.dt = float(dt)
        self.g = 0
        self.prev = self.state = None

    def bind(self, g, prev_state, state, fields) -> None:
        del fields
        self.g, self.prev, self.state = int(g), prev_state, state

    def unbind(self) -> None:
        self.prev = self.state = None

    def value(self, quantity: str, st, t: float) -> np.ndarray:
        return synth.linear_value(quantity, st.lon, st.lat, st.z, t)

    def sample(self, quantity: str, where: str, mask: np.ndarray) -> np.ndarray:
        st = self.prev if where == "start" else self.state
        t = (self.g + (0 if where == "start" else 1)) * self.dt
        return np.where(mask, self.value(quantity, st, t), np.nan)


def _sampler_with(values) -> type:
    """A :class:`_LinearSampler` whose ``value`` is ``values(quantity, st, t)``
    where that returns an array (else the linear field)."""

    class _Custom(_LinearSampler):
        def value(self, quantity, st, t):
            got = values(quantity, st, t)
            return super().value(quantity, st, t) if got is None else got

    return _Custom


def _fe(name: str, holds, *, props=("thetao",), change=True, log=False, log_instants=False,
        by=KEYS, **extra) -> dict:
    item = {"name": name, "type": "field_events", "field": "lat",
            "levels": list(extra.pop("levels", (5.0,))), "holds": copy.deepcopy(holds),
            "by": list(by), "log": bool(log)}
    if props:
        item["log_properties"] = list(props)
    if change is not False:
        item["change_sums"] = change
    if log_instants:
        item["log_instants"] = True
    item.update(extra)
    return item


def _twin(holds, *, props=("thetao",), by=KEYS, **extra) -> dict:
    """The twin of an item: every hold logged, ``log_instants``, no change sums."""
    logged = [dict(h, log=True) for h in holds]
    return _fe("tw", logged, props=props, change=False, log=True, log_instants=True, by=by,
               **extra)


def _section(field_path: Path, items, *, quantities=None, variables=("thetao", "so"),
             derived=None, **top) -> dict:
    sec = {"grids": copy.deepcopy(_GRID),
           "fields": {"lat": {"grid": "g", "file": str(field_path), "var": "f"}},
           "items": items}
    if variables:
        sec["variables"] = list(variables)
    if derived:
        sec["derived"] = copy.deepcopy(derived)
    if quantities:
        sec["quantities"] = copy.deepcopy(quantities)
    sec.update(top)
    return sec


def _drive(tmp_path: Path, section: dict, lats, *, lons=None, zs=None, statuses=None,
           release_step=None, three_d: bool = False, sampler: type = _LinearSampler,
           particle_weights=None):
    """Drive the set through explicit states; ``lats`` etc. are ``(n_steps + 1, P)``.

    The set's sampler is replaced by ``sampler``.  Returns ``(store_path, stats)``.
    """
    lats = np.asarray(lats, dtype=np.float64)
    n_steps, n_p = lats.shape[0] - 1, lats.shape[1]
    lons = np.full_like(lats, 5.0) if lons is None else np.asarray(lons, dtype=np.float64)
    zs = np.zeros_like(lats) if zs is None else np.asarray(zs, dtype=np.float64)
    statuses = (np.full(lats.shape, _ALIVE, dtype=np.int8) if statuses is None
                else np.asarray(statuses, dtype=np.int8))
    case = synth.case_2d(n_time=max(n_steps + 2, 4), scalars=True)
    if three_d:
        case = dataclasses.replace(case, mode=dataclasses.replace(
            case.mode, Fdrift2D=False, Fdrift3D=True))
    num = NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)
    tmp_path.mkdir(parents=True, exist_ok=True)
    store_path = tmp_path / "run_stats.zarr"
    kw = {}
    if particle_weights is not None:
        kw["particle_weights"] = np.asarray(particle_weights, dtype=np.float64)
    stats = synth.stats_for(dict(section, output_path=str(store_path)), case, tmp_path,
                            n_particles=n_p, planned_steps=n_steps, numerics=num, **kw)
    states = [_mk_state(lons[t], lats[t], zs[t], status=statuses[t], release_step=release_step)
              .replace(failure_reason=None) for t in range(n_steps + 1)]
    stats.begin(mesh=case.mesh, state=states[0], mode=case.mode, numerics=num, t_g0=0.0,
                on_axis=True, epoch=None, dt=DT, direction=1, start_step_i=0,
                n_steps=n_steps, particle_offset=0, realization_id=0)
    fields = None
    if stats._sampler is not None:
        stats._sampler = sampler(DT)
        fields = object()
    for g in range(n_steps):
        stats.update(states[g], states[g + 1], g, fields)
    stats.commit(n_steps - 1)
    return store_path, stats


def _pad(lats, path: str, statuses=None):
    """Hand tracks ``(n_steps + 1, n)``, padded with resting particles to
    :data:`N_FAST` on the fast path."""
    lats = np.asarray(lats, dtype=np.float64)
    st = (np.full(lats.shape, _ALIVE, dtype=np.int8) if statuses is None
          else np.asarray(statuses, dtype=np.int8))
    if path == "general":
        return lats, st
    extra = N_FAST - lats.shape[1]
    lats = np.concatenate([lats, np.full((lats.shape[0], extra), PAD_LAT)], axis=1)
    st = np.concatenate([st, np.full((st.shape[0], extra), _ALIVE, dtype=np.int8)], axis=1)
    return lats, st


def _walk(path: str, *, three_d: bool = False, seed: int = 7):
    """Random walks in latitude (and depth in 3-D): ``(lats, lons, zs, statuses,
    release)``.  ``fast``: :data:`N_FAST` particles released at step 0, 14
    steps; ``general``: 6 particles released at steps 0 to 3, 40 steps;
    ``large``: 3 particles released at steps 0 and 1, 10 steps."""
    rng = np.random.default_rng(seed)
    n_p, n_steps = {"fast": (N_FAST, 14), "general": (6, 40), "large": (3, 10)}[path]
    lat0 = rng.uniform(4.3, 5.7, n_p)
    lats = lat0 + np.concatenate([np.zeros((1, n_p)),
                                  np.cumsum(rng.normal(0.0, 0.15, (n_steps, n_p)), axis=0)])
    lats = np.clip(lats, 3.6, 6.4)
    lons = np.broadcast_to(rng.uniform(4.0, 6.0, n_p), lats.shape).copy()
    zs = (np.abs(np.cumsum(rng.normal(0.0, 5.0, (n_steps + 1, n_p)), axis=0)) + 10.0
          if three_d else np.zeros_like(lats))
    st = np.full(lats.shape, _ALIVE, dtype=np.int8)
    release = np.zeros(n_p, dtype=np.int32)
    if path != "fast":
        release = (np.array([0, 0, 1, 2, 3, 0], dtype=np.int32) if path == "general"
                   else np.array([0, 1, 0], dtype=np.int32))
        for i, r in enumerate(release):
            st[:r + 1, i] = np.where(np.arange(r + 1) < r, _NOT_RELEASED, _ALIVE)
            lats[:r + 1, i] = lats[r, i]
            zs[:r + 1, i] = zs[r, i]
    return lats, lons, zs, st, release


def _raw(store: Path, item: str) -> Dict[str, np.ndarray]:
    gen = read_generation(str(store), complete_generations(str(store))[-1])
    return {name: np.asarray(a) for name, (a, _dims) in gen["dense"][item].items()}


def _rows(store: Path, item: str = "tw") -> Dict[str, np.ndarray]:
    return _collect_rows(open_statistics(str(store)), item, "holds")


def _quantities_of(store: Path, item: str = "fe"):
    """``(props, quanta, i_max, products)`` from the item's attributes."""
    attrs = open_statistics(str(store)).items[item].attrs
    cq = attrs["change_quantities"]
    props = list(cq)
    quanta = {p: float(cq[p]["quantum"]) for p in props}
    imax = {p: int(np.rint(float(cq[p]["max"]) / quanta[p])) for p in props}
    products = [tuple(pair) for pair in attrs["change_products"]]
    return props, quanta, imax, products


def _python_sums(rows, props, quanta, imax, products, shape, *, keys=KEYS, weight=None,
                 refuse_ok: bool = True):
    """The ``change_*`` sums of the confirmed rows, in Python integers.

    ``shape`` is the shape of the arrays over ``keys`` (row columns); ``weight``:
    particle -> integer weight.  Returns name -> nested lists of ints.
    """
    conf = np.flatnonzero(rows["kind"] == CONFIRMED)
    names = (["change_n", "change_invalid", "change_beyond"]
             + [f"change_sum_{p}" for p in props]
             + [f"change_sum_{a}__{b}" for a, b in products])
    if weight is not None:
        names += ["change_n_weight", "change_invalid_weight", "change_beyond_weight"]
        names += [f"change_wsum_{p}" for p in props]
        names += [f"change_wsum_{a}__{b}" for a, b in products]
    out = {n: np.zeros(shape, dtype=object) for n in names}
    for a in out.values():
        a.fill(0)

    def col(p, end):
        if p == "z":
            return rows["x_z" if end == "x" else "at_z"]
        return rows[f"{end}_prop_{p}"]

    for r in conf:
        key = tuple(int(rows[k][r]) for k in keys)
        bad = big = False
        d = {}
        for p in props:
            x, at = float(col(p, "x")[r]), float(col(p, "at")[r])
            if not (np.isfinite(x) and np.isfinite(at)):
                bad = True
                continue
            i0 = float(np.rint(np.float64(x) / np.float64(quanta[p])))
            i1 = float(np.rint(np.float64(at) / np.float64(quanta[p])))
            if not (abs(i0) < 2.0 ** 53 and abs(i1) < 2.0 ** 53):
                big = True
                continue
            d[p] = int(i1) - int(i0)
            if abs(d[p]) > imax[p]:
                big = True
        w = None if weight is None else int(weight[int(rows["particle"][r])])
        if bad:
            out["change_invalid"][key] += 1
            if w is not None:
                out["change_invalid_weight"][key] += w
        elif big:
            out["change_beyond"][key] += 1
            if w is not None:
                out["change_beyond_weight"][key] += w
        else:
            out["change_n"][key] += 1
            for p in props:
                out[f"change_sum_{p}"][key] += d[p]
            for a, b in products:
                out[f"change_sum_{a}__{b}"][key] += d[a] * d[b]
            if w is not None:
                out["change_n_weight"][key] += w
                for p in props:
                    out[f"change_wsum_{p}"][key] += w * d[p]
                for a, b in products:
                    out[f"change_wsum_{a}__{b}"][key] += w * d[a] * d[b]
    return {n: a.tolist() for n, a in out.items()}


def _assert_sums_equal(raw, want) -> None:
    for name, w in want.items():
        got = raw[name].astype(object).tolist()
        assert got == w, name


def _count_fast(monkeypatch) -> Dict[str, int]:
    calls = {"fast": 0}
    scan = fe_mod._fe_scan_all_entries_count

    def counting(*args):
        calls["fast"] += 1
        return scan(*args)

    monkeypatch.setattr(fe_mod, "_fe_scan_all_entries_count", counting)
    return calls


@pytest.fixture(params=["fast", "general"])
def both_paths(request):
    """The two code paths of ``field_events``: ``fast`` (2500 particles, steps
    without a release after step 0) and ``general`` (few particles, releases)."""
    if request.param == "fast" and not fe_mod.HAS_NUMBA:
        pytest.skip("the fast path needs Numba")
    return request.param


@pytest.fixture
def lat_field(tmp_path):
    return _write_lat_field(tmp_path / "lat.nc", lon_edges=_EDGES, lat_edges=_EDGES)


def _theta_q(q=1e-6, m=40.0, cm=None) -> dict:
    out = {"thetao": {"quantum": q, "max": m}}
    if cm is not None:
        out["change_thetao"] = {"max": cm}
    return out


def _hand(tmp_path, field, path, tracks, items, *, quantities, sampler=_LinearSampler,
          **sec_kw):
    lats, st = _pad(np.array(tracks, dtype=np.float64).T, path)
    return _drive(tmp_path, _section(field, items, quantities=quantities, **sec_kw), lats,
                  statuses=st, sampler=sampler)


# ---------------------------------------------------------------------------
# The integer rule against Python integers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", ["fast", "general", "large"])
def test_change_sums_equal_python_integer_sums(tmp_path, lat_field, case, monkeypatch):
    if case == "fast" and not fe_mod.HAS_NUMBA:
        pytest.skip("the fast path needs Numba")
    calls = _count_fast(monkeypatch)
    lats, lons, zs, st, release = _walk(case, three_d=True)
    props = ("thetao", "sigma2")
    if case == "large":
        # changes of 1e8 quanta: their squares are not exact in float64
        q = {"thetao": {"quantum": 5e-10, "max": 40.0},
             "sigma2": {"quantum": 5e-10, "max": 60.0},
             "change_thetao": {"max": 0.2}, "change_sigma2": {"max": 0.15}}
        top = {"beyond_max": "count"}
    else:
        q = {"thetao": {"quantum": 1e-5, "max": 40.0}, "sigma2": {"quantum": 1e-5, "max": 60.0},
             "change_thetao": {"max": 10.0}, "change_sigma2": {"max": 10.0}}
        top = {}
    items = [_fe("fe", WALK_HOLDS, props=props, levels=WALK_LEVELS, pending_capacity=8.0),
             _twin(WALK_HOLDS, props=props, levels=WALK_LEVELS, pending_capacity=8.0)]
    sec = _section(lat_field, items, quantities=q, derived=DERIVED, **top)
    store, _ = _drive(tmp_path, sec, lats, lons=lons, zs=zs, statuses=st,
                      release_step=release, three_d=True)
    if case == "fast":
        assert calls["fast"] > 0
    props_s, quanta, imax, products = _quantities_of(store)
    assert props_s == ["thetao", "sigma2", "z"]
    assert products == [("thetao", "thetao"), ("sigma2", "sigma2"), ("z", "z")]
    rows = _rows(store)
    raw = _raw(store, "fe")
    shape = raw["count"].shape
    want = _python_sums(rows, props_s, quanta, imax, products, shape)
    _assert_sums_equal(raw, want)
    n_conf = int((rows["kind"] == CONFIRMED).sum())
    assert int(raw["count"].sum()) == n_conf
    assert int(raw["change_n"].sum()) > (100 if case == "fast" else 4)
    if case == "large":
        assert int(raw["change_beyond"].sum()) > 0
        # an odd change whose square is beyond the exact float64 integers was summed
        conf = rows["kind"] == CONFIRMED
        d = (np.rint(rows["at_prop_thetao"][conf] / quanta["thetao"])
             - np.rint(rows["x_prop_thetao"][conf] / quanta["thetao"])).astype(np.int64)
        d = d[np.abs(d) <= imax["thetao"]]
        assert any(int(v) % 2 == 1 and int(v) ** 2 > 2 ** 53 for v in d)


def _balance(raw) -> None:
    """``change_n + change_invalid + change_beyond == count`` per bin and
    ``change_outside == count_outside`` when the binning is the item's."""
    tot = raw["change_n"] + raw["change_invalid"] + raw["change_beyond"]
    assert np.array_equal(tot, raw["count"])
    assert np.array_equal(raw["change_outside"], raw["count_outside"])


@pytest.mark.parametrize("variant", ["full", "subset", "label_per_entry"])
def test_change_sums_balance_with_count(tmp_path, both_paths, variant):
    # three-hour windows: passes and decisions of the two-hour and three-hour holds fall
    # in different windows
    n_e = 2 if variant == "label_per_entry" else 1
    field = _write_lat_field(tmp_path / "lat.nc", lon_edges=_EDGES, lat_edges=_EDGES,
                             n_entries=n_e)
    lats, lons, zs, st, release = _walk(both_paths)
    by = ["hold", "level", "direction", "window"]
    extra = {}
    top = {"windows": {"w": {"every_days": 0.125}}}
    change = True
    if variant == "subset":
        change = {"by": ["window", "hold"]}
    if variant == "label_per_entry":
        lon_e = np.arange(_EDGES[0], _EDGES[1] + 0.5 * _EDGES[2], _EDGES[2])
        lon_c = 0.5 * (lon_e[:-1] + lon_e[1:])
        xx, yy = np.meshgrid(lon_c, lon_c)
        lab = np.stack([np.where(xx < 5.0, 0, 1), np.where(yy < 5.0, 1, -1)]).astype(np.int32)
        lpath = tmp_path / "lab2.nc"
        xr.Dataset({"label": (("layer", "lat", "lon"), lab)},
                   coords={"lon": lon_c, "lat": lon_c}).to_netcdf(lpath)
        top["labels"] = {"l2": {"grid": "g", "file": str(lpath), "var": "label"}}
        by = ["field", "hold", "label", "window"]
        extra = {"labels": "l2", "label_per_entry": True}
    items = [_fe("fe", WALK_HOLDS, levels=WALK_LEVELS, pending_capacity=8.0, by=by,
                 change=change, window="w", **extra),
             _twin(WALK_HOLDS, levels=WALK_LEVELS, pending_capacity=8.0, by=by, window="w",
                   **extra)]
    sec = _section(field, items, quantities=_theta_q(1e-5, 40.0, 20.0), **top)
    store, _ = _drive(tmp_path / "run", sec, lats, lons=lons, zs=zs, statuses=st,
                      release_step=release)
    ds = open_statistics(str(store)).items["fe"]
    raw = _raw(store, "fe")
    assert int(raw["count"].sum()) > (100 if both_paths == "fast" else 4)
    if variant == "subset":
        assert ds["change_n"].dims == ("hold", "window")
        cnt = raw["count"].sum(axis=(1, 2))                    # over level, direction
        tot = raw["change_n"] + raw["change_invalid"] + raw["change_beyond"]
        assert np.array_equal(tot, cnt)
        assert ds["change_outside"].dims == ()
        assert int(raw["change_outside"]) == int(raw["count_outside"])
    else:
        assert ds["change_n"].dims == ds["count"].dims
        _balance(raw)
        if variant == "label_per_entry":
            assert ds["change_n"].dims == ("field", "hold", "label", "window")
            assert int(raw["change_outside"]) > 0
    # every confirmed event once: in a bin or outside
    assert (int((raw["change_n"] + raw["change_invalid"] + raw["change_beyond"]).sum())
            + int(raw["change_outside"].sum())
            == int(raw["count"].sum()) + int(raw["count_outside"].sum()))
    # some events have their pass and their decision in different windows (of three
    # steps from the start of the run)
    rows = _rows(store)
    conf = rows["kind"] == CONFIRMED
    t_pass = rows["g"] + rows["frac"]
    t_dec = rows["at_g"] + rows["at_frac"]
    split = conf & (np.floor(t_pass / 3.0) != np.floor(t_dec / 3.0)) & (t_dec % 3.0 != 0.0)
    assert split.any()


def test_change_sums_with_a_multi_layer_label_set(tmp_path, both_paths):
    lon_e = np.arange(_EDGES[0], _EDGES[1] + 0.5 * _EDGES[2], _EDGES[2])
    lon_c = 0.5 * (lon_e[:-1] + lon_e[1:])
    xx, yy = np.meshgrid(lon_c, lon_c)
    lab = np.stack([np.where(xx < 5.0, 0, 1), np.where(yy < 5.0, 1, -1)]).astype(np.int32)
    lpath = tmp_path / "lab2.nc"
    xr.Dataset({"label": (("layer", "lat", "lon"), lab)},
               coords={"lon": lon_c, "lat": lon_c}).to_netcdf(lpath)
    field = _write_lat_field(tmp_path / "lat.nc", lon_edges=_EDGES, lat_edges=_EDGES)
    lats, lons, zs, st, release = _walk(both_paths)
    items = [_fe("fe", WALK_HOLDS, levels=WALK_LEVELS, pending_capacity=8.0,
                 by=["hold", "label"], labels="l2")]
    sec = _section(field, items, quantities=_theta_q(1e-5, 40.0, 20.0),
                   labels={"l2": {"grid": "g", "file": str(lpath), "var": "label"}})
    store, _ = _drive(tmp_path / "run", sec, lats, lons=lons, zs=zs, statuses=st,
                      release_step=release)
    ds = open_statistics(str(store)).items["fe"]
    assert ds["change_n"].dims == ("hold", "layer", "label")
    assert ds["change_sum_thetao"].dims == ("hold", "layer", "label")
    assert ds["change_outside"].dims == ("layer",)
    raw = _raw(store, "fe")
    assert int(raw["count"].sum()) > 4
    tot = raw["change_n"] + raw["change_invalid"] + raw["change_beyond"]
    assert np.array_equal(tot, raw["count"])
    assert np.array_equal(raw["change_outside"], raw["count_outside"])
    assert int(raw["change_outside"][1]) > 0
    # an event adds once per layer: the layer totals agree
    assert (tot[:, 0, :].sum() + raw["change_outside"][0]
            == tot[:, 1, :].sum() + raw["change_outside"][1])


# ---------------------------------------------------------------------------
# Validity, beyond, rounding
# ---------------------------------------------------------------------------

def _nan_theta_at_the_decision_of_a(quantity, st, t):
    """thetao NaN for particle 0 at the end of step 4 (the decision of HAND_A)."""
    if quantity != "thetao" or t != 5 * DT:
        return None
    x = synth.linear_value(quantity, st.lon, st.lat, st.z, t)
    x = np.array(x, dtype=np.float64, copy=True)
    x[0] = np.nan
    return x


def test_change_invalid_on_a_nan_endpoint(tmp_path, lat_field, both_paths):
    q = dict(_theta_q(1e-5, 40.0, 10.0), so={"quantum": 1e-5, "max": 50.0},
             change_so={"max": 10.0})
    props = ("thetao", "so")
    items = [_fe("fe", HAND_HOLDS, props=props), _twin(HAND_HOLDS, props=props)]
    store, _ = _hand(tmp_path, lat_field, both_paths, [HAND_A, HAND_B], items, quantities=q,
                     sampler=_sampler_with(_nan_theta_at_the_decision_of_a))
    raw = _raw(store, "fe")
    rows = _rows(store)
    assert int(raw["count"].sum()) == 3
    assert int(raw["change_invalid"].sum()) == 1
    assert int(raw["change_n"].sum()) == 2
    assert np.array_equal(raw["change_n"] + raw["change_invalid"] + raw["change_beyond"],
                          raw["count"])
    props_s, quanta, imax, products = _quantities_of(store)
    want = _python_sums(rows, props_s, quanta, imax, products, raw["count"].shape)
    _assert_sums_equal(raw, want)
    # nothing of the invalid event in the sums: those of particle 1 alone
    b = rows["particle"] == 1
    want_so = sum(int(np.rint(a / 1e-5)) - int(np.rint(x / 1e-5))
                  for a, x in zip(rows["at_prop_so"][b], rows["x_prop_so"][b]))
    assert int(raw["change_sum_so"].sum()) == want_so


def test_change_beyond_counts_or_refuses(tmp_path, lat_field, both_paths):
    # a change bound of 0.05 degrees: the changes of particle 0 (about 0.28) are beyond
    q = _theta_q(1e-5, 40.0, 0.05)
    items = [_fe("fe", HAND_HOLDS), _twin(HAND_HOLDS)]
    store, _ = _hand(tmp_path / "count", lat_field, both_paths, [HAND_A, HAND_B], items,
                     quantities=q, beyond_max="count")
    raw = _raw(store, "fe")
    rows = _rows(store)
    props_s, quanta, imax, products = _quantities_of(store)
    want = _python_sums(rows, props_s, quanta, imax, products, raw["count"].shape)
    _assert_sums_equal(raw, want)
    assert int(raw["change_beyond"].sum()) >= 1
    assert np.array_equal(raw["change_n"] + raw["change_invalid"] + raw["change_beyond"],
                          raw["count"])
    with pytest.raises(ValueError, match=r"statistics item 'fe': quantity 'change_thetao' = "
                                         r"\S+ at step \d+ \(particle [01]\) is beyond its bound "
                                         r"max = 0\.05 \(i_max 5000\); valid: a larger "
                                         r"statistics\.quantities\.change_thetao\.max, or "
                                         r"statistics\.beyond_max: count"):
        _hand(tmp_path / "refuse", lat_field, both_paths, [HAND_A, HAND_B], items,
              quantities=q)


def _half_quanta(quantity, st, t):
    """thetao 0.125 (half a quantum of 0.25) up to t = 2 dt, 0.375 after."""
    if quantity != "thetao":
        return None
    return np.full(st.lon.shape, 0.125 if t <= 2 * DT else 0.375)


def test_change_rounding_uses_the_rounded_endpoints(tmp_path, lat_field, both_paths):
    # A: crossing in step 1 (thetao 0.125 at both ends), decision at the end of step 4
    # (0.375): rint(1.5) - rint(0.5) = 2 - 0 = 2, where rint((0.375 - 0.125) / 0.25) = 1
    q = {"thetao": {"quantum": 0.25, "max": 40.0}}
    store, _ = _hand(tmp_path, lat_field, both_paths, [HAND_A], [_fe("fe", HAND_HOLDS)],
                     quantities=q, sampler=_sampler_with(_half_quanta))
    raw = _raw(store, "fe")
    assert int(raw["change_n"].sum()) == 1
    assert int(raw["change_sum_thetao"].sum()) == 2
    assert int(raw["change_sum_thetao__thetao"].sum()) == 4


def _nan_and_huge(quantity, st, t):
    """At the end of step 4, particle 0: thetao NaN, so at 2**53 quanta."""
    if t != 5 * DT or quantity not in ("thetao", "so"):
        return None
    x = np.array(synth.linear_value(quantity, st.lon, st.lat, st.z, t), dtype=np.float64,
                 copy=True)
    x[0] = np.nan if quantity == "thetao" else 2.0 ** 53
    return x


def test_change_invalid_wins_over_beyond(tmp_path, lat_field, both_paths):
    q = {"thetao": {"quantum": 1e-3, "max": 40.0}, "so": {"quantum": 1.0, "max": 50.0}}
    props = ("thetao", "so")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        store, _ = _hand(tmp_path, lat_field, both_paths, [HAND_A, HAND_B],
                         [_fe("fe", HAND_HOLDS, props=props)], quantities=q,
                         sampler=_sampler_with(_nan_and_huge))
    raw = _raw(store, "fe")
    assert int(raw["change_invalid"].sum()) == 1
    assert int(raw["change_beyond"].sum()) == 0
    assert int(raw["change_n"].sum()) == 2


# ---------------------------------------------------------------------------
# Headroom, the reader, products by mode, weights
# ---------------------------------------------------------------------------

def test_change_sums_headroom_refusal(tmp_path, lat_field):
    # a change bound of 1e8 degrees in quanta of 1e-6: the square reaches 1e28
    q = _theta_q(1e-6, 40.0, 1.0e8)
    with pytest.raises(ValueError) as err:
        _hand(tmp_path, lat_field, "general", [HAND_A], [_fe("fe", HAND_HOLDS)], quantities=q)
    msg = str(err.value)
    assert "statistics item 'fe'" in msg
    assert "'change_sum_thetao__thetao'" in msg
    assert "statistics.quantities.thetao.quantum" in msg


def test_change_means_decoded_by_open_statistics(tmp_path, lat_field):
    lats, lons, zs, st, release = _walk("general")
    q = dict(_theta_q(1e-5, 40.0, 10.0), so={"quantum": 1e-5, "max": 50.0})
    never = {"offset": 3.0, "days": 0.0, "hold": "side", "candidate": "first", "log": True}
    items = [_fe("fe", WALK_HOLDS + [never], props=("thetao", "so"), levels=WALK_LEVELS,
                 pending_capacity=8.0, change={"products": [["thetao", "so"], ["so", "so"]]},
                 weighted=True)]
    sec = _section(lat_field, items, quantities=q, weights={"quantum": 0.5, "units": "kg"})
    w = np.array([1.0, 2.5, 0.5, 3.0, 1.5, 2.0])
    store, _ = _drive(tmp_path, sec, lats, lons=lons, zs=zs, statuses=st,
                      release_step=release, particle_weights=w)
    ds = open_statistics(str(store)).items["fe"]
    raw = _raw(store, "fe")
    n = raw["change_n"].astype(np.float64)
    assert (n > 0).any() and (n == 0).any()
    with np.errstate(invalid="ignore", divide="ignore"):
        mt = np.where(n > 0, raw["change_sum_thetao"] * 1e-5 / n, np.nan)
        ms = np.where(n > 0, raw["change_sum_so"] * 1e-5 / n, np.nan)
        mom = np.where(n > 0, raw["change_sum_thetao__so"] * 1e-5 * 1e-5 / n, np.nan)
    assert np.array_equal(ds["change_mean_thetao"].values, mt, equal_nan=True)
    assert np.array_equal(ds["change_mean_so"].values, ms, equal_nan=True)
    assert np.array_equal(ds["change_moment_thetao__so"].values, mom, equal_nan=True)
    assert np.array_equal(ds["change_cov_thetao__so"].values, mom - mt * ms, equal_nan=True)
    assert "change_moment_so__so" in ds and "change_cov_so__so" in ds
    assert "change_moment_thetao__thetao" not in ds
    assert ds["change_mean_thetao"].attrs.get("units") == "degC"
    assert ds["change_mean_thetao"].dims == ds["count"].dims
    nw = raw["change_n_weight"].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        wmt = np.where(nw > 0, raw["change_wsum_thetao"] * 1e-5 / nw, np.nan)
    assert np.array_equal(ds["change_wmean_thetao"].values, wmt, equal_nan=True)
    assert "change_wcov_thetao__so" in ds
    # the weight count twins come decoded like every weight array
    assert np.array_equal(ds["change_n_weight"].values, nw * 0.5)


def test_change_sums_weighted_twins(tmp_path, lat_field, both_paths):
    lats, lons, zs, st, release = _walk(both_paths)
    n_p = lats.shape[1]
    rng = np.random.default_rng(3)
    w = rng.integers(1, 9, n_p) * 0.5
    q = _theta_q(1e-5, 40.0, 10.0)
    items = [_fe("fe", WALK_HOLDS, levels=WALK_LEVELS, pending_capacity=8.0, weighted=True),
             _twin(WALK_HOLDS, levels=WALK_LEVELS, pending_capacity=8.0)]
    sec = _section(lat_field, items, quantities=q, weights={"quantum": 0.5, "units": "kg"})
    store, _ = _drive(tmp_path, sec, lats, lons=lons, zs=zs, statuses=st,
                      release_step=release, particle_weights=w)
    raw = _raw(store, "fe")
    rows = _rows(store)
    props_s, quanta, imax, products = _quantities_of(store)
    qp = np.rint(w / 0.5).astype(np.int64)
    want = _python_sums(rows, props_s, quanta, imax, products, raw["count"].shape,
                        weight=qp)
    _assert_sums_equal(raw, want)
    assert int(raw["change_n_weight"].sum()) > int(raw["change_n"].sum())
    assert np.array_equal(raw["change_n_weight"] + raw["change_invalid_weight"]
                          + raw["change_beyond_weight"], raw["weight"])
    assert np.array_equal(raw["change_outside_weight"], raw["count_outside_weight"])


@pytest.mark.parametrize("three_d", [True, False])
def test_change_products_default_follows_the_mode(tmp_path, lat_field, three_d):
    lats, lons, zs, st, release = _walk("general", three_d=three_d)
    q = _theta_q(1e-5, 40.0, 10.0)
    items = [_fe("fe", WALK_HOLDS, levels=WALK_LEVELS, pending_capacity=8.0)]
    store, _ = _drive(tmp_path, _section(lat_field, items, quantities=q), lats, lons=lons,
                      zs=zs, statuses=st, release_step=release, three_d=three_d)
    ds = open_statistics(str(store)).items["fe"]
    props, _quanta, _imax, products = _quantities_of(store)
    if three_d:
        assert props == ["thetao", "z"]
        assert products == [("thetao", "thetao"), ("z", "z")]
        assert "change_sum_z__z" in ds and "change_sum_z" in ds
        assert ds.attrs["change_quantities"]["z"] == {"quantum": 2.0, "max": 24000.0,
                                                      "units": "m"}
    else:
        assert props == ["thetao"]
        assert products == [("thetao", "thetao")]
        assert not any("z" in name.split("_") for name in ds.data_vars)
        assert "change_sum_z__z" not in ds
    assert ds.attrs["change_quantities"]["thetao"]["max"] == 10.0
    assert int(ds["change_n"].sum()) > 4


# ---------------------------------------------------------------------------
# Change sums that log nothing; the three merges
# ---------------------------------------------------------------------------

def _real_run(tmp_path, lat_field, name, items, quantities):
    """``run_single_realization`` of three particles on the 2-D case with scalars."""
    from kelp.tracking import run_single_realization

    case = synth.case_2d(n_time=14, u=0.0, v=0.8, scalars=True)
    mode = dataclasses.replace(case.mode, sample_vars=["thetao"])
    init = make_state(np.array([5.0, 5.0, 5.2]), np.array([4.95, 4.98, 4.9]))
    num = NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)
    sec = _section(lat_field, items, quantities=quantities, variables=("thetao",))
    sec["output_path"] = str(tmp_path / f"{name}_stats.zarr")
    cfg = AppConfig(mode=mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                    statistics=parse_statistics(sec, tmp_path))
    stats = build_statistics_set(cfg, case.mesh, case.ds, n_particles=3,
                                 particle_offset=0, planned_steps=10)
    stats.preflight(state=init, mesh=case.mesh, mode=mode, numerics=num, ds=case.ds,
                    sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                    n_time_total=14, on_exhausted="stop", temporal_interp=True, dt=DT,
                    direction=1, start_step_i=0, n_steps=10, particle_offset=0,
                    realization_id=0)
    run_single_realization(case.mesh, case.ds, case.reader, init, mode, num,
                           start_time_idx=0, n_steps=10, n_time_total=14,
                           temporal_interp=True, file_times=case.file_times,
                           file_dt=case.file_dt, sample_vars=["thetao"], stats=stats)
    return Path(sec["output_path"])


@pytest.mark.parametrize("logged", ["none", "one"])
def test_change_sums_without_log_or_stream_samples_every_hold(tmp_path, lat_field, logged):
    q = _theta_q(1e-5, 40.0, 10.0)
    # a hold decided at the scan, a pass hold decided at once; an offset hold whose
    # passes are decided at level crossings and returns
    holds = [{"offset": 0.05, "days": 2.0 / 24.0, "hold": "side", "candidate": "first",
              "log": logged == "one"},
             {"offset": 0.0, "days": 0.0, "hold": "side", "candidate": "first", "log": False},
             {"offset": 0.05, "days": 1.0 / 24.0, "hold": "offset", "candidate": "any",
              "log": False}]
    fe = _fe("fe", holds, log=logged == "one", levels=(5.0, 5.1), pending_capacity=8.0)
    store = _real_run(tmp_path, lat_field, "only", [fe], q)
    twin = _real_run(tmp_path, lat_field, "twin",
                     [_twin(holds, levels=(5.0, 5.1), pending_capacity=8.0)], q)
    raw = _raw(store, "fe")
    rows = _rows(twin)
    props_s, quanta, imax, products = _quantities_of(store)
    want = _python_sums(rows, props_s, quanta, imax, products, raw["count"].shape)
    _assert_sums_equal(raw, want)
    assert int(raw["change_invalid"].sum()) == 0
    assert int(raw["count"].sum()) == int((rows["kind"] == CONFIRMED).sum())
    # every hold has confirmed events, each with a finite change
    per_hold = raw["change_n"].sum(axis=(1, 2))
    assert (per_hold > 0).all(), per_hold.tolist()


def _with_change_sums(monkeypatch):
    """The configured case of ``tests/test_statistics_format2_chain.py`` with
    ``change_sums`` on its ``field_events`` item."""
    from tests import test_statistics_format2_chain as f2

    base = f2._section

    def section(*args, **kw):
        sec = base(*args, **kw)
        for item in sec["items"]:
            if item["type"] == "field_events":
                item["change_sums"] = {"by": ["hold", "window"]}
                item["weighted"] = True
        return sec

    monkeypatch.setattr(f2, "_section", section)
    return f2


def _assert_change_present(store: Path) -> None:
    raw = _raw(store, "fronts")
    assert int(raw["change_n"].sum()) > 0
    assert "change_sum_thetao__thetao" in raw and "change_wsum_thetao" in raw


@pytest.mark.chain
def test_change_sums_add_over_legs_shards_and_jobs(tmp_path, monkeypatch):
    from tests import _stats_chain as chain

    f2 = _with_change_sums(monkeypatch)
    cfg = f2._load(f2._make_case(tmp_path / "base"))
    whole = f2._run_cfg(f2._variant(cfg, tmp_path / "whole.nc"))
    _assert_change_present(whole)
    files = f2._split(Path(cfg.data.inicloud), 2, tmp_path / "sh")
    shards = [f2._run_cfg(f2._variant(cfg, tmp_path / f"s{i}.nc", inicloud=f))
              for i, f in enumerate(files)]
    f2.assert_content_equal(f2._merge(shards[::-1], tmp_path / "m_sh.zarr", "shards"), whole,
                            label="shards")
    out = chain.run_legs(cfg, tmp_path / "legs", every=f2.LEG_CUT)
    legs = [Path(s) for s in out["stores"]]
    assert len(legs) == 2
    f2.assert_content_equal(f2._merge(legs[::-1], tmp_path / "m_legs.zarr", "legs"), whole,
                            label="legs")

    seeds = [(3.60, 4.45, 0, 1.0), (3.80, 4.95, 7200, 1.25), (4.00, 5.45, 0, 0.5),
             (4.20, 4.65, 3600, 2.0), (4.40, 5.15, 0, 0.75), (4.60, 5.55, 7200, 1.5),
             (4.10, 4.35, 0, 0.0), (4.50, 4.85, 0, 1.0), (4.80, 5.30, 3600, 0.5),
             (5.00, 4.75, 0, 1.75), (6.79, 4.39, 0, 1.0), (6.81, 4.89, 0, 0.75),
             (6.77, 5.39, 0, 0.5)]
    n_p, rebase, n_total = len(seeds), 24, 44
    base = f2._load(f2._make_case(tmp_path / "jbase", n_steps=n_total, n_time=n_total + 4,
                                  diffusion=False, beaching="on_failure", seeds=seeds,
                                  oscillating_v=True, n_pulses=2,
                                  pulse_interval=12 * 3600.0))
    base = dataclasses.replace(base, time=dataclasses.replace(base.time, start_date=None,
                                                              start_time_idx=0))
    j0 = f2._run_cfg(f2._variant(base, tmp_path / "j0.nc", job=0))
    j1 = f2._run_cfg(f2._variant(base, tmp_path / "j1.nc", job=1, start_time_idx=rebase,
                                 n_steps=n_total - rebase))
    combined = f2._run_cfg(f2._variant(base, tmp_path / "comb.nc", n_pulses=4))
    _assert_change_present(combined)
    merged = f2._merge([j1, j0], tmp_path / "m_jobs.zarr", "jobs")
    f2.assert_content_equal(merged, combined,
                            particle_map=lambda job, p: np.where(job == 0, p, 2 * n_p + p),
                            label="jobs")
