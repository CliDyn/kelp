"""Configured runs with the module statuses SURFACED, SETTLED and RETIRED, end to end.

Nothing in this version of KELP sets a status 6-8, so the runs below put them
in place with the test injector (``tests._module_probe.inject_statuses``),
which stands in for the module code of a later version: rules of the
positions alone, as pairs ``(status, select)`` from ALIVE and as triples
``(status, select, source)`` from another status (SURFACED -> ALIVE, SETTLED
-> ALIVE, SURFACED -> SETTLED, SURFACED -> RETIRED).  The runs declare the
statuses through their ``modules`` section (the test module
``tests._module_probe.Outcomes``) and track failure reasons.

Two cases:

* the 3-D z-level case of the golden status stores
  (``tests._gen_golden_stores._status_yaml``: RK2, depth beaching on a falling
  and rising tide, a maximum age of six steps) with ten seeds of their own,
  each the subject of one rule, run once for the module (:func:`run3d`);
  every statistic of the store is compared with the same quantity formed
  from the run's own trajectory statuses and positions;
* the flat 2-D case (``tests._stats_synth.case_2d_yaml``) for resume, shards,
  jobs merges, realizations, ``kelp info`` and the two-pass groups workflow.

Each test names the direct test of the same rule (a set driven by hand) it
mirrors and, in its docstring, the faulty implementation (mutant) that turns
it red.
"""
from __future__ import annotations

import copy
import dataclasses
import io
import shutil
import sys
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import yaml

from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason as R
from kelp.engine import registry
from tests import _resume_helpers as rh
from tests._info_refusal import refusal
from tests._module_probe import Outcomes, inject_statuses
from tests._status_stats import ALL_THREE, GRID, SURFACED_ONLY

REPO = Path(__file__).resolve().parents[1]
ALIVE, BEACHED, OUTSIDE, NOT_RELEASED = int(S.ALIVE), int(S.BEACHED), int(S.OUTSIDE), int(S.NOT_RELEASED)
EXPIRED, SURFACED, SETTLED, RETIRED = int(S.EXPIRED), int(S.SURFACED), int(S.SETTLED), int(S.RETIRED)
NAMES = {ALIVE: "alive", BEACHED: "beached", OUTSIDE: "outside", NOT_RELEASED: "not_released",
         EXPIRED: "expired", SURFACED: "surfaced", SETTLED: "settled", RETIRED: "retired"}
CODES = {v: k for k, v in NAMES.items()}
MOBILE = (ALIVE, SURFACED)
IMMOBILE = (BEACHED, SETTLED)
DT = 3600.0


def _days(steps: int) -> float:
    return steps * DT / 86400.0


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with :class:`Outcomes` and no other runtime module."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(Outcomes)
    return monkeypatch


def _box(lon0, lon1, lat0, lat1):
    """A selection of the positions inside ``[lon0, lon1) x [lat0, lat1)``."""
    def select(lon, lat, z):
        lon, lat = np.asarray(lon), np.asarray(lat)
        return (lon >= lon0) & (lon < lon1) & (lat >= lat0) & (lat < lat1)
    return select


def _never(lon, lat, z):
    return np.zeros(np.shape(lon), dtype=bool)


# ---------------------------------------------------------------------------
# the trajectory, read back, and the step states it implies
# ---------------------------------------------------------------------------

def _traj(path) -> dict:
    """The records ``(particle, record)`` of a trajectory store and the
    release positions; record ``g`` is the post-hook state of global step
    ``g`` (``output_freq`` 1)."""
    import xarray as xr
    with xr.open_dataset(str(path), decode_times=False) as ds:
        out = {k: np.asarray(ds[k].values) for k in ("status", "lon", "lat", "z")}
        out["reason"] = (np.asarray(ds["failure_reason"].values)
                         if "failure_reason" in ds else None)
        for k in ("release_lon", "release_lat", "release_z"):
            out[k] = np.asarray(ds[k].values)
    return out


def _steps(tr):
    """One dict per global step ``g``: the pre-step state (the previous
    record, NOT_RELEASED turned ALIVE where the particle is released in the
    step, the release position for a particle released in the step) and the
    post-hook state (record ``g``), each status, position and reason."""
    st = tr["status"]
    n_p, n_g = st.shape
    prev = np.full(n_p, NOT_RELEASED, dtype=st.dtype)
    p_lon, p_lat, p_z = tr["release_lon"], tr["release_lat"], tr["release_z"]
    for g in range(n_g):
        s1 = st[:, g]
        released = (prev == NOT_RELEASED) & (s1 != NOT_RELEASED)
        s0 = np.where(released, ALIVE, prev)
        lon0 = np.where(released, tr["release_lon"], p_lon)
        lat0 = np.where(released, tr["release_lat"], p_lat)
        z0 = np.where(released, tr["release_z"], p_z)
        yield {"g": g, "s0": s0, "s1": s1, "lon0": lon0, "lat0": lat0, "z0": z0,
               "lon1": tr["lon"][:, g], "lat1": tr["lat"][:, g], "z1": tr["z"][:, g],
               "r1": None if tr["reason"] is None else tr["reason"][:, g]}
        prev, p_lon, p_lat, p_z = s1, tr["lon"][:, g], tr["lat"][:, g], tr["z"][:, g]


def _eligible(step):
    """The crossing eligibility of a step from the trajectory: pre-step
    status mobile, post-hook status not OUTSIDE (nor NOT_RELEASED), and moved
    (an expiring particle keeps its position; its record is NaN)."""
    s0, s1 = step["s0"], step["s1"]
    ok = np.isin(s0, MOBILE) & np.isin(s1, (ALIVE, BEACHED, EXPIRED, SURFACED, SETTLED, RETIRED))
    ok &= s1 != EXPIRED
    moved = ((step["lon0"] != step["lon1"]) | (step["lat0"] != step["lat1"])
             | (step["z0"] != step["z1"]))
    return ok & moved


def _transitions(tr, names):
    """``{transition name: {reason: count}}`` of the pairs ``names`` lists,
    counted from the trajectory (a change of status in a step)."""
    pairs = {}
    for name in names:
        a, b = name.split("_to_")
        pairs[(CODES[a], CODES[b])] = name
    out = {name: {} for name in names}
    for step in _steps(tr):
        for p in np.flatnonzero(step["s0"] != step["s1"]):
            key = (int(step["s0"][p]), int(step["s1"][p]))
            if key in pairs:
                r = 0 if step["r1"] is None else int(step["r1"][p])
                out[pairs[key]][r] = out[pairs[key]].get(r, 0) + 1
    return out


def _end_record(tr, labels):
    """The end record of every particle replayed from the trajectory by the
    rule of the end record: a change into a status outside the mobile set
    (from a released particle) writes ``end_n = g + 1``, the code of the
    status's label, the reason and the post-hook position; a change from
    the immobile set into the mobile set clears it and counts a
    resuspension; ALIVE <-> SURFACED does nothing."""
    n_p = tr["status"].shape[0]
    end_n = np.full(n_p, -1, dtype=np.int64)
    code = np.zeros(n_p, dtype=np.int64)
    reason = np.zeros(n_p, dtype=np.int64)
    lon = np.full(n_p, np.nan)
    resusp = np.zeros(n_p, dtype=np.int64)
    for step in _steps(tr):
        s0, s1 = step["s0"], step["s1"]
        for p in np.flatnonzero(s0 != s1):
            a, b = int(s0[p]), int(s1[p])
            if b not in MOBILE and a != NOT_RELEASED:
                end_n[p] = step["g"] + 1
                code[p] = labels.index(NAMES[b])
                reason[p] = 0 if step["r1"] is None else int(step["r1"][p])
                lon[p] = step["lon1"][p]
            elif a in IMMOBILE and b in MOBILE:
                end_n[p], code[p], reason[p], lon[p] = -1, 0, 0, np.nan
                resusp[p] += 1
    return {"end_n": end_n, "end_status": code, "end_reason": reason, "end_lon": lon,
            "resuspensions": resusp}


# ---------------------------------------------------------------------------
# the 3-D case
# ---------------------------------------------------------------------------

#: Ten seeds ``(lon, lat, z)``, all released at step 0, each the subject of
#: the rules of its own box (the flow carries them about 0.0075 degrees east
#: per step; the strip of 1 m depth at 5.5 E dries from step 2 to 4):
#:
#: 0. ``a`` SURFACED at step 0, drifts across the meridian 4.99 E (step 1)
#:    and the cell face 5.0 E (step 2) as SURFACED, expires at step 6;
#: 1. ``b`` SURFACED at step 0, back to ALIVE at step 1 (a triple);
#: 2. ``c`` SETTLED at step 0, ALIVE again at step 1 (a triple), SETTLED at
#:    step 2, ALIVE at step 3: two ends cleared, two resuspensions;
#: 3. ``d`` RETIRED at step 2;
#: 4. ``e`` SURFACED at step 0, SETTLED at step 1 (a triple), for good;
#: 5. ``f`` SURFACED at step 0, RETIRED at step 1 (a triple);
#: 6. ``g`` SURFACED at step 0 in the drying strip, BEACHED at step 2,
#:    resuspended at step 5 and SURFACED again in the same step, expires;
#: 7. ``h`` SURFACED at step 0 at the east edge, leaves the mesh at step 2;
#: 8. ``i`` ALIVE until it expires;
#: 9. ``j`` ALIVE in the strip: BEACHED at step 2, ALIVE at step 5, expires.
SEEDS3D = [(4.98, 4.60, 5.0), (4.70, 4.80, 5.0), (4.70, 5.00, 20.0), (4.70, 5.20, 20.0),
           (4.70, 5.40, 5.0), (4.85, 4.70, 5.0), (5.30, 4.60, 0.3), (5.97, 4.90, 5.0),
           (4.60, 5.30, 20.0), (5.30, 5.30, 0.5)]
P3D = len(SEEDS3D)
STEPS3D = 11
MAX_AGE3D = 6
#: Snapshot ages (steps): before, at and after most injections and the expiry.
AGES3D = (2, 4, 7)
_A = _box(4.90, 5.10, 4.55, 4.65)
_B = (4.65, 4.80, 4.75, 4.85)
_C = (4.65, 4.80, 4.95, 5.05)
_D = (4.65, 4.80, 5.15, 5.25)
_E = (4.65, 4.80, 5.35, 5.45)
_F = (4.80, 4.95, 4.65, 4.75)
#: The rules of the 3-D case, in order (the first that selects a particle wins).
RULES3D = [
    ("surfaced", _A),
    ("surfaced", _box(_B[0], 4.712, *_B[2:])),
    ("alive", _box(4.712, _B[1], *_B[2:]), "surfaced"),
    ("settled", _box(_C[0], 4.72, *_C[2:])),
    ("alive", _box(*_C), "settled"),
    ("retired", _box(4.72, _D[1], *_D[2:])),
    ("surfaced", _box(_E[0], 4.712, *_E[2:])),
    ("settled", _box(4.712, _E[1], *_E[2:]), "surfaced"),
    ("surfaced", _box(_F[0], 4.862, *_F[2:])),
    ("retired", _box(4.862, _F[1], *_F[2:]), "surfaced"),
    ("surfaced", _box(5.25, 5.45, 4.55, 4.65)),
    ("surfaced", _box(5.90, 6.10, 4.85, 4.95)),
]
#: Source and destination boxes of the at-age connectivity.
BOXES3D = {"west": [4.0, 5.0, 4.0, 6.0], "east": [5.0, 6.0, 4.0, 6.0]}
#: The section line (a meridian at 4.99 E, 4.5-4.7 N) only seed ``a`` crosses.
LINE3D = {"name": "m499", "coords": [[4.99, 4.5], [4.99, 4.7]]}
HORIZON = 2.5


def _snap(name, status=None, *, ages=AGES3D, per_particle=True):
    item = {"name": name, "type": "snapshots", "grid": "g", "by": ["cell"],
            "ages_days": [_days(a) for a in ages], "per_particle": per_particle}
    if status is not None:
        item["status"] = status
    return item


#: The statistics section of the 3-D case: every item that reads the status.
SECTION3D = {
    "grids": {"g": {"lonlat": {"lon": [4.0, 6.0, 0.5], "lat": [4.0, 6.0, 0.5]}}},
    "windows": {"q": {"every_days": 0.125, "origin": "2001-01-31T00:00"}},
    "end_record": True,
    "items": [
        {"name": "bgt", "type": "budget", "window": "q", "by": ["window"]},
        {"name": "alive", "type": "counts", "grid": "g", "by": ["cell"]},
        {"name": "surf", "type": "counts", "grid": "g", "by": ["cell"], "status": ["surfaced"]},
        {"name": "mobile", "type": "counts", "grid": "g", "by": ["cell"],
         "status": ["alive", "surfaced"]},
        {"name": "wet", "type": "counts", "grid": "g", "by": ["cell"],
         "status": "alive_and_beached"},
        {"name": "lost", "type": "failures", "grid": "g", "by": ["cell"]},
        _snap("sa"),
        _snap("sas", ["alive", "surfaced"]),
        _snap("sab", "alive_and_beached"),
        {"name": "sec", "type": "crossings", "by": ["line", "direction"], "per_particle": True,
         "first_of_set": True, "lines": {"inline": [LINE3D]}},
        {"name": "h", "type": "horizon_crossings", "depth": HORIZON, "by": ["direction"]},
        {"name": "faces", "type": "face_transports", "grid": "g", "faces": ["east", "north"]},
        {"name": "zs", "type": "sums", "grid": "g", "by": ["cell"], "quantities": ["z"]},
    ],
}


def _run3d(workdir, *, rules=RULES3D, modules=ALL_THREE, section=SECTION3D):
    """The 3-D case in ``workdir`` (resume mode through the CLI, NetCDF),
    inside its own registry sandbox and injector; returns the paths of the
    trajectory and the statistics store."""
    from tests import _gen_golden_stores as gen
    workdir = Path(workdir)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(registry, "_RUNTIME_MODULES", {})
        registry.register_module(Outcomes)
        inject_statuses(mp, rules)
        beach = {**gen._STATUS_BEACH, "criteria": ["depth"]}
        cfg = gen._status_yaml(workdir, stats=section, modules=modules, seeds=SEEDS3D,
                               pulsed=False, numerics={"beaching": beach})
        doc = yaml.safe_load(cfg.read_text())
        doc["time"]["max_age_days"] = _days(MAX_AGE3D)
        cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
        rh.uncut(cfg)
    return {"cfg": cfg, "traj": workdir / "out.nc", "stats": workdir / "out_stats.zarr"}


@pytest.fixture(scope="module")
def run3d(tmp_path_factory):
    """The 3-D case with :data:`RULES3D`, run once: ``{"cfg", "traj",
    "stats", "tr" (the trajectory), "res" (the opened store)}``."""
    from kelp.statistics.read import open_statistics
    paths = _run3d(tmp_path_factory.mktemp("run3d"))
    paths["tr"] = _traj(paths["traj"])
    paths["res"] = open_statistics(str(paths["stats"]))
    return paths


def _window_of_step(item) -> np.ndarray:
    """The window index of every step end, from ``steps_in_window`` (the
    windows hold consecutive step ends)."""
    n = np.asarray(item["steps_in_window"].values, dtype=np.int64)
    return np.repeat(np.arange(n.size), n)


def _cell(lon, lat):
    """The flat cell of the 3-D case's grid (4-6 E x 4-6 N, 0.5 degrees)."""
    return (np.floor((np.asarray(lat) - 4.0) / 0.5).astype(int) * 4
            + np.floor((np.asarray(lon) - 4.0) / 0.5).astype(int))


# ---------------------------------------------------------------------------
# the 3-D run: every item against its own trajectory
# ---------------------------------------------------------------------------

def test_run_holds_every_injected_change(run3d):
    """The run holds what the rules are for (a guard of the case itself):
    the trajectory statuses of :data:`SEEDS3D` as listed there."""
    st = run3d["tr"]["status"]
    want = [
        [6, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5],
        [6, 1, 1, 1, 1, 1, 5, 5, 5, 5, 5],
        [7, 1, 7, 1, 7, 1, 5, 5, 5, 5, 5],
        [1, 1, 8, 8, 8, 8, 8, 8, 8, 8, 8],
        [6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7],
        [6, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8],
        [6, 6, 2, 2, 2, 6, 5, 5, 5, 5, 5],
        [6, 6, 3, 3, 3, 3, 3, 3, 3, 3, 3],
        [1, 1, 1, 1, 1, 1, 5, 5, 5, 5, 5],
        [1, 1, 2, 2, 2, 1, 5, 5, 5, 5, 5],
    ]
    assert st.tolist() == want


def test_run_budget_row_sums(run3d):
    """``budget`` by window (mirrors the hand-driven
    ``test_budget_row_sum_with_module_statuses``): the ``status`` axis is
    ``not_released alive beached outside expired surfaced settled retired``;
    per window and status the count is the number of step ends of that
    status in the window's steps (read from the trajectory), so every
    window's row sum is ``P`` times its sampled step ends and nothing falls
    to ``outside``.

    Mutants: the 1.3.1 axis (statuses 6-8 routed to ``outside``): red; the
    lookup table of six codes: red; ``declared`` not set on the item: red."""
    b = run3d["res"].items["bgt"]
    labels = [str(s) for s in b["status"].values]
    assert labels == ["not_released", "alive", "beached", "outside", "expired", "surfaced",
                      "settled", "retired"]
    st = run3d["tr"]["status"]
    win = _window_of_step(b)
    assert win.size == STEPS3D
    want = np.zeros((int(b.sizes["window"]), len(labels)), dtype=np.int64)
    for g in range(STEPS3D):
        for code in st[:, g]:
            want[win[g], labels.index(NAMES[int(code)])] += 1
    np.testing.assert_array_equal(b["count"].values, want)
    np.testing.assert_array_equal(b["count"].values.sum(axis=1),
                                  P3D * b["steps_in_window"].values)
    assert int(b["outside"].values) == 0
    assert all(want[:, labels.index(n)].sum() > 0 for n in ("surfaced", "settled", "retired"))


def test_run_failures_transitions(run3d):
    """``failures`` by cell (mirrors ``test_failures_module_transitions``): the
    ``transition`` axis for SURFACED, SETTLED and RETIRED with a maximum age,
    and per transition and reason the count of the changes read from the
    trajectory statuses and reasons: ``alive_to_surfaced``,
    ``surfaced_to_alive`` (a triple), ``surfaced_to_beached`` (the drying
    strip), ``surfaced_to_outside`` (the east edge), ``surfaced_to_expired``
    (under reason 0), ``alive_to_settled``, ``alive_to_retired``,
    ``surfaced_to_settled`` and ``surfaced_to_retired`` (triples), each at
    least once, binned at the post-hook cell; ``beached_to_surfaced`` (a
    resuspension and a SURFACED rule in one step) is no listed pair.

    Mutants: ``surfaced_to_settled`` and ``surfaced_to_retired`` left out of
    the transitions: red; ``reason0`` for ``reason1``: red; the 1.3.1 list:
    red."""
    f = run3d["res"].items["lost"]
    names = [str(t) for t in f["transition"].values]
    assert names == ["alive_to_beached", "alive_to_outside", "beached_to_alive",
                     "alive_to_expired", "beached_to_expired",
                     "alive_to_surfaced", "surfaced_to_alive", "surfaced_to_beached",
                     "surfaced_to_outside", "surfaced_to_expired",
                     "alive_to_settled", "surfaced_to_settled",
                     "alive_to_retired", "surfaced_to_retired"]
    tr = run3d["tr"]
    want = _transitions(tr, names)
    got = f["count"].values                                   # (cell, transition, reason)
    for k, name in enumerate(names):
        per_reason = {r: int(got[:, k, r].sum()) for r in range(got.shape[2])
                      if got[:, k, r].sum()}
        assert per_reason == want[name], (name, per_reason, want[name])
    assert int(f["outside"].values) == 0
    for name in ("alive_to_surfaced", "surfaced_to_alive", "surfaced_to_beached",
                 "surfaced_to_outside", "surfaced_to_expired", "alive_to_settled",
                 "alive_to_retired", "surfaced_to_settled", "surfaced_to_retired"):
        assert sum(want[name].values()) >= 1, name
    assert set(want["surfaced_to_expired"]) == {0}
    # binned at the post-hook cell: the retirement of seed d at step 2
    k = names.index("alive_to_retired")
    cell = int(_cell(tr["lon"][3, 2], tr["lat"][3, 2]))
    assert int(got[cell, k, :].sum()) == 1
    # a change no pair lists: BEACHED -> SURFACED of seed g at step 5
    assert tr["status"][6, 4] == BEACHED and tr["status"][6, 5] == SURFACED


def test_run_snapshots_and_end_record(run3d):
    """``snapshots`` at the ages 2, 4 and 7 steps (mirrors
    ``test_snapshots_row_sum_with_module_statuses``, ``test_snapshot_codes_by_list``
    and ``test_end_record_module_ends``): per age the row sum ``count +
    outside + ended.sum`` is every particle, and ``count`` and each ``ended``
    column equal the trajectory statuses at the age (record ``age - 1``) under
    ``alive``, ``[alive, surfaced]`` and ``alive_and_beached``; the positions
    table codes are the positions of those statuses in ``position_states``.
    The end record replays from the trajectory: seed d RETIRED at step 2 has
    ``end_n == 3`` and the code of ``retired`` in ``end_status_codes``; the
    end of seed c is cleared at each SETTLED -> ALIVE (a triple), three
    resuspensions, before it expires at step 6 (``end_n == 7``); ALIVE <->
    SURFACED writes no end.

    Mutants: the nested ``where`` of four codes (6-8 get code 0): red;
    ``end_state`` without the declared statuses the set does not name: red;
    the counted set from ``str(option)``: red; ``end_n = g``: red; literal end
    codes 1/2/3: red; ALIVE -> SURFACED as an end: red."""
    res, tr = run3d["res"], run3d["tr"]
    st = tr["status"]
    sets = {"sa": ("alive",), "sas": ("alive", "surfaced"), "sab": ("alive", "beached")}
    for item, named in sets.items():
        ds = res.items[item]
        ends = [str(e) for e in ds["end_state"].values]
        declared_unnamed = [n for n in ("surfaced", "settled", "retired") if n not in named]
        assert ends == ["beached", "outside", "expired"] + declared_unnamed, item
        states = list(res.items[item].attrs["position_states"])
        assert states == ["not_reached", "alive", "beached", "outside", "expired", "surfaced",
                          "settled", "retired"]
        table = res.table(item)
        for k, age in enumerate(AGES3D):
            at = st[:, age - 1]
            names = [NAMES[int(c)] for c in at]
            assert int(ds["count"].values[:, k].sum()) == sum(n in named for n in names), item
            assert int(ds["outside"].values[k]) == 0          # every position in the grid
            for j, e in enumerate(ends):
                want = 0 if e in named else names.count(e)
                assert int(ds["ended"].values[k, j]) == want, (item, age, e)
            row = (int(ds["count"].values[:, k].sum()) + int(ds["outside"].values[k])
                   + int(ds["ended"].values[k].sum()))
            assert row == P3D, (item, age)
            assert table["state"].values[:, k].tolist() == [states.index(n) for n in names]
    # the three ages hold a module status each
    assert {NAMES[int(c)] for c in st[:, np.array(AGES3D) - 1].ravel()} >= {
        "surfaced", "settled", "retired", "expired", "beached", "outside"}

    labels = list(res.attrs["end_status_codes"])
    assert labels == ["none", "beached", "outside", "expired", "settled", "retired"]
    want = _end_record(tr, labels)
    s = res.table("_set")
    for col in ("end_n", "end_status", "end_reason", "resuspensions"):
        assert s[col].values.tolist() == want[col].tolist(), col
    finite = np.isfinite(want["end_lon"])
    np.testing.assert_array_equal(s["end_lon"].values[finite], want["end_lon"][finite])
    assert int(s["end_n"].values[3]) == 3 and labels[int(s["end_status"].values[3])] == "retired"
    assert int(s["resuspensions"].values[2]) == 3
    assert int(s["end_n"].values[2]) == 7 and labels[int(s["end_status"].values[2])] == "expired"
    assert labels[int(s["end_status"].values[4])] == "settled"
    assert labels[int(s["end_status"].values[5])] == "retired"


def test_run_counts_and_sums(run3d):
    """``counts`` with ``[alive, surfaced]`` equals the sum of the items
    ``alive`` and ``[surfaced]`` per cell, and each equals the step ends of
    its statuses per post-hook cell in the trajectory; ``sums`` of ``z``
    counts the post-hook ALIVE step ends only, never a SURFACED one (mirrors
    ``test_counts_status_lists`` and ``test_sums_skip_module_statuses``).

    Mutants: the option read with ``str(...)`` (a list counts ALIVE only):
    red; SURFACED added to the statuses ``sums`` keeps: red."""
    items, tr = run3d["res"].items, run3d["tr"]
    st, lon, lat = tr["status"], tr["lon"], tr["lat"]

    def by_cell(codes):
        out = np.zeros(16, dtype=np.int64)
        for p, g in zip(*np.nonzero(np.isin(st, codes))):
            out[_cell(lon[p, g], lat[p, g])] += 1
        return out
    np.testing.assert_array_equal(items["alive"]["count"].values, by_cell([ALIVE]))
    np.testing.assert_array_equal(items["surf"]["count"].values, by_cell([SURFACED]))
    np.testing.assert_array_equal(items["mobile"]["count"].values,
                                  items["alive"]["count"].values + items["surf"]["count"].values)
    np.testing.assert_array_equal(items["wet"]["count"].values, by_cell([ALIVE, BEACHED]))
    assert int(items["surf"]["count"].values.sum()) > 0
    np.testing.assert_array_equal(items["zs"]["n"].values, by_cell([ALIVE]))


def test_run_crossings_of_surfaced(run3d):
    """Seed a, SURFACED from step 0, crosses the meridian 4.99 E in step 1 and
    the cell face 5.0 E in step 2: one crossing of the line (its first line
    reached at step 1) and one eastward face crossing; the face divergence of
    every cell equals the step starts minus the step ends of the eligible
    steps read from the trajectory (pre-step ALIVE or SURFACED, post-hook not
    OUTSIDE, moved); the ALIVE -> SURFACED steps from about 4.5 m to the
    surface cross the 2.5 m horizon upward (mirrors
    ``test_crossing_eligibility_mobile``).

    Mutants: the pre-step rule ``== ALIVE`` (no crossing of a SURFACED
    particle): red; the post-hook set of 1.3.1 (no ALIVE -> SURFACED crossing
    of the horizon): red."""
    from kelp.statistics.analysis import face_divergence
    res, tr = run3d["res"], run3d["tr"]
    sec = res.items["sec"]
    assert int(sec["count"].values.sum()) == 1
    table = res.table("sec")
    assert table["first_hit_g"].values.tolist() == [1] + [-1] * (P3D - 1)
    assert tr["status"][0, 0] == SURFACED and tr["status"][0, 1] == SURFACED
    assert tr["lon"][0, 0] < 4.99 < tr["lon"][0, 1]

    div = np.zeros((4, 4), dtype=np.int64)
    up = down = 0
    for step in _steps(tr):
        ok = _eligible(step)
        for p in np.flatnonzero(ok):
            c0 = _cell(step["lon0"][p], step["lat0"][p])
            c1 = _cell(step["lon1"][p], step["lat1"][p])
            div[c0 // 4, c0 % 4] += 1
            div[c1 // 4, c1 % 4] -= 1
            z0, z1 = step["z0"][p], step["z1"][p]
            up += int(z1 < HORIZON < z0)
            down += int(z0 < HORIZON < z1)
    got = face_divergence(res, "faces")["divergence"].values
    np.testing.assert_array_equal(got, div)
    faces = res.items["faces"]
    assert int(faces["east"].values.sum()) == 1 and int(np.abs(faces["east"].values).sum()) == 1
    assert res.items["h"]["count"].values.tolist() == [down, up]
    assert up == 5


def test_run_connectivity_row_sums(run3d):
    """``connectivity(kind='at_age')`` on the positions tables of
    ``alive_and_beached`` and ``[alive, surfaced]`` at every age (mirrors
    ``test_partition_alive_and_beached`` and
    ``test_partition_named_module_status``): per source box the row sum
    ``count + ended + not_reached`` is the number of particles released
    there; ``count`` holds exactly the particles whose status at the age the
    set counts (BEACHED stays in ``ended`` under ``alive_and_beached``) and
    each ``ended`` column the particles of its status.

    Mutants: the literal codes 1 / 2 / 3 / 4 (the codes 5-7 fall in no
    bucket): red; a named module status left in ``ended``: red."""
    from kelp.statistics.analysis import connectivity
    res, tr = run3d["res"], run3d["tr"]
    st = tr["status"]
    rel_lon = tr["release_lon"]
    src = np.where(rel_lon < 5.0, 0, 1)
    for item, counted in (("sab", ("alive",)), ("sas", ("alive", "surfaced"))):
        for age in AGES3D:
            out = connectivity(res, item, kind="at_age", age_days=_days(age),
                               sources=BOXES3D, destinations=BOXES3D)
            rows = (out["count"].sum("destination") + out["ended"].sum("end_state")
                    + out["not_reached"]).values.tolist()
            want_rows = [int((src == 0).sum()), int((src == 1).sum()), 0]
            assert rows == want_rows, (item, age, rows)
            names = [NAMES[int(c)] for c in st[:, age - 1]]
            assert int(out["count"].values.sum()) == sum(n in counted for n in names)
            for e in out["end_state"].values:
                assert int(out["ended"].sel(end_state=e).values.sum()) == names.count(str(e))


# ---------------------------------------------------------------------------
# the injector
# ---------------------------------------------------------------------------

def _fake_resolver(monkeypatch, status, *, reason=None, z=None):
    """Replace ``kelp.tracking.resolve_state`` by a resolver that returns a
    state of five particles on 4.1 ... 4.5 E with ``status`` (and the given
    reasons and depths)."""
    import kelp.tracking
    from kelp.core.particles import make_state
    n = len(status)
    lon = 4.1 + 0.1 * np.arange(n)
    state = make_state(lon, np.full(n, 5.0), np.full(n, 7.0) if z is None else np.asarray(z))
    state = state.replace(status=np.asarray(status, dtype=state.status.dtype))
    if reason is not None:
        state = state.replace(failure_reason=np.asarray(reason, dtype=np.int8))
    monkeypatch.setattr(kelp.tracking, "resolve_state", lambda *a, **k: state)
    return state


def _resolved():
    import kelp.tracking
    return kelp.tracking.resolve_state(None, None, ())


def test_injector_pairs_unchanged(monkeypatch):
    """The pair form ``(status, select)`` acts as before the triples: only
    particles ALIVE after the real resolver change; the first rule that
    selects a particle wins; SURFACED goes to ``z = 0``; the reasons
    SURFACE_HIT (SURFACED, RETIRED) and BOTTOM_HIT (SETTLED), others kept;
    a rule given as a name, a code or a member gives the same; a rule that
    selects nobody returns the resolver's state itself.  The pair equals the
    triple with source ``alive``.  (The configured runs of the earlier pairs,
    ``tests/test_modules_statuses_run.py``, stay green; this test is green on
    the injector of pairs alone by design.)

    Mutant: the ``changed`` mask dropped from a later rule's candidates (a
    particle picked by two rules gets the second status): red."""
    west = _box(4.0, 4.35, 0.0, 90.0)
    every = _box(0.0, 90.0, 0.0, 90.0)
    status = [ALIVE, ALIVE, BEACHED, ALIVE, SURFACED]
    want_status = [SURFACED, SURFACED, BEACHED, RETIRED, SURFACED]
    for rule in ([("surfaced", west), ("retired", every)],
                 [(SURFACED, west), (S.RETIRED, every)],
                 [("surfaced", west, "alive"), ("retired", every, ALIVE)]):
        with monkeypatch.context() as mp:
            _fake_resolver(mp, status, reason=[0, 2, 0, 0, 3])
            inject_statuses(mp, rule)
            out = _resolved()
        assert out.status.tolist() == want_status, rule
        assert out.z.tolist() == [0.0, 0.0, 7.0, 7.0, 7.0]
        assert out.failure_reason.tolist() == [3, 3, 0, 3, 3]
    with monkeypatch.context() as mp:
        _fake_resolver(mp, status)
        inject_statuses(mp, ("settled", every))
        out = _resolved()
    assert out.status.tolist() == [SETTLED, SETTLED, BEACHED, SETTLED, SURFACED]
    assert out.failure_reason is None
    with monkeypatch.context() as mp:
        state = _fake_resolver(mp, status)
        inject_statuses(mp, ("settled", _never))
        assert _resolved() is state


def test_injector_triples(monkeypatch):
    """A triple ``(status, select, source)`` changes only the selected
    particles whose status after the real resolver is ``source``: SURFACED ->
    ALIVE (reason NONE, the depth kept), SETTLED -> ALIVE, SURFACED ->
    SETTLED (BOTTOM_HIT), SURFACED -> RETIRED (SURFACE_HIT); a particle a
    first rule changed in the step is not changed again by a later rule whose
    source is its new status.

    Red on the injector of pairs alone (a list of triples does not unpack)."""
    every = _box(0.0, 90.0, 0.0, 90.0)
    west = _box(4.0, 4.15, 0.0, 90.0)
    status = [SURFACED, SURFACED, ALIVE, SETTLED, BEACHED]
    with monkeypatch.context() as mp:
        _fake_resolver(mp, status, reason=[3, 3, 0, 4, 0], z=[0.0, 0.0, 6.0, 8.0, 9.0])
        inject_statuses(mp, [("alive", west, "surfaced"), ("alive", every, "settled")])
        out = _resolved()
    assert out.status.tolist() == [ALIVE, SURFACED, ALIVE, ALIVE, BEACHED]
    assert out.failure_reason.tolist() == [0, 3, 0, 0, 0]
    assert out.z.tolist() == [0.0, 0.0, 6.0, 8.0, 9.0]
    with monkeypatch.context() as mp:
        _fake_resolver(mp, status, reason=[3, 3, 0, 4, 0])
        inject_statuses(mp, [("settled", west, S.SURFACED), ("retired", every, SURFACED)])
        out = _resolved()
    assert out.status.tolist() == [SETTLED, RETIRED, ALIVE, SETTLED, BEACHED]
    assert out.failure_reason.tolist() == [4, 3, 0, 4, 0]
    # ALIVE -> SURFACED by the first rule is not turned back by the second
    with monkeypatch.context() as mp:
        _fake_resolver(mp, status, reason=[3, 3, 0, 4, 0])
        inject_statuses(mp, [("surfaced", every), ("alive", every, "surfaced")])
        out = _resolved()
    assert out.status.tolist() == [ALIVE, ALIVE, SURFACED, SETTLED, BEACHED]
    assert out.failure_reason.tolist() == [0, 0, 3, 4, 0]


# ---------------------------------------------------------------------------
# the 2-D case
# ---------------------------------------------------------------------------

#: The rules of the 2-D case (the six seeds of ``tests._stats_synth``, a flow
#: of 0.3 m/s east, about 0.0098 degrees per step):
#: seed 2 (4.208 E 3.529 N) SURFACED at step 0, ALIVE again at step 3;
#: seed 1 (5.354 E 4.265 N) SETTLED at step 0, ALIVE again at step 1;
#: seed 4 (4.916 E 5.058 N) RETIRED at step 2;
#: seed 5 (3.770 E 4.322 N) SURFACED at step 0, SETTLED at step 1;
#: seed 3 (6.062 E 5.794 N) SURFACED at step 0, RETIRED at step 2;
#: seed 0 stays ALIVE.
RULES2D = [
    ("surfaced", _box(4.0, 4.23, 3.5, 3.6)),
    ("alive", _box(4.24, 4.5, 3.5, 3.6), "surfaced"),
    ("settled", _box(5.3, 5.37, 4.2, 4.3)),
    ("alive", _box(5.3, 5.5, 4.2, 4.3), "settled"),
    ("retired", _box(4.94, 5.2, 5.0, 5.1)),
    ("surfaced", _box(3.7, 3.79, 4.3, 4.35)),
    ("settled", _box(3.79, 4.0, 4.3, 4.35), "surfaced"),
    ("surfaced", _box(6.0, 6.08, 5.7, 5.9)),
    ("retired", _box(6.09, 6.5, 5.7, 5.9), "surfaced"),
]
STATUS2D = [[1, 1, 1, 1, 1, 1, 1, 1],
            [7, 1, 1, 1, 1, 1, 1, 1],
            [6, 6, 6, 1, 1, 1, 1, 1],
            [6, 6, 8, 8, 8, 8, 8, 8],
            [1, 1, 8, 8, 8, 8, 8, 8],
            [6, 7, 7, 7, 7, 7, 7, 7]]
#: The statistics section of the 2-D case: the items whose labels follow
#: the declared statuses, and the end record.
SECTION2D = {
    "grids": GRID,
    "windows": {"d": {"every": "1D"}},
    "end_record": True,
    "items": [
        {"name": "b", "type": "budget", "window": "d", "by": ["window"]},
        {"name": "n", "type": "counts", "grid": "g", "by": ["cell"],
         "status": ["alive", "surfaced"]},
        {"name": "f", "type": "failures", "grid": "g", "by": ["cell"]},
        {"name": "s", "type": "snapshots", "grid": "g", "by": ["cell"],
         "ages_days": [_days(2), _days(4)], "per_particle": True},
    ],
}
#: :data:`SECTION2D` with ``counts`` of ``alive`` (a section a run without
#: modules accepts).
SECTION2D_NO_LIST = copy.deepcopy(SECTION2D)
SECTION2D_NO_LIST["items"][1].pop("status")
#: The labels of :data:`SECTION2D` under :data:`ALL_THREE` without a maximum age.
LABELS2D = {
    "b.status": ["not_released", "alive", "beached", "outside", "surfaced", "settled",
                 "retired"],
    "f.transition": ["alive_to_beached", "alive_to_outside", "beached_to_alive",
                     "alive_to_surfaced", "surfaced_to_alive", "surfaced_to_beached",
                     "surfaced_to_outside", "alive_to_settled", "surfaced_to_settled",
                     "alive_to_retired", "surfaced_to_retired"],
    "s.end_state": ["beached", "outside", "surfaced", "settled", "retired"],
    "s.position_states": ["not_reached", "alive", "beached", "outside", "surfaced", "settled",
                          "retired"],
    "end_status_codes": ["none", "beached", "outside", "settled", "retired"],
}


def _labels(store) -> dict:
    """The status labels of a store of :data:`SECTION2D`."""
    from kelp.statistics.read import open_statistics
    res = open_statistics(str(store))
    it = res.items
    return {"b.status": [str(x) for x in it["b"]["status"].values],
            "f.transition": [str(x) for x in it["f"]["transition"].values],
            "s.end_state": [str(x) for x in it["s"]["end_state"].values],
            "s.position_states": list(it["s"].attrs["position_states"]),
            "end_status_codes": list(res.attrs["end_status_codes"])}


def _case2d(tmp, *, modules=ALL_THREE, section=SECTION2D, ext=".zarr", **kw):
    """The 2-D case as YAML in ``tmp``, failure reasons tracked, with
    ``modules`` (None: no section)."""
    from tests import _stats_synth as synth
    from tests._module_probe import with_modules
    cfg = synth.case_2d_yaml(tmp, ext=ext, statistics=copy.deepcopy(section),
                             track_failure_reason=True, **kw)
    if modules is not None:
        with_modules(cfg, modules)
    return cfg


def _variant(base, name, **changes):
    """A copy of the YAML ``base`` beside it with sections replaced or
    updated (``data={...}``; ``modules=None`` drops the section)."""
    doc = yaml.safe_load(Path(base).read_text())
    for key, value in changes.items():
        if key == "modules" and value is None:
            doc.pop("modules", None)
        elif isinstance(value, dict) and key not in ("statistics", "modules"):
            doc.setdefault(key, {}).update(value)
        else:
            doc[key] = copy.deepcopy(value)
    path = Path(base).with_name(name)
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def _run(cfg):
    """``run_tracking`` of a YAML configuration (warnings ignored)."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(load_config(str(cfg)))


def _with_rules(fn, rules=RULES2D):
    """``fn()`` inside a registry sandbox with the injector of ``rules``."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(registry, "_RUNTIME_MODULES", {})
        registry.register_module(Outcomes)
        inject_statuses(mp, rules)
        return fn()


def _status_of(path):
    return _traj(path)["status"]


@pytest.fixture(scope="module")
def shards2d(tmp_path_factory):
    """The 2-D case with :data:`RULES2D`: the whole run and its two shards
    (``split_seeds``), each with ``ALL_THREE``; and the first shard with
    ``ALL_THREE`` and the second without ``modules`` (and without the
    injector), both with :data:`SECTION2D_NO_LIST`."""
    tmp = tmp_path_factory.mktemp("shards2d")
    sys.path.insert(0, str(REPO / "utils"))
    try:
        from split_seeds import split_seeds
    finally:
        sys.path.remove(str(REPO / "utils"))
    cfg = _case2d(tmp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        files = split_seeds(tmp / "seeds.dat", 2, outdir=tmp / "sh")
    shards = [_variant(cfg, f"shard{k}.yaml",
                       data={"inicloud": str(f), "output_path": str(tmp / f"shard{k}.zarr")})
              for k, f in enumerate(files)]
    # the pair of the merge refusal: a section without status lists (a run
    # without modules refuses ``surfaced`` in a list)
    mod0 = _variant(shards[0], "mod0.yaml", statistics=SECTION2D_NO_LIST,
                    data={"output_path": str(tmp / "mod0.zarr")})
    plain = _variant(shards[1], "plain1.yaml", modules=None, statistics=SECTION2D_NO_LIST,
                     data={"output_path": str(tmp / "plain1.zarr")})

    def runs():
        for path in [cfg] + shards + [mod0]:
            _run(path)
    _with_rules(runs)
    _run(plain)
    return {"cfg": cfg, "whole": tmp / "out_stats.zarr", "traj": tmp / "out.zarr",
            "shards": [tmp / f"shard{k}_stats.zarr" for k in range(2)],
            "mod0": tmp / "mod0_stats.zarr", "plain1": tmp / "plain1_stats.zarr", "tmp": tmp}


def test_run2d_statuses(shards2d):
    """The 2-D run holds the statuses :data:`RULES2D` are for (a guard of the
    case), and its store the labels of :data:`LABELS2D`."""
    assert _status_of(shards2d["traj"]).tolist() == STATUS2D
    assert _labels(shards2d["whole"]) == LABELS2D


def test_shards_merge_equals_unsharded(shards2d, tmp_path):
    """Two shards of the 2-D run merged with ``kind="shards"`` equal the
    unsharded store (every dense array aligned by its coordinates, the
    tables, the item attributes), and every store carries the labels of the
    declared statuses, also the shard whose particles never hold a status of
    the other shard (mirrors the labels of the hand-driven tests, which the
    configuration alone decides).

    Mutant: ``declared`` not set on the items (the labels of a run without
    module statuses; the statuses 6-8 fall in no column): red."""
    from tests import test_statistics_merge as tsm
    merged = tsm._merge(shards2d["shards"], tmp_path / "m.zarr", "shards")
    tsm.assert_stores_equal(merged, shards2d["whole"])
    for store in [merged, shards2d["whole"], *shards2d["shards"]]:
        assert _labels(store) == LABELS2D, store


def test_merge_refuses_other_modules(shards2d, tmp_path):
    """A shards merge of the first shard (modules declaring SURFACED, SETTLED
    and RETIRED) and the second shard without ``modules``, both with one
    statistics section, is refused by the
    compatibility check, the message naming the ``modules`` section, and
    writes nothing.  (The refusal exists in earlier versions too; the test
    pins that it covers the label lists.)

    Mutant: ``modules`` removed from the compared compatibility sections
    (``merge._COMPAT_SECTIONS``): the merge then stops later at the first
    differing coordinate, with a message that does not name the section:
    red."""
    from tests import test_statistics_merge as tsm
    out = tmp_path / "m.zarr"
    with pytest.raises(ValueError, match=r"modules"):
        tsm._merge([shards2d["mod0"], shards2d["plain1"]], out, "shards")
    assert not out.exists()


def test_write_groups_by_end_status(shards2d):
    """``write_groups`` of ``_set.end_status`` of the 2-D run (ends SETTLED
    and RETIRED, by the codes of ``end_status_codes``): the groups file holds
    the codes; a second pass grouped by them (a budget by window and group)
    counts each group's particles at every step end, so the sum over the
    statuses and windows divided by the steps equals the number of particles
    with that end; a second pass with another ``modules`` section is refused
    before any output.

    Mutant: the ``modules`` section left out of the groups key (the other
    second pass is accepted): red."""
    import xarray as xr
    from kelp.statistics.analysis import write_groups
    from kelp.statistics.read import open_statistics
    cfg, tmp = shards2d["cfg"], shards2d["tmp"]
    res = open_statistics(str(shards2d["whole"]))
    end = res.table("_set")["end_status"].values
    labels = list(res.attrs["end_status_codes"])
    assert [labels[int(c)] for c in end] == ["none", "none", "none", "retired", "retired",
                                             "settled"]
    groups = tmp / "groups.nc"
    write_groups(str(groups), res, end)
    with xr.open_dataset(groups) as ds:
        assert ds["group"].values.tolist() == end.tolist()
    second = {"grids": GRID, "windows": {"d": {"every": "1D"}},
              "groups": {"file": str(groups), "var": "group"},
              "items": [{"name": "b", "type": "budget", "window": "d", "by": ["window", "group"]}]}
    ok = _variant(cfg, "pass2.yaml", statistics=second,
                  data={"output_path": str(tmp / "pass2.zarr")})
    _with_rules(lambda: _run(ok))
    b = open_statistics(str(tmp / "pass2_stats.zarr")).items["b"]
    per_group = b["count"].sum(dim=[d for d in b["count"].dims if d != "group"]).values
    steps = int(b["steps_in_window"].values.sum())
    groups_seen = [int(v) for v in b["group"].values]
    want = {int(v): int((end == v).sum()) * steps for v in np.unique(end)}
    assert dict(zip(groups_seen, per_group.tolist())) == want
    other = _variant(cfg, "pass2_other.yaml", statistics=second, modules=SURFACED_ONLY,
                     data={"output_path": str(tmp / "pass2_other.zarr")})
    with pytest.raises(ValueError, match="written for another flow setup"):
        _with_rules(lambda: _run(other), rules=[("surfaced", _never)])
    assert not (tmp / "pass2_other.zarr").exists()
    assert not (tmp / "pass2_other_stats.zarr").exists()


def test_resume_equals_uncut(tmp_path):
    """The 2-D run in three jobs (cut after global steps 1 and 4, in resume
    mode through the CLI) equals the uncut run bit for bit: the trajectory
    store, the statistics store (content, coverage, attributes) and the
    restart; the labels of both are those of the declared statuses (the
    statistics restart stores no ``declared``: every leg forms it from the
    configuration).

    Mutant: ``declared`` not set on the items (both runs get the labels of
    a run without module statuses): red."""
    cfg = _case2d(tmp_path)
    _with_rules(lambda: rh.uncut(cfg))
    ref = tmp_path / "ref"
    rh.move_outputs(tmp_path, ref)
    assert _with_rules(lambda: rh.jobs(cfg, (1, 4))) == [75, 75, 0]
    rh.assert_runs_equal(tmp_path, ref, label="module statuses")
    assert _labels(tmp_path / "out_stats.zarr") == _labels(ref / "out_stats.zarr") == LABELS2D
    assert _status_of(tmp_path / "out.zarr").tolist() == STATUS2D


def test_resume_refuses_other_modules(tmp_path):
    """A job cut after global step 3 with modules declaring SURFACED, SETTLED
    and RETIRED, resumed with modules declaring SURFACED alone, is refused
    by the run record before any output (the message names the differing
    ``modules`` key): the trajectory store, the statistics store and the
    restart are unchanged, byte for byte.

    Mutant: the ``modules`` section left out of the run record and the
    statistics compatibility record (the resumed leg runs on with other
    labels): red."""
    from kelp.cli.main import main
    import kelp.resume
    cfg = _case2d(tmp_path)

    def cut():
        orig = kelp.resume.WallBudget.should_stop
        kelp.resume.WallBudget.should_stop = lambda self, g: int(g) == 3
        try:
            return main(["run", str(cfg), "--resume", "--max-wall", "600m"])
        finally:
            kelp.resume.WallBudget.should_stop = orig
    assert _with_rules(cut) == kelp.resume.EXIT_BUDGET

    def snapshot():
        files = {}
        for p in sorted(tmp_path.rglob("*")):
            rel = p.relative_to(tmp_path)
            if p.is_file() and rel.parts[0].startswith("out"):
                files[str(rel)] = p.read_bytes()
        return files
    before = snapshot()
    assert any(k.startswith("out_stats.zarr") for k in before)
    with_surfaced = _variant(cfg, "config.yaml", modules=SURFACED_ONLY)
    assert with_surfaced == cfg

    def resume():
        return main(["run", str(cfg), "--resume", "--max-wall", "600m"])
    with refusal(match=r"^resume: this run differs from the checkpoint .* at "
                       r"modules\.outcomes\.config\."):
        _with_rules(resume, rules=[("surfaced", _never)])
    assert snapshot() == before


def test_realizations_agree(tmp_path):
    """``time.num_runs: 2`` (``run_interval: 2``): the statistics store of each
    realization carries the labels of the declared statuses, and, as the
    flow is steady and the rules are of the positions alone, the same
    statuses, transitions and end records.

    Mutant: ``declared`` set for the first realization only: red."""
    from tests import _stats_synth as synth
    from kelp.statistics.read import open_statistics
    from kelp.tracking import run_tracking
    cfg = synth.case_2d_config(tmp_path, ext=".zarr", n_steps=8, num_runs=2, run_interval=2,
                               statistics=copy.deepcopy(SECTION2D), track_failure_reason=True)
    cfg = dataclasses.replace(cfg, modules=ALL_THREE)

    def go():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_tracking(cfg)
    _with_rules(go)
    stores = [tmp_path / f"out_r{k}_stats.zarr" for k in (0, 1)]
    for k, store in enumerate(stores):
        assert _labels(store) == LABELS2D, k
        assert _status_of(tmp_path / f"out_r{k}.zarr").tolist() == STATUS2D, k
    r0, r1 = (open_statistics(str(s)) for s in stores)
    for name in ("end_n", "end_status", "end_reason", "resuspensions"):
        assert r0.table("_set")[name].values.tolist() == r1.table("_set")[name].values.tolist()
    np.testing.assert_array_equal(r0.items["f"]["count"].values, r1.items["f"]["count"].values)
    np.testing.assert_array_equal(r0.items["b"]["count"].values.sum(axis=0),
                                  r1.items["b"]["count"].values.sum(axis=0))


def _budget_bins(text):
    """The number of bins of the budget item ``b`` in ``kelp info``."""
    line = next(ln for ln in text.splitlines() if ln.strip().startswith("item b (budget"))
    return int(line.split(":")[1].split("bins")[0].replace("at most", "")), line


def _info(cfg):
    from kelp.cli.main import main
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["info", str(cfg)])
    assert rc == 0
    return buf.getvalue()


def test_kelp_info_bins(tmp_path, sandbox):
    """``kelp info`` of the 2-D case with a budget by window: without
    ``modules`` its bins are windows x 4 (``not_released alive beached
    outside``), the line of earlier versions, the same line with modules that
    declare no status 6-8; with modules declaring SURFACED windows x 5, and
    windows x 6 with ``time.max_age_days`` (``expired`` and ``surfaced``).

    Mutant: ``item.declared`` not set in ``info_lines`` (the bins of a run
    without module statuses): red."""
    section = {"grids": GRID,
               "windows": {"q": {"every_days": 0.125, "origin": "2001-01-31T00:00"}},
               "items": [{"name": "b", "type": "budget", "window": "q", "by": ["window"]}]}
    plain = _case2d(tmp_path / "plain", modules=None, section=section)
    bins, line = _budget_bins(_info(plain))
    assert bins % 4 == 0 and bins >= 8, line
    windows = bins // 4
    silent = _case2d(tmp_path / "silent", modules={"outcomes": {"proposals": [["alive", "none"]]}},
                     section=section)
    assert _budget_bins(_info(silent))[1] == line
    surf = _case2d(tmp_path / "surf", modules=SURFACED_ONLY, section=section)
    assert _budget_bins(_info(surf))[0] == windows * 5
    aged = _case2d(tmp_path / "aged", modules=SURFACED_ONLY, section=section,
                   max_age_days=_days(4))
    assert _budget_bins(_info(aged))[0] == windows * 6
    plain_aged = _case2d(tmp_path / "plain_aged", modules=None, section=section,
                         max_age_days=_days(4))
    assert _budget_bins(_info(plain_aged))[0] == windows * 5


def test_injector_bare_triple_and_reason(tmp_path):
    """A bare triple ``inject_statuses(mp, ("alive", select, "surfaced"))``
    (not in a list), on top of a SURFACED rule, is accepted and gives the
    trajectory of the same triple in a list, bit for bit; seed 2, SURFACED
    from step 0 with SURFACE_HIT, is ALIVE from step 3 with the reason NONE
    in the trajectory.

    Mutants: the old test ``len(rule) == 2`` (the bare triple is taken as a
    list of three rules and fails): red; the reason left unchanged for a
    particle turned ALIVE (it keeps SURFACE_HIT): red."""
    rule_s = ("surfaced", _box(4.0, 4.23, 3.5, 3.6))
    triple = ("alive", _box(4.24, 4.5, 3.5, 3.6), "surfaced")
    outs = []
    for name, form in (("bare", triple), ("listed", [triple])):
        work = tmp_path / name
        cfg = _case2d(work, section={"grids": GRID, "items": [
            {"name": "n", "type": "counts", "grid": "g", "by": ["cell"]}]})

        def go(cfg=cfg, form=form):
            with pytest.MonkeyPatch.context() as mp:
                inject_statuses(mp, form)
                _run(cfg)
        _with_rules(go, rules=[rule_s])
        outs.append(work / "out.zarr")
    a, b = _traj(outs[0]), _traj(outs[1])
    for key in ("status", "lon", "lat", "z", "reason"):
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)
    assert a["status"][2].tolist() == [6, 6, 6, 1, 1, 1, 1, 1]
    assert a["reason"][2].tolist() == [3, 3, 3, 0, 0, 0, 0, 0]


def test_jobs_merge_keeps_labels(tmp_path):
    """Two jobs of the 2-D case over consecutive windows of the forcing (job 0
    from record 0 for 6 steps, job 1 from record 6 for 8 steps; the merged
    scope declared by ``statistics.headroom``) merged with
    ``kind="jobs"``: the merged store keeps the label coordinates and
    ``end_status_codes`` of the inputs (those of the declared statuses), its
    dense counts are the sums of the inputs', and ``_set.end_n`` is job 0's
    column followed by job 1's, moved by job 1's rebase where it is >= 0 (the
    retirements of seeds 3 and 4 in both jobs).

    Mutant: ``declared`` not set on the items (the labels of a run without
    module statuses): red."""
    from tests import _stats_synth as synth
    from tests import test_statistics_merge as tsm
    from kelp.statistics.read import open_statistics
    section = {**copy.deepcopy(SECTION2D), "headroom": {"particles": 24, "steps": 40}}
    base = synth.case_2d_config(tmp_path, ext=".zarr", n_particles=6, n_steps=6, n_time=6 + 8 + 4,
                                statistics=section, track_failure_reason=True)
    base = dataclasses.replace(base, modules=ALL_THREE)
    a = _with_rules(lambda: tsm._run(tsm._variant(base, tmp_path / "a.zarr", job=0)))
    b = _with_rules(lambda: tsm._run(tsm._variant(base, tmp_path / "b.zarr", job=1,
                                                  start_time_idx=6, n_steps=8)))
    merged = tsm._merge([a, b], tmp_path / "m.zarr", "jobs")
    assert _labels(a) == _labels(b) == _labels(merged) == LABELS2D
    ra, rb, rm = (open_statistics(str(p)) for p in (a, b, merged))
    np.testing.assert_array_equal(rm.items["f"]["count"].values,
                                  ra.items["f"]["count"].values + rb.items["f"]["count"].values)
    rebase = {int(j["job"]): int(j["rebase"]) for j in tsm._root(merged)["jobs"]}
    ea, eb = ra.table("_set")["end_n"].values, rb.table("_set")["end_n"].values
    assert ea.tolist() == [-1, -1, -1, 3, 3, 2] == eb.tolist()
    assert rebase[1] > 0
    want = np.concatenate([np.where(ea >= 0, ea + rebase[0], ea),
                           np.where(eb >= 0, eb + rebase[1], eb)])
    assert rm.table("_set")["end_n"].values.tolist() == want.tolist()
    assert rm.table("_set")["end_status"].values.tolist() == (
        ra.table("_set")["end_status"].values.tolist()
        + rb.table("_set")["end_status"].values.tolist())


def test_config_refusals_receive_the_run_flags(tmp_path, sandbox):
    """A spy on ``collection._config_refusals`` during a configured run
    (``run_tracking``) and ``kelp info`` of the 2-D case with ``ALL_THREE`` and
    ``time.max_age_days``: every call carries the run's declared module
    statuses (6, 7, 8) and ``expiry`` true, from the three callers (the run's
    check, the set's build and ``info_lines``).

    Mutants: a caller without ``declared=`` (the call sees no module status):
    red; ``expiry=`` dropped at a caller: red."""
    from kelp.statistics import collection
    from kelp.statistics.config import module_statuses
    calls = []
    real = collection._config_refusals

    def spy(*args, **kwargs):
        calls.append((module_statuses(kwargs.get("declared")), bool(kwargs.get("expiry"))))
        return real(*args, **kwargs)
    sandbox.setattr(collection, "_config_refusals", spy)
    section = copy.deepcopy(SECTION2D)
    section["items"][1]["status"] = ["alive", "surfaced", "expired"]
    cfg = _case2d(tmp_path, section=section, max_age_days=_days(5))
    inject_statuses(sandbox, RULES2D)
    _run(cfg)
    n_run = len(calls)
    _info(cfg)
    assert n_run >= 2 and len(calls) > n_run
    assert calls == [((6, 7, 8), True)] * len(calls)
