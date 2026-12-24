"""The statistics of icebergs computed inside a run: the mass by status, a map of the melt, the
changes of status and the maximum age.

The runs are the case with every event of ``tests/_iceberg_case.fleet``.  Weighted sums are whole
quanta and are compared exactly with sums over the written trajectories.  Each test names the
changes of the source that turn it red.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tests import _iceberg_case as ic
from tests._iceberg_case import (DAY, EXPIRED, NOT_RELEASED, RETIRED, SETTLED, SURFACED, row)
from tests.test_iceberg_restart import MAP, _drivers  # noqa: F401  (a fixture)
from tests.test_iceberg_runs import refusal

Q = 1000.0
STEP_DAYS = ic.FLEET_DT / DAY
CHANGES = {"name": "f", "type": "failures", "by": ["cell"], "grid": "g"}
BUDGET = {"grids": MAP["grids"],
          "weights": {"property": "berg_mass", "quantum": Q, "max": 1e12, "units": "kg"},
          "windows": {"w": {"every_days": STEP_DAYS}},
          "items": [{"name": "b", "type": "budget", "window": "w", "by": ["window"],
                     "weighted": True},
                    CHANGES]}


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    _cfg, sea, streams = ic.fleet(tmp_path_factory.mktemp("files"))
    return SimpleNamespace(sea=sea, streams=streams)


def _run(files, folder, statistics, **kw):
    """``(trajectories, items)`` of the case with ``statistics``."""
    from kelp.statistics.read import open_statistics
    t = ic.run(ic.fleet(folder, files.sea, files.streams, statistics=statistics, **kw)[0])
    return t, open_statistics(str(folder / "out_stats.zarr")).items


def _changes(status, start, a, b):
    """How often a record with status ``b`` follows one with ``a``, the state before the first
    record being ``start``."""
    before = np.c_[start, status[:, :-1]]
    return int(((before == a) & (status == b)).sum())


def test_mass_by_status(files, tmp_path):
    """A budget weighted by ``berg_mass``: at every step end the statuses hold the mass of their
    bergs in the trajectories to the quantum, the sum of all of them is the released mass minus the
    melt, and it never exceeds the released mass (a berg not released yet has no mass there).  The
    changes of status, the ones out of ``settled`` included, are those of the trajectories.

    Mutant: the transitions out of ``settled`` left out of the list -> red."""
    t, items = _run(files, tmp_path, BUDGET)
    status = t["status"]
    weight = items["b"]["weight"].transpose("window", "status")
    names = [str(s) for s in weight["status"].values]
    got = weight.values / Q
    assert got.shape[0] == ic.FLEET_STEPS
    mass = np.nan_to_num(t["berg_mass"]) / Q
    for name, code in (("surfaced", SURFACED), ("settled", SETTLED), ("retired", RETIRED)):
        np.testing.assert_array_equal(got[:, names.index(name)],
                                      np.where(status == code, mass, 0.0).sum(axis=0), name)
    assert got[:, names.index("settled")].any() and not got[:, names.index("retired")].any()
    started = status != NOT_RELEASED
    q0 = np.where(started, t["berg_q0"][:, None], 0)
    melted = np.where(started, sum(t[m] for m in ic.MELTS), 0)
    np.testing.assert_array_equal(got.sum(axis=1), (q0 - melted).sum(axis=0))
    assert (got.sum(axis=1) <= t["berg_q0"].sum()).all()

    f = items["f"]["count"]
    f = f.sum([d for d in f.dims if d != "transition"])
    changes = [str(c) for c in f["transition"].values]
    codes = {"surfaced": SURFACED, "settled": SETTLED, "retired": RETIRED}
    start = np.where(status[:, 0] == NOT_RELEASED, NOT_RELEASED, SURFACED)
    for change in ("surfaced_to_settled", "surfaced_to_retired", "settled_to_surfaced",
                   "settled_to_retired"):
        a, b = change.split("_to_")
        assert change in changes
        assert int(f.sel(transition=change)) == _changes(status, start, codes[a], codes[b]), change
    assert int(f.sel(transition="settled_to_surfaced")) >= 2
    assert int(f.sel(transition="surfaced_to_retired")) == 1


def test_map_of_the_melt(files, tmp_path):
    """A map weighted by ``berg_dmelt`` over the three statuses: its sum is that of the three melts
    of all bergs, exactly, although one has melted out long before the end; each cell holds the
    melt of the steps that end in it.  Without ``retired`` the last melt of that berg is missing.
    Every second step is refused, since the melt between would be lost.

    Mutant: ``berg_dmelt`` not set to 0 at the start of each step -> red (the last melt of the berg
    counts again at every later step)."""
    t, items = _run(files, tmp_path / "all", MAP)
    melted = sum(t[m][:, -1] for m in ic.MELTS).sum()
    item = items["melt"]
    gone = int(np.argmax(t["status"][4] == RETIRED))
    assert t["berg_dmelt"][4, gone] > 0 and gone < ic.FLEET_STEPS - 4
    assert float(item["weight"].sum()) / Q == melted
    assert float(item["outside_weight"].sum()) == 0.0
    on = np.isin(t["status"], (SURFACED, SETTLED, RETIRED))
    lon, lat = (np.floor(t[name][on] - west).astype(int) for name, west in (("lon", -55),
                                                                           ("lat", -70)))
    want = np.zeros((10, 10))
    np.add.at(want, (lat, lon), t["berg_dmelt"][on])
    np.testing.assert_array_equal(np.asarray(item["weight"]).reshape(10, 10), want)

    def changed(**change):
        return {**MAP, "items": [{**MAP["items"][0], **change}]}
    _t, items = _run(files, tmp_path / "two", changed(status=["surfaced", "settled"]))
    assert melted - float(items["melt"]["weight"].sum()) / Q == t["berg_dmelt"][4, gone] / Q
    cfg = ic.fleet(tmp_path / "every", files.sea, files.streams, output="new.nc",
                   statistics=changed(every_steps=2))[0]
    assert refusal(cfg).startswith("statistics.items.melt: every_steps: 2 with the weight "
                                   "'berg_dmelt', the amount of one step, would leave out")


def test_aground_at_the_maximum_age(files, tmp_path):
    """``time.max_age_days: 2``: a berg aground expires like a drifting one, its reason cleared, and
    the statistics count one ``settled_to_expired``; the one that has melted stays ``RETIRED``.

    Mutant: a settled particle never expires -> red."""
    seeds = [row(-48.9, -65.9, 700, 600, 360), row(-50.6, -65.0, 1500, 1000, 250),
             row(-50.4, -64.4, 3, 2, 2)]
    t, items = _run(files, tmp_path, {"grids": MAP["grids"], "items": [CHANGES]}, seeds=seeds,
                    time={"max_age_days": 2.0})
    status = t["status"]
    assert (status[0, :8] == SETTLED).all() and (status[0, 8:] == EXPIRED).all()
    assert (status[1, :8] == SURFACED).all() and (status[1, 8:] == EXPIRED).all()
    assert status[2, 7] == RETIRED and (status[2, 8:] == RETIRED).all()
    assert (t["failure_reason"][:2, 8:] == 0).all()
    f = items["f"]["count"]
    f = f.sum([d for d in f.dims if d != "transition"])
    assert int(f.sel(transition="settled_to_expired")) == 1
    assert int(f.sel(transition="surfaced_to_expired")) == 1


@pytest.mark.parametrize("berg", ic.BREAKS[1:])
def test_mass_budget(files, tmp_path, berg):
    """With a breakup the mass of the bergs in a budget weighted by ``berg_mass`` is the released
    mass minus the melt and minus the mass broken off, in quanta at every step end; a map weighted
    by ``berg_dmelt`` holds the melt alone.

    Mutant: the mass broken off added to ``berg_dmelt`` -> red."""
    large = dict(berg=berg, seeds=ic.FLEET + ic.BIG)
    budget = {**BUDGET, "weights": {**BUDGET["weights"], "max": 1e13}, "items": BUDGET["items"][:1]}
    t, items = _run(files, tmp_path / "mass", budget, **large)
    status = t["status"]
    started = status != NOT_RELEASED
    q0 = np.where(started, t["berg_q0"][:, None], 0)
    melted = np.where(started, sum(t[m] for m in ic.MELTS), 0)
    calved = np.where(started, t["berg_calved"], 0)
    assert calved[:, -1].sum() > 0
    got = items["b"]["weight"].transpose("window", "status").values.sum(axis=1) / Q
    np.testing.assert_array_equal(got, (q0 - melted - calved).sum(axis=0))

    melt_map = {**MAP, "weights": {**MAP["weights"], "max": 1e11}}
    t, items = _run(files, tmp_path / "melt", melt_map, **large)
    assert t["berg_calved"][:, -1].sum() > 0
    assert float(items["melt"]["weight"].sum()) / Q == sum(t[m][:, -1] for m in ic.MELTS).sum()
