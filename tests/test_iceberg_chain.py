"""The chain of three runs: icebergs that break up (A), their fragments as icebergs (B), and the
meltwater of both as passive particles (C), tied together by ``utils/iceberg_seeds.py``.

The case is the fleet of ``tests/_iceberg_case.py`` with its two large bergs, eight days of run A in
forcing of eleven days, so that runs B and C can still move the last seeds.  Each test names the
changes of the chain that turn it red.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from tests import _iceberg_case as ic
from tests import _oil_case as oc
from tests._bitwise import assert_bitwise
from tests._iceberg_case import DAY, NOT_RELEASED, OUTSIDE
from tests.test_iceberg_restart import _drivers  # noqa: F401  (a fixture)

tool = oc.utils("iceberg_seeds")
EPOCH = "2005-01-01"
Q = 1000.0
ALIVE = 1
#: days of forcing; run A takes the first eight
DAYS = 10
DAILY = {"output_freq": 4}
#: about the number of water particles
PARTICLES = 3000
EDGES = [0.0, 10.0, 50.0, 100.0, 200.0, 400.0]
#: the western edge of the grid lies east of the bergs in the ice: their water is counted outside
STATISTICS = {
    "weights": {"quantum": Q, "units": "kg"},
    "grids": {"g": {"lonlat": {"lon": [-52, -45, 1.0], "lat": [-70, -60, 1.0]}}},
    "depth_bins": {"layers": EDGES},
    "windows": {"w": {"every_days": ic.FLEET_DT / DAY}},
    "items": [{"name": "water", "type": "counts", "by": ["cell", "depth", "window"], "grid": "g",
               "depth_bins": "layers", "window": "w", "weighted": True}]}


def read_run(cfg):
    """Run ``cfg`` and read its store.  ``ic.run`` also checks every record, which holds only with
    a record per step: between daily records a berg can refloat, and ``berg_dmelt`` is one step."""
    return ic.read(ic.launch(cfg)[0])


def run_fleet(folder, sea=None, streams=None, output_freq=4):
    """Run A: ``(variables, ocean, streams)``."""
    cfg, sea, streams = ic.fleet(folder, sea, streams, seeds=ic.FLEET + ic.BIG, days=DAYS,
                                 numerics={"output_freq": output_freq}, berg=ic.BREAK)
    return (ic.run if output_freq == 1 else read_run)(cfg), sea, streams


def water_config(folder, sea, streams, seeds, n_steps):
    """Run C: passive particles in the ocean of the bergs, with vertical mixing."""
    def passive(doc):
        del doc["modules"], doc["data"]["aux_streams"]
    return ic.berg_config(
        folder, sea, seeds, streams, dt=ic.FLEET_DT, n_steps=n_steps, output="water.nc",
        mode={"sample_vars": ["temp", "salt"]}, statistics=STATISTICS, change=passive,
        numerics={"diffusion": {"enabled": True, "az_enabled": True, "az_const": 0.01,
                                "seed": 3}})


def seed_tool(command, *args, **kw):
    out = {}
    oc.quietly(lambda: out.update(command(*args, start=EPOCH, dt=ic.FLEET_DT, **kw)))
    return out


def rows(path):
    return np.loadtxt(path, comments="#", ndmin=2)


def melted(t):
    """Quanta melted per berg up to the last record; 0 for a berg never released (the fill
    value is negative)."""
    return sum(np.maximum(t[name][:, -1], 0) for name in ic.MELTS)


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """Runs A, B and C, once."""
    root = tmp_path_factory.mktemp("chain")
    a, sea, streams = run_fleet(root / "a")
    store_a, store_b = root / "a" / "out.nc", root / "b" / "out.nc"
    frag = seed_tool(tool.fragments, [store_a], root / "fragments.dat", mass=2e10)
    # run B ends with a record: the next multiple of output_freq
    n_b = 4 * math.ceil(frag["n_steps"] / 4)
    b = read_run(ic.berg_config(root / "b", sea, root / "fragments.dat", streams, dt=ic.FLEET_DT,
                              n_steps=n_b, numerics=DAILY))
    mass = Q * round(float(melted(a).sum() + melted(b).sum()) / PARTICLES)
    water = seed_tool(tool.meltwater, [store_a, store_b], root / "water.dat", mass=mass)
    cfg = water_config(root / "c", sea, streams, root / "water.dat", water["n_steps"])
    ic.launch(cfg)
    return SimpleNamespace(root=root, sea=sea, streams=streams, a=a, b=b, c=ic.read(
        root / "c" / "water.nc"), cfg=cfg, frag=frag, water=water, mass=mass, n_b=n_b,
        seeds=rows(root / "water.dat"))


def test_mass_of_the_chain(chain):
    """In quanta, exact: what was released in run A floats, is melt water of run C, or went to run B
    as fragments, and there floats or is melt water too.

    Mutants: the store of run A or of run B left out of ``meltwater``; the rest of the portions
    left out of ``fragments`` -> red."""
    a, b = chain.a, chain.b
    released, floating, calved, released_b, floating_b = (int(np.rint(x).sum()) for x in (
        a["berg_q0"], a["berg_mass"][:, -1] / Q, a["berg_calved"][:, -1], b["berg_q0"],
        b["berg_mass"][:, -1] / Q))
    melt_a, melt_b = int(melted(a).sum()), int(melted(b).sum())
    not_placed = chain.frag["stores"][0]["not_placed"]
    water = int(np.rint(chain.seeds[:, 4] / Q).sum())
    assert (a["status"][:, -1] != NOT_RELEASED).all() and "berg_calved" not in b
    assert min(floating, melt_a, calved, floating_b, melt_b) > 0
    assert released == floating + melt_a + calved
    assert not_placed == 0                      # the parents here all show a size in some record
    assert calved == released_b + not_placed
    assert released_b == floating_b + melt_b
    assert water == melt_a + melt_b
    assert released == floating + floating_b + water + not_placed
    assert 0.8 * PARTICLES < len(chain.seeds) < 1.3 * PARTICLES


def test_statistics_of_the_water(chain):
    """The weighted counts of the last step, cells and outside together, and the particles that the
    current took off the mesh hold the mass of the seed file.  ``outside`` of the store has no
    window, so which part of it the last step holds is read from the trajectories.

    Mutant: no weight added to ``outside`` -> red."""
    from kelp.statistics.read import open_statistics
    item = open_statistics(str(chain.root / "c" / "water_stats.zarr")).items["water"]
    c, weight = chain.c, chain.seeds[:, 4]
    alive = c["status"] == ALIVE
    gone = c["status"][:, -1] == OUTSIDE                # left the mesh in the east: not counted
    assert (alive[:, -1] | gone).all() and gone.any()
    west = alive & (c["lon"] < -52.0)                   # alive, west of the grid: counted outside
    last = item["weight"].isel(window=-1)
    assert west[:, -1].any() and float(last.sum()) > 0.0
    assert (float(last.sum()) + math.fsum(weight[west[:, -1]]) + math.fsum(weight[gone])
            == math.fsum(weight))
    assert float(item["outside_weight"].sum()) == math.fsum(np.repeat(weight, west.sum(axis=1)))
    by_depth = last.sum([d for d in last.dims if d != "depth"]).values
    here = alive[:, -1] & ~west[:, -1]
    want = np.histogram(c["z"][here, -1], bins=EDGES, weights=weight[here])[0]
    np.testing.assert_array_equal(by_depth, want)


def water_by_hand(stores, m, mass_per_quantum=Q):
    """The rows ``lon lat depth release_sec weight_kg`` of the meltwater of the daily ``stores``,
    berg by berg: a portion for every further ``m`` quanta of a source, the rest with the last
    loss."""
    out, kinds = [], []
    for t in stores:
        for i in range(t["berg_q0"].size):
            for name, part in (("berg_melt_basal", 1.0), ("berg_melt_side", 0.5),
                               ("berg_melt_erosion", 0.0)):
                losses, draft, total = [], 0.0, 0
                for j in range(t["time"].size):
                    if t["status"][i, j] == NOT_RELEASED:
                        continue
                    draft = t["berg_draft"][i, j] if t["berg_draft"][i, j] > 0.0 else draft
                    now = int(t[name][i, j])
                    if now > total:
                        water = t["berg_water_depth"][i, j]
                        at = min(draft, water) if water > 0.0 else draft
                        row = [t["lon"][i, j], t["lat"][i, j], part * at, DAY * (j + 1)]
                        losses.append((row, now // m - total // m))
                        kinds += [(name, draft > water)] * (now // m - total // m)
                        total = now
                for k, (row, n) in enumerate(losses):
                    out += [row + [m * mass_per_quantum]] * n
                    if k == len(losses) - 1 and total % m:
                        out.append(row + [total % m * mass_per_quantum])
                        kinds.append((name, row[2] < part * draft))
    return np.array(out), kinds


def test_births(chain):
    """Every particle of run C waits until its step and starts where its berg is in that record:
    water of the base at the draft, or at the bed under a berg aground.

    Mutants: the side water at the draft; the depth not limited by the water; the release at the
    start of the step -> red."""
    want, kinds = water_by_hand((chain.a, chain.b), round(chain.mass / Q))
    np.testing.assert_array_equal(chain.seeds, want)
    base = np.array([name == "berg_melt_basal" for name, _ in kinds])
    capped = np.array([bed for _, bed in kinds])
    assert (base & capped).any() and (base & ~capped).any()
    c = chain.c
    for name, column in (("release_lon", 0), ("release_lat", 1), ("release_z", 2),
                         ("release_time", 3)):
        got = c[name] - (c["release_time"].min() - want[:, 3].min()
                         if name == "release_time" else 0.0)
        assert_bitwise(got, want[:, column], name)
    step = np.rint(want[:, 3] / ic.FLEET_DT).astype(int)
    record = np.arange(chain.water["n_steps"])
    np.testing.assert_array_equal(c["status"] == NOT_RELEASED, record < step[:, None])
    # in the step of its release each one moves; next to the eastern edge some leave at once
    born = c["status"][np.arange(len(want)), step]
    assert np.isin(born, (ALIVE, OUTSIDE)).all() and (born == ALIVE).mean() > 0.9


def test_last_step(chain):
    """With the printed ``n_steps`` every seed is released.  With one step less, which here is also
    the multiple of ``output_freq: 4`` below, the last ones never move and their melt is missing.

    Mutant: ``n_steps`` printed as the last release step -> red."""
    assert chain.n_b == chain.frag["n_steps"] + 3 and chain.n_b % 4 == 0
    assert (chain.b["status"][:, -1] != NOT_RELEASED).all()
    assert (chain.c["status"][:, -1] != NOT_RELEASED).all()
    n = chain.frag["n_steps"] - 1
    assert n % 4 == 0
    short = read_run(ic.berg_config(chain.root / "short", chain.sea, chain.root / "fragments.dat",
                                  chain.streams, dt=ic.FLEET_DT, n_steps=n, numerics=DAILY))
    step = np.rint(rows(chain.root / "fragments.dat")[:, 3] / ic.FLEET_DT)
    late = step == chain.frag["last_step"]
    assert late.any()
    np.testing.assert_array_equal(short["status"][:, -1] == NOT_RELEASED, late)
    assert melted(chain.b)[late].sum() > 0              # the melt that the short run would miss


def test_every_step_or_every_day(chain, tmp_path):
    """Run A with a record per step gives the same quanta per berg and source, and each portion of
    water starts less than a day earlier than with a record per day.

    Mutant: the portions from the loss of each record alone -> red."""
    fine = run_fleet(tmp_path / "a", chain.sea, chain.streams, output_freq=1)[0]
    for name in (*ic.MELTS, "berg_calved"):
        np.testing.assert_array_equal(fine[name][:, -1], chain.a[name][:, -1], err_msg=name)
    stores = (chain.root / "a" / "out.nc", tmp_path / "a" / "out.nc")
    daily, each = (seed_tool(tool.meltwater, [path], tmp_path / f"{k}.dat", mass=chain.mass)
                   for k, path in enumerate(stores))
    assert daily["stores"][0]["sources"] == each["stores"][0]["sources"]
    r, s = rows(tmp_path / "0.dat"), rows(tmp_path / "1.dat")
    np.testing.assert_array_equal(r[:, 4], s[:, 4])
    earlier = r[:, 3] - s[:, 3]
    assert (earlier >= 0.0).all() and (earlier < DAY).all() and earlier.any()


def test_split_water(chain, tmp_path):
    """The water file in two shards, merged, is the run in one.  The shards write Zarr, which the
    merge needs, with a record per day, since each record of a Zarr store is slow to write: they
    are compared with every fourth record of the run in one.

    Mutant: the shard files without the header of their offset -> red (other vertical kicks)."""
    def daily_zarr(k, doc):
        del doc["statistics"]
        doc["numerics"]["output_freq"] = 4
        doc["data"]["output_path"] = doc["data"]["output_path"].replace(".nc", ".zarr")
    parts = []
    for cfg in oc.split(chain.cfg, tmp_path, 2, change=daily_zarr):
        ic.launch(cfg)
        parts.append(str(cfg.parent / "water.zarr"))
    merged = tmp_path / "merged.zarr"
    oc.quietly(lambda: oc.utils("concat_trajectories").main([str(merged), *parts]))
    got = ic.read(merged)
    assert sorted(got) == sorted(chain.c)
    records = chain.c["time"].size
    for name, value in chain.c.items():
        assert_bitwise(got[name], value[..., 3::4] if value.shape[-1] == records else value, name)
