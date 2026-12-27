"""Configured runs of icebergs on meshes with the velocity on the cell sides: the case with every
event, the drift written by hand, the ice, the bottom step, coasts and open edges, the melt against
a FESOM2 mesh, the north fold, cut and split runs, statistics and the chain of three runs.

The files are those of ``tests/_side_iceberg_case.py``; every run with a record per step goes
through ``check_every_record``.  Each test names the mutant of the source that turns it red.
"""
import math

import numpy as np
import pytest

from tests import _iceberg_case as ic, _oil_case as oc, _resume_helpers as rh
from tests import _side_iceberg_case as case, _surface_drift_synth as sd
from tests._bitwise import assert_bitwise
from tests._iceberg_case import (BEACHED, DAY, HOUR, OUTSIDE, RATIO, RETIRED, SETTLED, SURFACED,
                                 row)

DRY = {"decay": False}                      # no melt
ALIVE = 1
Q = 1000.0
#: a sheared current to the east (m/s per layer), the mean over 70 m and that of a top layer
SHEAR = np.array([0.30, 0.25, 0.20, 0.10, 0.05, 0.0])
MEAN_70 = (10 * 0.30 + 15 * 0.25 + 25 * 0.20 + 20 * 0.10) / 70.0
H_70 = 70.0 / RATIO
SIZES = (200.0, 2000.0, 20000.0)
BEACHING = {"beaching": {"enabled": True, "criteria": ["on_failure"]}}


@pytest.fixture(scope="module", autouse=True)
def _drivers(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.getbasetemp() / "iceberg_drivers"))
        yield


def _same(got, want):
    names = set(want) - {"log", "warnings"}
    assert names == set(got) - {"log", "warnings"}
    for name in sorted(names):
        assert_bitwise(got[name], want[name], name)


def wind_drift(length, width, u10, lat):
    """The wind drift ``(u, v)`` of a wind to the east in the southern hemisphere: Wagner et al.
    (2017a) as written in ``docs/iceberg/physics.md`` 2.2."""
    gamma = math.sqrt(1.2 * (1025.0 - 850.0) * 1.3 / (1025.0 * 850.0 * 0.9))
    f = abs(2.0 * 7.2921e-5 * math.sin(math.radians(lat)))
    lam = gamma * 0.9 * u10 / (math.pi * f * length * width / (length + width))
    if lam <= 1.0:
        q = math.sqrt(1.0 + 4.0 * lam ** 4)
        a = 2.0 * lam / (1.0 + q)
        b = lam ** 3 * math.sqrt(2.0 / ((1.0 + lam ** 4) * q + 1.0 + 3.0 * lam ** 4))
    else:
        m = 1.0 / lam
        t = math.sqrt(m ** 4 + 4.0)
        a = 2.0 * m / (m * m + t)
        b = math.sqrt(2.0 / ((m ** 4 + 1.0) * t + m ** 6 + 3.0 * m * m))
    return gamma * b * u10, gamma * a * u10


def _nemo(folder, seeds, *, days=(0.0, 1.0, 2.0), wind=(0.0, 0.0), files=None, berg=DRY,
          dt=HOUR, n_steps=2, **kw):
    sea, streams = case.nemo(folder, days=np.asarray(days), **(files or {}))
    streams["atmos"] = ic.wind(folder, np.arange(0.0, days[-1] + 0.1, 0.25), *wind)
    return case.config(folder, sea, seeds, streams, dt=dt, n_steps=n_steps, berg=berg, **kw)


# ---------------------------------------------------------------------------
# the case with every event
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("three_d", [True, False])
def test_fleet(tmp_path, three_d):
    """Eight bergs over eight days.  By hand: berg 3 (draft 298 m over 200 m) is aground all the
    time; berg 2 (draft 200.6 m over 200 m) is aground at first and afloat again once the base has
    melted 0.7 m; berg 4 (10 m thick, scale 500) melts out; berg 5 (width over thickness 0.94,
    less than the 0.92 of a stable block once it has melted a little) rolls; berg 1 is in ice of
    95 % and 2.5 m and berg 0 is not; berg 6 is pushed against the eastern coast and slides.  No
    berg is beached or leaves a box with a ring of land.  One thread writes the same bytes.
    Mutant: the ring of land read as open edges -> a berg leaves."""
    cfg, sea, streams = case.fleet(tmp_path / "all", three_d=three_d,
                                   berg={} if three_d else ic.SURFACE, numerics=BEACHING)
    t = ic.run(cfg)
    status = t["status"]
    assert (status[3] == SETTLED).all()
    assert status[2, 0] == SETTLED and t["berg_n_refloated"][2] >= 1
    assert status[4, 0] == SURFACED and status[4, -1] == RETIRED
    assert t["berg_n_capsized"][5] > 0
    assert t["berg_n_locked"][1] > 20 and t["berg_n_locked"][0] == 0
    assert t["berg_n_slid"][6] > 0
    assert not np.isin(status, (OUTSIDE, BEACHED)).any()
    assert not any(t[f"berg_n_no_{what}"].any() for what in ("wind", "water", "ice", "bed"))
    print("counts", {n: t[f"berg_n_{n}"].tolist() for n in
                     ("grounded", "refloated", "capsized", "locked", "slid", "held")})

    import numba
    before = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        one = ic.run(case.fleet(tmp_path / "one", sea, streams, three_d=three_d,
                                berg={} if three_d else ic.SURFACE, numerics=BEACHING)[0])
    finally:
        numba.set_num_threads(before)
    _same(one, t)


# ---------------------------------------------------------------------------
# drift by hand
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("current", [False, True], ids=["still", "sheared"])
@pytest.mark.parametrize("three_d", [True, False])
def test_drift_by_hand(tmp_path, three_d, current):
    """A wind of 10 m/s to the east at 64.75 S on bergs of 200 m, 2 km and 20 km: the velocity of
    the first step is the drift of Wagner et al. (2017a), in a sheared current plus its mean over
    the draft of 70 m (in 2-D plus the top layer).
    Mutant: the anomaly of the cells left out -> red in the sheared 3-D case."""
    lat = -64.75
    u = SHEAR if current else 0.0
    seeds = [row(-49.75 + 0.5 * i, lat, size, size / 1.5, H_70) for i, size in enumerate(SIZES)]
    cfg = _nemo(tmp_path, seeds, wind=(10.0, 0.0), files={"u": u, "three_d": three_d})
    t = ic.run(cfg)
    water = (MEAN_70 if three_d else 0.30) if current else 0.0
    want = np.array([wind_drift(size, size / 1.5, 10.0, lat) for size in SIZES])
    np.testing.assert_allclose(t["vel_u"][:, 0], water + want[:, 0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(t["vel_v"][:, 0], want[:, 1], rtol=0, atol=1e-6)


def test_locked(tmp_path):
    """Ice of 95 % and 2.5 m over a sheared current: the berg has the velocity of the ice of its
    cell and nothing of the current over its draft.
    Mutant: the anomaly added in the ice too -> red."""
    seeds = [row(-49.75, -64.75, 900, 600, H_70)]
    ice = {"conc": 0.95, "u": -0.08, "v": 0.03, "volume": 2.5}
    t = ic.run(_nemo(tmp_path, seeds, wind=(10.0, 3.0), files={"u": SHEAR, "ice": ice},
                     n_steps=4))
    assert t["berg_n_locked"][0] == 4
    np.testing.assert_allclose(t["vel_u"][0], -0.08, rtol=0, atol=1e-6)
    np.testing.assert_allclose(t["vel_v"][0], 0.03, rtol=0, atol=1e-6)


def test_bottom_step(tmp_path):
    """0.5 m/s on every side, a bottom step from 400 to 180 m at 50 W, a draft of 165.85 m.  Seen
    from the deep cell beside the side the layer from 100 to 200 m is 80 m thick there:
    (100 + 65.85 * 80 / 100) * 0.5 / 165.85 = 0.4603 m/s; from the shallow cell 0.5 m/s.  A berg of
    83 m draft, shallower than the side, has 0.5 m/s on both sides, and both cross it.
    Mutant: the mean without the thickness of the sides -> 0.5 m/s in the deep cell too."""
    seeds = [row(lon, -64.75, 600, 400, thick) for lon, thick in
             ((-50.0 - 1e-7, 200.0), (-50.0 + 1e-7, 200.0), (-50.0 - 1e-7, 100.0))]
    t = ic.run(_nemo(tmp_path, seeds, n_steps=3, files={
        "u": 0.5, "bed": lambda lon, lat: np.where(lon > -50.0, 180.0, 400.0)}))
    draft = RATIO * 200.0
    deep = (100.0 + (draft - 100.0) * 80.0 / 100.0) * 0.5 / draft
    assert deep == pytest.approx(0.4603, abs=1e-4)
    np.testing.assert_allclose(t["vel_u"][:, 0], [deep, 0.5, 0.5], rtol=0, atol=1e-4)
    assert (t["status"] == SURFACED).all() and (t["lon"][:, -1] > -49.99).all()


# ---------------------------------------------------------------------------
# coasts and open edges
# ---------------------------------------------------------------------------

def test_coast_straight(tmp_path):
    """A wind to the east onto a coast at 48.5 W, with ``numerics.beaching`` on: of each step the
    part across the coast is lost whole, so the berg keeps its longitude, and the part along it
    (to the north) is kept.  On the way, at 64.5 S, the floor steps from 400 to 180 m, deeper
    than the draft of 58 m: the side there is closed below only, no coast.
    Mutants: the closed sides not marked and the dry cells open to the berg; a side closed at
    some level taken as a coast -> the berg stops before the step."""
    lat = -64.75
    seeds = [row(-48.501, -64.501, 200, 133, H_70)]
    t = ic.run(_nemo(tmp_path, seeds, wind=(10.0, 0.0), n_steps=6, numerics=BEACHING, files={
        "land": lambda lon, lat: lon > -48.6,
        "bed": lambda lon, lat: np.where(lat > -64.5, 180.0, 400.0)}))
    lat = -64.5
    assert t["lat"][0, -1] > -64.497
    assert t["berg_n_slid"][0] == 6 and (t["status"] == SURFACED).all()
    np.testing.assert_allclose(t["vel_u"][0], 0.0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(t["vel_v"][0], wind_drift(200.0, 133.0, 10.0, lat)[1], rtol=2e-4)
    np.testing.assert_allclose(t["lon"][0], -48.501, rtol=0, atol=1e-12)


def test_coast_corner(tmp_path):
    """A wind to the east pushes a berg of 200 m to the north-east into a corner of land at
    48.5 W, 64.5 S: it slides to the north side, then to the east side, and is held there.
    Mutant: the slide not ended before the second side -> the berg is not there."""
    seeds = [row(-48.501, -64.501, 200, 133, H_70)]
    t = ic.run(_nemo(tmp_path, seeds, wind=(10.0, 0.0), n_steps=8, numerics=BEACHING,
                     files={"land": lambda lon, lat: (lon > -48.6) | (lat > -64.6)}))
    assert (t["status"] == SURFACED).all() and t["berg_n_held"][0] >= 4
    assert t["berg_n_slid"][0] >= 1
    assert sd.chord_m(t["lon"][0, -1], t["lat"][0, -1], -48.5, -64.5) < 0.1
    assert np.ptp(t["lon"][0, -4:]) == 0.0 and np.ptp(t["lat"][0, -4:]) == 0.0
    assert not t["vel_u"][0, -4:].any() and not t["vel_v"][0, -4:].any()


@pytest.mark.parametrize("border", ["land", "open"])
def test_coast_border(tmp_path, border):
    """A wind to the west at the western border of the box, beaching on.  A ring of land (its side
    at 54 W) keeps the berg, which slides along it to the south; through an open edge (54 W too,
    1.4 km from the start, at 650 m a step) it leaves at the position of its step start,
    ``OUTSIDE``.
    Mutant: an open side read as a coast -> the second stays."""
    lat = -64.75
    start = -53.999 if border == "land" else -53.97
    seeds = [row(start, lat, 200, 133, H_70)]
    t = ic.run(_nemo(tmp_path, seeds, wind=(-10.0, 0.0), n_steps=6, numerics=BEACHING,
                     files={"border": border}))
    status = t["status"][0]
    assert not (status == BEACHED).any()
    if border == "land":
        assert (status == SURFACED).all() and t["berg_n_slid"][0] == 6
        np.testing.assert_allclose(t["lon"][0], start, rtol=0, atol=1e-12)
        np.testing.assert_allclose(t["vel_v"][0], -wind_drift(200.0, 133.0, 10.0, lat)[1],
                                   rtol=2e-4)
    else:
        assert status.tolist()[:2] == [SURFACED, SURFACED] and status[-1] == OUTSIDE
        assert not t["berg_n_held"][0] and not t["berg_n_slid"][0]
        assert -54.0 < t["lon"][0, -1] < -53.98


# ---------------------------------------------------------------------------
# the melt against another mesh
# ---------------------------------------------------------------------------

def test_melt_is_that_of_other_meshes(tmp_path):
    """Uniform water, wind and ice of 50 %: the masses, sizes and quanta of the three melts on the
    C-grid are those on the FESOM2 node mesh to 1e-9, since the module sees the same numbers.
    Mutant: the ice concentration of the cells read as 0 -> the waves are not damped, red."""
    temp, salt = 1.5, 34.0
    days = np.arange(4.0)
    seeds = [row(-50.1 + 0.2 * i, -64.9, size, size / 1.5, thick)
             for i, (size, thick) in enumerate(((100, 30), (600, 120), (1500, 250)))]
    out = {}
    for mesh in ("node", "cgrid"):
        folder = tmp_path / mesh
        if mesh == "node":
            sea = ic.ocean(folder, days=days, u=0.2, temp=temp, salt=salt)
            streams = {"ice": ic.ice(folder, sea, days, 0.5, 0.1, 0.0, 1.0)}
            build = ic.berg_config
        else:
            sea, streams = case.nemo(folder, days=days, u=0.2, temp=temp, salt=salt, ice={
                "conc": 0.5, "u": 0.1, "v": 0.0, "volume": 1.0})
            build = case.config
        streams["atmos"] = ic.wind(folder, np.arange(0.0, 3.1, 0.25), 8.0, 3.0)
        out[mesh] = ic.run(build(folder, sea, seeds, streams, dt=6 * HOUR, n_steps=8))
    assert all((out["node"][name][:, -1] > 0).all() for name in ic.MELTS[:2])
    for name in ("berg_mass", "berg_length", "berg_width", "berg_thickness", *ic.MELTS):
        np.testing.assert_allclose(out["cgrid"][name], out["node"][name], rtol=1e-9, atol=0,
                                   err_msg=name)


# ---------------------------------------------------------------------------
# the north fold
# ---------------------------------------------------------------------------

def test_fold(tmp_path):
    """A flow to the north carries bergs over the F-pivot fold, the segment of the equator between
    1 W and 1 E.  On the mesh turned by the angles of FESOM2 they end where they do on the
    geographic one, within 6 m of 86 km: the sides of a cell are straight in the longitude and
    latitude of one frame only, and a particle without a module ends as far apart.
    Mutant: the sign of the sides not turned behind the fold -> red."""
    days = np.arange(4.0)
    sea = case.fold(tmp_path, days=days, vy=0.5)
    streams = {"atmos": sd.stream(sd.wind_file(
        tmp_path / "wind.nc", np.arange(0.0, 3.1, 0.25) * DAY, 0.0, 0.0, lon=np.arange(-6.0, 6.1, 1.0),
        lat=np.arange(-6.0, 6.1, 1.0)), sd.WIND_ROLES)}
    seeds = [row(lon, -0.3, 200, 133, 10.0) for lon in (-0.45, 0.35)]
    ends = {}
    for rotation in (None, "fesom2"):
        cfg = case.config(tmp_path, sea, seeds, streams, dt=3 * HOUR, n_steps=16,
                          berg={**ic.SURFACE, "decay": False, "grounding": False},
                          output=f"out_{rotation}.nc",
                          mesh={"rotation": rotation} if rotation else {})
        ends[rotation] = ic.read(ic.launch(cfg)[0])
    a, b = ends[None], ends["fesom2"]
    assert (a["status"] == SURFACED).all() and (b["status"] == SURFACED).all()
    # two days at 0.5 m/s are 0.78 degrees
    assert (a["lat"][:, -1] > 0.3).all(), a["lat"][:, -1]
    np.testing.assert_allclose(a["vel_v"], 0.5, rtol=0.02)
    away = sd.chord_m(a["lon"][:, -1], a["lat"][:, -1], b["lon"][:, -1], b["lat"][:, -1])
    assert (away < 6.0).all(), away


# ---------------------------------------------------------------------------
# cut and split
# ---------------------------------------------------------------------------

@pytest.mark.chain
def test_cut_and_split(tmp_path):
    """The case with breakup: a run cut into three jobs, one with a read-ahead of two records and a
    folder of shared snapshots, and two shards write the stores of the whole run.
    Mutant: the number of a berg of a shard counted from 0 in its draws -> the shards differ."""
    seeds = ic.FLEET + ic.BIG
    keys = {"seeds": seeds, "output": "out.zarr", "berg": ic.BREAK}
    cfg, sea, streams = case.fleet(tmp_path / "whole", numerics={"prefetch_background": 0}, **keys)
    oc.quietly(lambda: rh.uncut(cfg))
    t = ic.read(tmp_path / "whole" / "out.zarr")
    ic.check_every_record(t)
    assert t["berg_calved"].any() and t["berg_n_slid"].any() and t["berg_n_locked"].any()

    same = {**keys, "seeds": tmp_path / "whole" / "seeds.dat"}
    legs = case.fleet(tmp_path / "legs", sea, streams, numerics={"prefetch_background": 0},
                      **same)[0]
    codes = []
    oc.quietly(lambda: codes.extend(rh.jobs(legs, (11, 22))))
    assert codes == [75, 75, 0]
    rh.assert_runs_equal(tmp_path / "legs", tmp_path / "whole", label="three jobs")

    ahead = case.fleet(tmp_path / "ahead", sea, streams, numerics={
        "prefetch_background": 2, "shared_fields_dir": str(tmp_path / "shared")}, **same)[0]
    oc.quietly(lambda: rh.uncut(ahead))
    _same(ic.read(tmp_path / "ahead" / "out.zarr"), t)

    parts = oc.split(cfg, tmp_path / "shards", 2)
    for part in parts:
        code, text = oc.kelp("run", part)
        assert code == 0, text
    oc.quietly(lambda: oc.utils("concat_trajectories").main(
        [str(tmp_path / "out.zarr"), *(str(p.parent / "out.zarr") for p in parts)]))
    rh.assert_stores_bitwise(tmp_path / "out.zarr", tmp_path / "whole" / "out.zarr",
                             label="shards", skip_attrs=("kelp_run_record", "sharded_from"))


# ---------------------------------------------------------------------------
# statistics and the chain
# ---------------------------------------------------------------------------

def test_statistics(tmp_path):
    """A budget weighted by ``berg_mass`` over an open box: each status holds the mass of its bergs
    in the trajectories, ice that has left stands in ``outside``, and at every step the statuses,
    the melt and the calved mass make up the release in whole quanta.
    Mutant: a berg that leaves through an open edge held at it -> nothing stands in outside."""
    from kelp.statistics.read import open_statistics
    budget = {"weights": {"property": "berg_mass", "quantum": Q, "max": 1e13, "units": "kg"},
              "windows": {"w": {"every_days": ic.FLEET_DT / DAY}},
              "items": [{"name": "b", "type": "budget", "window": "w", "by": ["window"],
                         "weighted": True}]}
    seeds = ic.FLEET + ic.BIG
    cfg = case.fleet(tmp_path, border="open", seeds=seeds, berg=ic.BREAK, statistics=budget)[0]
    t = ic.read(ic.launch(cfg)[0])
    status = t["status"]
    assert ((status[:, 0] == SURFACED) & (status[:, -1] == OUTSIDE)).any()
    item = open_statistics(str(tmp_path / "out_stats.zarr")).items["b"]
    weight = item["weight"].transpose("window", "status")
    names = [str(s) for s in weight["status"].values]
    got = weight.values[:ic.FLEET_STEPS] / Q
    # the last mass and the last counters of a berg that has left are those of its last step here
    held = {}
    for name in ("berg_mass", *ic.MELTS, "berg_calved"):
        a = np.array(t[name] / (Q if name == "berg_mass" else 1), dtype=float)
        for p in range(len(seeds)):
            for g in range(1, ic.FLEET_STEPS):
                if status[p, g] == OUTSIDE:
                    a[p, g] = a[p, g - 1]
        held[name] = np.where(status == ic.NOT_RELEASED, 0.0, a)
    for name, code in (("surfaced", SURFACED), ("settled", SETTLED), ("retired", RETIRED),
                       ("outside", OUTSIDE)):
        np.testing.assert_array_equal(
            got[:, names.index(name)],
            np.where(status == code, held["berg_mass"], 0.0).sum(axis=0), err_msg=name)
    assert got[-1, names.index("outside")] > 0
    q0 = np.where(status != ic.NOT_RELEASED, t["berg_q0"][:, None], 0).sum(axis=0)
    gone = sum(held[n] for n in (*ic.MELTS, "berg_calved")).sum(axis=0)
    np.testing.assert_array_equal(got.sum(axis=1) + gone, q0)


def test_chain(tmp_path):
    """Run A on the NEMO files breaks up; the fragments and the meltwater of its store are seeds
    that all lie in wet cells of the mesh, and runs B (bergs) and C (passive water) start.
    Mutant: the seeds of the tool written 3 degrees to the east -> seeds on land."""
    tool = oc.utils("iceberg_seeds")
    a_cfg, sea, streams = case.fleet(tmp_path / "a", seeds=ic.FLEET + ic.BIG, berg=ic.BREAK)
    a = ic.run(a_cfg)
    store = tmp_path / "a" / "out.nc"
    kw = {"start": "2005-01-01", "dt": ic.FLEET_DT}
    out = {}
    oc.quietly(lambda: out.update(frag=tool.fragments([store], tmp_path / "frag.dat", mass=2e10,
                                                      **kw)))
    melted = sum(np.maximum(a[n][:, -1], 0) for n in ic.MELTS).sum()
    oc.quietly(lambda: out.update(water=tool.meltwater([store], tmp_path / "water.dat",
                                                       mass=Q * round(float(melted) / 500), **kw)))
    wet = sea.bed.reshape(case.N, case.N) > 0
    for name in ("frag.dat", "water.dat"):
        seeds = np.loadtxt(tmp_path / name, comments="#", ndmin=2)
        assert len(seeds) > 5 and wet[case.cell_of(seeds[:, 0], seeds[:, 1])].all(), name

    b = ic.run(case.config(tmp_path / "b", sea, tmp_path / "frag.dat", streams, dt=ic.FLEET_DT,
                           n_steps=min(out["frag"]["n_steps"], 40)))
    assert (b["status"] == SURFACED).any() and b["berg_q0"].max() > 0

    def passive(doc):
        del doc["modules"], doc["data"]["aux_streams"]
    cfg = case.config(tmp_path / "c", sea, tmp_path / "water.dat", streams, dt=ic.FLEET_DT,
                      n_steps=min(out["water"]["n_steps"], 40), change=passive,
                      numerics={"diffusion": {"enabled": True, "az_enabled": True,
                                              "az_const": 0.01, "seed": 3}})
    c = ic.read(ic.launch(cfg)[0])
    assert (c["status"] == ALIVE).any() and not (c["status"] == OUTSIDE).any()


# ---------------------------------------------------------------------------
# the other integrators
# ---------------------------------------------------------------------------

def _own_path(scheme, lon, lat, n, dt, current):
    """``n`` steps of ``scheme`` in degrees for a berg of 200 m in a uniform current to the east
    and a wind of 10 m/s to the east."""
    def f(p):
        u, v = wind_drift(200.0, 133.0, 10.0, p[1])
        return np.array([(current + u) / (ic.M * math.cos(math.radians(p[1]))), v / ic.M])
    p, out = np.array([lon, lat]), []
    for _ in range(n):
        k1 = f(p)
        if scheme == "euler":
            p = p + dt * k1
        else:
            k2 = f(p + 0.5 * dt * k1)
            k3 = f(p + 0.5 * dt * k2)
            k4 = f(p + dt * k3)
            p = p + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        out.append(p)
    return np.array(out)


@pytest.mark.parametrize("scheme", ["euler", "rk4"])
def test_other_integrators(tmp_path, scheme):
    """Euler and RK4 in 3-D, a wind of 10 m/s to the east: in a uniform current of 0.2 m/s the
    positions are those of the scheme written here (the two differ by about a metre after six
    hours), within 5 cm; at a coast at 48.5 W the berg slides in every step.
    Mutants: the other scheme run -> the positions; the closed sides not marked and the dry cells
    open to the berg -> no slide."""
    free = ic.run(_nemo(tmp_path / "free", [row(-49.75, -64.75, 200, 133, H_70)],
                        wind=(10.0, 0.0), n_steps=6, files={"u": 0.2}, integrator=scheme))
    want = _own_path(scheme, -49.75, -64.75, 6, HOUR, 0.2)
    away = sd.chord_m(free["lon"][0], free["lat"][0], want[:, 0], want[:, 1])
    assert (away < 0.05).all(), away

    coast = ic.run(_nemo(tmp_path / "coast", [row(-48.501, -64.75, 200, 133, H_70)],
                         wind=(10.0, 0.0), n_steps=6, integrator=scheme, numerics=BEACHING,
                         files={"land": lambda lon, lat: lon > -48.6}))
    assert coast["berg_n_slid"][0] == 6 and (coast["status"] == SURFACED).all()
    np.testing.assert_allclose(coast["lon"][0], -48.501, rtol=0, atol=1e-12)
    np.testing.assert_allclose(coast["vel_v"][0], wind_drift(200.0, 133.0, 10.0, -64.74)[1],
                               rtol=2e-3)
