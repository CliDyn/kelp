"""Two-state sea ice: a run cut and resumed, a run split into shards, and the run without ice.

Full runs on the equatorial strip of ``tests/_ice_strip.py`` through ``kelp run --resume`` (the
cuts) and ``run_tracking`` (the comparisons with the module off).  A cut or sharded run equals
the whole one bit for bit; a run with the module on and no ice equals the run without the module
bit for bit.

The expected counts are those of an independent reference model of the rules on an exact plane
world (NumPy only) with the package's counter random numbers.  The runs start from the same
positions on a mesh with the same cells and the same time records, and their particles are
released one step after the start, because the reference counts its steps (which key the random
kicks) from 1: the global step ``g`` of a run is the reference's step.  Every state of every
particle was checked equal to the reference's.

An equality can hold because nothing was tested, so each group has controls: the same comparison
with one item left out of the restore, or with another blend of the two velocities, must fail,
and by the number of particles the reference gives.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from tests import _resume_helpers as rh
from tests._ice_strip import (ALIVE, BEACHED, DAY, FROZEN_IN, HOUR, ICE, KM, LANDFAST, M,
                              NOT_RELEASED, OUTSIDE, SURFACED, Run, daily, edge_a, hashed_seeds,
                              ramp, run, strip_case, world_g)

#: one step of 6 h: the release of the runs compared with the reference (module docstring)
STEP = 6 * HOUR


@pytest.fixture(scope="module", autouse=True)
def _shared_drivers(tmp_path_factory):
    """The generated drivers of the file's runs in one folder, so equal ones compile once."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        yield


def _bits(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64)).view(np.int64)


def _kelp_run(cfg, *extra) -> int:
    from kelp.cli.main import main
    return int(main(["run", str(cfg), "--resume", *map(str, extra)]))


def _again(whole: Run, folder, **data) -> Path:
    """The configuration of ``whole`` with its own output (and ``data`` keys) in ``folder``: the
    same input files, so both runs have the same run record."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    doc = yaml.safe_load((whole.folder / "config.yaml").read_text())
    doc["data"].update(output_path=str(folder / Path(doc["data"]["output_path"]).name), **data)
    (folder / "config.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    return folder / "config.yaml"


def _changed(a: Run, b: Run) -> int:
    """The number of particles whose last record differs (position, status or reason)."""
    diff = (a.status[:, -1] != b.status[:, -1]) | (a.reason[:, -1] != b.reason[:, -1])
    for name in ("lon", "lat"):
        diff |= _bits(a.t[name][:, -1]) != _bits(b.t[name][:, -1])
    return int(diff.sum())


def _dropping(monkeypatch, *names):
    """From now on a restore loses the properties ``names``: they come back as 0."""
    import kelp.writers
    real = kelp.writers.load_restart

    def load(path):
        r = real(path)
        extras = dict(r["state"].extras)
        for name in names:
            extras[name] = np.zeros_like(extras[name])
        return {**r, "state": r["state"].replace(extras=extras)}

    monkeypatch.setattr(kelp.writers, "load_restart", load)


def _cut_once(cfg, g) -> Run:
    """The run stopped after global step ``g`` and finished by a second job."""
    from kelp.resume import EXIT_BUDGET
    assert _kelp_run(cfg, "--stop-every", g) == EXIT_BUDGET
    assert _kelp_run(cfg) == 0
    return Run(Path(cfg).parent)


# ---------------------------------------------------------------------------
# streaks, residence and random kicks across a cut
# ---------------------------------------------------------------------------

COUNTS = ("ice_entries", "ice_releases", "ice_forced_releases", "ice_deferred_entries",
          "ice_deferred_releases")
STATISTICS = {
    "grids": {"g": {"lonlat": {"lon": [-1.0, 12.0, 0.5], "lat": [-2.0, 2.0, 0.5]}}},
    "items": [{"name": "map", "type": "counts", "by": ["cell"], "grid": "g"},
              {"name": "f", "type": "failures", "by": ["cell"], "grid": "g"}]}


def _cloud(tmp) -> Path:
    """60 particles under the moving ice edge (ocean +0.05 m/s, ice -0.05 m/s, ``Kh`` 50 m2/s)
    with streaks of 3 and residence times of 4 steps in the water and 120 in the ice."""
    seeds = hashed_seeds(60, (330.0, 470.0), (-50.0, 50.0), key=999, salt=3, draws=(7, 8))
    edge = ramp(edge_a)
    return strip_case(
        tmp, x0=[(x, y, 0.0, STEP) for x, y in seeds], n_steps=241, ocean_u=0.05, ice_u=-0.05,
        conc=lambda t, x, y: edge(t - STEP, x), times=daily(62), ice_times=daily(62, -0.75),
        kh=50.0, mesh={"dx_km": 20.0, "rows_km": tuple(range(-200, 201, 20))},
        module={"n_in": 3, "N_out": 3, "N_res_water": 4, "N_res_ice": 120, "counts": True},
        sections={"numerics": {"diffusion": {"seed": 12345}}, "statistics": STATISTICS,
                  "data": {"output_path": str(Path(tmp) / "out.zarr")}})


@pytest.fixture(scope="module")
def cloud(tmp_path_factory, _shared_drivers) -> Run:
    """The uncut run."""
    cfg = _cloud(tmp_path_factory.mktemp("cloud"))
    assert _kelp_run(cfg) == 0
    return Run(cfg.parent)


def test_cloud_counts(cloud):
    """60 entries, 60 releases, 17 of them forced (no ice node left), 5 steps in which an entry
    waited for the residence time and 160 in which a release did.

    Red when: a release ignores the residence; ``ice_forced`` is not cleared or not booked; a
    residence is not reset at a switch; ``Kh`` moves particles in ice."""
    assert cloud.status.shape == (60, 241)
    assert (cloud.status[:, 0] == NOT_RELEASED).all() and (cloud.status[:, -1] == ALIVE).all()
    assert [cloud.total(n) for n in COUNTS] == [60, 60, 17, 5, 160]


def test_cut_equals_uncut(tmp_path, cloud):
    """The run stopped by ``--stop-every 60`` after the steps 60, 120 and 180 equals the uncut
    one bit for bit: trajectories, module properties, statistics and the last checkpoint.

    Red when: a property of the module is not restored."""
    from kelp.resume import EXIT_BUDGET
    cfg = _again(cloud, tmp_path)
    assert [_kelp_run(cfg, "--stop-every", 60) for _ in range(4)] == [EXIT_BUDGET] * 3 + [0]
    rh.assert_runs_equal(cfg.parent, cloud.folder, label="cut")


@pytest.mark.parametrize("g, dropped, changed", [
    (56, ("ice_res_steps",), 1),
    (2, ("ice_entry_streak", "ice_free_streak"), 6),
    (4, COUNTS, 0)], ids=["residence", "streaks", "counts"])
def test_lost_property_shows(tmp_path, monkeypatch, cloud, g, dropped, changed):
    """Controls of the equality above: a restore after step ``g`` that loses the residence time
    changes the end of 1 particle, one that loses the streaks 6, one that loses the counts
    none, only the counts."""
    _dropping(monkeypatch, *dropped)
    r = _cut_once(_again(cloud, tmp_path), g)
    assert _changed(r, cloud) == changed
    if not changed:
        assert [r.total(n) for n in COUNTS] != [cloud.total(n) for n in COUNTS]
        for name in ("lon", "lat", "status", "failure_reason", "ice_entry_n", "ice_exit_n"):
            rh.assert_bitwise(r.t[name], cloud.t[name], name)


def test_restarted_step_count_shows(tmp_path, monkeypatch, cloud):
    """Control of the equality above: with the global step of the random kicks counted from 0
    again after a cut at step 120 all 60 particles end elsewhere."""
    from kelp.numerics import integrators
    from kelp.resume import EXIT_BUDGET
    cfg = _again(cloud, tmp_path)
    assert _kelp_run(cfg, "--stop-every", 120) == EXIT_BUDGET
    real = integrators._fill_uniform_kicks
    monkeypatch.setattr(integrators, "_fill_uniform_kicks", lambda kx, ky, dt, seed, real_id, g, *a:
                        real(kx, ky, dt, seed, real_id, np.uint64(int(g) - 120), *a))
    assert _kelp_run(cfg) == 0
    assert _changed(Run(cfg.parent), cloud) == 60


def test_forced_flag_is_not_checkpointed(cloud):
    """The checkpoint holds every property of the module but ``ice_forced`` and
    ``ice_deferred``, which each step writes before it reads them.

    Red when: one of them is declared with ``restart=True``."""
    held = rh.read_store(cloud.folder / "out_stats_restart.nc")[1]
    names = {n[len("restart_extra_"):] for n in held if n.startswith("restart_extra_")}
    assert {"ice_res_steps", "ice_entry_streak", "ice_free_streak", "landfast_streak",
            "release_streak", *COUNTS} <= names
    assert not {"ice_forced", "ice_deferred"} & names


@pytest.mark.filterwarnings("ignore:sharded runs reproduce")
def test_shards_equal_whole(tmp_path, cloud, monkeypatch):
    """Two shards of the seed file, run on their own and merged, equal the whole run bit for
    bit: trajectories, summaries of the module and statistics.

    Red when: the kicks of a shard ignore its particle offset."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "utils"))
    from concat_trajectories import concat_trajectories
    from split_seeds import split_seeds

    from kelp.statistics.merge import concat_statistics
    parts = []
    for k, seeds in enumerate(split_seeds(cloud.folder / "seeds.dat", 2, outdir=tmp_path / "s")):
        cfg = _again(cloud, tmp_path / f"shard_{k}", inicloud=str(seeds))
        assert _kelp_run(cfg) == 0
        parts.append(cfg.parent)
    concat_trajectories([p / "out.zarr" for p in parts], tmp_path / "merged.zarr")
    rh.assert_stores_bitwise(tmp_path / "merged.zarr", cloud.folder / "out.zarr",
                             skip_attrs=("kelp_run_record", "sharded_from"), label="shards")
    concat_statistics([str(p / "out_stats.zarr") for p in parts],
                      str(tmp_path / "merged_stats.zarr"), kind="shards", expected_particles=60)
    rh.assert_content_equal(tmp_path / "merged_stats.zarr", cloud.folder / "out_stats.zarr",
                            label="shards")


# ---------------------------------------------------------------------------
# the LANDFAST streaks across a cut
# ---------------------------------------------------------------------------

#: ice speed by day (m/s): fast, slow on days 6-15, fast
SLOW_SPELL = [0.05 if d <= 5 or d > 15 else 0.005 for d in range(41)]


def _packed(tmp) -> Path:
    """Ten particles released in ice (A = 0.95) that comes to rest and moves again."""
    seeds = hashed_seeds(10, (300.0, 900.0), (-30.0, 30.0), key=999, salt=4, draws=(7, 8))
    return strip_case(tmp, **world_g(
        SLOW_SPELL, [0.95] * 41, x0=seeds,
        mesh={"dx_km": 20.0, "rows_km": tuple(range(-50, 51, 20))},
        module={"landfast": True, "landfast_gate": "none", "n_fast": 3, "release_steps": 3}))


@pytest.fixture(scope="module")
def packed(tmp_path_factory, _shared_drivers) -> Run:
    """The uncut run."""
    cfg = _packed(tmp_path_factory.mktemp("packed"))
    assert _kelp_run(cfg) == 0
    return Run(cfg.parent)


def test_landfast_cut_equals_uncut(tmp_path, packed):
    """Ten particles become ``LANDFAST`` at step 8 and are frozen in again at step 18; the run
    cut after steps 7 and 17, with both streaks pending, equals the uncut one bit for bit.

    Red when: ``landfast_streak`` or ``release_streak`` is not restored; a ``LANDFAST`` exit or
    entry is not booked."""
    held = (packed.status == BEACHED) & (packed.reason == LANDFAST)
    want = np.zeros(40, dtype=bool)
    want[7:17] = True                             # the records of the steps 8 ... 17
    np.testing.assert_array_equal(held, np.broadcast_to(want, held.shape))
    assert (packed.state == ICE).all()
    assert [packed.total(n) for n in ("landfast_entries", "landfast_exits", "ice_entries",
                                      "ice_releases")] == [10, 10, 0, 0]
    cfg = _again(packed, tmp_path)
    assert rh.jobs(cfg, (6, 16)) == [75, 75, 0]
    rh.assert_runs_equal(cfg.parent, packed.folder, label="cut")


@pytest.mark.parametrize("steps, dropped", [(6, "landfast_streak"), (16, "release_streak")])
def test_lost_landfast_streak_shows(tmp_path, monkeypatch, packed, steps, dropped):
    """Controls: a restore after step 6 without ``landfast_streak``, or after step 16 without
    ``release_streak``, delays the change of all ten particles."""
    _dropping(monkeypatch, dropped)
    assert _changed(_cut_once(_again(packed, tmp_path), steps - 1), packed) == 10


# ---------------------------------------------------------------------------
# without ice the module changes nothing
# ---------------------------------------------------------------------------

#: 0-300 km by 0-100 km in cells of 20 km
BOX = {"x_km": (0.0, 300.0), "dx_km": 20.0, "rows_km": tuple(range(0, 101, 20))}
#: three particles at a coordinate of -0.0 in water at rest, thirteen in the current; the last
#: next to the node (120 km, 40 km)
SIXTEEN = ([(-0.0, 10.0), (-0.0, 90.0), (10.0, -0.0)]
           + hashed_seeds(12, (100.0, 180.0), (10.0, 90.0), key=5, salt=0, draws=(3, 4))
           + [(125.0, 45.0)])
IN_ICE = [(250.0, 30.0), (260.0, 50.0), (270.0, 70.0)]


def _current(t, x, y):
    """0.02-0.035 m/s east of 80 km; at rest west of it, written as -0.0 on part of the edge."""
    i = np.round(x / (20.0 * KM))
    return np.where(i >= 5, 0.02 + 0.001 * i,
                    np.where((i == 0) & (y <= 40.0 * KM), -0.0, 0.0))


def _cross_current(t, x, y):
    i, j = np.round(x / (20.0 * KM)), np.round(y / (20.0 * KM))
    return np.where(i >= 5, 0.001 * (j - 2), np.where(j == 0, -0.0, 0.0))


def _east(value):
    """``value`` on the nodes from 240 km on, 0 west of them, NaN on the node (120, 40) km."""
    def field(t, x, y):
        out = np.where(x >= 239.9 * KM, value, 0.0)
        out[(np.abs(x - 120.0 * KM) < 1.0) & (np.abs(y - 40.0 * KM) < 1.0)] = np.nan
        return out
    return field


def _none_in_the_run(t, x, y):
    """No ice from day 0 to day 11; the records a day before and a day after have some, which no
    step reads (the units of a concentration are read from its values, and a file without any
    ice along the run's way is refused)."""
    return 0.9 if not -0.5 * DAY < t < 11.5 * DAY else 0.0


def _box(tmp, *, seeds=SIXTEEN, time_dir=1, kh=0.0, ice=False, **kw) -> Run:
    fields = dict(ice_u=_east(0.01), ice_v=_east(0.0), conc=_east(1.0)) if ice else dict(
        ice_u=0.0, conc=_none_in_the_run)
    module = {"backward": "symmetric", "counts": True, **kw.pop("module", {})}
    return run(strip_case(
        tmp, x0=[(x, y, 0.0, STEP) for x, y in seeds], n_steps=41, time_dir=time_dir, kh=kh,
        ocean_u=_current, ocean_v=_cross_current, times=daily(12), ice_times=daily(14, -1),
        mesh=BOX, module=module, **fields, **kw,
        sections={"numerics": {"diffusion": {"seed": 12345}}} if kh else None))


def _same_run(on: Run, off: Run):
    for name in ("lon", "lat", "vel_u", "vel_v"):
        np.testing.assert_array_equal(_bits(on.t[name]), _bits(off.t[name]), err_msg=name)
    np.testing.assert_array_equal(on.status, off.status)
    np.testing.assert_array_equal(on.reason, off.reason)


def _lost(r: Run) -> int:
    return int(((r.status[:, -1] == OUTSIDE) | ~np.isfinite(r.x_km[:, -1])).sum())


@pytest.mark.parametrize("time_dir", [1, -1], ids=["forward", "backward"])
@pytest.mark.parametrize("kh", [0.0, 20.0], ids=["no_diffusion", "diffusion"])
def test_no_ice_equals_module_off(tmp_path, kh, time_dir):
    """With a concentration of 0 throughout the run 16 particles have the bits of the run without
    the module, also a latitude of -0.0, which a backward run in water at rest keeps.

    Red when: the lock blends by arithmetic; a missing ice node stops a particle in the water."""
    on = _box(tmp_path / "on", kh=kh, time_dir=time_dir)
    off = _box(tmp_path / "off", kh=kh, time_dir=time_dir, sea_ice=False)
    _same_run(on, off)
    if time_dir < 0 and kh == 0.0:
        assert on.t["lat"][2, -1] == 0.0 and np.signbit(on.t["lat"][2, -1])


@pytest.mark.parametrize("time_dir", [1, -1], ids=["forward", "backward"])
def test_ice_elsewhere(tmp_path, time_dir):
    """Ice (0.01 m/s) covers the domain from 240 km on, one ice node at (120, 40) km is NaN and
    ``Kh`` is 20 m2/s.  The 16 particles in the water have the bits of the run without the
    module; three particles released in ice move 8640.0 m in 10 days and get no kick.

    Red when: ``Kh`` moves particles in ice; the lock reads a NaN ice node, or finds no ice node,
    for a particle in the water and that reaches its step."""
    kw = dict(ice=True, kh=20.0, time_dir=time_dir)
    off = _box(tmp_path / "off", kh=20.0, time_dir=time_dir, sea_ice=False)
    _same_run(_box(tmp_path / "water", **kw), off)
    r = _box(tmp_path / "ice", seeds=IN_ICE, module={"initial_state": "ice"}, **kw)
    assert (r.status[:, 1:] == SURFACED).all() and (r.reason[:, 1:] == FROZEN_IN).all()
    lon0, lat0 = (np.asarray(IN_ICE) * KM / M).T
    np.testing.assert_array_equal(r.t["lat"][:, 1:], np.broadcast_to(lat0[:, None], (3, 40)))
    moved = (r.t["lon"][:, -1] - lon0) * np.cos(np.deg2rad(lat0)) * M
    np.testing.assert_allclose(moved, time_dir * 0.01 * 10 * DAY, rtol=0, atol=1e-6)


def _blend_by_arithmetic(monkeypatch, u_ice):
    """Replace the lock's selects by ``(1 - alpha) (U + 0.0) + alpha U_ice`` for every particle,
    ``U_ice`` the plain interpolation of the node field ``u_ice`` (NaN nodes included)."""
    from kelp.numerics import ice_drift

    def plain(lon, lat):
        xi, eta = lon * M / (20.0 * KM), lat * M / (20.0 * KM)
        i, j = np.clip(np.floor(xi), 0, 14), np.clip(np.floor(eta), 0, 4)
        a, b = xi - i, eta - j
        node = lambda di, dj: u_ice(0.0, (i + di) * 20.0 * KM, (j + dj) * 20.0 * KM)
        return np.where(a >= b, (1 - a) * node(0, 0) + (a - b) * node(1, 0) + b * node(1, 1),
                        (1 - b) * node(0, 0) + a * node(1, 1) + (b - a) * node(0, 1))

    def stage(lock, mesh, s, time_dir, lon, lat, U, V, ok, mask, *, am, sl=None):
        alpha = lock.alpha if sl is None else lock.alpha[sl]
        ice = time_dir * plain(np.asarray(lon), np.asarray(lat))
        return ((1.0 - alpha) * (U + 0.0) + alpha * ice,
                (1.0 - alpha) * (V + 0.0) + alpha * (0.0 * ice), ok)

    monkeypatch.setattr(ice_drift, "lock_stage", stage)


@pytest.mark.parametrize("time_dir, changed", [(1, []), (-1, [2])], ids=["forward", "backward"])
def test_blend_by_arithmetic_shows(tmp_path, monkeypatch, time_dir, changed):
    """Control of the equality without ice: with an arithmetic blend in place of the selects no
    particle changes its bits forward, and backward the one at a latitude of -0.0 does.  (The
    reference also keeps a longitude of -0.0; a run turns it into +0.0 in the wrap of the
    longitude after every step, with and without the module.)"""
    off = _box(tmp_path / "off", time_dir=time_dir, sea_ice=False)
    _blend_by_arithmetic(monkeypatch, lambda t, x, y: 0.0 * x)
    on = _box(tmp_path / "on", time_dir=time_dir)
    diff = (_bits(on.t["lon"]) != _bits(off.t["lon"])) | (_bits(on.t["lat"]) != _bits(off.t["lat"]))
    assert np.flatnonzero(diff.any(axis=1)).tolist() == changed


def test_blend_by_arithmetic_loses_particles(tmp_path, monkeypatch):
    """Control of the equality beside the NaN ice node: with the arithmetic blend 7 particles
    are lost, where the run without the module and the run with the selects lose the same 2 at
    the boundary."""
    assert _lost(_box(tmp_path / "off", kh=20.0, sea_ice=False)) == 2
    assert _lost(_box(tmp_path / "select", kh=20.0, ice=True)) == 2
    _blend_by_arithmetic(monkeypatch, _east(0.01))
    assert _lost(_box(tmp_path / "blend", kh=20.0, ice=True)) == 7
