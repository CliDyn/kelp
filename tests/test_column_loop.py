"""An iceberg in the time loop: what the loop hands to the ``post_step`` kernels, the hold at the
edge of the mesh, a property that starts anew at every step, and the invariance of a run with
averages over a draft against restarts, shards, threads, read-ahead and the shared fields.

The runs are configured FESOM2 runs of ``tests/_physics_column_probe`` on a box of 8 x 8 degrees
around (5, 5); its module makes every particle an iceberg and copies its inputs into the record.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from kelp.engine import registry
from tests import _physics_column_probe as P
from tests import _resume_helpers as rh
from tests._bitwise import assert_bitwise
from tests._physics_column_probe import DAY, HOUR, SHEAR, TEMP
from tests.test_column_terms import _probe, _sheared, _sheared_v  # noqa: F401  (a fixture)

ICEBERG, SURFACED, SETTLED, OUTSIDE = 12, 6, 7, 3


# ---------------------------------------------------------------------------
# the inputs of the post_step kernels
# ---------------------------------------------------------------------------

def _tide(k, lon, lat):
    """An elevation that differs from node to node and changes from record to record."""
    return (k + 1.0) * (0.1 * lon + 0.01 * lat ** 2)


@pytest.mark.parametrize("case,want", [
    # 6-h steps on daily records, to the last record
    ("inside", np.arange(1, 21) / 4.0),
    # a step longer than what is left of the interval ends behind the next record
    ("across", np.arange(1, 13) * 10.0 / 24.0),
    # the last step ends behind the records: the elevation at its start
    ("beyond", [50.0 / 24.0, 100.0 / 24.0, 100.0 / 24.0]),
    # discrete mode: the next record, in the last step the step's own
    ("discrete", [1.0, 2.0, 3.0, 4.0, 5.0, 5.0]),
    ("cycle", [1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 1.0])])
def test_eta_end(tmp_path, case, want):
    """The elevation of record ``k`` is ``k`` m: ``eta_nn`` is the one at the END of the step.
    Mutant: the elevation of the step start (``vel.eta``) -> red."""
    kw = {"inside": dict(dt=6 * HOUR), "across": dict(dt=10 * HOUR, integrator="euler"),
          "beyond": dict(dt=50 * HOUR, integrator="euler"),
          "discrete": dict(dt=DAY, numerics={"temporal_interp": False}),
          "cycle": dict(dt=DAY, numerics={"temporal_interp": False},
                        time_={"on_exhausted": "cycle"})}[case]
    t = P.run(P.case(tmp_path, seeds=[(4.0, 4.6, 70.0)], n_steps=len(want), u=0.0, ssh=range(6),
                     **kw))
    np.testing.assert_allclose(t["probe_eta"][0], want, rtol=1e-12, atol=1e-12)


def test_eta_at_the_end_position(tmp_path, monkeypatch):
    """The node of ``eta_nn`` is the one nearest to the position at the end of the step, and no
    whole field of elevations is blended for it.  Mutants: the node of the step start -> red;
    ``vel_end.eta`` of a blended field -> red (the blend is seen)."""
    from kelp.core import io
    from kelp.core.mesh import find_nearest_nodes
    from kelp.readers import get_reader
    blended = []
    real = io._blend
    monkeypatch.setattr(io, "_blend", lambda a, b, w: blended.append(a.ndim) or real(a, b, w))
    cfg = P.case(tmp_path, seeds=[(3.3, 4.6, 0.0), (6.4, 5.1, 70.0)], dt=6 * HOUR, n_steps=16,
                 u=1.2, ssh=_tide)
    t = P.run(cfg)
    from kelp.core.config import load_config
    mesh = get_reader("fesom2").load_mesh(load_config(str(cfg)).mesh)
    nodes = np.stack([find_nearest_nodes(mesh, t["lon"][i], t["lat"][i]) for i in range(2)])
    assert np.unique(nodes[0]).size >= 3
    day = np.arange(1, 17) / 4.0
    want = _tide(day[None, :], mesh.nodes_lon[nodes], mesh.nodes_lat[nodes])
    np.testing.assert_allclose(t["probe_eta"], want, rtol=1e-12)
    assert 1 not in blended


def test_no_elevation(tmp_path):
    """0 where the output holds no elevation."""
    t = P.run(P.case(tmp_path, seeds=[(4.0, 4.6, 70.0)], dt=6 * HOUR, n_steps=3, u=SHEAR))
    np.testing.assert_array_equal(t["probe_eta"], 0.0)


@pytest.mark.parametrize("integrator", ["euler", "rk2", "rk4"])
def test_u_start(tmp_path, integrator):
    """``u_start``, ``v_start`` are the velocity of the first stage with the draft term, the
    ``vel_u``, ``vel_v`` of the record.  Particles that are released after two steps run through
    the first two without an error although no velocity exists yet.
    Mutant: ``state.u`` taken as it is -> red (None in the first step)."""
    t = P.run(P.case(tmp_path, seeds=[(4.0, 4.6, 70.0, 12 * HOUR), (5.4, 6.0, 200.0, 12 * HOUR)],
                     dt=6 * HOUR, n_steps=6, u=_sheared, v=_sheared_v, integrator=integrator))
    assert np.all(t["status"][:, :2] == 4) and np.all(t["status"][:, 2:] == SURFACED)
    assert np.all(np.abs(t["probe_u0"][:, 2:]) > 1e-3)
    assert_bitwise(t["probe_u0"][:, 2:], t["vel_u"][:, 2:], "u_start")
    assert_bitwise(t["probe_v0"][:, 2:], t["vel_v"][:, 2:], "v_start")


def test_observer_sees_the_written_step(tmp_path):
    """The observer of a leg gets the properties as the ``post_step`` kernels of the step wrote
    them, also in a run of one step, and the statuses before they are settled.
    Mutant: the observer called before the kernels -> red (0 in place of 1)."""
    t = P.run(P.case(tmp_path, seeds=[(4.0, 4.6, 70.0)], dt=6 * HOUR, n_steps=1, u=SHEAR, bed=60.0,
                     probe={"ground": True}))
    assert [tuple(float(a[0]) for a in step) for step in P.WATCHED] == [(1.0, SURFACED, SURFACED)]
    assert int(t["status"][0, 0]) == SETTLED and int(t["failure_reason"][0, 0]) == 10


# ---------------------------------------------------------------------------
# the hold at the edge
# ---------------------------------------------------------------------------

_BEACHING = {"enabled": True, "criteria": ["depth", "coastal_element", "on_failure"],
             "depth_min": 5.0, "zone_depth": 1000.0}


@pytest.mark.parametrize("two_d", [False, True])
def test_hold_in_the_loop(tmp_path, two_d):
    """An iceberg pushed against the edge of the box for 30 steps stays where the first one began,
    ``held`` in every step and at rest; one seeded outside the box is
    ``OUTSIDE`` from the first step.  Beaching with ``on_failure`` changes no byte.
    Mutants: no hold -> red; the reasons of the step start not handed to the beaching -> red (the
    second one becomes BEACHED)."""
    kw = dict(seeds=[(8.99, 4.6, 3.0), (9.02, 5.0, 3.0), (4.0, 4.6, 3.0)], dt=6 * HOUR, n_steps=30,
              n_time=9, u=0.3, bed=4.0, two_d=two_d, probe={"anomaly": not two_d},
              grid={"levels": (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0)})
    a = P.run(P.case(tmp_path / "off", **kw))
    b = P.run(P.case(tmp_path / "on", numerics={"beaching": _BEACHING}, **kw))
    for t in (a, b):
        np.testing.assert_array_equal(t["probe_held"][0], np.arange(1, 31))
        np.testing.assert_array_equal(t["lon"][0], 8.99)
        np.testing.assert_array_equal(t["lat"][0], 4.6)
        assert np.all(t["status"][0] == SURFACED) and np.all(t["failure_reason"][0] == ICEBERG)
        np.testing.assert_array_equal(t["probe_u0"][0], 0.0)
        np.testing.assert_allclose(t["probe_u0"][2, :5], 0.3, rtol=1e-12)
        assert np.all(t["status"][1] == OUTSIDE)
        assert np.all(t["probe_held"][2] == 0) and t["lon"][2, -1] > 5.0
    for name in sorted(set(a) & set(b)):
        assert_bitwise(a[name], b[name], name)


@pytest.mark.parametrize("release", [0.0, 12 * HOUR])
def test_release_under_a_shelf(tmp_path, release):
    """Under an ice shelf (the elements east of 6 degrees) an iceberg goes out in the step of its
    release, whenever that is; one that drifts to the shelf front stays before it.
    Mutant: the step of the release taken as step 0 -> red for the later release."""
    from tests._fesom2_synth import node_ulevels
    lon, _lat, tri = _grid()
    ulevels = np.where(lon[tri - 1].min(axis=1) >= 6.0, 3, 1)
    t = P.run(P.case(tmp_path, seeds=[(7.4, 4.6, 70.0, release), (5.9, 4.6, 70.0, release)],
                     dt=6 * HOUR, n_steps=8, u=0.3, grid={
                         "ulevels": ulevels, "ulevels_nod2D": node_ulevels(tri, ulevels),
                         "nlevels": np.full(ulevels.size, 7)}))
    first = int(release // (6 * HOUR))
    assert np.all(t["status"][0, first:] == OUTSIDE)
    assert np.all(t["status"][1, first:] == SURFACED) and np.all(t["lon"][1, first:] < 6.0)
    assert t["probe_held"][1, -1] >= 5


def _grid():
    from tests._fesom2_synth import grid_geometry
    return grid_geometry(9, 9, 1.0, 1.0, 1.0)


# ---------------------------------------------------------------------------
# a property that starts anew at every step
# ---------------------------------------------------------------------------

def _uncut_and_cut(folder, cfg, cuts):
    """Run ``cfg`` uncut and in jobs that stop after the steps ``cuts``, compare the two file by
    file, and give the folder of the outputs."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, stops in (("uncut", ()), ("cut", cuts)):
            rh.jobs(cfg, stops)
            rh.move_outputs(cfg.parent, folder / name)
    rh.assert_runs_equal(folder / "cut", folder / "uncut")
    return folder / "cut"


def test_reset_and_early_stop(tmp_path):
    """``probe_last`` is 0 at the start of every step and the kernel adds ``g + 1``: each record
    holds the value of its own step.  When the records end before the run does, the restart keeps
    the value of the last step.  A run cut twice gives the same files.
    Mutants: no reset -> red (1, 3, 6, ...); the reset before the check that the records reach
    the step -> red (0 in the restart)."""
    from kelp.writers import load_restart
    cfg = P.case(tmp_path, seeds=[(4.0, 4.6, 70.0), (8.99, 5.0, 30.0)], dt=6 * HOUR, n_steps=12,
                 n_time=3, u=SHEAR)
    out = _uncut_and_cut(tmp_path, cfg, (2, 5))
    t = P.read(out / "out.nc")
    # the step that starts on the last record is the ninth
    np.testing.assert_array_equal(t["probe_last"], np.tile(np.arange(1.0, 10.0), (2, 1)))
    state = load_restart(str(out / "out_restart.nc"))["state"]
    np.testing.assert_array_equal(state.extras["probe_last"], 9.0)


# ---------------------------------------------------------------------------
# the same bytes however the run is made
# ---------------------------------------------------------------------------

def _warm(k, lon, lat):
    return (4.0 + 0.5 * np.sin(lon + 0.2 * k) + 0.1 * lat)[None, :] * np.linspace(1, 0, 6)[:, None]


#: eight icebergs of different drafts; one starts at the edge, one runs aground
_SEEDS = [(4.1, 4.3, 5.0), (5.6, 5.2, 70.0), (4.9, 6.1, 350.0), (8.99, 2.5, 123.4),
          (6.1, 3.6, 40.0), (3.3, 6.3, 80.0), (5.0, 3.1, 250.0), (3.9, 5.2, 0.0)]
_NAMES = ("lon", "lat", "z", "status", "failure_reason", "vel_u", "probe_um", "probe_tmean",
          "probe_trate", "probe_tkeel", "probe_held", "probe_last", "probe_eta", "probe_u0")


@pytest.fixture(scope="module")
def ocean(tmp_path_factory):
    """The box, shallow in the west, and its output."""
    tmp = tmp_path_factory.mktemp("ocean")
    mesh = P.box(tmp, bed=lambda lon, lat: np.where(lon < 4.0, 60.0, 400.0))
    return {"mesh": mesh, "data": P.flow(tmp, mesh, _sheared, _sheared_v, temp=_warm, ssh=_tide)}


def _case(folder, ocean, **kw):
    return P.case(folder, **{**dict(seeds=_SEEDS, dt=6 * HOUR, n_steps=10,
                                    probe={"sample": ["mean", "top", "temp"], "ground": True}),
                             **ocean, **kw})


@pytest.fixture
def uncut(tmp_path, ocean):
    t = P.run(_case(tmp_path / "reference", ocean))
    assert {SURFACED, SETTLED} == set(np.unique(t["status"]))
    # the one at the eastern edge slides along it
    assert t["lon"][3].max() < 9.0 and (np.abs(t["probe_u0"][3]) < 1e-9).any()
    return t


def _same(got, want, label):
    for name in _NAMES:
        assert_bitwise(got[name], want[name], f"{label}: {name}")


def test_resumed(tmp_path, ocean):
    """A run cut after steps 3 and 6 is the uncut run, file by file; also one whose icebergs are
    all aground after the first step, so that no particle moves in its later jobs.
    Mutant: the depth of the draft (``probe_depth``) read as 0 in a resumed job -> red."""
    _uncut_and_cut(tmp_path / "a", _case(tmp_path / "a", ocean), (3, 6))
    aground = [(3.0, 4.6, 70.0), (3.1, 5.2, 380.0)]
    out = _uncut_and_cut(tmp_path / "b", _case(tmp_path / "b", ocean, seeds=aground), (3, 6))
    t = P.read(out / "out.nc")
    assert np.all(t["status"] == SETTLED)
    np.testing.assert_array_equal(t["probe_u0"][:, 1:], 0.0)


def test_shards_and_threads(tmp_path, ocean, uncut):
    """Three shards merged, and the run on one thread, give the bytes of the run.
    Mutant: the depths of the draft in another order than the particles -> red."""
    import numba

    from tests import _fouling_runs as fr
    cfg = _case(tmp_path / "whole", ocean)
    stores = []
    for shard in fr.shards(cfg, tmp_path / "shards", 3):
        P.run(shard)
        stores.append(str(shard.parent / "out.zarr"))
    import concat_trajectories
    fr.quietly(lambda: concat_trajectories.main([str(tmp_path / "merged.zarr"), *stores]))
    _same(P.read(tmp_path / "merged.zarr"), uncut, "shards")
    before = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        _same(P.run(cfg), uncut, "one thread")
    finally:
        numba.set_num_threads(before)


def test_read_ahead_and_shared_fields(tmp_path, ocean, uncut):
    """One or two records read ahead in the background, and the records taken from the cache that
    processes share (written by the first run, read by the second)."""
    for ahead in (1, 2):
        _same(P.run(_case(tmp_path / f"ahead{ahead}", ocean,
                          numerics={"prefetch_background": ahead})), uncut, f"ahead {ahead}")
    shared = {"shared_fields_dir": str(tmp_path / "cache"), "shared_fields_generation": "g"}
    for k in range(2):
        _same(P.run(_case(tmp_path / f"shared{k}", ocean, numerics=shared)), uncut, f"shared {k}")
    assert any((tmp_path / "cache").rglob("*"))


def test_two_realizations(tmp_path, ocean):
    """Each of two realizations, the second a record later, is the single run from its start."""
    P.launch(_case(tmp_path / "two", ocean, time_={"num_runs": 2, "run_interval": 1}))
    for k in range(2):
        single = P.run(_case(tmp_path / f"one{k}", ocean, time_={"start_time_idx": k}))
        _same(P.read(tmp_path / "two" / f"out_r{k}.nc"), single, f"realization {k}")


# ---------------------------------------------------------------------------
# other runs
# ---------------------------------------------------------------------------

def test_dormant(tmp_path, monkeypatch):
    """A run whose modules ask for none of it calls neither the averages, nor the hold, nor the
    reset, nor forms an elevation; nor does a run without modules.
    Mutant: the hold called in every run -> red."""
    from kelp import tracking
    from kelp.engine import coast, velocity_terms
    from kelp.numerics import column_mean, stream_sampling
    from tests import _primary_probe as pp
    from tests.test_primary_passive import _edit, _fesom2, _run
    registry.register_module(pp.PrimaryProbe)

    def never(name):
        def call(*a, **k):
            raise AssertionError(f"{name} was called")
        return call

    for where, name in ((velocity_terms, "sample_columns"), (velocity_terms, "column_payload"),
                        (coast, "hold_at_coast"), (coast, "shelf_elements"),
                        (tracking, "reset_values"), (tracking, "_eta_at_nodes"),
                        (column_mean, "column_table"), (column_mean, "column_uv")):
        monkeypatch.setattr(where, name, never(name))
    keywords = []
    real = stream_sampling.sample_primary
    monkeypatch.setattr(stream_sampling, "sample_primary",
                        lambda *a, **k: keywords.append(sorted(k)) or real(*a, **k))
    hook = tracking._apply_beaching_hook
    monkeypatch.setattr(tracking, "_apply_beaching_hook",
                        lambda *a, **k: keywords.append(sorted(k)) or hook(*a, **k))
    cfg = _fesom2(tmp_path, numerics={"beaching": {"enabled": True, "criteria": ["on_failure"]}},
                  n_steps=2)
    _run(cfg)
    _run(_edit(cfg, "plain.yaml", modules=None))
    assert keywords == [["Dmin", "sample_interp", "three_d"], []] * 2 + [[]] * 2
