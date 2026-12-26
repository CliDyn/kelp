"""Records read in a helper thread while the steps run (``numerics.prefetch_background``).

The helper makes the reader calls a miss would make, one record ahead in the
travel direction (one or two windows under ``prefetch_size > 1``), so every
field is the one the synchronous read gives. Reader calls never overlap,
and failures surface when a step requests the record. A configured run with statistics
variables, fields and items gives the same trajectory file and statistics
store with the option as without, bit for bit.

Synthetic readers and files in ``tmp_path`` only.
"""
from __future__ import annotations

import dataclasses
import signal
import threading
import time
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import kelp.tracking as T
from kelp.core.config import NumericsConfig
from kelp.core.io import VelocityField
from kelp.tracking import _VelCache


class _Reader:
    """A reader whose record ``i`` is ``u = i``; it notes every call, the
    thread that made it and how many calls ran at once."""

    def __init__(self, n_time: int = 12, fail=None, delay: float = 0.002):
        self.n_time = n_time
        self.calls = []                 # (index, thread name)
        self.fail = dict(fail or {})    # index -> number of calls that raise
        self.delay = delay
        self._lock = threading.Lock()
        self._active = 0
        self.max_active = 0

    def read_velocities(self, ds, i, mesh, mode, **kw):
        with self._lock:
            self._active += 1
            self.max_active = max(self.max_active, self._active)
        try:
            time.sleep(self.delay)
            self.calls.append((int(i), threading.current_thread().name))
            if self.fail.get(int(i), 0) > 0:
                self.fail[int(i)] -= 1
                raise ValueError(f"record {i} refused")
            n = 4
            return VelocityField(u=np.full(n, float(i)), v=np.full(n, -float(i)),
                                 eta=np.zeros(n), uv_layout="node",
                                 scalars={"thetao": np.full(n, 10.0 + i)}
                                 if kw.get("sample_vars") else None)
        finally:
            with self._lock:
                self._active -= 1


_DS = SimpleNamespace(sizes={"time": 12})
_MODE = SimpleNamespace()


def _drive(cache, reader, idxs, *, direction=1, window_keep=True):
    """The discrete loop's calls: get(i), get(i + d), evict the rest."""
    got = []
    for i in idxs:
        a = cache.get(i, reader, _DS, None, _MODE, sample_vars=["thetao"])
        b = cache.get(i + direction, reader, _DS, None, _MODE, sample_vars=["thetao"])
        got.append((float(a.u[0]), float(b.u[0]), float(a.scalars["thetao"][0])))
        if window_keep:
            cache.evict_except({i, i + direction})
    return got


def test_config_default_and_validation():
    assert NumericsConfig().prefetch_background is False
    assert NumericsConfig(prefetch_background=True).prefetch_background is True
    for good in (False, True, 0, 1, 2):
        assert NumericsConfig(prefetch_background=good).prefetch_background == good
    for bad in (3, -1, 1.5, "true", "2", None):
        with pytest.raises(ValueError, match="prefetch_background"):
            NumericsConfig(prefetch_background=bad)
    assert [T._background_depth(NumericsConfig(prefetch_background=v))
            for v in (False, True, 0, 1, 2)] == [0, 1, 0, 1, 2]


@pytest.mark.parametrize("direction", [1, -1])
def test_helper_reads_the_next_record_and_values_are_unchanged(direction):
    idxs = list(range(1, 9)) if direction > 0 else list(range(10, 2, -1))
    r_sync, r_bg = _Reader(), _Reader()
    sync = _VelCache(direction=direction, n_time=12)
    bg = _VelCache(direction=direction, n_time=12, background=True)
    want = _drive(sync, r_sync, idxs, direction=direction)
    got = _drive(bg, r_bg, idxs, direction=direction)
    bg.close()
    assert got == want
    # Every required record is read once. The last speculative read may
    # already be active when close cancels pending work.
    required = [i for i, _ in r_sync.calls]
    reads = [i for i, _ in r_bg.calls]
    assert reads[:len(required)] == required
    assert reads[len(required):] in ([], [idxs[-1] + 2 * direction])
    helper = [i for i, name in r_bg.calls if name.startswith("kelp-read-")]
    assert len(helper) >= len(idxs) - 1 and bg._n_ahead_used >= len(idxs) - 2
    assert r_bg.max_active == 1


def test_window_reads_in_the_helper_equal_the_synchronous_windows():
    class _DS2:
        sizes = {"time": 12}

        def isel(self, time):
            outer = self

            class _W:
                sizes = {"time": time.stop - time.start}
                start = time.start

                def load(self):
                    return self
            w = _W()
            w.parent = outer
            return w

    class _WinReader(_Reader):
        def read_velocities(self, ds, i, mesh, mode, **kw):
            return super().read_velocities(ds, getattr(ds, "start", 0) + i, mesh, mode, **kw)

    r_sync, r_bg = _WinReader(), _WinReader()
    sync = _VelCache(prefetch_size=3, n_time=12)
    bg = _VelCache(prefetch_size=3, n_time=12, background=True)
    ds = _DS2()
    for cache, reader in ((sync, r_sync), (bg, r_bg)):
        vals = []
        for i in range(0, 9):
            a = cache.get(i, reader, ds, None, _MODE)
            b = cache.get(i + 1, reader, ds, None, _MODE)
            cache.evict_except({i, i + 1})
            vals.append((float(a.u[0]), float(b.u[0])))
        cache.close()
        assert vals == [(float(i), float(i + 1)) for i in range(9)]
    assert sorted(i for i, _ in r_bg.calls)[:10] == sorted(i for i, _ in r_sync.calls)[:10]
    assert r_bg.max_active == 1


@pytest.mark.parametrize("shared", [False, True])
def test_required_read_raises_the_original_error(tmp_path, monkeypatch, shared):
    from kelp.readers.fesom2 import Fesom2Reader
    from tests._stats_synth import case_2d_config

    cfg = case_2d_config(tmp_path, n_steps=3, prefetch_background=True)
    if shared:
        cfg.numerics = dataclasses.replace(
            cfg.numerics, shared_fields_dir=str(tmp_path / "cache"),
            shared_fields_generation="required")
    original = Fesom2Reader.read_velocities
    error = OSError("the required record failed once")
    attempts = []

    def read(ds, index, *args, **kwargs):
        if index == 2:
            attempts.append(threading.current_thread().name)
            if len(attempts) == 1:
                raise error
        return original(ds, index, *args, **kwargs)

    monkeypatch.setattr(Fesom2Reader, "read_velocities", staticmethod(read))
    with pytest.raises(OSError) as exc:
        T.run_tracking(cfg)
    assert exc.value is error
    assert attempts == ["kelp-read-2"]


def test_refusal_joins_the_reader_before_writer_close(tmp_path, monkeypatch):
    from kelp.readers.fesom2 import Fesom2Reader
    from kelp.statistics.collection import StatisticsSet
    from kelp.writers import TrajectoryWriter
    from tests._stats_synth import case_2d_config

    stats = {
        "grids": {"g": {"lonlat": {"lon": [3, 7, .5], "lat": [3, 7, .5]}}},
        "quantities": {"u": {"quantum": .001, "max": .01}},
        "items": [{"name": "m", "type": "sums", "by": ["cell"], "grid": "g",
                   "quantities": ["u"]}],
    }
    cfg = case_2d_config(tmp_path, n_steps=3, node_velocity=True,
                         prefetch_background=True, statistics=stats)
    original_read = Fesom2Reader.read_velocities
    original_update = StatisticsSet.update
    original_join = _VelCache.close
    original_close = TrajectoryWriter.close
    entered, release, finished = (threading.Event() for _ in range(3))
    close_observations = []

    def read(ds, index, *args, **kwargs):
        if index == 2 and threading.current_thread().name == "kelp-read-2":
            entered.set()
            assert release.wait(60)
            try:
                return original_read(ds, index, *args, **kwargs)
            finally:
                finished.set()
        return original_read(ds, index, *args, **kwargs)

    def update(stats, *args, **kwargs):
        assert entered.wait(5)
        return original_update(stats, *args, **kwargs)

    def join(cache):
        release.set()
        return original_join(cache)

    def close(writer):
        close_observations.append(finished.is_set())
        release.set()
        assert finished.wait(5)
        return original_close(writer)

    monkeypatch.setattr(Fesom2Reader, "read_velocities", staticmethod(read))
    monkeypatch.setattr(StatisticsSet, "update", update)
    monkeypatch.setattr(_VelCache, "close", join)
    monkeypatch.setattr(TrajectoryWriter, "close", close)
    with pytest.raises(ValueError, match="beyond_max"):
        T.run_tracking(cfg)
    assert close_observations == [True]


def test_sigterm_checkpoints_without_an_unused_read(tmp_path, monkeypatch):
    import fcntl
    from kelp.core.shared_fields import SharedFieldCache
    from kelp.readers.fesom2 import Fesom2Reader
    from kelp.resume import WallBudget, install_sigterm
    from tests._stats_synth import case_2d_config

    cfg = case_2d_config(tmp_path, ext=".zarr", n_steps=3, prefetch_background=True,
                         resume="auto", shared_fields_dir=str(tmp_path / "cache"),
                         shared_fields_generation="signal")
    cache = SharedFieldCache(cfg.numerics.shared_fields_dir, T._shared_fields_tag(cfg))
    lock = (cache.root / ".lock").open("a")
    original_get = T._VelCache._shared_get
    original_read = Fesom2Reader.read_velocities
    speculative = threading.Event()
    reads = []
    budget = WallBudget(60)
    should_stop = budget.should_stop
    restart = tmp_path / "out_restart.nc"
    while_locked = []

    def get(vel_cache, index, *args, **kwargs):
        if index == 2:
            speculative.set()
        result = original_get(vel_cache, index, *args, **kwargs)
        if index == 1:
            # The first interval's two snapshots are already mapped. From
            # here until the checkpoint, a sibling owns the publisher lock.
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return result

    def check_and_unlock():
        # the checkpoint must come while the lock is held: a loaded machine gets time for it,
        # one that waits for the lock never writes it
        end = time.monotonic() + 30
        while not restart.exists() and time.monotonic() < end:
            time.sleep(0.05)
        while_locked.append(restart.exists())
        fcntl.flock(lock, fcntl.LOCK_UN)

    release = threading.Thread(target=check_and_unlock)

    def read(ds, index, *args, **kwargs):
        reads.append(index)
        return original_read(ds, index, *args, **kwargs)

    def stop(step):
        assert step == 0
        assert speculative.wait(2)
        signal.raise_signal(signal.SIGTERM)
        release.start()
        return should_stop(step)

    monkeypatch.setattr(T._VelCache, "_shared_get", get)
    monkeypatch.setattr(Fesom2Reader, "read_velocities", staticmethod(read))
    monkeypatch.setattr(budget, "should_stop", stop)
    restore = install_sigterm(budget)
    try:
        records = T.run_tracking(cfg, budget=budget)
        assert records[0].stopped_by_budget and restart.exists()
        assert reads == [0, 1]
    finally:
        if release.ident is not None:
            release.join()
        lock.close()
        cache.close()
        restore()
    assert while_locked == [True]


def test_wall_budget_keeps_prefetch_enabled(tmp_path, monkeypatch):
    from kelp.readers.fesom2 import Fesom2Reader
    from kelp.resume import WallBudget
    from tests._stats_synth import case_2d_config

    cfg = case_2d_config(tmp_path, n_steps=3, prefetch_background=True, resume="auto")
    budget = WallBudget(60)
    original = Fesom2Reader.read_velocities
    helper_reads = []

    def read(ds, index, *args, **kwargs):
        if threading.current_thread().name.startswith("kelp-read-"):
            helper_reads.append(index)
        return original(ds, index, *args, **kwargs)

    monkeypatch.setattr(Fesom2Reader, "read_velocities", staticmethod(read))
    assert not T.run_tracking(cfg, budget=budget)[0].stopped_by_budget
    assert 2 in helper_reads


def test_stop_request_skips_queued_reads_before_cleanup():
    from kelp.resume import WallBudget

    entered, release = threading.Event(), threading.Event()

    class Reader(_Reader):
        def read_velocities(self, ds, i, mesh, mode, **kwargs):
            if i == 1:
                entered.set()
                assert release.wait(5)
            return super().read_velocities(ds, i, mesh, mode, **kwargs)

    budget = WallBudget(60)
    bg = _VelCache(n_time=12, background=2, budget=budget)
    reader = Reader()
    try:
        bg.get(0, reader, _DS, None, _MODE)
        assert entered.wait(5)
        assert [ahead.index for ahead in bg._aheads] == [1, 2]
        budget.request_stop()
        release.set()
        bg.settle()
        assert [index for index, _ in reader.calls] == [0, 1]
        # A required read can still finish the current step.
        assert bg.get(2, reader, _DS, None, _MODE).u[0] == 2
        assert bg._ahead is None
    finally:
        release.set()
        bg.close()


def test_sigterm_waits_for_one_read_and_resumes_bitwise(tmp_path, monkeypatch):
    from kelp.cli.main import main
    from kelp.readers.fesom2 import Fesom2Reader
    from kelp.resume import EXIT_BUDGET, WallBudget
    from kelp.statistics.collection import StatisticsSet
    from tests._bitwise import assert_bitwise
    from tests._resume_helpers import read_store
    from tests._stats_synth import case_2d_yaml
    from tests.test_statistics_format2_chain import assert_content_equal

    stats = {
        "variables": ["thetao"],
        "quantities": {"thetao": {"quantum": .001, "max": 100}},
        "grids": {"g": {"lonlat": {"lon": [3, 7, .5], "lat": [3, 7, .5]}}},
        "items": [{"name": "m", "type": "sums", "by": ["cell"], "grid": "g",
                   "quantities": ["thetao"]}],
    }
    cfg = case_2d_yaml(tmp_path, ext=".zarr", n_steps=5, scalars=True,
                      prefetch_background=2, statistics=stats)
    uncut = tmp_path / "uncut.zarr"
    output = tmp_path / "out.zarr"
    args = ["run", str(cfg), "--resume", "--max-wall", "60m", "--output"]
    assert main([*args, str(uncut)]) == 0
    restart = tmp_path / "out_stats_restart.nc"
    entered, release, completed = (threading.Event() for _ in range(3))
    original_read = Fesom2Reader.read_velocities
    original_update = StatisticsSet.update
    original_wait = T._AheadRead.wait
    original_note = getattr(WallBudget, "note_read", None)
    original_checkpoint = T._resume_checkpoint
    read_durations = []
    waited = []
    helper_reads = []

    def read(ds, index, *args, **kwargs):
        if threading.current_thread().name.startswith("kelp-read-"):
            helper_reads.append(index)
            if index == 2:
                entered.set()
                assert release.wait(5)
                result = original_read(ds, index, *args, **kwargs)
                completed.set()
                return result
        return original_read(ds, index, *args, **kwargs)

    def update(stats, prev, state, g, **kwargs):
        assert g == 0
        assert entered.wait(2)
        signal.raise_signal(signal.SIGTERM)
        return original_update(stats, prev, state, g, **kwargs)

    def wait(ahead):
        if ahead.index == 2 and threading.current_thread() is threading.main_thread():
            waited.append((completed.is_set(), restart.exists()))
            release.set()
        return original_wait(ahead)

    def note(budget, seconds):
        read_durations.append(seconds)
        if original_note is not None:
            original_note(budget, seconds)

    def checkpoint(**kwargs):
        assert completed.is_set()
        return original_checkpoint(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Fesom2Reader, "read_velocities", staticmethod(read))
        patch.setattr(StatisticsSet, "update", update)
        patch.setattr(T._AheadRead, "wait", wait)
        patch.setattr(WallBudget, "note_read", note, raising=False)
        patch.setattr(T, "_resume_checkpoint", checkpoint)
        assert main([*args, str(output)]) == EXIT_BUDGET
    assert waited == [(False, False)]
    assert completed.is_set() and restart.exists()
    assert helper_reads == [1, 2]
    assert len(read_durations) == 2 and min(read_durations) > 0
    assert main([*args, str(output)]) == 0
    assert_content_equal(tmp_path / "out_stats.zarr", tmp_path / "uncut_stats.zarr")
    _, got = read_store(output)
    _, want = read_store(uncut)
    assert got.keys() == want.keys()
    for name in want:
        assert_bitwise(got[name][1], want[name][1], name)


def test_settle_waits_for_the_helper_and_keeps_its_record_with_the_helper():
    # RED on the mutant "settle puts the helper's record in the cache" (the
    # loop's next eviction drops it and the step reads it again)
    reader = _Reader(delay=0.05)
    bg = _VelCache(n_time=12, background=True)
    bg.get(0, reader, _DS, None, _MODE, sample_vars=["thetao"])
    assert bg._ahead is not None              # record 1 is being read
    bg.settle()
    assert not bg._ahead._thread.is_alive()   # no read in flight
    assert 1 not in bg._cache
    n_calls = len(reader.calls)
    bg.settle()                               # nothing in flight: no read
    bg.evict_except({0})                      # the loop's eviction of a step
    bg.get(1, reader, _DS, None, _MODE, sample_vars=["thetao"])
    bg.close()
    assert [i for i, _ in reader.calls[:n_calls]] == [0, 1]
    assert [i for i, _ in reader.calls].count(1) == 1 and bg._n_ahead_used == 1
    assert float(bg._cache[1].u[0]) == 1.0


@pytest.mark.parametrize("direction", [1, -1])
def test_two_records_ahead_one_read_at_a_time(direction):
    # RED on the mutant "the depth is ignored" (one record ahead)
    idxs = list(range(1, 8)) if direction > 0 else list(range(10, 3, -1))
    r_sync, r_bg = _Reader(), _Reader(delay=0.01)
    sync = _VelCache(direction=direction, n_time=12)
    bg = _VelCache(direction=direction, n_time=12, background=2)
    first = idxs[0]
    bg.get(first, r_bg, _DS, None, _MODE, sample_vars=["thetao"])
    bg.get(first + direction, r_bg, _DS, None, _MODE, sample_vars=["thetao"])
    assert [a.index for a in bg._aheads] == [first + 2 * direction, first + 3 * direction]
    bg.evict_except({first, first + direction})
    want = _drive(sync, r_sync, idxs, direction=direction)
    got = _drive(bg, r_bg, idxs, direction=direction)
    assert len(bg._aheads) <= 2               # memory: two records at most
    bg.close()
    assert got == want
    n = len(r_sync.calls)
    assert [i for i, _ in r_bg.calls][:n] == [i for i, _ in r_sync.calls]
    assert r_bg.max_active == 1               # reader calls never overlap
    assert bg._n_ahead_used >= len(idxs) - 1


def test_close_drops_a_queued_read_that_has_not_started():
    # RED on the mutant "close waits for every queued read" (record 2 read)
    reader = _Reader(delay=0.3)
    bg = _VelCache(n_time=12, background=2)
    bg.get(0, reader, _DS, None, _MODE)
    assert [a.index for a in bg._aheads] == [1, 2]
    t_end = time.perf_counter() + 5.0
    while reader._active == 0 and time.perf_counter() < t_end:   # record 1 is being read
        time.sleep(0.001)
    t0 = time.perf_counter()
    bg.close()
    assert time.perf_counter() - t0 < 0.55     # one read in flight, not two
    time.sleep(0.4)
    assert [i for i, _ in reader.calls] == [0, 1]
    assert bg._ahead is None


def test_close_cancels_a_wait_for_a_sibling_publisher(tmp_path, monkeypatch):
    import fcntl
    from kelp.core import shared_fields

    cache = shared_fields.SharedFieldCache(tmp_path, "locking")
    reader = _Reader()
    _VelCache(shared=cache).get(0, reader, _DS, None, _MODE)
    original_lock = shared_fields._lock_exclusive
    entered, unlocked = threading.Event(), threading.Event()

    def exclusive(fd, cancel):
        entered.set()
        return original_lock(fd, cancel)

    monkeypatch.setattr(shared_fields, "_lock_exclusive", exclusive)
    bg = _VelCache(n_time=12, shared=cache, background=True)
    with (cache.root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)

        def unlock():
            unlocked.set()
            fcntl.flock(lock, fcntl.LOCK_UN)

        release = threading.Timer(1, unlock)
        try:
            bg.get(0, reader, _DS, None, _MODE)
            assert entered.wait(5)
            release.start()
            bg.close()
            assert not unlocked.is_set()
        finally:
            release.cancel()
            if release.ident is not None:
                release.join()
            fcntl.flock(lock, fcntl.LOCK_UN)
            bg.close()
            cache.close()
    assert [i for i, _ in reader.calls] == [0]


def test_hdf5_free_datasets(tmp_path):
    # RED on the mutant "_hdf5_free answers True" (NetCDF inputs would not wait)
    xr = pytest.importorskip("xarray")
    pytest.importorskip("zarr")
    ds = xr.Dataset({"u": (("time", "n"), np.arange(6.0).reshape(2, 3))},
                    coords={"time": [0.0, 1.0]})
    ds.to_netcdf(tmp_path / "a.nc")
    ds.to_zarr(tmp_path / "a.zarr")
    with xr.open_dataset(tmp_path / "a.nc") as nc:
        assert T._hdf5_free(nc) is False
        assert T._hdf5_free(nc.load()) is True       # held in memory
    with xr.open_dataset(tmp_path / "a.zarr", engine="zarr") as zs:
        assert T._hdf5_free(zs) is True
    with xr.open_dataset(tmp_path / "a.zarr", engine="zarr", chunks={}) as zd:
        assert T._hdf5_free(zd) is False             # a dask graph: not recognised
    assert T._hdf5_free(ds) is True
    assert T._hdf5_free(_DS) is False


def test_zarr_scalar_reads_overlap_netcdf_output(tmp_path, monkeypatch, capsys):
    import xarray as xr
    from kelp.readers.fesom2 import Fesom2Reader
    from kelp.writers import TrajectoryWriter
    from tests._stats_synth import case_2d_config

    stats = {
        "variables": ["thetao", "so"],
        "quantities": {"thetao": {"quantum": .001, "max": 100},
                       "so": {"quantum": .001, "max": 100}},
        "grids": {"g": {"lonlat": {"lon": [3, 7, .5], "lat": [3, 7, .5]}}},
        "items": [{"name": "m", "type": "sums", "by": ["cell"], "grid": "g",
                   "quantities": ["thetao", "so"]}],
    }
    cfg = case_2d_config(tmp_path, n_steps=3, scalars=True, statistics=stats,
                         prefetch_background=2)
    forcing = tmp_path / "forcing.zarr"
    with xr.open_dataset(cfg.data.ncinput) as ds:
        ds.to_zarr(forcing, zarr_format=2)
    cfg.data = dataclasses.replace(cfg.data, ncinput=str(forcing))

    # Warm JIT kernels (integrator, scalar sampling, sums) so cold compilation
    # does not race with the 5 s overlap rendezvous below.
    warm_dir = tmp_path / "warm"
    warm_dir.mkdir()
    warm_cfg = case_2d_config(warm_dir, n_steps=1, scalars=True, statistics=stats,
                              prefetch_background=False)
    warm_cfg.data = dataclasses.replace(warm_cfg.data, ncinput=str(forcing))
    T.run_tracking(warm_cfg)
    capsys.readouterr()

    original_read = Fesom2Reader.read_scalar_fields
    original_append = TrajectoryWriter.append
    reading, appended = threading.Event(), threading.Event()
    reads = []

    def read(ds, index, mesh, names, mode, **kwargs):
        if index == 2:
            reads.append((threading.current_thread().name, tuple(names)))
            reading.set()
            assert appended.wait(5)
        return original_read(ds, index, mesh, names, mode, **kwargs)

    def append(writer, *args, **kwargs):
        if not appended.is_set():
            assert reading.wait(5)
            original_append(writer, *args, **kwargs)
            appended.set()
        else:
            original_append(writer, *args, **kwargs)

    monkeypatch.setattr(Fesom2Reader, "read_scalar_fields", staticmethod(read))
    monkeypatch.setattr(TrajectoryWriter, "append", append)
    T.run_tracking(cfg)
    assert reads == [("kelp-read-2", ("thetao", "so"))]
    assert "prefetch_background: 2 record(s) read ahead" in capsys.readouterr().out


def test_a_refused_record_raises_in_the_step_that_needs_it():
    reader = _Reader(fail={5: 99})
    bg = _VelCache(n_time=12, background=True)
    _drive(bg, reader, range(0, 4))           # steps 0..3 run (records up to 4)
    with pytest.raises(ValueError, match="record 5 refused"):
        bg.get(4, reader, _DS, None, _MODE, sample_vars=["thetao"])
        bg.get(5, reader, _DS, None, _MODE, sample_vars=["thetao"])
    bg.close()


def test_a_failed_record_inside_a_window_raises_only_when_requested():
    import xarray as xr

    error = OSError("the second record of a window failed")

    class Reader(_Reader):
        def read_velocities(self, ds, i, mesh, mode, **kwargs):
            index = int(ds.time[i])
            if index == 3:
                raise error
            return super().read_velocities(ds, index, mesh, mode, **kwargs)

    reader = Reader()
    ds = xr.Dataset(coords={"time": np.arange(6)})
    bg = _VelCache(n_time=6, prefetch_size=2, background=True)
    try:
        assert bg.get(0, reader, ds, None, _MODE).u[0] == 0
        assert bg.get(2, reader, ds, None, _MODE).u[0] == 2
        with pytest.raises(OSError) as exc:
            bg.get(3, reader, ds, None, _MODE)
        assert exc.value is error
    finally:
        bg.close()


@pytest.mark.parametrize("depth", [True, 2])
def test_configured_run_only_reads_through_its_last_linear_bracket(tmp_path, monkeypatch, depth):
    from kelp.readers.fesom2 import Fesom2Reader
    from tests._stats_synth import case_2d_config

    cfg = case_2d_config(tmp_path, n_steps=3, n_time=10, prefetch_background=depth)
    original = Fesom2Reader.read_velocities
    reads = []

    def read(ds, index, *args, **kwargs):
        reads.append(index)
        return original(ds, index, *args, **kwargs)

    monkeypatch.setattr(Fesom2Reader, "read_velocities", staticmethod(read))
    T.run_tracking(cfg)
    assert reads == [0, 1, 2, 3]


def test_statistics_only_scalars_skip_whole_field_blends(tmp_path, monkeypatch):
    import xarray as xr
    from kelp.core import io
    from kelp.statistics import open_statistics
    from tests._stats_synth import case_2d_config

    stats = {
        "variables": ["thetao", "so"],
        "quantities": {"thetao": {"quantum": .001, "max": 100}},
        "grids": {"g": {"lonlat": {"lon": [3, 7, .5], "lat": [3, 7, .5]}}},
        "items": [{"name": "m", "type": "sums", "by": ["cell"], "grid": "g",
                   "quantities": ["thetao"]}],
    }
    cfg = case_2d_config(tmp_path, n_steps=3, scalars=True, statistics=stats,
                         dt=1800, sample_vars=["so"], node_velocity=True,
                         elem_search="walk")
    original = io._blend
    temperatures = []

    def blend(a, b, alpha):
        if 8 < a.flat[0] < 15:
            temperatures.append(alpha)
        return original(a, b, alpha)

    monkeypatch.setattr(io, "_blend", blend)
    T.run_tracking(cfg)
    with xr.open_dataset(cfg.data.output_path) as ds:
        assert np.isfinite(ds["so"]).any()
    assert int(open_statistics(tmp_path / "out_stats.zarr").items["m"]["n"].sum()) > 0
    assert temperatures == []


def test_cycle_wraps_and_the_end_of_the_records_stops_the_helper():
    reader = _Reader()
    bg = _VelCache(n_time=12, background=True, cycle=True)
    for i in (10, 11, 0, 1):
        bg.get(i, reader, _DS, None, _MODE)
        bg.get((i + 1) % 12, reader, _DS, None, _MODE)
        bg.evict_except({i, (i + 1) % 12})
    bg.close()
    assert [i for i, _ in reader.calls][:5] == [10, 11, 0, 1, 2]
    reader2 = _Reader()
    stop = _VelCache(n_time=12, background=True)
    stop.get(10, reader2, _DS, None, _MODE)
    stop.get(11, reader2, _DS, None, _MODE)
    stop.close()
    assert [i for i, _ in reader2.calls] == [10, 11]     # nothing past the last record


def test_workqueue_layer_reads_in_the_steps(monkeypatch):
    numba = pytest.importorskip("numba")
    monkeypatch.setattr(T, "_BACKGROUND_SAFE", None)
    monkeypatch.setattr(numba, "threading_layer", lambda: "workqueue")
    if numba.config.DISABLE_JIT:
        pytest.skip("no compiled kernels without the JIT")
    with pytest.warns(RuntimeWarning, match="workqueue"):
        cache = _VelCache(background=True)
    assert cache._background is False
    monkeypatch.setattr(T, "_BACKGROUND_SAFE", None)


# ---------------------------------------------------------------------------
# A configured run: the same files with and without the option
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("recon", ["linear", "pchip"])
def test_configured_run_is_bit_identical(tmp_path, monkeypatch, recon):
    from tests._resume_helpers import read_store
    from tests._bitwise import assert_bitwise
    from tests.test_statistics_format2_chain import (_load, _make_case, _run_cfg,
                                                      assert_content_equal)
    cfg = _load(_make_case(tmp_path / "base", diffusion=False, beaching="none"))
    started = []
    real = T._AheadRead

    class _Counted(real):
        def __init__(self, index, job, *a):
            started.append(int(index))
            super().__init__(index, job, *a)

    monkeypatch.setattr(T, "_AheadRead", _Counted)
    stores, trajs = [], []
    for name, flag in (("sync", False), ("bg", True), ("bg2", 2)):
        out = tmp_path / f"{name}.nc"
        numerics = dataclasses.replace(cfg.numerics, prefetch_background=flag,
                                       temporal_reconstruction=recon)
        c = dataclasses.replace(cfg, numerics=numerics,
                                data=dataclasses.replace(cfg.data, output_path=str(out)))
        n0 = len(started)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stores.append(_run_cfg(c))
        trajs.append(out)
        assert (len(started) > n0) == bool(flag)
    for i in (1, 2):
        assert_content_equal(stores[i], stores[0], label=f"prefetch_background {i}")
        _ga, va = read_store(trajs[i])
        _gb, vb = read_store(trajs[0])
        assert sorted(va) == sorted(vb)
        for k in vb:
            assert_bitwise(va[k][1], vb[k][1], k)


def test_shared_fallback_reduces_read_ahead_to_one_record():
    """When the shared cache fails, every process holds private copies:
    two records read ahead then cost two more private snapshots per
    process. The fallback drops the depth to one and says so; values stay
    those of the synchronous read."""

    class _Broken:
        def get_or_publish(self, *a, **kw):
            raise OSError("shared directory gone")

        def gc(self, *a, **kw):
            pass

        def close(self):
            pass

    reader = _Reader()
    cache = _VelCache(n_time=12, background=2, shared=_Broken())
    if not cache._background:
        pytest.skip("background reads unavailable on this platform")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        got = _drive(cache, reader, range(0, 6))
        cache.close()
    msgs = [str(w.message) for w in rec]
    assert any("shared_fields disabled" in m and "read ahead reduced to 1 record" in m
               for m in msgs), msgs
    assert cache._depth == 1
    assert got == [(float(i), float(i + 1), 10.0 + i) for i in range(0, 6)]
