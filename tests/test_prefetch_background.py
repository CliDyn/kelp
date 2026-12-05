"""Records read in a helper thread while the steps run (``numerics.prefetch_background``).

The helper makes the reader calls a miss would make, one record ahead in the
travel direction (the next window under ``prefetch_size > 1``), so every field
is the one the synchronous read gives; reader calls never overlap; a failed
helper read is dropped and the record read again where it is needed, so an
error surfaces in the step it always did.  A configured run with statistics
variables, fields and items gives the same trajectory file and statistics
store with the option as without, bit for bit.

Synthetic readers and files in ``tmp_path`` only.
"""
from __future__ import annotations

import dataclasses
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
    for bad in (1, 0, "true", None):
        with pytest.raises(ValueError, match="prefetch_background"):
            NumericsConfig(prefetch_background=bad)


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
    # every record read once, in the travel order, the later ones by the helper
    assert [i for i, _ in r_bg.calls] == [i for i, _ in r_sync.calls] + [idxs[-1] + 2 * direction]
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


def test_a_failed_helper_read_is_read_again_where_it_is_needed():
    reader = _Reader(fail={4: 1})            # the helper's read of record 4 fails once
    bg = _VelCache(n_time=12, background=True)
    got = _drive(bg, reader, range(0, 6))
    bg.close()
    assert got == [(float(i), float(i + 1), 10.0 + i) for i in range(6)]
    four = [name for i, name in reader.calls if i == 4]
    assert len(four) == 2 and four[0].startswith("kelp-read-") and \
        not four[1].startswith("kelp-read-")


def test_settle_waits_for_the_helper_and_keeps_its_record():
    reader = _Reader(delay=0.05)
    bg = _VelCache(n_time=12, background=True)
    bg.get(0, reader, _DS, None, _MODE, sample_vars=["thetao"])
    assert bg._ahead is not None              # record 1 is being read
    bg.settle()
    assert bg._ahead is None and 1 in bg._cache and bg._n_ahead_used == 1
    n_calls = len(reader.calls)
    bg.settle()                               # nothing in flight: no read
    bg.get(1, reader, _DS, None, _MODE, sample_vars=["thetao"])
    bg.close()
    assert [i for i, _ in reader.calls[:n_calls]] == [0, 1]
    assert float(bg._cache[1].u[0]) == 1.0


def test_a_refused_record_raises_in_the_step_that_needs_it():
    reader = _Reader(fail={5: 99})
    bg = _VelCache(n_time=12, background=True)
    _drive(bg, reader, range(0, 4))           # steps 0..3 run (records up to 4)
    with pytest.raises(ValueError, match="record 5 refused"):
        bg.get(4, reader, _DS, None, _MODE, sample_vars=["thetao"])
        bg.get(5, reader, _DS, None, _MODE, sample_vars=["thetao"])
    bg.close()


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
        def __init__(self, index, job):
            started.append(int(index))
            super().__init__(index, job)

    monkeypatch.setattr(T, "_AheadRead", _Counted)
    stores, trajs = [], []
    for name, flag in (("sync", False), ("bg", True)):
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
        assert (len(started) > n0) == flag
    assert_content_equal(stores[1], stores[0], label="prefetch_background")
    _ga, va = read_store(trajs[1])
    _gb, vb = read_store(trajs[0])
    assert sorted(va) == sorted(vb)
    for k in vb:
        assert_bitwise(va[k][1], vb[k][1], k)
