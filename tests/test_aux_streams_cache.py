"""The record cache of an auxiliary stream and its read-ahead
(``tracking._StreamCache``, ``tracking._ReadQueue``, ``engine.streams.records_bound``).

Each stream of a run (``data.aux_streams``) has one cache beside the primary's
``_VelCache``, keyed by stream record index.  Per step it holds the records
the step's sample times need (the stage clock: the step start for
``passive_step`` roles, every stage time for ``active_stage`` roles; one record
on a record instant, else the two around it) and evicts the others.  With
``numerics.prefetch_background`` the records of the next step(s) are read by
the primary's single helper thread, queued behind the primary's request, so
reader calls never overlap; the values are the ones a read in the step gives.
A NetCDF trajectory file waits for the helper's reads unless the primary AND
every stream are read without the NetCDF / HDF5 libraries.  Streams never
enter the shared-fields cache.

Only synthetic files in ``tmp_path``; expected values are computed by the
tests' own code.  Each test names the mutant that turns it red.
"""
from __future__ import annotations

import io
import math
import threading
import time
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
import yaml

import kelp.tracking as T
from kelp.engine import streams as st

H = 3600.0
ORIGIN = "seconds since 2005-01-01 00:00:00"


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


@pytest.fixture
def probes(monkeypatch):
    """The test modules: ``stage_probe`` (an ``active_stage`` vector field) and
    ``stream_probe`` (a ``passive_step`` scalar field)."""
    from kelp.engine import registry
    from tests._stage_probe import StageProbe
    from tests.test_aux_streams_time import StreamProbe
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(StageProbe)
    registry.register_module(StreamProbe)
    StreamProbe.SEEN = []


def _run(cfg_path):
    from kelp.core.config import load_config
    out = io.StringIO()
    with redirect_stdout(out), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        T.run_tracking(load_config(str(cfg_path)))
    return out.getvalue()


def _info(cfg_path, capsys):
    from kelp.cli.main import main
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rc = main(["info", str(cfg_path)])
    got = capsys.readouterr()
    assert rc == 0, got.err
    return got.out


def _wind_file(path, hours, *, lat=(-40.0, 80.0), lon=(-20.0, 240.0), seed=3):
    """A ``cf_latlon`` NetCDF file with ``u10``, ``v10`` (m s-1) on a 5-degree
    grid at the instants ``hours`` (hours since 2005-01-01)."""
    la = np.arange(lat[0], lat[1] + 0.1, 5.0)
    lo = np.arange(lon[0], lon[1] + 0.1, 5.0)
    rng = np.random.default_rng(seed)
    shape = (len(hours), la.size, lo.size)
    ds = xr.Dataset(
        {"u10": (("time", "lat", "lon"), rng.uniform(-8.0, 8.0, shape), {"units": "m s-1"}),
         "v10": (("time", "lat", "lon"), rng.uniform(-8.0, 8.0, shape), {"units": "m s-1"})},
        coords={"time": ("time", np.asarray(hours, dtype=np.float64),
                         {"units": "hours since 2005-01-01 00:00:00", "calendar": "standard"}),
                "lat": ("lat", la, {"units": "degrees_north"}),
                "lon": ("lon", lo, {"units": "degrees_east"})})
    ds.to_netcdf(path)
    return Path(path)


# ---------------------------------------------------------------------------
# a HEALPix run (Zarr primary) with a NetCDF cf_latlon and a Zarr healpix stream
# ---------------------------------------------------------------------------

def _healpix_case(tmp, *, prefetch, streams=("atmos", "bgc"), out="out.nc", n_steps=8,
                  shared_dir=None):
    """A 2-D HEALPix run on the ocean block of the synthetic nside-16 sphere
    (primary ``uo = 0.1``, ``vo = 0.02`` daily from 2005-01-01T23:15, a Zarr
    store), RK4, ``dt`` 6 h, time-interpolated, 8 steps; the streams
    ``atmos`` (``cf_latlon`` NetCDF, ``u10``/``v10`` every 3 h, read at every
    RK4 stage by ``stage_probe``) and ``bgc`` (``healpix`` Zarr, ``chl`` every
    12 h, read at the step start by ``stream_probe``)."""
    import healpy
    from tests._sea_ice_synth import (NPIX, NSIDE, OCEAN_PIX, pixel_field,
                                      write_healpix_store, write_seeds)
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    zarr_ocean = tmp / "ocean.zarr"
    if not zarr_ocean.exists():
        nc = write_healpix_store(tmp / "ocean.nc", {"uo": pixel_field({"ocean": 0.1}),
                                                    "vo": pixel_field({"ocean": 0.02})},
                                 n_records=4)
        with xr.open_dataset(nc) as d:
            d.load().to_zarr(zarr_ocean)
        chl = np.random.default_rng(1).uniform(0.0, 2.0, (9, NPIX))
        bgc = xr.Dataset({"chl": (("time", "value"), chl, {"units": "mg m-3"})},
                         coords={"time": ("time", np.arange(9) * 43200.0,
                                          {"units": ORIGIN, "calendar": "standard"})})
        bgc["crs"] = ((), np.int32(0), {"grid_mapping_name": "healpix",
                                        "healpix_nside": NSIDE, "healpix_order": "nest"})
        bgc.to_zarr(tmp / "bgc.zarr")
        _wind_file(tmp / "wind.nc", np.arange(0.0, 24.0 * 4 + 0.1, 3.0))
        lon, lat = healpy.pix2ang(NSIDE, OCEAN_PIX, nest=True, lonlat=True)
        write_seeds(tmp / "seeds.dat", [(float(lon.mean()), float(lat.mean())),
                                        (float(lon.mean()) + 2.0, float(lat.mean()) - 1.0)])
    all_streams = {
        "atmos": {"reader": "cf_latlon", "path": str(tmp / "wind.nc"),
                  "variables": {"u10": "u10", "v10": "v10"}, "time_averaging": "instant"},
        "bgc": {"reader": "healpix", "path": str(tmp / "bgc.zarr"),
                "variables": {"chl": "chl"}, "time_averaging": "instant"}}
    modules = {}
    if "atmos" in streams:
        modules["stage_probe"] = {"stream": "atmos", "alpha": 0.01}
    if "bgc" in streams:
        modules["stream_probe"] = {"stream": "bgc", "fields": [{"var": "chl"}]}
    numerics = {"integrator": "rk4", "dt": 6 * H, "uv_interp": "barycentric",
                "temporal_interp": True, "prefetch_background": prefetch}
    if shared_dir is not None:
        numerics["shared_fields_dir"] = str(shared_dir)
        numerics["shared_fields_generation"] = "cache-test"
    doc = {"mesh": {"type": "healpix", "meshpath": str(zarr_ocean)},
           "data": {"ncinput": str(zarr_ocean), "inicloud": str(tmp / "seeds.dat"),
                    "output_path": str(tmp / out), "time_averaging": "instant",
                    "aux_streams": {k: all_streams[k] for k in streams}},
           "mode": {"Fdrift2D": True, "Fdrift3D": False, "var_u": "uo", "var_v": "vo",
                    "time_dir": 1.0},
           "numerics": numerics,
           "time": {"start_time_idx": 0, "n_steps": n_steps},
           "modules": modules}
    cfg = tmp / f"config_{Path(out).stem}.yaml"
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    return cfg


class _Spy:
    """Notes every reader call of a run (primary and streams): its thread,
    the most calls at once, and the records each stream cache hands out."""

    def __init__(self, monkeypatch, delay=0.004):
        from kelp.readers.cf_latlon import CfLatLonReader
        from kelp.readers.healpix import HealpixReader
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.threads = []           # (what, thread name)
        self.records = []           # (stream, index, {role: array copy})
        self.caches = []
        spy = self

        def counted(what, fn):
            def call(*a, **kw):
                with spy.lock:
                    spy.active += 1
                    spy.max_active = max(spy.max_active, spy.active)
                    spy.threads.append((what, threading.current_thread().name))
                try:
                    time.sleep(delay)
                    return fn(*a, **kw)
                finally:
                    with spy.lock:
                        spy.active -= 1
            return staticmethod(call)

        monkeypatch.setattr(HealpixReader, "read_velocities",
                            counted("primary", HealpixReader.read_velocities))
        monkeypatch.setattr(HealpixReader, "read_stream_record",
                            counted("bgc", HealpixReader.read_stream_record))
        monkeypatch.setattr(CfLatLonReader, "read_stream_record",
                            counted("atmos", CfLatLonReader.read_stream_record))
        real_init, real_get = T._StreamCache.__init__, T._StreamCache.get

        def init(cache, *a, **kw):
            real_init(cache, *a, **kw)
            spy.caches.append(cache)

        def get(cache, index):
            rec = real_get(cache, index)
            spy.records.append((cache.name, int(index), {k: v.copy() for k, v in rec.items()}))
            return rec

        monkeypatch.setattr(T._StreamCache, "__init__", init)
        monkeypatch.setattr(T._StreamCache, "get", get)


def test_prefetch_modes_same_bytes(tmp_path, monkeypatch, probes):
    """A HEALPix run (Zarr primary, RK4, ``dt`` 6 h, 8 steps) reads a NetCDF
    ``cf_latlon`` stream at every stage (3-hourly records: 4 per step) and a
    Zarr ``healpix`` stream at the step start (12-hourly).  With
    ``prefetch_background`` 0, 1 and 2: the trajectory files are equal bit for
    bit; every step is handed the same records, each equal bit for bit to the
    reader's own read of that record; with 1 and 2 stream records come from
    the helper thread (``kelp-read-*``) and never with 0; no two reader calls
    (primary or stream) ever run at once.

    Mutants: the helper reads the record after the one queued -> red (the
    records differ from the reader's); no stream read ahead -> red (no record
    from the helper); a stream read not queued behind the run's last read
    (``after = None``) -> red (two reader calls at once)."""
    from kelp.readers.cf_latlon import CfLatLonReader
    from kelp.readers.healpix import HealpixReader
    from tests._resume_helpers import assert_stores_bitwise
    real = {"atmos": CfLatLonReader.read_stream_record,
            "bgc": HealpixReader.read_stream_record}
    runs = {}
    for depth in (0, 1, 2):
        with monkeypatch.context() as mp:
            spy = _Spy(mp)
            cfg = _healpix_case(tmp_path, prefetch=depth, out=f"p{depth}.nc")
            text = _run(cfg)
        runs[depth] = spy
        assert spy.max_active == 1, f"prefetch {depth}: reader calls overlapped"
        caches = {c.name: c for c in spy.caches}
        assert sorted(caches) == ["atmos", "bgc"]
        from_helper = sum(c.n_ahead_used for c in caches.values())
        helper_threads = {t for w, t in spy.threads if w != "primary" and t != "MainThread"}
        if depth == 0:
            assert from_helper == 0 and not helper_threads
        else:
            assert from_helper > 0, f"prefetch {depth}: no stream record read ahead"
            assert helper_threads and all(t.startswith("kelp-read-") for t in helper_threads)
            assert "auxiliary streams: the records of" in text
        # every record handed out equals the reader's own read of it
        for name, index, rec in spy.records:
            plan = caches[name].plan
            names = {v.role: v.names for v in plan.spec.variables}
            want = real[name](plan.ds, index, plan.grid, names, None, None)
            assert sorted(rec) == sorted(want)
            for k in rec:
                assert rec[k].dtype == np.float64
                assert np.array_equal(rec[k].view(np.uint64),
                                      np.asarray(want[k], np.float64).view(np.uint64)), (
                    f"prefetch {depth}: {name} record {index} role {k}")
    # the stage clock: 4 cf_latlon records per step (RK4 stages 0, 3, 3, 6 h of a
    # 3-hourly stream, the step starting 23:15: two blended times, one between)
    first = [(n, i) for n, i, _r in runs[0].records]
    assert len([1 for n, _i in first if n == "atmos"]) == 8 * 4
    for depth in (1, 2):
        assert [(n, i) for n, i, _r in runs[depth].records] == first
        for (_n, _i, a), (_m, _j, b) in zip(runs[depth].records, runs[0].records):
            for k in b:
                assert np.array_equal(a[k].view(np.uint64), b[k].view(np.uint64))
        assert_stores_bitwise(tmp_path / f"p{depth}.nc", tmp_path / "p0.nc",
                              label=f"prefetch_background {depth}")


def test_next_step_does_not_wait_for_a_later_ocean_record(tmp_path, monkeypatch, probes):
    """``prefetch_background: 1``, daily ocean records, 6-hourly steps, a 3-hourly
    wind stream.  Step 4 starts on ocean record 1, takes record 2 and queues
    record 3, needed a day later.  Step 5 samples the wind 30 to 36 h after the
    start (53.25 to 59.25 h: wind records 17 to 20); all of them are read before
    ocean record 3, so step 5 does not wait for it.

    Mutant: the streams only one step ahead (``return int(depth)`` in
    ``stream_steps_ahead``) -> red (wind records 19 and 20 after ocean record 3)."""
    from kelp.readers.cf_latlon import CfLatLonReader
    from kelp.readers.healpix import HealpixReader
    order = []

    def noted(what, fn):
        def call(ds, index, *a, **kw):
            order.append((what, int(index)))
            return fn(ds, index, *a, **kw)
        return staticmethod(call)

    monkeypatch.setattr(HealpixReader, "read_velocities",
                        noted("ocean", HealpixReader.read_velocities))
    monkeypatch.setattr(CfLatLonReader, "read_stream_record",
                        noted("wind", CfLatLonReader.read_stream_record))
    _run(_healpix_case(tmp_path, prefetch=1, streams=("atmos",), n_steps=10))
    late = order.index(("ocean", 3))
    assert [i for i in (17, 18, 19, 20) if order.index(("wind", i)) > late] == []


# ---------------------------------------------------------------------------
# the records of a step and their bound
# ---------------------------------------------------------------------------

def _brute_most(T_rec, dt, offsets, steps, phases):
    """The most distinct records ``steps`` consecutive steps read, over the
    start phases, by the test's own bracketing (a time within 1e-9 of a record
    reads it alone, else the two around it)."""
    most = 0
    for t0 in phases:
        recs = set()
        for k in range(steps):
            for off in offsets:
                s = t0 + k * dt + off * dt
                j = int(np.searchsorted(T_rec, s))
                if j < len(T_rec) and abs(T_rec[j] - s) < 1e-9:
                    recs.add(j)
                elif j > 0 and abs(T_rec[j - 1] - s) < 1e-9:
                    recs.add(j - 1)
                else:
                    recs.update((j - 1, j))
        most = max(most, len(recs))
    return most


def _fesom2_rk4_case(tmp, *, prefetch):
    """A 2-D FESOM2 run with 3-hourly records, RK4, ``dt`` 3 h, 6 steps,
    time-interpolated, from 2005-01-01T03:00; an hourly ``cf_latlon`` stream at
    the half hours (``u10``, ``v10``) read at every stage by ``stage_probe``."""
    from tests.test_aux_streams_time import _primary, _yaml
    tmp = Path(tmp)
    mp, data, seeds = _primary(tmp, 12, step=3 * H)
    wind = _wind_file(tmp / "wind.nc", np.arange(0.5, 36.0, 1.0), lat=(50.0, 85.0),
                      lon=(-20.0, 20.0))
    streams = {"atmos": {"reader": "cf_latlon", "path": str(wind),
                         "variables": {"u10": "u10", "v10": "v10"},
                         "time_averaging": "instant"}}
    return _yaml(tmp, mp, data, seeds,
                 numerics={"integrator": "rk4", "dt": 3 * H,
                           "prefetch_background": prefetch},
                 time={"start_time_idx": 1, "n_steps": 6}, streams=streams,
                 modules={"stage_probe": {"stream": "atmos", "alpha": 0.01}},
                 out=f"rk4_{prefetch}.nc")


@pytest.mark.parametrize("prefetch,bound", [(0, 5), (1, 11)])
def test_records_per_step_bound(tmp_path, monkeypatch, capsys, probes, prefetch, bound):
    """RK4 with ``dt`` three stream intervals (hourly records at the half
    hours, 3-hourly steps on the hours): one step samples 0, 1.5 h and 3 h
    after its start, i.e. off a record, on a record, off a record, and needs
    2 + 1 + 2 = 5 records; with ``prefetch_background: 1`` two steps are read
    ahead and the cache holds the records of three steps, 11.  The bound (``records_bound``, the cache's
    ``max_records``) equals the test's own count over every start phase; it
    is the number printed by ``kelp info`` and by the run; the run's cache
    never holds more and reaches it.

    Mutants: the read-ahead steps left out of the bound -> red (5 printed for
    11); the two records around the span dropped (``+ 2``) -> red; the cache
    evicting after the step's reads instead of before -> red (peak 8 with no
    read-ahead)."""
    T_rec = (np.arange(0, 60) + 0.5) * H
    offsets = st.sample_offsets(st.STAGE_C["rk4"], passive=False, active=True,
                                plan_end=False)
    assert offsets == (0.0, 0.5, 1.0)
    phases = np.linspace(10 * H, 11 * H, 121)
    steps = 1 + (prefetch + 1 if prefetch else 0)
    assert _brute_most(T_rec, 3 * H, offsets, steps, phases) == bound
    assert st.records_bound(T_rec, 3 * H, offsets, steps=steps) == bound
    # Euler, a passive role: two records a step
    assert st.records_bound(T_rec, 3 * H, (0.0,)) == 2
    assert _brute_most(T_rec, 3 * H, (0.0,), 1, phases) == 2

    cfg = _fesom2_rk4_case(tmp_path, prefetch=prefetch)
    line = f"    resident:  up to {bound} records, 0.0 MB"
    assert line in _info(cfg, capsys).splitlines()
    caches = []
    real_init = T._StreamCache.__init__

    def init(cache, *a, **kw):
        real_init(cache, *a, **kw)
        caches.append(cache)

    monkeypatch.setattr(T._StreamCache, "__init__", init)
    text = _run(cfg)
    assert line in text.splitlines()
    (cache,) = caches
    assert cache.max_records(3 * H, st.STAGE_C["rk4"]) == bound
    assert cache.peak == bound


def test_records_for_step_stage_clock():
    """The records of one step come from the stage clock: RK4, hourly records
    at 0, 1, 2, ... h, ``t_start`` 10.25 h, ``step_len`` 1 h -> stages 10.25,
    10.75, 11.25 h -> records 10, 11, 12; backward from 10.25 h -> 9.25, 9.75 h
    and 10.25 -> 9, 10, 11; a stage on a record (``t_start`` 10 h) reads it
    alone (10, 11 forward); a passive role reads only the step start.
    Mutant: the nominal ``dt`` in place of ``step_len`` -> red."""
    T_rec = np.arange(0, 48) * H
    cache = _fake_cache(T_rec, kinds=("active_stage",))
    c = st.STAGE_C["rk4"]
    assert cache.records_for_step(10.25 * H, H, 1, c) == (10, 11, 12)
    assert cache.records_for_step(10.25 * H, H, -1, c) == (9, 10, 11)
    assert cache.records_for_step(10.0 * H, H, 1, c) == (10, 11)
    assert cache.records_for_step(10.0 * H, 2 * H, 1, c) == (10, 11, 12)
    passive = _fake_cache(T_rec, kinds=("passive_step",))
    assert passive.records_for_step(10.25 * H, H, 1, c) == (10, 11)


# ---------------------------------------------------------------------------
# a cache with a synthetic reader: values, errors, one reader at a time
# ---------------------------------------------------------------------------

class _FakeStreamReader:
    """Record ``i`` of role ``r`` is ``i + 0.5·len(r)``; notes every call, its
    thread and the most calls at once (shared with the primary's reader)."""

    def __init__(self, counter, fail=(), delay=0.003):
        self.counter = counter
        self.fail = set(fail)
        self.delay = delay
        self.calls = []

    def read_stream_record(self, ds, index, grid, names, level, mode):
        with self.counter.lock:
            self.counter.active += 1
            self.counter.max_active = max(self.counter.max_active, self.counter.active)
        try:
            time.sleep(self.delay)
            self.calls.append((int(index), threading.current_thread().name))
            if int(index) in self.fail:
                raise ValueError(f"stream record {index} refused")
            return {k: np.full(3, index + 0.5 * len(k), dtype=np.float32)
                    for k in names}
        finally:
            with self.counter.lock:
                self.counter.active -= 1


def _counter():
    return SimpleNamespace(lock=threading.Lock(), active=0, max_active=0)


def _fake_cache(T_rec, *, kinds=("passive_step",), reader=None, background=0, queue=None):
    fields = tuple(SimpleNamespace(kind=k, role="chl", north=None, level=None)
                   for k in kinds)
    plan = SimpleNamespace(
        axis=SimpleNamespace(name="s", seconds=np.asarray(T_rec, dtype=np.float64)),
        grid=None, fields=fields, plan_end=False,
        spec=SimpleNamespace(variables=(SimpleNamespace(role="chl", names=("chl",)),)))
    return T._StreamCache(plan, reader, None, None, None, band=st.stream_band(H),
                          background=background, queue=queue)


def test_helper_reads_queue_behind_the_primary():
    """A ``_VelCache`` and a ``_StreamCache`` on one ``_ReadQueue``: the
    stream's read-ahead runs in the helper thread after the primary's read
    ahead, no two reader calls run at once (the primary's in the steps
    included), values are float64 and equal to a read in the step, and a
    failed helper read raises its own error when the record is needed (not
    before).  Mutants: the stream's read not chained on the queue -> red (two
    calls at once); the primary's miss not waiting for the queue -> red."""
    from tests.test_prefetch_background import _DS, _MODE, _Reader
    counter = _counter()
    primary = _Reader(n_time=12, delay=0.006)
    real_read = primary.read_velocities

    def read_velocities(ds, i, mesh, mode, **kw):
        with counter.lock:
            counter.active += 1
            counter.max_active = max(counter.max_active, counter.active)
        try:
            return real_read(ds, i, mesh, mode, **kw)
        finally:
            with counter.lock:
                counter.active -= 1

    primary.read_velocities = read_velocities
    queue = T._ReadQueue()
    vel = T._VelCache(background=1, queue=queue)
    sreader = _FakeStreamReader(counter, fail={7})
    cache = _fake_cache(np.arange(0, 12) * H, reader=sreader, background=1, queue=queue)
    sync = _fake_cache(np.arange(0, 12) * H, reader=_FakeStreamReader(_counter()))
    try:
        for i in range(5):
            vel.get(i, primary, _DS, None, _MODE)       # queues the primary's next read
            idx = cache.records_for_step(i * H + 0.5 * H, 0.0, 1, (0.0,))
            cache.evict_except(idx)
            got = [cache.get(j) for j in idx]
            for j, rec in zip(idx, got):
                assert rec["chl"].dtype == np.float64
                assert np.array_equal(rec["chl"], sync.get(j)["chl"])
            cache.prefetch((i + 1, i + 2))
            vel.evict_except({i})
        assert any(name.startswith("kelp-read-") for _i, name in sreader.calls)
        assert counter.max_active == 1
        assert cache.n_ahead_used > 0
        # a slow stream read in flight, then a primary record no helper holds:
        # the primary's read in the step waits for the stream's
        sreader.delay = 0.05
        cache.prefetch((8, 9))
        vel.get(11, primary, _DS, None, _MODE)
        assert counter.max_active == 1
        # record 7 fails in the helper: the error comes when record 7 is needed
        cache.prefetch((6, 7))
        assert cache.get(6)["chl"][0] == 6 + 0.5 * 3
        with pytest.raises(ValueError, match="stream record 7 refused"):
            cache.get(7)
    finally:
        vel.close()
        cache.close()


# ---------------------------------------------------------------------------
# the shared-fields cache
# ---------------------------------------------------------------------------

def test_never_in_shared_cache(tmp_path, monkeypatch, probes):
    """A run with ``numerics.shared_fields_dir`` and two streams: every
    snapshot the shared cache publishes or attaches is a primary record (keys
    ``t<index>``, the primary's arrays), the streams' records are read by the
    process itself, and the namespace tag equals the tag of the same run
    without ``data.aux_streams`` and modules.  Mutant: the streams entering
    the tag -> red."""
    from kelp.core import shared_fields
    from kelp.core.config import load_config
    keys = []
    real = shared_fields.SharedFieldCache.get_or_publish

    def get_or_publish(self, key, builder, **kw):
        def build():
            arrays, meta = builder()
            keys.append((key, tuple(sorted(arrays))))
            return arrays, meta
        got = real(self, key, build, **kw)
        keys.append((key, None))
        return got

    monkeypatch.setattr(shared_fields.SharedFieldCache, "get_or_publish", get_or_publish)
    caches = []
    real_init = T._StreamCache.__init__

    def init(cache, *a, **kw):
        real_init(cache, *a, **kw)
        caches.append(cache)

    monkeypatch.setattr(T._StreamCache, "__init__", init)
    shared = tmp_path / "shared"
    cfg = _healpix_case(tmp_path, prefetch=0, shared_dir=shared, n_steps=4)
    _run(cfg)
    assert keys and all(k.startswith("t") and k[1:].isdigit() for k, _a in keys)
    published = {a for _k, a in keys if a is not None}
    assert published and all(set(a) <= {"u", "v", "eta"} for a in published)
    assert sorted(c.name for c in caches) == ["atmos", "bgc"]
    assert all(c.n_reads > 0 for c in caches)
    # the tag: the same with and without the streams
    with_streams = load_config(str(cfg))
    doc = yaml.safe_load(Path(cfg).read_text())
    doc["data"].pop("aux_streams")
    doc["modules"] = {}
    bare = tmp_path / "bare.yaml"
    bare.write_text(yaml.safe_dump(doc, sort_keys=False))
    assert T._shared_fields_tag(with_streams) == T._shared_fields_tag(load_config(str(bare)))


# ---------------------------------------------------------------------------
# the HDF5-free condition over every store
# ---------------------------------------------------------------------------

def test_hdf5_condition_all_stores(tmp_path, monkeypatch, probes):
    """``_hdf5_free(primary, *streams)``: a NetCDF ``cf_latlon`` stream makes
    it false although the primary is a Zarr store; Zarr stores alone keep it
    true.  A run with a Zarr primary, ``prefetch_background: 1`` and a NetCDF
    trajectory file therefore waits for the helper's reads before its writes
    with the NetCDF stream (the run says so; ``settle`` is called) and never
    with the Zarr stream alone.  Mutant: the condition on the primary alone
    -> red."""
    from kelp.core.config import load_config
    from kelp.readers import get_reader
    from kelp.engine.registry import resolve_config
    cfg = _healpix_case(tmp_path, prefetch=1, out="both.nc", n_steps=4)
    c = load_config(str(cfg))
    with xr.open_dataset(tmp_path / "ocean.zarr", engine="zarr") as primary:
        assert T._hdf5_free(primary) is True
        mesh = get_reader("healpix").load_mesh(c.mesh, mode_cfg=c.mode)
        opened = {}
        for name, spec in c.data.aux_streams.items():
            reader = get_reader(spec.reader)
            vr = ("u10", "v10") if name == "atmos" else ()
            opened[name] = reader.open_stream(spec, mesh, c.mode, vector_roles=vr)
        assert T._hdf5_free(opened["bgc"]) is True
        assert T._hdf5_free(opened["atmos"]) is False
        assert T._hdf5_free(primary, opened["bgc"]) is True
        assert T._hdf5_free(primary, opened["atmos"]) is False
        assert T._hdf5_free(primary, opened["bgc"], opened["atmos"]) is False
    assert resolve_config(c) is not None

    settles = []
    real = T._VelCache.settle

    def settle(cache):
        settles.append(1)
        return real(cache)

    monkeypatch.setattr(T._VelCache, "settle", settle)
    text = _run(cfg)
    assert "NetCDF writes wait for input reads" in text
    assert settles
    settles.clear()
    text = _run(_healpix_case(tmp_path, prefetch=1, out="zarr_only.nc", n_steps=4,
                              streams=("bgc",)))
    assert "prefetch_background: 1 record(s) read ahead" in text
    assert "NetCDF writes wait for input reads" not in text
    assert not settles


def test_runs_without_streams_build_no_stream_cache(tmp_path, monkeypatch):
    """A run without ``data.aux_streams`` builds no ``_StreamCache`` and no
    ``_ReadQueue``; its primary cache chains its own reads (``queue`` None).
    Mutant: a queue built for every run -> red."""
    from tests.test_aux_streams_time import _primary, _yaml
    built = []
    for cls in (T._StreamCache, T._ReadQueue):
        real = cls.__init__

        def init(obj, *a, _real=real, **kw):
            built.append(type(obj).__name__)
            _real(obj, *a, **kw)

        monkeypatch.setattr(cls, "__init__", init)
    queues = []
    real_vel = T._VelCache.__init__

    def vel_init(cache, *a, **kw):
        real_vel(cache, *a, **kw)
        queues.append(cache._queue)

    monkeypatch.setattr(T._VelCache, "__init__", vel_init)
    mp, data, seeds = _primary(tmp_path, 12)
    _run(_yaml(tmp_path, mp, data, seeds, numerics={"prefetch_background": 1},
               time={"n_steps": 3}))
    assert built == []
    assert queues == [None]


def test_bound_matches_formula():
    """``records_bound``: ``min(n, ceil(L / I) + 2, 2·len(offsets)·steps)`` with
    ``L = ((steps − 1) + max(offsets))·dt`` on the shortest interval ``I``;
    a stream of one record holds one; no offset, none.  Values from the
    formula written out here."""
    T_rec = np.array([0.0, 1.0, 3.0, 4.0, 6.0, 7.0, 9.0, 10.0]) * H
    for dt in (0.5 * H, H, 2.5 * H, 3 * H):
        for offs in ((0.0,), (0.0, 0.5), (0.0, 0.5, 1.0)):
            for steps in (1, 2, 3):
                span = ((steps - 1) + max(offs)) * dt
                want = min(T_rec.size, math.ceil(span / H - 1e-9) + 2,
                           2 * len(offs) * steps)
                assert st.records_bound(T_rec, dt, offs, steps=steps) == want
    assert st.records_bound(np.array([5.0]), H, (0.0,)) == 1
    assert st.records_bound(T_rec, H, ()) == 0
