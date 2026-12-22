"""Trajectory writer flush, reopen with truncation back to a checkpoint, the
resume attributes of a standalone restart, marking a restart complete, and
the run record in ``concat_trajectories``.

Every store here is synthetic and written in ``tmp_path``.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import netCDF4 as nc4
import numpy as np
import pytest

zarr = pytest.importorskip("zarr")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))

from _bitwise import assert_bitwise  # noqa: E402
from kelp import writers as W  # noqa: E402
from kelp.core.particles import make_state  # noqa: E402
from kelp.writers import (TrajectoryWriter, load_restart,  # noqa: E402
                          write_restart_file)


def mark_restart_complete(path):
    """Looked up at call time, so each test fails on its own."""
    return W.mark_restart_complete(path)

P = 5
T_G0 = -5.5
DT = 0.1
RUN = '{"run": {"a": 1}}'
META = {"kelp_run_record": RUN, "integrator": "euler", "dt": DT}
NEW_RESTART_ATTRS = ("restart_run_record", "restart_n_records",
                     "restart_sim_time", "restart_t_g0",
                     "restart_run_complete")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _t(k, direction=1, output_freq=1):
    """Time of record ``k`` (0-based): the label of record ``k + 1``."""
    return T_G0 + ((k + 1) * output_freq) * DT * direction


def _state(k):
    """Record ``k`` of a small run with velocities, failure codes and a
    status that changes along the run."""
    i = np.arange(P, dtype=np.float64)
    st = make_state(5.0 + 0.01 * k + 0.001 * i, 50.0 - 0.02 * k + 0.003 * i,
                    10.0 + k + i)
    status = st.status.copy()
    status[(k + np.arange(P)) % 4 == 0] = 2
    lon = st.lon.copy()
    lon[status == 2] = np.nan
    fr = ((k + np.arange(P)) % 3).astype(np.int8)
    return st.replace(lon=lon, status=status, u=0.1 * k + i, v=-0.2 * k + i,
                      failure_reason=fr)


def _sampled(k):
    return {"temp": 1.5 * k + np.arange(P, dtype=np.float64)}


def _setup(w):
    """The setup calls a run makes after opening its writer."""
    w.set_global_attr("particle_offset", 0)
    w.set_time_units("seconds since 2000-01-01 00:00:00", "standard")
    w.set_trajectory_ids(np.arange(P) + 100)
    w.write_release(np.full(P, 5.0), np.full(P, 50.0), np.zeros(P),
                    np.full(P, T_G0))
    w.declare_velocity(False)
    w.declare_expired_status()


def _append(w, k0, k1, direction=1, output_freq=1):
    for k in range(k0, k1):
        w.append(_state(k), _t(k, direction, output_freq), sampled=_sampled(k))


def _writer(path, flush_every=0, meta=META):
    return TrajectoryWriter(str(path), P, metadata=dict(meta) if meta else None,
                            sample_var_attrs={"temp": {"units": "degC"}},
                            flush_every=flush_every)


def _write_store(path, n, *, flush_at=None, flush_every=0, meta=META,
                 direction=1, output_freq=1):
    w = _writer(path, flush_every, meta).open()
    _setup(w)
    if flush_at is not None:
        _append(w, 0, flush_at, direction, output_freq)
        w.flush()
        _append(w, flush_at, n, direction, output_freq)
    else:
        _append(w, 0, n, direction, output_freq)
    w.close()


def _norm(v):
    if isinstance(v, np.ndarray):
        return ("arr", str(v.dtype), v.tobytes().hex())
    if isinstance(v, np.generic):
        return ("scalar", str(v.dtype), v.tobytes().hex())
    if isinstance(v, list):
        return [_norm(x) for x in v]
    if isinstance(v, float) and np.isnan(v):
        return "nan"
    return v


def _read_all(path):
    """(global attributes, {name: (attributes, raw data)})."""
    path = str(path)
    out = {}
    if path.endswith(".zarr"):
        g = zarr.open_group(path, mode="r")
        gattrs = {k: _norm(v) for k, v in dict(g.attrs).items()}
        for name in g.array_keys():
            a = g[name]
            out[name] = ({k: _norm(v) for k, v in dict(a.attrs).items()},
                         np.asarray(a[...]))
        return gattrs, out
    with nc4.Dataset(path, "r") as ds:
        gattrs = {k: _norm(ds.getncattr(k)) for k in ds.ncattrs()}
        for name, var in ds.variables.items():
            var.set_auto_maskandscale(False)
            out[name] = ({k: _norm(var.getncattr(k)) for k in var.ncattrs()},
                         np.array(var[...]))
        return gattrs, out


def _assert_same_store(got, want):
    ga, va = _read_all(got)
    gb, vb = _read_all(want)
    assert ga == gb
    assert sorted(va) == sorted(vb)
    for name in vb:
        assert va[name][0] == vb[name][0], name
        assert_bitwise(va[name][1], vb[name][1], name)


def _files(path):
    """{relative path: bytes} of every file of a store (a file or a tree)."""
    path = Path(path)
    if path.is_file():
        return {"": path.read_bytes()}
    return {str(p.relative_to(path)): p.read_bytes()
            for p in sorted(path.rglob("*")) if p.is_file()}


def _hash(path):
    return {k: hashlib.sha256(v).hexdigest() for k, v in _files(path).items()}


def _small_obs_chunk(monkeypatch):
    """Zarr obs chunk of 4 records for P = 5 (several chunks per run)."""
    monkeypatch.setattr(W._ZarrBackend, "TARGET_CHUNK_BYTES", 4 * P * 8)


# ---------------------------------------------------------------------------
# flush
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ext", ["nc", "zarr"])
def test_flush_writes_buffer(tmp_path, ext):
    """``flush`` puts the buffered records on disk: a second handle reads
    them while the writer stays open.  Red on the old source: no ``flush``
    attribute (``AttributeError``); red on a mutant whose ``flush`` does
    nothing (the second handle reads 0 records)."""
    path = tmp_path / f"a.{ext}"
    w = _writer(path, flush_every=10).open()
    _append(w, 0, 3)
    w.flush()
    if ext == "zarr":
        g = zarr.open_group(str(path), mode="r")
        assert g["time"].shape == (3,)
        for name in ("lon", "lat", "z", "status", "vel_u", "vel_v",
                     "failure_reason", "temp"):
            assert g[name].shape == (P, 3), name
        assert_bitwise(np.asarray(g["lon"][:, 2]), _state(2).lon, "lon")
    else:
        with nc4.Dataset(str(path), "r") as ds:
            assert len(ds.dimensions["time"]) == 3
            assert_bitwise(np.array(ds.variables["time"][:]),
                           np.array([_t(k) for k in range(3)]), "time")
    assert w.n_obs == 3
    _append(w, 3, 5)
    w.close()
    ref = tmp_path / f"b.{ext}"
    wb = _writer(ref, flush_every=10).open()
    _append(wb, 0, 5)
    wb.close()
    _assert_same_store(path, ref)


def test_flush_streaming_netcdf_unchanged(tmp_path):
    """Streaming NetCDF: ``flush`` syncs and leaves the data bytes as an
    uninterrupted writer's.  Red on the old source: no ``flush``."""
    a, b = tmp_path / "a.nc", tmp_path / "b.nc"
    w = _writer(a).open()
    _append(w, 0, 2)
    w.flush()
    _append(w, 2, 4)
    w.close()
    wb = _writer(b).open()
    _append(wb, 0, 4)
    wb.close()
    _assert_same_store(a, b)


# ---------------------------------------------------------------------------
# reopen: append equal to an uninterrupted run
# ---------------------------------------------------------------------------

_CASES = [
    # (zarr obs chunk small?, records at the flush, on disk, checkpoint, final)
    pytest.param(False, 7, 10, 7, 12, id="one-chunk-7-10-12"),
    pytest.param(False, 7, 10, 7, 9, id="one-chunk-7-10-9"),
    pytest.param(True, 7, 10, 7, 12, id="chunk4-7-10-12"),
    pytest.param(True, 5, 7, 5, 6, id="chunk4-5-7-6"),
    pytest.param(True, 8, 10, 8, 9, id="chunk4-8-10-9"),
    pytest.param(False, 2, 2, 0, 3, id="m2-n0"),
    pytest.param(True, 2, 2, 0, 3, id="chunk4-m2-n0"),
    pytest.param(False, 3, 3, 0, 1, id="m3-n0-f1"),
]


@pytest.mark.parametrize("small,flush_at,on_disk,n,final", _CASES)
@pytest.mark.parametrize("ext,flush_every", [("zarr", 0), ("nc", 0),
                                             ("nc", 2)])
def test_reopen_appends_equal_to_uninterrupted(tmp_path, monkeypatch, ext,
                                               flush_every, small, flush_at,
                                               on_disk, n, final):
    """A store killed after its checkpoint (more records on disk than the
    checkpoint holds) is reopened at the checkpoint and continued: every
    variable and attribute equals a store written in one go; for Zarr every
    file (chunks and metadata) is byte-identical.

    Red on the old source: no ``flush`` / ``reopen``.  Mutant "resize
    without the tail fill": the stale records past the checkpoint stay in
    the boundary chunk, and the Zarr byte comparison fails in the cases
    whose final length ends inside that chunk (``one-chunk-7-10-9``,
    ``chunk4-5-7-6``)."""
    if small:
        _small_obs_chunk(monkeypatch)
    a, b = tmp_path / f"a.{ext}", tmp_path / f"b.{ext}"
    _write_store(a, on_disk, flush_at=flush_at, flush_every=flush_every)
    w = _writer(a, flush_every).reopen(
        n, run_record=RUN, last_time=_t(n - 1) if n > 0 else None)
    assert w.n_obs == n
    _setup(w)
    _append(w, n, final)
    w.close()
    _write_store(b, final, flush_every=flush_every)
    _assert_same_store(a, b)
    if ext == "zarr":
        fa, fb = _files(a), _files(b)
        assert sorted(fa) == sorted(fb)
        bad = [k for k in fb if fa[k] != fb[k]]
        assert not bad, f"files differ: {bad}"


@pytest.mark.parametrize("ext,flush_every", [("zarr", 0), ("nc", 0),
                                             ("nc", 2)])
def test_reopen_at_the_end_appends(tmp_path, ext, flush_every):
    """A store that holds exactly the checkpoint's records (a budget exit)
    is reopened without truncation and continued."""
    a, b = tmp_path / f"a.{ext}", tmp_path / f"b.{ext}"
    _write_store(a, 4, flush_every=flush_every)
    w = _writer(a, flush_every).reopen(4, run_record=RUN, last_time=_t(3))
    _setup(w)
    _append(w, 4, 6)
    w.close()
    _write_store(b, 6, flush_every=flush_every)
    _assert_same_store(a, b)


@pytest.mark.parametrize("final", [8, 12])
def test_reopen_after_partial_truncation(tmp_path, final):
    """A job killed in a block write or in a truncation leaves the record
    arrays at unequal lengths, all >= the checkpoint (7, 10 and 9 here); the
    next reopen finishes the truncation and the continued store equals the
    uncut one byte for byte.  Red on the old source: no ``reopen``; red on
    a mutant that truncates only the arrays of ``time``'s length (``lat``
    keeps a stale record in its chunk when the run ends at 8)."""
    a, b = tmp_path / "a.zarr", tmp_path / "b.zarr"
    _write_store(a, 10, flush_at=7)
    g = zarr.open_group(str(a), mode="r+")
    lon = g["lon"]                      # a finished truncation: 7
    lon[:, 7:10] = np.full((P, 3), np.nan)
    lon.resize((P, 7))
    lat = g["lat"]                      # the last block never reached: 9
    lat[:, 9:10] = np.full((P, 1), np.nan)
    lat.resize((P, 9))
    g["status"][:, 7:8] = np.zeros((P, 1), dtype=np.int32)   # filled, 10
    assert g["time"].shape == (10,)
    w = _writer(a).reopen(7, run_record=RUN, last_time=_t(6))
    _setup(w)
    _append(w, 7, final)
    w.close()
    _write_store(b, final)
    _assert_same_store(a, b)
    fa, fb = _files(a), _files(b)
    assert sorted(fa) == sorted(fb)
    assert not [k for k in fb if fa[k] != fb[k]]


@pytest.mark.parametrize("flush_every", [0, 2])
def test_reopen_netcdf_copy_truncate(tmp_path, flush_every):
    """NetCDF cannot shrink its record dimension: a file with more records
    than the checkpoint is rewritten once as a truncated copy in the same
    directory.  No ``.trunc`` file stays, ``time`` holds the checkpoint's
    records, every variable keeps its filters, chunking and fill value (also
    a variable with its own chunking), and a leftover ``<path>.trunc999`` is
    removed.  Red on the old source: no ``reopen``; red on mutants that copy
    without the fill value or without the chunk sizes."""
    def _extra_values(m):
        return (100 * np.arange(P)[:, None]
                + np.arange(m)[None, :]).astype(np.float32)

    def _extra(path, m):
        """A record variable with its own chunking, filters and fill value
        (the writer's variables use the library defaults)."""
        with nc4.Dataset(str(path), "a") as ds:
            v = ds.createVariable("extra", "f4", ("trajectory", "time"),
                                  zlib=True, complevel=2, shuffle=True,
                                  chunksizes=(2, 3), fill_value=-9.0)
            v.units = "1"
            v[:, :m] = _extra_values(m)

    a = tmp_path / "a.nc"
    _write_store(a, 10, flush_at=7, flush_every=flush_every)
    _extra(a, 10)
    with nc4.Dataset(str(a), "r") as ds:
        before = {n: (v.filters(), v.chunking(), v.dtype, v.dimensions,
                      _norm(getattr(v, "_FillValue", None)))
                  for n, v in ds.variables.items()}
    leftover = Path(str(a) + ".trunc999")
    leftover.write_bytes(b"partial")
    w = _writer(a, flush_every).reopen(7, run_record=RUN, last_time=_t(6))
    w.close()
    assert not leftover.exists()
    assert not [p for p in os.listdir(tmp_path) if ".trunc" in p]
    with nc4.Dataset(str(a), "r") as ds:
        assert len(ds.dimensions["time"]) == 7
        assert ds.dimensions["time"].isunlimited()
        after = {n: (v.filters(), v.chunking(), v.dtype, v.dimensions,
                     _norm(getattr(v, "_FillValue", None)))
                 for n, v in ds.variables.items()}
    assert after == before
    b = tmp_path / "b.nc"
    _write_store(b, 7, flush_every=flush_every)
    with nc4.Dataset(str(a), "r") as ds:
        assert_bitwise(np.array(ds.variables["extra"][:]),
                       _extra_values(7), "extra")
    _extra(b, 7)
    _assert_same_store(a, b)


@pytest.mark.parametrize("flush_every", [0, 2])
@pytest.mark.parametrize("kill_at", ["createVariable", "fsync", "replace"])
def test_reopen_netcdf_copy_truncate_interrupted(tmp_path, monkeypatch,
                                                 flush_every, kill_at):
    """A failure inside NetCDF ``_copy_truncate`` (during variable creation,
    fsync, or rename) leaves the original file byte-identical and removes the
    ``.trunc`` sibling; the next ``reopen`` succeeds and continues equal to an
    uninterrupted run.

    Red on mutants that drop ``_fsync_file(tmp)`` (the ``fsync`` case does not
    raise), drop ``_remove_quietly(tmp)`` (a ``.trunc`` file stays), or write
    in place instead of to a sibling (the original file hash changes)."""
    a, b = tmp_path / "a.nc", tmp_path / "b.nc"
    _write_store(a, 10, flush_at=7, flush_every=flush_every)
    h = _hash(a)

    if kill_at == "createVariable":
        orig_cv = nc4.Dataset.createVariable
        seen = [0]

        def _bad_cv(self, *args, **kwargs):
            seen[0] += 1
            if seen[0] == 4:
                raise OSError("killed in createVariable")
            return orig_cv(self, *args, **kwargs)

        monkeypatch.setattr(nc4.Dataset, "createVariable", _bad_cv)
    elif kill_at == "fsync":
        def _bad_fsync(path):
            raise OSError("killed in fsync")

        monkeypatch.setattr(W, "_fsync_file", _bad_fsync)
    else:
        def _bad_replace(src, dst):
            raise OSError("killed in replace")

        monkeypatch.setattr(W.os, "replace", _bad_replace)

    with pytest.raises(OSError, match="killed"):
        _writer(a, flush_every).reopen(7, run_record=RUN, last_time=_t(6))
    monkeypatch.undo()

    assert _hash(a) == h
    assert not [p for p in os.listdir(tmp_path) if ".trunc" in p]

    w = _writer(a, flush_every).reopen(7, run_record=RUN, last_time=_t(6))
    _setup(w)
    _append(w, 7, 12)
    w.close()
    _write_store(b, 12, flush_every=flush_every)
    _assert_same_store(a, b)


# ---------------------------------------------------------------------------
# reopen: refusals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ext", ["nc", "zarr"])
def test_reopen_refusals(tmp_path, monkeypatch, ext):
    """Each refusal raises ``ValueError`` naming the path and the field, and
    leaves every byte of the store unchanged.  Red on the old source: no
    ``reopen``; each case is red on a mutant that drops its check (the
    store is then truncated or the append continues)."""
    missing = tmp_path / f"missing.{ext}"
    with pytest.raises(ValueError, match="missing"):
        _writer(missing).reopen(0, run_record=RUN, last_time=None)
    assert not missing.exists()

    def _refused(path, n, match, run_record=RUN, last_time="label", np_=P):
        h = _hash(path)
        lt = _t(n - 1) if last_time == "label" else last_time
        w = TrajectoryWriter(str(path), np_)
        with pytest.raises(ValueError, match=match) as exc:
            w.reopen(n, run_record=run_record, last_time=lt)
        assert str(path) in str(exc.value)
        assert _hash(path) == h

    norec = tmp_path / f"norec.{ext}"
    _write_store(norec, 10, meta={"integrator": "euler"})
    _refused(norec, 7, "kelp_run_record")

    s = tmp_path / f"s.{ext}"
    _write_store(s, 10)
    _refused(s, 7, "written by another run", run_record='{"other": 1}')
    _refused(s, 7, "particles", np_=P + 1)
    _refused(s, 7, "the record clock differs",
             last_time=float(np.nextafter(_t(6), np.inf)))
    _refused(s, 7, "the record clock differs", last_time=None)
    _refused(s, 7, "the record clock differs", last_time=_t(7))

    short = tmp_path / f"short.{ext}"
    _write_store(short, 5)
    _refused(short, 7, "holds 5 records, the checkpoint needs 7")

    fmt = tmp_path / f"fmt.{ext}"
    _write_store(fmt, 3)
    if ext == "zarr":
        g = zarr.open_group(str(fmt), mode="r+")
        g.attrs["kelp_output_format"] = 1
    else:
        with nc4.Dataset(str(fmt), "a") as ds:
            ds.setncattr("kelp_output_format", np.int32(1))
    _refused(fmt, 3, "kelp_output_format")

    if ext == "zarr":
        short_lat = tmp_path / "short_lat.zarr"
        _write_store(short_lat, 10)
        zarr.open_group(str(short_lat), mode="r+")["lat"].resize((P, 6))
        _refused(short_lat, 7, "lat holds 6 records, the checkpoint needs 7")

        chunks = tmp_path / "chunks.zarr"
        _small_obs_chunk(monkeypatch)
        _write_store(chunks, 6)
        monkeypatch.undo()
        _refused(chunks, 5, "chunks")


@pytest.mark.parametrize("ext,flush_every", [("zarr", 0), ("nc", 0),
                                             ("nc", 2)])
def test_reopen_setup_calls_idempotent(tmp_path, ext, flush_every):
    """After ``reopen`` the setup calls of a run (global attribute, time
    units, trajectory IDs, release, velocity and expired-status
    declarations) run with the same values, and the store equals one that
    never closed.  Red on the old source: no ``reopen``; red on a mutant
    that leaves ``_time_units`` at its default (``release_time`` loses its
    calendar) or ``_sampled_names`` empty (the sampled array is created a
    second time)."""
    a, b = tmp_path / f"a.{ext}", tmp_path / f"b.{ext}"
    _write_store(a, 4, flush_every=flush_every)
    w = _writer(a, flush_every).reopen(4, run_record=RUN, last_time=_t(3))
    # every setup call but set_time_units: release_time takes its units and
    # calendar from the reopened store
    w.set_global_attr("particle_offset", 0)
    w.set_trajectory_ids(np.arange(P) + 100)
    w.write_release(np.full(P, 5.0), np.full(P, 50.0), np.zeros(P),
                    np.full(P, T_G0))
    w.declare_velocity(False)
    w.declare_expired_status()
    _append(w, 4, 6)
    w.close()
    _write_store(b, 6, flush_every=flush_every)
    _assert_same_store(a, b)


@pytest.mark.parametrize("ext", ["nc", "zarr"])
@pytest.mark.parametrize("direction", [1, -1])
def test_reopen_label_check(tmp_path, ext, direction):
    """``output_freq`` 2, checkpoint after step 4: 2 records, the last
    labelled ``t_g0 + (2*2)*dt*direction``; the check passes forward and
    backward, and the label of record 3 is refused.  Red on the old
    source: no ``reopen``; red on a mutant comparing ``time[n]``."""
    s = tmp_path / f"s.{ext}"
    _write_store(s, 3, direction=direction, output_freq=2)
    n = (4 + 1) // 2
    label = T_G0 + (n * 2) * DT * direction
    h = _hash(s)
    with pytest.raises(ValueError, match="the record clock differs"):
        TrajectoryWriter(str(s), P).reopen(
            n, run_record=RUN, last_time=T_G0 + (3 * 2) * DT * direction)
    assert _hash(s) == h
    w = TrajectoryWriter(str(s), P).reopen(n, run_record=RUN,
                                           last_time=label)
    assert w.n_obs == 2
    w.close()


# ---------------------------------------------------------------------------
# standalone restart: resume attributes, fsync, mark complete
# ---------------------------------------------------------------------------

def _restart_state():
    st = make_state(np.linspace(5.0, 5.4, P), np.full(P, 50.0))
    return st


def _attrs(path):
    with nc4.Dataset(str(path), "r") as ds:
        return {k: _norm(ds.getncattr(k)) for k in ds.ncattrs()}


def test_restart_file_resume_attrs(tmp_path):
    """The resume attributes come back exactly from ``load_restart``
    (``0.1 + 0.2`` stays ``0.30000000000000004``); without the keywords the
    keys load as ``None`` / ``False`` and the file has no new attribute.
    Red on the old source: ``TypeError`` (unexpected keyword
    ``run_record``)."""
    p = tmp_path / "r.nc"
    write_restart_file(str(p), _restart_state(), 3, 0, run_record="{}",
                       n_records=7, sim_time=0.1 + 0.2, t_g0=-5.5)
    r = load_restart(str(p))
    assert r["run_record"] == "{}"
    assert r["n_records"] == 7 and isinstance(r["n_records"], int)
    assert r["sim_time"] == 0.30000000000000004
    assert r["t_g0"] == -5.5
    assert r["run_complete"] is False
    with nc4.Dataset(str(p), "r") as ds:
        assert ds.getncattr("restart_n_records").dtype == np.int64
        assert ds.getncattr("restart_sim_time").dtype == np.float64
        assert "restart_run_complete" not in ds.ncattrs()

    q = tmp_path / "q.nc"
    write_restart_file(str(q), _restart_state(), 3, 0)
    r = load_restart(str(q))
    assert r["run_record"] is None and r["n_records"] is None
    assert r["sim_time"] is None and r["t_g0"] is None
    assert r["run_complete"] is False
    assert list(_attrs(q)) == ["restart_optional"]

    # a zero record count is stored (not dropped as falsy)
    z = tmp_path / "z.nc"
    write_restart_file(str(z), _restart_state(), 0, 0, run_record="{}",
                       n_records=0, sim_time=0.0, t_g0=0.0)
    r = load_restart(str(z))
    assert (r["n_records"], r["sim_time"], r["t_g0"]) == (0, 0.0, 0.0)


def test_restart_fsync_before_replace(tmp_path, monkeypatch):
    """The temporary restart file is fsynced before ``os.replace`` moves it
    into place (with and without the resume keywords).  Red on the old
    source: no ``os.fsync`` call before the rename."""
    calls = []
    real_fsync, real_replace = os.fsync, os.replace

    def _fsync(fd):
        calls.append(("fsync", os.fstat(fd).st_ino))
        return real_fsync(fd)

    def _replace(src, dst):
        calls.append(("replace", os.stat(src).st_ino, str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(W.os, "fsync", _fsync)
    monkeypatch.setattr(W.os, "replace", _replace)
    for kw in ({}, {"run_record": "{}", "n_records": 1}):
        calls.clear()
        p = tmp_path / f"r{len(kw)}.nc"
        write_restart_file(str(p), _restart_state(), 1, 0, **kw)
        rep = [c for c in calls if c[0] == "replace"]
        assert len(rep) == 1 and rep[0][3] == str(p)
        assert ".tmp" in rep[0][2]
        i = calls.index(rep[0])
        assert ("fsync", rep[0][1]) in calls[:i]


def test_mark_restart_complete(tmp_path):
    """``mark_restart_complete`` sets ``restart_run_complete = 1`` and leaves
    every variable bitwise and every other attribute as it was; a file
    without a valid checkpoint is refused.  Red on the old source: no
    ``mark_restart_complete`` (``AttributeError``)."""
    p = tmp_path / "r.nc"
    write_restart_file(str(p), _restart_state(), 4, 1, run_record=RUN,
                       n_records=2, sim_time=0.4, t_g0=T_G0)
    _, before = _read_all(p)
    a_before = _attrs(p)
    mark_restart_complete(str(p))
    _, after = _read_all(p)
    a_after = _attrs(p)
    assert a_after.pop("restart_run_complete") == _norm(np.int32(1))
    assert a_after == a_before
    assert sorted(after) == sorted(before)
    for name in before:
        assert after[name][0] == before[name][0]
        assert_bitwise(after[name][1], before[name][1], name)
    assert load_restart(str(p))["run_complete"] is True
    assert not [f for f in os.listdir(tmp_path) if ".tmp" in f]

    bad = tmp_path / "bad.nc"
    write_restart_file(str(bad), _restart_state(), 4, 1, run_record=RUN)
    with nc4.Dataset(str(bad), "a") as ds:
        ds.variables["restart_valid"][...] = 0
    h = _hash(bad)
    with pytest.raises(ValueError, match="restart_valid"):
        mark_restart_complete(str(bad))
    assert _hash(bad) == h


def test_mark_complete_killed_keeps_file(tmp_path, monkeypatch):
    """A failure at the rename leaves the original restart byte-identical
    (still not complete).  Red on the old source: no
    ``mark_restart_complete``; red on a mutant that sets the attribute on
    the file in place."""
    p = tmp_path / "r.nc"
    write_restart_file(str(p), _restart_state(), 4, 1, run_record=RUN)
    h = _hash(p)

    def _boom(src, dst):
        raise OSError("killed at the rename")

    monkeypatch.setattr(W.os, "replace", _boom)
    with pytest.raises(OSError, match="killed"):
        mark_restart_complete(str(p))
    monkeypatch.undo()
    assert _hash(p) == h
    assert load_restart(str(p))["run_complete"] is False


def test_mark_restart_complete_fsync_idempotent_stats(tmp_path, monkeypatch):
    """``mark_restart_complete`` fsyncs the temporary copy before
    ``os.replace``, preserves an embedded ``statistics`` payload bitwise, and
    is idempotent on a second call.

    Red on a mutant that drops ``_fsync_file(tmp)`` in
    ``mark_restart_complete`` (no ``os.fsync`` precedes the rename) or drops
    the statistics variables when rewriting the file."""
    from kelp.statistics.base import StateArray

    p = tmp_path / "r_stats.nc"
    vals = np.arange(P, dtype=np.int64) * 3 + 1
    payload = {
        "meta": {"store_uuid": "uuid-test-1", "generation": 4},
        "arrays": {"counts": {"n": StateArray(vals, ("particle",))}},
    }
    write_restart_file(str(p), _restart_state(), 4, 1, statistics=payload,
                       run_record=RUN, n_records=2, sim_time=0.4, t_g0=T_G0)

    calls = []
    real_fsync, real_replace = os.fsync, os.replace

    def _fsync(fd):
        calls.append(("fsync", os.fstat(fd).st_ino))
        return real_fsync(fd)

    def _replace(src, dst):
        calls.append(("replace", os.stat(src).st_ino, str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(W.os, "fsync", _fsync)
    monkeypatch.setattr(W.os, "replace", _replace)
    mark_restart_complete(str(p))
    monkeypatch.undo()

    rep = [c for c in calls if c[0] == "replace"]
    assert len(rep) == 1 and rep[0][3] == str(p)
    assert ".tmp" in rep[0][2]
    assert ("fsync", rep[0][1]) in calls[:calls.index(rep[0])]

    r1 = load_restart(str(p))
    assert r1["run_complete"] is True
    assert r1["statistics"]["meta"]["store_uuid"] == "uuid-test-1"
    assert r1["statistics"]["meta"]["generation"] == 4
    assert_bitwise(r1["statistics"]["arrays"]["counts"]["n"], vals, "stats")
    g1, v1 = _read_all(p)

    # Idempotent second call
    mark_restart_complete(str(p))
    assert not [f for f in os.listdir(tmp_path) if ".tmp" in f]
    r2 = load_restart(str(p))
    assert r2["run_complete"] is True
    assert_bitwise(r2["statistics"]["arrays"]["counts"]["n"], vals, "stats2")
    g2, v2 = _read_all(p)
    assert g2 == g1
    assert sorted(v2) == sorted(v1)
    for name in v1:
        assert v2[name][0] == v1[name][0], name
        assert_bitwise(v2[name][1], v1[name][1], name)


# ---------------------------------------------------------------------------
# concat_trajectories
# ---------------------------------------------------------------------------

def test_concat_ignores_run_record(tmp_path):
    """Shards of one resumable run carry different ``kelp_run_record``
    values (offset, seed file); they concatenate, and the merged store has
    no ``kelp_run_record``.  Red on the old source: "attr 'kelp_run_record'
    ... differs"."""
    from concat_trajectories import concat_trajectories
    shards = []
    for i in range(2):
        p = tmp_path / f"shard{i}.zarr"
        meta = {"kelp_run_record": f'{{"shard": {i}}}',
                "particle_offset": i * P, "random_draws": 0}
        w = _writer(p, meta=meta).open()
        _append(w, 0, 3)
        w.close()
        shards.append(p)
    out = tmp_path / "merged.zarr"
    concat_trajectories(shards, out)
    g = zarr.open_group(str(out), mode="r")
    assert "kelp_run_record" not in g.attrs
    assert g["lon"].shape == (2 * P, 3)
