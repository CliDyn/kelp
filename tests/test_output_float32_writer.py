"""Trajectory record variables in float32 (``TrajectoryWriter(...,
float32=True)``, config ``numerics.output_float32``): the record dtype of
both backends, the cast, the variables that stay float64, reopen,
``load_trajectories`` and ``utils/concat_trajectories.py``.

Every store here is synthetic and written in ``tmp_path``.  Each test names
the mutant (or the old-source failure) it is red on.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import netCDF4 as nc4
import numpy as np
import pytest

zarr = pytest.importorskip("zarr")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))

from _bitwise import assert_bitwise  # noqa: E402
from kelp.core.particles import make_state  # noqa: E402
from kelp.writers import TrajectoryWriter, load_trajectories  # noqa: E402

P = 5
NREC = 7
T_G0 = 100.0
DT = 60.0
RUN = '{"run": {"f32": 1}}'
REC_FLOAT = ("lon", "lat", "z", "vel_u", "vel_v", "vel_w", "temp", "salt")
SAMPLED = ("temp", "salt")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _t(k):
    return T_G0 + (k + 1) * DT


def _vals(k, n=P, i0=0, seed=0):
    """Float64 record values of record ``k`` for particles ``i0..i0+n-1``:
    longitudes in [128, 256) degrees, latitudes, negative and positive
    depths, values that are not float32-representable."""
    i = np.arange(i0, i0 + n, dtype=np.float64)
    rng = np.random.default_rng(1000 * seed + 17 * k + 3)
    full = rng.random((6, 64))[:, : int(i0 + n)][:, int(i0):]
    lon = 128.0 + 127.9 * full[0] + 1e-9 * k
    lat = -60.0 + 120.0 * full[1]
    z = -3.0 + 5000.0 * full[2] * (i % 2) + 0.1 * k
    u = 0.37 * full[3] - 0.1 + 1e-12 * i
    v = -0.21 * full[4] + 1e-13 * k
    w = 1e-4 * (full[5] - 0.5)
    return lon, lat, z, u, v, w


def _state(k, n=P, i0=0, *, uv=True, w=True, dormant=True):
    """Record ``k``: particle ``i0`` dormant (NaN position and velocity)
    in the first three records when ``dormant``."""
    lon, lat, z, u, v, ww = _vals(k, n, i0)
    st = make_state(lon, lat, z)
    status = st.status.copy()
    if dormant and k < 3 and i0 == 0:
        status[0] = 4
        lon = lon.copy()
        lat = lat.copy()
        z = z.copy()
        lon[0] = lat[0] = z[0] = np.nan
        u = u.copy()
        u[0] = np.nan
    fr = ((k + np.arange(n)) % 3).astype(np.int8)
    return st.replace(lon=lon, lat=lat, z=z, status=status,
                      u=u if uv else None, v=v if uv else None,
                      w=ww if w else None, failure_reason=fr)


def _sampled(k, n=P, i0=0):
    i = np.arange(i0, i0 + n, dtype=np.float64)
    return {"temp": 1.5 * k + i / 3.0, "salt": 34.0 + i / 7.0 + k * 1e-7}


def _writer(path, n=P, *, meta=None, flush_every=0, **kw):
    return TrajectoryWriter(str(path), n, metadata=dict(meta or {}),
                            sample_var_attrs={"temp": {"units": "degC"}},
                            flush_every=flush_every, **kw)


def _setup(w, n=P, i0=0):
    w.set_time_units("seconds since 2000-01-01 00:00:00", "standard")
    w.set_trajectory_ids(np.arange(i0, i0 + n))
    lon, lat, z, *_ = _vals(0, n, i0)
    w.write_release(lon, lat, z, np.full(n, T_G0))
    w.declare_velocity(True)


def _write(path, n_rec=NREC, *, n=P, i0=0, meta=None, flush_every=0,
           checkpoint=False, **kw):
    w = _writer(path, n, meta=meta, flush_every=flush_every, **kw).open()
    _setup(w, n, i0)
    for k in range(n_rec):
        w.append(_state(k, n, i0), _t(k), sampled=_sampled(k, n, i0))
    if checkpoint:
        w.write_checkpoint(_state(n_rec - 1, n, i0), n_rec, 0)
    w.close()


def _read(path):
    """(global attributes, {name: raw array}) without masking."""
    path = str(path)
    if path.endswith(".zarr"):
        g = zarr.open_group(path, mode="r")
        return dict(g.attrs), {k: np.asarray(g[k][...])
                               for k in g.array_keys()}
    out = {}
    with nc4.Dataset(path, "r") as ds:
        attrs = {k: ds.getncattr(k) for k in ds.ncattrs()}
        for name, var in ds.variables.items():
            var.set_auto_maskandscale(False)
            out[name] = np.array(var[...])
    return attrs, out


def _norm(v):
    if isinstance(v, (np.ndarray, np.generic)):
        return (str(np.asarray(v).dtype), np.asarray(v).tobytes().hex())
    return v


def _files(path):
    path = Path(path)
    if path.is_file():
        return {"": path.read_bytes()}
    return {str(p.relative_to(path)): p.read_bytes()
            for p in sorted(path.rglob("*")) if p.is_file()}


def _hash(path):
    return {k: hashlib.sha256(v).hexdigest() for k, v in _files(path).items()}


def _mtimes(path):
    path = Path(path)
    if path.is_file():
        return {"": path.stat().st_mtime_ns}
    return {str(p.relative_to(path)): p.stat().st_mtime_ns
            for p in sorted(path.rglob("*")) if p.is_file()}


def _expected(name, k, n=P, i0=0):
    """The float64 value a record variable receives at record ``k``."""
    st = _state(k, n, i0)
    if name in SAMPLED:
        return _sampled(k, n, i0)[name]
    return {"lon": st.lon, "lat": st.lat, "z": st.z, "vel_u": st.u,
            "vel_v": st.v, "vel_w": st.w}[name]


def _assert_cast(got, want64, name):
    """``got`` equals ``want64.astype(float32)`` bit for bit, NaN masks
    equal."""
    want = np.asarray(want64, dtype=np.float64).astype(np.float32)
    got = np.asarray(got)
    assert got.dtype == np.float32, f"{name}: dtype {got.dtype}"
    assert np.array_equal(np.isnan(got), np.isnan(want)), name
    ok = ~np.isnan(want)
    assert np.array_equal(got[ok].view(np.uint32), want[ok].view(np.uint32)), \
        name


# ---------------------------------------------------------------------------
# default path
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_default_store_unchanged(tmp_path, ext):
    """``float32=False`` writes the store a writer without the keyword
    writes (every dtype, value, attribute and Zarr ``zarr.json``), every
    record float variable is float64 holding the input bit for bit, and no
    ``output_float32`` attribute exists.  Mutant: the backends' default
    ``_rec_dtype = "f4"`` -> red (dtype float32, ``data_type`` float32)."""
    a, b = tmp_path / f"a{ext}", tmp_path / f"b{ext}"
    _write(a, checkpoint=True, float32=False)
    _write(b, checkpoint=True)
    ga, va = _read(a)
    gb, vb = _read(b)
    assert {k: _norm(v) for k, v in ga.items()} == \
        {k: _norm(v) for k, v in gb.items()}
    assert "output_float32" not in ga
    assert sorted(va) == sorted(vb)
    for name in vb:
        assert_bitwise(va[name], vb[name], name)
    for name in REC_FLOAT:
        assert va[name].dtype == np.float64, name
        for k in range(NREC):
            assert_bitwise(va[name][:, k],
                           np.asarray(_expected(name, k), dtype=np.float64),
                           f"{name}[{k}]")
    if ext == ".zarr":
        for name in vb:
            ja = json.loads((a / name / "zarr.json").read_text())
            jb = json.loads((b / name / "zarr.json").read_text())
            assert ja == jb, name
        for name in REC_FLOAT:
            meta = json.loads((a / name / "zarr.json").read_text())
            assert meta["data_type"] == "float64", name
    w = TrajectoryWriter(str(tmp_path / f"c{ext}"), P)
    assert w.float32 is False


# ---------------------------------------------------------------------------
# float32 path
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_float32_dtypes(tmp_path, ext):
    """With ``float32=True``: lon/lat/z, vel_u/v/w and both sampled fields
    float32; time, release_* and every restart_* float array float64;
    status int32, failure_reason int8; ``output_float32 == 1``.  Red on the
    old source: ``TypeError`` (no ``float32`` keyword)."""
    path = tmp_path / f"s{ext}"
    _write(path, checkpoint=True, float32=True)
    attrs, v = _read(path)
    assert int(attrs["output_float32"]) == 1
    for name in REC_FLOAT:
        assert v[name].dtype == np.float32, name
    assert v["time"].dtype == np.float64
    for name in ("release_lon", "release_lat", "release_z", "release_time",
                 "restart_lon", "restart_lat", "restart_z"):
        assert v[name].dtype == np.float64, name
    assert v["status"].dtype == np.int32
    assert v["failure_reason"].dtype == np.int8
    assert v["trajectory"].dtype == np.int32
    # restart block = the float64 state, not the cast
    st = _state(NREC - 1)
    assert_bitwise(v["restart_lon"], st.lon, "restart_lon")
    assert_bitwise(v["restart_z"], st.z, "restart_z")
    assert TrajectoryWriter(str(path), P, float32=True).float32 is True


@pytest.mark.parametrize("ext,flush_every",
                         [(".nc", 0), (".nc", 3), (".zarr", 0)])
def test_float32_values_are_the_cast(tmp_path, monkeypatch, ext, flush_every):
    """Every stored record value is ``x.astype(np.float32)`` of the float64
    value bit for bit (NaN rows of dormant particles kept), also through the
    NetCDF buffered mode and Zarr block flushes (obs chunk of 2 records);
    a value just above a float32 midpoint rounds up and an exact midpoint
    rounds to even.  Mutants: a cast via ``np.float16`` -> red (dtype or
    bits); a truncating cast (mantissa bits cut) -> red on the
    tie-sensitive column."""
    from kelp import writers as W
    monkeypatch.setattr(W._ZarrBackend, "TARGET_CHUNK_BYTES", 2 * P * 8)
    path = tmp_path / f"v{ext}"
    a = np.float32(200.0)
    b = np.nextafter(a, np.float32(np.inf))
    mid = (np.float64(a) + np.float64(b)) / 2.0          # exact in float64
    above = np.nextafter(mid, np.inf)                   # rounds up to b
    odd = np.nextafter(np.float32(201.0), np.float32(np.inf))
    odd_next = np.nextafter(odd, np.float32(np.inf))
    mid_odd = (np.float64(odd) + np.float64(odd_next)) / 2.0   # tie -> even
    ties = np.array([above, mid, mid_odd, -above, 1.0 + 2.0 ** -30])
    w = _writer(path, flush_every=flush_every, float32=True).open()
    _setup(w)
    for k in range(NREC):
        st = _state(k)
        if k == 4:
            st = st.replace(lon=ties.copy())
        w.append(st, _t(k), sampled=_sampled(k))
    w.close()
    _, v = _read(path)
    for name in REC_FLOAT:
        for k in range(NREC):
            want = ties if (name == "lon" and k == 4) else _expected(name, k)
            _assert_cast(v[name][:, k], want, f"{name}[{k}]")
    # the tie column, spelled out
    col = v["lon"][:, 4]
    assert col[0] == b and col[3] == -b
    assert col[2].view(np.uint32) % 2 == 0
    assert_bitwise(v["time"], np.array([_t(k) for k in range(NREC)]), "time")


@pytest.mark.parametrize("target", [2 * P * 8, 4_000_000])
def test_float32_zarr_chunks_unchanged(tmp_path, monkeypatch, target):
    """A float32 Zarr store has the chunk shapes of the float64 store of
    the same calls, for every array (record variables, ``status``, release
    and restart arrays): with an obs chunk of 2 records
    (``TARGET_CHUNK_BYTES = 2 * P * 8``) and with the default target.
    Mutant: the obs chunk sized from 4 bytes per value for float32
    (``per_col = traj_chunk * (4 if self._f32 else 8)``) -> red (``lon``
    chunks ``(5, 4)``, the float64 store's ``(5, 2)``)."""
    from kelp import writers as W
    monkeypatch.setattr(W._ZarrBackend, "TARGET_CHUNK_BYTES", target)
    a, b = tmp_path / "f4.zarr", tmp_path / "f8.zarr"
    _write(a, checkpoint=True, float32=True)
    _write(b, checkpoint=True)
    ga = zarr.open_group(str(a), mode="r")
    gb = zarr.open_group(str(b), mode="r")
    assert sorted(ga.array_keys()) == sorted(gb.array_keys())
    for name in gb.array_keys():
        assert tuple(ga[name].chunks) == tuple(gb[name].chunks), name
    if target == 2 * P * 8:
        assert tuple(ga["lon"].chunks) == (P, 2)
    assert ga["lon"].dtype == np.float32 and gb["lon"].dtype == np.float64


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_float32_lazy_var_mid_run(tmp_path, ext):
    """Records 0-1 carry no velocity, record 2 does: the lazily created
    ``vel_u`` (and a sampled field first seen at record 2) is float32, its
    first two columns NaN.  Mutant: ``_create_vel_var`` /
    ``_ensure_uv_vars`` keeps ``"f8"`` -> red."""
    path = tmp_path / f"l{ext}"
    w = _writer(path, float32=True).open()
    for k in range(4):
        st = _state(k, uv=k >= 2, w=False, dormant=False)
        w.append(st, _t(k), sampled=_sampled(k) if k >= 2 else None)
    w.close()
    _, v = _read(path)
    for name in ("vel_u", "vel_v", "temp", "salt"):
        assert v[name].dtype == np.float32, name
        assert np.isnan(v[name][:, :2]).all(), name
        for k in (2, 3):
            st = _state(k, uv=True, w=False, dormant=False)
            want = (_sampled(k)[name] if name in SAMPLED
                    else {"vel_u": st.u, "vel_v": st.v}[name])
            _assert_cast(v[name][:, k], want, f"{name}[{k}]")
    assert "vel_w" not in v


# ---------------------------------------------------------------------------
# reopen
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_float32_reopen(tmp_path, ext):
    """A float32 store reopened at 4 records by a float32 writer and
    continued equals the uninterrupted float32 store bit for bit; a
    float64 writer is refused (``lon is stored as float32``) with every
    byte and mtime of the store unchanged.  Mutant: no dtype check in
    ``_check_reopen`` -> red (the float64 writer truncates the store)."""
    meta = {"kelp_run_record": RUN}
    a, ref = tmp_path / f"a{ext}", tmp_path / f"ref{ext}"
    _write(a, 6, meta=meta, float32=True)
    _write(ref, 6, meta=meta, float32=True)

    h, mt = _hash(a), _mtimes(a)
    with pytest.raises(ValueError, match="lon is stored as float32") as exc:
        _writer(a, meta=meta).reopen(4, run_record=RUN, last_time=_t(3))
    assert "numerics.output_float32" in str(exc.value)
    assert str(a) in str(exc.value)
    assert _hash(a) == h and _mtimes(a) == mt

    w = _writer(a, meta=meta, float32=True).reopen(4, run_record=RUN,
                                                   last_time=_t(3))
    _setup(w)
    for k in range(4, 6):
        w.append(_state(k), _t(k), sampled=_sampled(k))
    w.close()
    ga, va = _read(a)
    gb, vb = _read(ref)
    assert {k: _norm(x) for k, x in ga.items()} == \
        {k: _norm(x) for k, x in gb.items()}
    assert sorted(va) == sorted(vb)
    for name in vb:
        assert_bitwise(va[name], vb[name], name)

    # the other direction: a float64 store, a float32 writer
    d = tmp_path / f"d{ext}"
    _write(d, 6, meta=meta)
    h = _hash(d)
    with pytest.raises(ValueError, match="lon is stored as float64, this "
                                         "writer writes float32"):
        _writer(d, meta=meta, float32=True).reopen(4, run_record=RUN,
                                                   last_time=_t(3))
    assert _hash(d) == h


@pytest.mark.parametrize("flush_every", [0, 2])
def test_float32_truncate_keeps_dtype(tmp_path, flush_every):
    """NetCDF copy-truncate of a float32 file (6 records, reopened at 4):
    ``lon`` and the other record floats stay float32, the first 4 records
    bitwise the original's.  Red on a mutant whose copy creates every
    variable as ``"f8"``."""
    meta = {"kelp_run_record": RUN}
    path = tmp_path / "t.nc"
    _write(path, 6, meta=meta, flush_every=flush_every, float32=True)
    _, before = _read(path)
    w = _writer(path, meta=meta, flush_every=flush_every,
                float32=True).reopen(4, run_record=RUN, last_time=_t(3))
    w.close()
    _, after = _read(path)
    for name in REC_FLOAT:
        assert after[name].dtype == np.float32, name
        assert after[name].shape == (P, 4), name
        assert_bitwise(after[name], before[name][:, :4], name)
    assert after["time"].dtype == np.float64


# ---------------------------------------------------------------------------
# load_trajectories
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_load_trajectories_dtype(tmp_path, ext):
    """``load_trajectories`` returns float32 for the flagged variables on
    both backends (NaN for dormant rows), float64 for the release
    variables and for every float variable of a default store.  Red on the
    old source for NetCDF (``_float`` upcasts to float64)."""
    f32, f64 = tmp_path / f"a{ext}", tmp_path / f"b{ext}"
    _write(f32, float32=True)
    _write(f64)
    r = load_trajectories(str(f32))
    for name in REC_FLOAT:
        assert r[name].dtype == np.float32, name
        for k in range(NREC):
            _assert_cast(r[name][:, k], _expected(name, k), f"{name}[{k}]")
    for name in ("release_lon", "release_lat", "release_z", "release_time",
                 "time"):
        assert r[name].dtype == np.float64, name
    r = load_trajectories(str(f64))
    for name in REC_FLOAT:
        assert r[name].dtype == np.float64, name
        for k in range(NREC):
            assert_bitwise(r[name][:, k],
                           np.asarray(_expected(name, k), dtype=np.float64),
                           f"{name}[{k}]")


# ---------------------------------------------------------------------------
# concat_trajectories
# ---------------------------------------------------------------------------

def _shard(path, i0, n, float32):
    meta = {"particle_offset": i0, "random_draws": 0}
    _write(path, n=n, i0=i0, meta=meta, float32=float32)


def test_concat_float32_shards(tmp_path):
    """Two float32 shards (offsets 0 and 3) merge to a store whose every
    variable equals the 6-particle float32 store bit for bit; merged
    ``lon`` float32, ``output_float32 == 1``.  Red on a mutant that
    creates the merged arrays as float64."""
    from concat_trajectories import concat_trajectories
    s0, s1 = tmp_path / "shard0.zarr", tmp_path / "shard1.zarr"
    _shard(s0, 0, 3, True)
    _shard(s1, 3, 3, True)
    whole = tmp_path / "whole.zarr"
    _write(whole, n=6, meta={"particle_offset": 0, "random_draws": 0},
           float32=True)
    out = tmp_path / "m.zarr"
    concat_trajectories([s0, s1], out)
    gm, vm = _read(out)
    _, vw = _read(whole)
    assert int(gm["output_float32"]) == 1
    assert vm["lon"].dtype == np.float32
    assert sorted(vm) == sorted(vw)
    for name in vw:
        assert_bitwise(vm[name], vw[name], name)


def test_concat_mixed_precision_refused(tmp_path):
    """A float32 shard and a float64 shard are refused before the output
    exists, naming the variable and the key; with ``output_float32``
    deleted by hand from the float32 shard the dtype refusal still fires.
    Mutant: the dtype check removed -> red (the global attribute check
    fires with another message; with the attribute deleted, the merge
    succeeds)."""
    from concat_trajectories import concat_trajectories
    s0, s1 = tmp_path / "shard0.zarr", tmp_path / "shard1.zarr"
    _shard(s0, 0, 3, True)
    _shard(s1, 3, 3, False)
    out = tmp_path / "m.zarr"
    with pytest.raises(ValueError, match="variable lon is float") as exc:
        concat_trajectories([s0, s1], out)
    msg = str(exc.value)
    assert "output_float32" in msg
    assert "float32" in msg and "float64" in msg
    assert str(s1) in msg
    assert not out.exists()

    g = zarr.open_group(str(s0), mode="r+")
    del g.attrs["output_float32"]
    with pytest.raises(ValueError, match="variable lon is float64, the first "
                                         "shard's float32"):
        concat_trajectories([s0, s1], out)
    assert not out.exists()
