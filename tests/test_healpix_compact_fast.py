"""Bit-identity and edge-case tests for chunk-selective HEALPix compaction."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
import zarr
from numcodecs import Blosc, Zstd

from kelp.core.config import ModeConfig
from kelp.readers import healpix as hp_mod
from kelp.readers.healpix import (
    HealpixReader,
    _compact_3d,
    _compact_to_nodes,
    _unwrap_direct_zarr_v2,
)


def _reference_compact_3d(da, idx, n_keep):
    """Whole-sphere float64 reference implementation."""
    lev_dim = next(d for d in da.dims if d.startswith("level"))
    cell_dim = next(d for d in da.dims if d != lev_dim)
    full = np.asarray(da.transpose(lev_dim, cell_dim).isel({lev_dim: slice(0, n_keep)}).values,
                      dtype=np.float64)
    return np.ascontiguousarray(full[:, idx])


def _make_mesh(nside: int, n_lev: int, idx: np.ndarray, *, order: str = "nest"):
    npix = 12 * nside * nside
    return SimpleNamespace(
        n_nodes=int(idx.size),
        sigma=np.linspace(0.0, 2000.0, n_lev + 1),
        metadata={"healpix_nside": nside, "healpix_npix": npix, "healpix_geometry": "dual"},
        _healpix_data_idx=np.asarray(idx, dtype=np.int64),
        _healpix_data_ncells=npix,
        _healpix_data_order=order,
    )


def _write_zarr_v2(path, arr, *, chunks, compressor=None, fill_value=np.nan,
                   dimension_separator=".", omit_chunk=None):
    g = zarr.open_group(str(path), mode="w", zarr_format=2)
    nt, nl, nc = arr.shape
    t = g.create_array("time", data=np.arange(nt, dtype=np.float64))
    t.attrs["_ARRAY_DIMENSIONS"] = ["time"]
    t.attrs["units"] = "seconds since 2020-01-01"
    lv = g.create_array("level", data=np.arange(nl, dtype=np.int32))
    lv.attrs["_ARRAY_DIMENSIONS"] = ["level"]
    ce = g.create_array("cell", data=np.arange(nc, dtype=np.int64))
    ce.attrs["_ARRAY_DIMENSIONS"] = ["cell"]
    va = g.create_array(
        "temp", shape=arr.shape, chunks=chunks, dtype=arr.dtype,
        compressor=compressor, fill_value=fill_value,
        chunk_key_encoding={"name": "v2", "separator": dimension_separator},
    )
    va.attrs["_ARRAY_DIMENSIONS"] = ["time", "level", "cell"]
    va[:] = arr
    if omit_chunk is not None:
        cp = path / "temp" / dimension_separator.join(str(x) for x in omit_chunk)
        if cp.exists():
            cp.unlink()


@pytest.mark.parametrize("comp_kind", ["blosc", "zstd", "none"])
@pytest.mark.parametrize("sep", [".", "/"])
@pytest.mark.parametrize("order", ["nest", "ring"])
def test_direct_zarr_v2_matches_reference_and_skips_unneeded_chunks(
    tmp_path, monkeypatch, comp_kind, sep, order
):
    rng = np.random.default_rng(123)
    nside = 4
    npix = 12 * nside * nside  # 192
    n_lev = 6
    data = rng.normal(10.0, 3.0, size=(2, n_lev, npix)).astype(np.float32)
    data[1, 3, ::7] = np.nan
    data[1, 5, ::3] = np.nan
    comp = {
        "blosc": Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE),
        "zstd": Zstd(level=3),
        "none": None,
    }[comp_kind]
    store = tmp_path / f"z2_{comp_kind}_{ord(sep)}.zarr"
    # 3 cell chunks of 64 cells; select indices ONLY in chunks 1 and 2 (skip chunk 0!)
    _write_zarr_v2(store, data, chunks=(1, 1, 64), compressor=comp,
                   fill_value=np.float32(np.nan), dimension_separator=sep,
                   omit_chunk=(1, 2, 2))
    idx = np.array([64, 65, 70, 127, 128, 130, 191], dtype=np.int64)
    if order == "ring":
        idx = idx[::-1].copy()  # unsorted indices exercise scattered gather
    mesh = _make_mesh(nside, n_lev, idx, order=order)

    # Corrupt chunk 0 on disk: the direct path MUST NOT touch chunk 0 at all!
    for k in range(n_lev):
        c0 = store / "temp" / sep.join(["1", str(k), "0"])
        if c0.exists():
            c0.write_bytes(b"corrupt-unneeded-chunk")

    with xr.open_dataset(str(store), engine="zarr", consolidated=False) as ds:
        da = ds["temp"].isel(time=1)
        assert _unwrap_direct_zarr_v2(da, "level", "cell") is not None
        got = _compact_3d(da, mesh, "temp", n_lev, family="layers",
                          table="test", record="t=1", ds=ds)

        # Reference directly from numpy with omitted chunk (1, 2, 2) -> NaN
        ref_arr = data[1].astype(np.float64)
        ref_arr[2, 128:192] = np.nan
        want = np.ascontiguousarray(ref_arr[:, idx])
        np.testing.assert_array_equal(got, want)

        # Python fallback (HAS_NUMBA=False) must be bit-identical
        monkeypatch.setattr(hp_mod, "HAS_NUMBA", False)
        got_py = _compact_3d(da, mesh, "temp", n_lev, family="layers",
                             table="test", record="t=1", ds=ds)
        np.testing.assert_array_equal(got_py, want)


def test_cf_scaled_and_non_nan_fill_falls_back_cleanly(tmp_path):
    """A store with CF scale_factor or non-NaN _FillValue falls back to xarray slicing."""
    nside = 4
    npix = 12 * nside * nside
    n_lev = 4
    raw_i16 = np.arange(n_lev * npix, dtype=np.int16).reshape(1, n_lev, npix)
    raw_i16[0, 1, 100] = -9999
    ds_out = xr.Dataset(
        {"temp": (("time", "level", "cell"), raw_i16,
                  {"scale_factor": 0.01, "add_offset": 273.15, "_FillValue": np.int16(-9999)})},
        coords={"time": [0.0], "level": np.arange(n_lev), "cell": np.arange(npix)},
    )
    store = tmp_path / "cf_scaled.zarr"
    ds_out.chunk({"time": 1, "level": 1, "cell": 64}).to_zarr(str(store), zarr_format=2)

    idx = np.array([64, 100, 127, 130, 191], dtype=np.int64)
    mesh = _make_mesh(nside, n_lev, idx)
    with xr.open_dataset(str(store), engine="zarr", consolidated=False) as ds:
        da = ds["temp"].isel(time=0)
        assert _unwrap_direct_zarr_v2(da, "level", "cell") is None
        got = _compact_3d(da, mesh, "temp", n_lev, family="layers",
                          table="test", record="t=0", ds=ds)
        want = _reference_compact_3d(da, idx, n_lev)
        np.testing.assert_array_equal(got, want)
        assert np.isnan(got[1, 1])  # cell 100 had _FillValue -9999


def test_last_plane_refusal_in_direct_zarr_v2_path(tmp_path):
    """K-level layer variable with data in the K-th plane is refused in direct Zarr path."""
    nside = 4
    npix = 12 * nside * nside
    k_ifc = 5  # K=5 interfaces, K-1=4 layers
    arr = np.ones((1, k_ifc, npix), dtype=np.float32)
    arr[0, k_ifc - 1, :] = np.nan
    arr[0, k_ifc - 1, 130] = 1.25  # stray non-NaN in tracked column on K-th plane
    store = tmp_path / "k_plane.zarr"
    _write_zarr_v2(store, arr, chunks=(1, 1, 64), fill_value=np.float32(np.nan))

    idx = np.array([64, 128, 130, 191], dtype=np.int64)
    mesh = _make_mesh(nside, k_ifc - 1, idx)
    with xr.open_dataset(str(store), engine="zarr", consolidated=False) as ds:
        da = ds["temp"].isel(time=0)
        assert _unwrap_direct_zarr_v2(da, "level", "cell") is not None
        with pytest.raises(ValueError, match="last level carries data at 1"):
            _compact_3d(da, mesh, "temp", k_ifc - 1, family="layers",
                        table="test", record="t=0", last="refuse", ds=ds)

        # When K-th plane is all NaN at tracked columns (even with data in untracked chunk 0),
        # direct path passes and matches reference.
        arr[0, k_ifc - 1, 130] = np.nan
        arr[0, k_ifc - 1, 5] = 99.0  # untracked chunk 0
    store2 = tmp_path / "k_plane_ok.zarr"
    _write_zarr_v2(store2, arr, chunks=(1, 1, 64), fill_value=np.float32(np.nan))
    with xr.open_dataset(str(store2), engine="zarr", consolidated=False) as ds:
        da = ds["temp"].isel(time=0)
        got = _compact_3d(da, mesh, "temp", k_ifc - 1, family="layers",
                          table="test", record="t=0", last="refuse", ds=ds)
        np.testing.assert_array_equal(got, np.ones((k_ifc - 1, idx.size), dtype=np.float64))


def test_compact_to_nodes_chunk_sliced_matches_reference(tmp_path):
    nside = 4
    npix = 12 * nside * nside
    eta = np.linspace(-1.5, 1.5, npix, dtype=np.float32)
    ds_out = xr.Dataset(
        {"avg_zos": (("time", "cell"), eta[None, :])},
        coords={"time": [0.0], "cell": np.arange(npix)},
    )
    store = tmp_path / "eta.zarr"
    ds_out.chunk({"time": 1, "cell": 64}).to_zarr(str(store), zarr_format=2)
    idx = np.array([130, 64, 191, 128], dtype=np.int64)
    mesh = _make_mesh(nside, 2, idx, order="ring")
    with xr.open_dataset(str(store), engine="zarr", consolidated=False) as ds:
        got = _compact_to_nodes(ds["avg_zos"].isel(time=0), mesh, "avg_zos", ModeConfig())
        want = eta[idx].astype(np.float64)
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_null_fill_value_unwritten_chunk_matches_xarray(tmp_path, dtype):
    """Zarr v2 arrays with ``fill_value=None`` return 0.0 on unwritten chunks via xarray."""
    nside = 4
    npix = 12 * nside * nside
    k_ifc = 4
    store = tmp_path / f"null_fill_{dtype}.zarr"
    g = zarr.open_group(str(store), mode="w", zarr_format=2)
    g.create_array("time", data=np.array([0.0], dtype="float64")).attrs["_ARRAY_DIMENSIONS"] = ["time"]
    g.create_array("level", data=np.arange(k_ifc - 1, dtype="int32")).attrs["_ARRAY_DIMENSIONS"] = ["level"]
    g.create_array("cell", data=np.arange(npix, dtype="int64")).attrs["_ARRAY_DIMENSIONS"] = ["cell"]
    va = g.create_array(
        "temp", shape=(1, k_ifc - 1, npix), chunks=(1, 1, 64),
        dtype=dtype, fill_value=None,
    )
    va.attrs["_ARRAY_DIMENSIONS"] = ["time", "level", "cell"]
    # Write level 0 only; leave levels 1 and 2 completely unwritten (missing chunks)
    va[0, 0, :] = np.full(npix, 275.0, dtype=dtype)

    idx = np.array([64, 65, 130, 191], dtype=np.int64)
    mesh = _make_mesh(nside, k_ifc - 1, idx)
    with xr.open_dataset(str(store), engine="zarr", consolidated=False) as ds:
        da = ds["temp"].isel(time=0)
        got = _compact_3d(da, mesh, "temp", k_ifc - 1, family="layers",
                          table="test", record="t=0", last="refuse", ds=ds)
        want = np.asarray(da.values[:, idx], dtype=np.float64)
        assert np.all(want[1:, :] == 0.0)
        np.testing.assert_array_equal(got, want)
        assert _unwrap_direct_zarr_v2(da, "level", "cell") is None
