"""Statistics inputs through the node-shared snapshot cache (``numerics.shared_fields_dir``).

The labels, fields and references of a statistics section are decoded by one
process of a node and published to the cache; every other process maps the
published files read-only.  The arrays are the decoded ones, byte for byte;
two processes decode an input once; a half-written or broken snapshot is
never mapped; an input rewritten in place gets a new key; a refusal of the
input is raised as without the cache; the record snapshots' collection
leaves the inputs alone.

Synthetic files in ``tmp_path`` only.
"""
from __future__ import annotations

import hashlib
import json
import mmap
import multiprocessing
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from kelp.core.shared_fields import SharedFieldCache
from kelp.statistics.collection import resolve_inputs
from kelp.statistics.config import parse_statistics
from kelp.statistics.grids import build_grid
from kelp.statistics.config import GridSpec

REGIONAL = ((-60.0, -40.0, 0.5), (-70.0, -50.0, 0.5))


def _section(base: Path, *, bad_label: bool = False) -> dict:
    """A section with labels from a file (3 layers) and from boxes, a lon-lat
    field of 2 entries, a HEALPix field and a reference."""
    g = build_grid(GridSpec("ll", "lonlat", lon=REGIONAL[0], lat=REGIONAL[1]))
    lon_c, lat_c = g.lon_centres(), g.lat_centres()
    LON, LAT = np.meshgrid(lon_c, lat_c)
    coords = {"lon": ("lon", lon_c), "lat": ("lat", lat_c)}
    lab = np.stack([np.where(LAT > -60.0 + k, k + (LON > -50.0), -1) for k in range(3)])
    lab = lab.astype(np.int32)
    if bad_label:
        lab[1, 3, 4] = -5
    xr.Dataset({"seg": (("layer", "lat", "lon"), lab)}, coords=coords).to_netcdf(
        base / "seg.nc")
    plane = (2.0 * LON + 3.0 * LAT).astype(np.float32)
    xr.Dataset({"zos": (("field", "lat", "lon"), np.stack([plane, -plane]))},
               coords=coords).to_netcdf(base / "ssh.nc")
    npix = 48
    xr.Dataset({"hf": (("cell",), np.linspace(-1.0, 1.0, npix))}).to_netcdf(base / "hf.nc")
    xr.Dataset({"uo": (("cell",), np.full(npix, 0.1)),
                "vo": (("cell",), np.linspace(-0.3, 0.3, npix))}).to_netcdf(base / "ref.nc")
    return {"grids": {"ll": {"lonlat": {"lon": list(REGIONAL[0]), "lat": list(REGIONAL[1])}},
                      "hp": {"healpix": 2}},
            "labels": {"seg": {"grid": "ll", "file": str(base / "seg.nc"), "var": "seg"},
                       "halves": {"grid": "hp", "boxes": {"west": [-180, 0, -90, 90],
                                                          "east": [0, 180, -90, 90]}}},
            "fields": {"ssh": {"grid": "ll", "file": str(base / "ssh.nc"), "var": "zos"},
                       "hf": {"grid": "hp", "file": str(base / "hf.nc"), "var": "hf"}},
            "references": {"eul": {"grid": "hp", "file": str(base / "ref.nc"),
                                   "u": "uo", "v": "vo"}},
            "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "ll"}]}


def _arrays(inp) -> dict:
    """Every decoded array of the inputs, by name."""
    out = {}
    for n, lab in inp.labels.items():
        out[f"labels.{n}.ext"] = lab._ext_pm
        out[f"labels.{n}.data"] = lab.data
    for n, f in inp.fields.items():
        out[f"fields.{n}.data"] = f.data
        if f._pm is not None:
            out[f"fields.{n}.pm"] = f._pm
    for n, r in inp.references.items():
        out[f"references.{n}.iu"] = r.iu
        out[f"references.{n}.iv"] = r.iv
    return out


def _digests(inp) -> dict:
    return {k: (str(a.dtype), a.shape, hashlib.sha256(np.ascontiguousarray(a).tobytes())
                .hexdigest()) for k, a in _arrays(inp).items()}


def _assert_same(a, b) -> None:
    """The same decoded inputs, byte for byte, with the same descriptions."""
    assert _digests(a) == _digests(b)
    assert a.provenance == b.provenance and a.nbytes == b.nbytes
    for n in a.labels:
        x, y = a.labels[n], b.labels[n]
        assert (x.name, x.grid, x.n_layers, x.n_labels, x.names, x.nbytes) == \
            (y.name, y.grid, y.n_layers, y.n_labels, y.names, y.nbytes)
    for n in a.fields:
        x, y = a.fields[n], b.fields[n]
        assert (x.name, x.grid, x.kind, x.n_entries, x.nbytes) == \
            (y.name, y.grid, y.kind, y.n_entries, y.nbytes)
    for n in a.references:
        x, y = a.references[n], b.references[n]
        assert (x.name, x.grid, x.depth_bins, x.n_layers) == \
            (y.name, y.grid, y.depth_bins, y.n_layers)


def _mapped(a) -> bool:
    while a is not None:
        if isinstance(a, (np.memmap, mmap.mmap)):
            return True
        a = getattr(a, "base", None)
    return False


def _published(cache) -> list:
    return sorted(p.name for p in cache.root.iterdir()
                  if p.is_dir() and not p.name.startswith("."))


def test_shared_inputs_equal_the_private_copy_and_are_mapped(tmp_path):
    # RED on the mutant "_SharedInputs.get builds locally" (nothing mapped)
    cfg = parse_statistics(_section(tmp_path), tmp_path)
    private = resolve_inputs(cfg)
    cache = SharedFieldCache(tmp_path / "shm", "tag-a")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first = resolve_inputs(cfg, shared=cache)       # decodes and publishes
        second = resolve_inputs(cfg, shared=cache)      # maps what is there
    for got in (first, second):
        _assert_same(got, private)
        for k, a in _arrays(got).items():
            assert _mapped(a), k
            assert not a.flags.writeable, k
    # five inputs, five keys, none of them a record key
    keys = _published(cache)
    assert len(keys) == 5 and all(k.startswith("s") for k in keys)
    # the kernels read the mapped arrays: the same values at positions
    lon = np.linspace(-59.0, -41.0, 37)
    lat = np.linspace(-69.0, -51.0, 37)
    f0, f1 = private.fields["ssh"], second.fields["ssh"]
    assert f1.at(1, lon, lat).tobytes() == f0.at(1, lon, lat).tobytes()
    cells = np.arange(-1, 1600, 7, dtype=np.int64)
    assert second.labels["seg"].at(cells).tobytes() == private.labels["seg"].at(cells).tobytes()
    cache.close()


def _child(root: str, base: str, log: str, delay: float) -> dict:
    """One process of a node: decode the section's inputs through the cache;
    every decoding it runs is noted in ``log``."""
    from kelp.statistics import collection as CC

    def noted(fn):
        def wrapper(spec, *a, **kw):
            with open(log, "a") as fh:
                fh.write(f"{os.getpid()} {spec.name}\n")
            time.sleep(delay)
            return fn(spec, *a, **kw)
        return wrapper

    for name in ("load_labels", "load_field", "load_reference"):
        setattr(CC, name, noted(getattr(CC, name)))
    input_sha256 = CC.input_sha256

    def hash_input(path):
        with open(log, "a") as fh:
            fh.write(f"{os.getpid()} hash:{Path(path).name}\n")
        return input_sha256(path)

    CC.input_sha256 = hash_input
    cfg = parse_statistics(json.loads(Path(base, "section.json").read_text()), Path(base))
    cache = SharedFieldCache(root, "tag-two")
    # both processes start decoding together
    Path(base, f"ready.{os.getpid()}").touch()
    t_end = time.monotonic() + 60.0
    while len(list(Path(base).glob("ready.*"))) < 2 and time.monotonic() < t_end:
        time.sleep(0.01)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="shared_fields.*", category=RuntimeWarning)
        inp = CC.resolve_inputs(cfg, shared=cache)
    mapped = all(_mapped(a) for a in _arrays(inp).values())
    cache.close()
    return {"digests": _digests(inp), "mapped": mapped}


def test_two_processes_decode_each_input_once(tmp_path):
    # RED on the mutant "get_or_publish without the second attach under the
    # lock" (both processes decode every input)
    section = _section(tmp_path)
    (tmp_path / "section.json").write_text(json.dumps(section))
    private = _digests(resolve_inputs(parse_statistics(section, tmp_path)))
    log = tmp_path / "decoded.txt"
    ctx = multiprocessing.get_context("spawn")
    args = (str(tmp_path / "shm"), str(tmp_path), str(log), 0.3)
    with ctx.Pool(2) as pool:
        res = pool.starmap(_child, [args, args])
    for r in res:
        assert r["mapped"]
        assert r["digests"] == private
    lines = log.read_text().split()
    names = lines[1::2]
    assert sorted(names) == sorted([
        "seg", "halves", "ssh", "hf", "eul",
        "hash:seg.nc", "hash:ssh.nc", "hash:hf.nc", "hash:ref.nc",
    ])


def test_a_crashed_writer_and_a_broken_snapshot_are_never_mapped(tmp_path):
    # RED on the mutant "get_or_publish without dropping a broken key" (the
    # publish fails, the run decodes locally with a warning)
    cfg = parse_statistics(_section(tmp_path), tmp_path)
    private = resolve_inputs(cfg)
    cache = SharedFieldCache(tmp_path / "shm", "tag-b")
    resolve_inputs(cfg, shared=cache)
    keys = _published(cache)
    for k in keys:                       # wipe, then leave crash debris
        cache._destroy(cache.root / k)
    key = keys[0]
    half = cache.root / f"{key}.tmp.99999999"
    half.mkdir()
    (half / "ext.npy").write_bytes(b"\x93NUMPY truncated")
    broken = cache.root / key            # a key dir without its manifest
    broken.mkdir()
    (broken / "ext.npy").write_bytes(b"\x93NUMPY")
    assert cache.attach(key) is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = resolve_inputs(cfg, shared=cache)
    _assert_same(got, private)
    assert not half.exists()
    assert sorted(_published(cache)) == sorted(keys)
    assert all(_mapped(a) for a in _arrays(got).values())
    cache.close()


def test_an_input_rewritten_in_place_gets_a_new_snapshot(tmp_path):
    # RED on the mutant "the key leaves out the files' stat identity" (the
    # stale arrays of the old file are mapped)
    section = _section(tmp_path)
    cfg = parse_statistics(section, tmp_path)
    cache = SharedFieldCache(tmp_path / "shm", "tag-c")
    old = resolve_inputs(cfg, shared=cache)
    n_old = len(_published(cache))
    with xr.open_dataset(tmp_path / "ssh.nc") as ds:
        new = ds.load()
    new["zos"] = new["zos"] * 2.0 + 1.0
    os.remove(tmp_path / "ssh.nc")
    new.to_netcdf(tmp_path / "ssh.nc")
    st = os.stat(tmp_path / "ssh.nc")
    os.utime(tmp_path / "ssh.nc", ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
    got = resolve_inputs(cfg, shared=cache)
    want = resolve_inputs(cfg)
    _assert_same(got, want)
    assert got.fields["ssh"].data.tobytes() != old.fields["ssh"].data.tobytes()
    assert len(_published(cache)) == n_old + 1
    cache.close()


def test_a_refused_input_raises_as_without_the_cache(tmp_path):
    # RED on the mutant "every error of a decoding is taken for a shared-layer
    # error" (a fallback warning, then the refusal from the local decoding)
    cfg = parse_statistics(_section(tmp_path, bad_label=True), tmp_path)
    with pytest.raises(ValueError) as plain:
        resolve_inputs(cfg)
    cache = SharedFieldCache(tmp_path / "shm", "tag-d")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError) as shared:
            resolve_inputs(cfg, shared=cache)
    assert str(shared.value) == str(plain.value) and "-5" in str(plain.value)
    assert not [p for p in cache.root.iterdir() if ".tmp." in p.name]
    cache.close()


def test_a_broken_shared_layer_falls_back_with_one_warning(tmp_path):
    cfg = parse_statistics(_section(tmp_path), tmp_path)
    private = resolve_inputs(cfg)

    class _Broken:
        calls = 0

        def get_or_publish(self, key, builder):
            _Broken.calls += 1
            raise OSError("no space left on device")

    with pytest.warns(RuntimeWarning, match="decoded in this process") as rec:
        got = resolve_inputs(cfg, shared=_Broken())
    assert len([w for w in rec if "shared_fields" in str(w.message)]) == 1
    assert _Broken.calls == 1                      # the rest decode locally
    _assert_same(got, private)


def test_record_collection_leaves_the_inputs(tmp_path):
    # RED on the mutant "gc ignores the prefix" (the inputs are collected
    # with the records outside the window)
    cache = SharedFieldCache(tmp_path / "shm", "tag-e")
    one = ({"a": np.arange(3.0)}, {})
    for key in ("s0123", "t00000001", "t00000009"):
        cache.get_or_publish(key, lambda: one)
    cache.gc(keep={"t00000009"}, prefix="t")
    assert _published(cache) == ["s0123", "t00000009"]
    cache.gc(keep=set())                           # no prefix: every key
    assert _published(cache) == []
    cache.close()


def test_a_configured_run_maps_the_inputs_and_writes_the_same_store(tmp_path, monkeypatch):
    """A tracked run with statistics fields: the same trajectory file and
    statistics store with the shared cache as without; the inputs were
    published once and stay through the record snapshots' collection."""
    import dataclasses
    from tests._resume_helpers import read_store
    from tests._bitwise import assert_bitwise
    from tests.test_statistics_format2_chain import (_load, _make_case, _run_cfg,
                                                      assert_content_equal)
    monkeypatch.setenv("KELP_SHARED_FIELDS_GENERATION", "stats-inputs-1")
    cfg = _load(_make_case(tmp_path / "base", diffusion=False, beaching="none"))
    assert cfg.statistics.fields or cfg.statistics.labels
    stores, trajs = [], []
    shm = tmp_path / "shm"
    for name, shared in (("plain", None), ("shared", str(shm))):
        out = tmp_path / f"{name}.nc"
        numerics = dataclasses.replace(cfg.numerics, shared_fields_dir=shared)
        c = dataclasses.replace(cfg, numerics=numerics,
                                data=dataclasses.replace(cfg.data, output_path=str(out)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stores.append(_run_cfg(c))
        trajs.append(out)
    assert_content_equal(stores[1], stores[0], label="shared_fields_dir")
    _ga, va = read_store(trajs[1])
    _gb, vb = read_store(trajs[0])
    assert sorted(va) == sorted(vb)
    for k in vb:
        assert_bitwise(va[k][1], vb[k][1], k)
    spaces = [d for d in shm.iterdir() if d.is_dir() and not d.name.startswith(".")]
    assert len(spaces) == 1
    inputs = [d.name for d in spaces[0].iterdir() if d.name.startswith("s")]
    n_inputs = (len(cfg.statistics.fields) + len(cfg.statistics.labels)
                + len(cfg.statistics.references))
    assert len(inputs) == n_inputs


def test_configured_followers_map_resident_scalars_without_rereading(tmp_path, monkeypatch):
    import dataclasses
    from kelp.readers.fesom2 import Fesom2Reader
    from kelp.tracking import run_tracking
    from tests._stats_synth import case_2d_config

    cfg = case_2d_config(tmp_path, n_steps=3, scalars=True, shared_fields_dir=str(tmp_path / "cache"),
                         shared_fields_generation="scalars", statistics={
        "variables": ["thetao", "so"],
        "grids": {"g": {"lonlat": {"lon": [3, 7, .5], "lat": [3, 7, .5]}}},
        "items": [{"name": "m", "type": "sums", "by": ["cell"], "grid": "g",
                   "quantities": ["thetao", "so"]}],
        "quantities": {"thetao": {"quantum": .001, "max": 100},
                       "so": {"quantum": .001, "max": 100}},
    })
    original = Fesom2Reader.read_scalar_fields
    calls = []

    def read(ds, index, mesh, names, mode, **kwargs):
        calls.append((index, tuple(names)))
        return original(ds, index, mesh, names, mode, **kwargs)

    monkeypatch.setattr(Fesom2Reader, "read_scalar_fields", staticmethod(read))
    run_tracking(cfg)
    assert calls[:2] == [(0, ("thetao",)), (0, ("so",))]
    assert calls[2:] == [(i, ("thetao", "so")) for i in range(4)]
    calls.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run_tracking(dataclasses.replace(
            cfg, data=dataclasses.replace(cfg.data, output_path=str(tmp_path / "follower.nc"))))
    assert calls == []
