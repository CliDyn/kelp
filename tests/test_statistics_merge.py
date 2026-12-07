"""Merges of statistics stores: ``kelp.statistics.merge.concat_statistics`` and
``utils/concat_statistics.py``.

``--kind shards`` adds up the stores of the particle shards of one run,
``legs`` the consecutive legs of one particle set (a resume after a kill
included: the killed store is read through the generation its successor
resumed from), ``jobs`` independent runs of one experiment on a common step
grid.  Every merge is exact and checks its inputs before it writes anything:
the merged store equals the store of the one run it stands for, bit for bit,
dense arrays aligned on their coordinate values, event rows in canonical
order, end-of-store tables and the covered steps per window.  The kinds
compose in the order ``legs`` → ``shards`` → ``jobs``.  The ``snapshots``
items (positions at given ages) keep no per-particle state and go through
every kind as they are, also with an age reached at the first or the last
step of a leg and with the forcing ending before an age is reached.
"""
from __future__ import annotations

import dataclasses
import json
import os
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from tests import _stats_chain as chain
from tests import _stats_synth as synth
from tests._bitwise import assert_bitwise

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "utils") not in sys.path:
    sys.path.insert(0, str(REPO / "utils"))

GRID = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}
#: A cap crossed twice by the particle released at (3.5 E, 5 N), which moves
#: east at about 0.0097 degrees per hour: in its steps 3 and 6 after release.
CAP = [[3.53, 4.9], [3.53, 5.1], [3.56, 5.1], [3.56, 4.9]]
#: Counts by cell, six-hour window and release cohort; failures; crossings
#: with the per-particle summary and the row log.
SECTION = {
    "grids": GRID,
    "windows": {"w": {"every_days": 0.25, "origin": "2001-01-31T00:00"}},
    "cohorts": {"by": ["release_time"]},
    "items": [
        {"name": "n", "type": "counts", "by": ["cell", "window", "cohort"], "grid": "g",
         "window": "w"},
        {"name": "f", "type": "failures", "by": ["cell"], "grid": "g"},
        {"name": "x", "type": "crossings", "by": ["line", "window"], "window": "w",
         "per_particle": True, "log": True, "lines": {"inline": [{"name": "cap", "coords": CAP}]}},
    ],
}
#: The calendar of the stores written by hand (no tracker).
EPOCH = ("seconds since 2001-01-01 00:00:00", "proleptic_gregorian")
#: A counts item on the 2-D grid, with a merged scope large enough for every hand-made merge.
HAND = {"grids": GRID, "headroom": {"particles": 100, "steps": 100},
        "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _merge(inputs, out, kind, **kw):
    from kelp.statistics.merge import concat_statistics
    return concat_statistics([str(p) for p in inputs], str(out), kind=kind, **kw)


def _gen(path, n=None):
    from kelp.statistics.store import read_generation
    return read_generation(str(path), n)


def _root(path):
    import zarr
    return dict(zarr.open_group(str(path), mode="r").attrs)


def _covered(path):
    from kelp.statistics.store import complete_generations, read_record
    return read_record(str(path), complete_generations(str(path))[-1])["covered_steps"]


def _rows(path, item, chunk_rows=None):
    """The event rows of ``item`` in canonical order (``{}`` without rows)."""
    from kelp.statistics.store import iter_canonical_rows
    kw = {} if chunk_rows is None else {"chunk_rows": chunk_rows}
    blocks = list(iter_canonical_rows(str(path), item, **kw))
    if not blocks:
        return {}
    return {c: np.concatenate([b[c] for b in blocks]) for c in blocks[0]}


def _index_keys(coords, dim, n):
    """One key per index of ``dim``: the values of the dim's coordinates there
    (cohort: the cohort table row, window: its key ...), else the index."""
    cols = [a for _name, (a, dims) in sorted(coords.items()) if tuple(dims) == (dim,)]
    if not cols:
        return [(i,) for i in range(n)]
    return [tuple(c[i].item() for c in cols) for i in range(n)]


def _steps_in_window(gen, item):
    """``{window key: covered step ends}`` of an item from the record's coverage."""
    from kelp.statistics.clock import Coverage, StatsClock, Windows, steps_in_window
    wd = gen["item_attrs"][item]["window_definition"]
    c = gen["coords"][item]
    w = Windows(wd["name"], wd["kind"], c["window"][0], c["window_start"][0],
                c["window_end"][0], wd["origin"], wd["every_days"])
    cov = gen["record"]["coverage"][item]
    covs = [Coverage(**x) for x in (cov if isinstance(cov, list) else [cov])]
    n = steps_in_window(covs, StatsClock.from_attrs(gen["root_attrs"]), w)
    return dict(zip(w.keys.tolist(), n.tolist()))


def _cohort_keys(tables):
    """The cohort of every particle as its cohort-table row (None: no cohort)."""
    s = tables["_set"]
    if "cohort" not in s:
        return None
    cols = [s[c][0] for c in sorted(s) if tuple(s[c][1]) == ("cohort",)]
    rows = [tuple(x.item() for x in r) for r in zip(*cols)]
    return [None if int(c) < 0 else rows[int(c)] for c in s["cohort"][0]]


def assert_stores_equal(a, b, *, particle_map=None):
    """The latest generations of two stores hold the same statistics.

    Dense arrays after aligning every dim on its coordinate values (the
    coordinate sets must be equal), the item attributes, the covered steps
    per window (from the coverage), the canonical event rows, and the
    tables in their stored order (``_set/cohort`` by cohort key).  Never the
    store uuids, the paths or the merge attributes.  ``particle_map(job,
    particle)`` maps the particle keys of the jobs-merged store ``a`` to the
    particle indices of ``b``; the rows are then sorted again and the
    per-row ``job`` and ``last_covered_step`` columns of ``a`` are left out.
    """
    ga, gb = _gen(a), _gen(b)
    assert ga["record"]["covered_steps"] == gb["record"]["covered_steps"]
    assert sorted(ga["dense"]) == sorted(gb["dense"])
    for item in gb["dense"]:
        ca, cb = ga["coords"][item], gb["coords"][item]
        assert ga["item_attrs"][item] == gb["item_attrs"][item], item
        assert sorted(ga["dense"][item]) == sorted(gb["dense"][item]), item
        for name, (arr_b, dims) in gb["dense"][item].items():
            arr_a, dims_a = ga["dense"][item][name]
            assert tuple(dims_a) == tuple(dims), (item, name)
            perm = []
            for ax, dim in enumerate(dims):
                ka = _index_keys(ca, dim, arr_a.shape[ax])
                kb = _index_keys(cb, dim, arr_b.shape[ax])
                assert sorted(ka) == sorted(kb), f"{item}.{name}: the {dim} coordinates differ"
                at = {k: i for i, k in enumerate(kb)}
                perm.append(np.array([at[k] for k in ka], dtype=np.int64))
            assert_bitwise(arr_a, arr_b[np.ix_(*perm)] if perm else arr_b, f"{item}.{name}")
        for name, (cv, dims) in cb.items():             # coordinates of no dense dim
            if not any(dims[0] in d for _a, d in gb["dense"][item].values()):
                assert_bitwise(ca[name][0], cv, f"{item}.{name}")
        if "window_definition" in gb["item_attrs"][item]:
            assert _steps_in_window(ga, item) == _steps_in_window(gb, item), item
    assert sorted(ga["record"]["rows"]) == sorted(gb["record"]["rows"])
    for item in gb["record"]["rows"]:
        ra, rb = _rows(a, item), _rows(b, item)
        if particle_map is not None and ra:
            job = ra.pop("job")
            ra["particle"] = particle_map(job, ra["particle"]).astype(np.int64)
            sub = gb["record"]["streams"][item]["subkey"]
            order = np.lexsort((ra["ordinal"], ra["g"], ra[sub], ra["particle"]))
            ra = {c: v[order] for c, v in ra.items()}
        assert sorted(ra) == sorted(rb), item
        for c in rb:
            assert_bitwise(ra[c], rb[c], f"rows {item}.{c}")
    ta, tb = ga["tables"], gb["tables"]
    assert sorted(ta) == sorted(tb)
    job = ta["_set"]["job"][0] if particle_map is not None else None
    assert _cohort_keys(ta) == _cohort_keys(tb)
    for item in tb:
        A = dict(ta[item])
        if particle_map is not None:
            A.pop("job")
            A.pop("last_covered_step")
            if item == "_set":
                A["particle"] = (particle_map(job, A["particle"][0]).astype(np.int64),
                                 A["particle"][1])
        assert sorted(A) == sorted(tb[item]), item
        for name, (vb, dims) in tb[item].items():
            if item == "_set" and name == "cohort":
                continue                                # compared by key above
            assert tuple(A[name][1]) == tuple(dims), (item, name)
            assert_bitwise(A[name][0], vb, f"tables {item}.{name}")


def _split(seeds, k, outdir):
    from split_seeds import split_seeds
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return split_seeds(seeds, k, outdir=outdir)


def _store_of(cfg):
    p = Path(cfg.data.output_path)
    return p.with_name(f"{p.stem}_stats.zarr")


def _run(cfg):
    """``run_tracking(cfg)``; the path of its statistics store."""
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(cfg)
    return _store_of(cfg)


def _variant(cfg, out, *, job=None, inicloud=None, **time):
    """``cfg`` with another trajectory path (and so another store), seed file,
    job key or time fields."""
    data = dataclasses.replace(cfg.data, output_path=str(out),
                               **({} if inicloud is None else {"inicloud": str(inicloud)}))
    kw = {"data": data}
    if time:
        kw["time"] = dataclasses.replace(cfg.time, **time)
    if job is not None:
        kw["statistics"] = dataclasses.replace(cfg.statistics, job=int(job))
    return dataclasses.replace(cfg, **kw)


def _load(yaml_path):
    from kelp.core.config import load_config
    return load_config(str(yaml_path))


def _yaml_variant(base, name, *, statistics=None, **sections):
    """A copy of the YAML configuration ``base`` with fields of its sections
    replaced (``data={"inicloud": ...}``), beside it."""
    import yaml
    doc = yaml.safe_load(Path(base).read_text())
    for sec, kv in sections.items():
        doc.setdefault(sec, {}).update(kv)
    if statistics is not None:
        doc["statistics"] = statistics
    p = Path(base).with_name(name)
    p.write_text(yaml.safe_dump(doc, sort_keys=False))
    return p


def _uncut(yaml_path):
    """The store of ``run_tracking`` on a YAML configuration."""
    return _run(_load(yaml_path))


def _hand_case(epoch):
    import xarray as xr
    attrs = {} if epoch is None else {"units": epoch[0], "calendar": epoch[1]}
    ds = xr.Dataset(coords={"time": ("time", np.arange(2, dtype=np.float64), attrs)})
    return dataclasses.replace(synth.case_2d(n_time=2), ds=ds)


def _hand_store(tmp, name, section, *, t_g0=0.0, dt=3600.0, n_steps=4, n_particles=3,
                particle_offset=0, realization=0, num_runs=1, epoch=EPOCH, numerics=None,
                start=None, moves=None, particle_weights=None):
    """A store written by a statistics set driven by hand (no tracker).

    ``begin`` with the given clock, one ``update`` per step and the final
    ``commit``.  The particles stand at ``start`` (``(lon, lat)`` arrays;
    default 5 E, 5 N) except in the steps of ``moves`` (``{g: (lon0, lat0,
    lon1, lat1)}``: the positions before and after step ``g``; they stay at
    the end position).  ``particle_weights`` goes to ``build_statistics_set``.
    """
    from kelp.core.config import NumericsConfig
    from kelp.core.particles import make_state
    case = _hand_case(epoch)
    num = numerics if numerics is not None else NumericsConfig(dt=dt, integrator="euler")
    path = Path(tmp) / name
    stats = synth.stats_for(section, case, tmp, n_particles=n_particles, planned_steps=n_steps,
                            numerics=num, output_path=str(path),
                            particle_offset=particle_offset, realization_id=realization,
                            num_runs=num_runs, particle_weights=particle_weights)
    if start is None:
        lon, lat = np.full(n_particles, 5.0), np.full(n_particles, 5.0)
    else:
        lon, lat = (np.asarray(v, dtype=np.float64) for v in start)
    stats.begin(mesh=case.mesh, state=make_state(lon, lat), mode=case.mode, numerics=num,
                t_g0=float(t_g0), on_axis=epoch is not None, epoch=epoch, dt=float(dt),
                direction=1, start_step_i=0, n_steps=n_steps, particle_offset=particle_offset,
                realization_id=realization)
    for g in range(n_steps):
        if moves and g in moves:
            lon0, lat0, lon, lat = (np.asarray(v, dtype=np.float64) for v in moves[g])
        else:
            lon0, lat0 = lon, lat
        stats.update(make_state(lon0, lat0), make_state(lon, lat), g)
    stats.commit(n_steps - 1)
    return path


# ---------------------------------------------------------------------------
# Shared runs
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def shards2d(tmp_path_factory):
    """The 2-D case with twelve seeds: the whole run and its three shards."""
    tmp = tmp_path_factory.mktemp("shards2d")
    cfg = synth.case_2d_config(tmp, n_particles=12, n_steps=8, statistics=SECTION)
    seeds = Path(cfg.data.inicloud)
    files = _split(seeds, 3, tmp / "sh")
    whole = _run(_variant(cfg, tmp / "whole.nc"))
    shards = [_run(_variant(cfg, tmp / f"s{i}.nc", inicloud=f)) for i, f in enumerate(files)]
    return {"whole": whole, "shards": shards, "manifest": tmp / "sh" / "shards_meta.npz"}


@pytest.fixture(scope="module")
def ref16(tmp_path_factory):
    """The uncut 16-step run of :data:`SECTION` (the leg driver's configuration)."""
    tmp = tmp_path_factory.mktemp("ref16")
    return _uncut(synth.case_2d_yaml(tmp, n_steps=16, statistics=SECTION))


# ---------------------------------------------------------------------------
# shards
# ---------------------------------------------------------------------------

def _hpx_run(store, seeds, out, tmp):
    from kelp.core.config import (AppConfig, BeachingConfig, DataConfig, DiffusionConfig,
                                  MeshConfig, ModeConfig, NumericsConfig, TimeConfig)
    from kelp.statistics.config import parse_statistics
    section = {
        "grids": {"h": {"healpix": 4}},
        "windows": {"d": {"every": "1D"}},
        "items": [
            {"name": "n", "type": "counts", "by": ["cell", "window"], "grid": "h", "window": "d"},
            {"name": "f", "type": "failures", "by": ["cell"], "grid": "h"},
            {"name": "x", "type": "crossings", "by": ["line", "direction"], "per_particle": True,
             "log": True, "lines": {"inline": [{"name": "m0", "coords": [[0.0, -40.0],
                                                                       [0.0, 40.0]]}]}},
        ],
    }
    cfg = AppConfig(
        mode=ModeConfig(Fdrift2D=True, Fdrift3D=False),
        numerics=NumericsConfig(
            uv_interp="barycentric", integrator="rk2", temporal_interp=True,
            diffusion=DiffusionConfig(enabled=True, scheme="uniform", kh_zonal=50.0,
                                      kh_meridional=20.0, seed=3),
            beaching=BeachingConfig(enabled=True, criteria=["stochastic"], depth_min=0.3,
                                    t_beach=1.5 * 86400.0, seed=11)),
        mesh=MeshConfig(type="healpix", meshpath=str(store)),
        data=DataConfig(ncinput=str(store), inicloud=str(seeds), output_path=str(out),
                        time_averaging="instant"),
        time=TimeConfig(start_time_idx=0, n_steps=2),
        statistics=parse_statistics(section, Path(tmp)))
    return _run(cfg)


def test_two_and_three_shards_equal_the_unsharded_run(tmp_path):
    pytest.importorskip("healpy")
    from tests.test_healpix_reader import _make_uv_store
    store = _make_uv_store(tmp_path / "3D_t_ocean.nc", u_value=0.3)
    rng = np.random.default_rng(5)
    seeds = tmp_path / "seeds.dat"
    np.savetxt(seeds, np.column_stack([rng.uniform(-0.45, -0.05, 30),
                                       rng.uniform(-35.0, 35.0, 30)]), fmt="%.6f")
    whole = _hpx_run(store, seeds, tmp_path / "whole.zarr", tmp_path)
    g = _gen(whole)
    for item in ("n", "f", "x"):                 # counts, beaching transitions, crossings
        assert g["dense"][item]["count"][0].sum() > 0, item
    assert _rows(whole, "x")["g"].size > 0
    for k, order in ((2, [1, 0]), (3, [2, 0, 1])):
        files = _split(seeds, k, tmp_path / f"sh{k}")
        stores = [_hpx_run(store, f, tmp_path / f"s{k}_{i}.zarr", tmp_path)
                  for i, f in enumerate(files)]
        merged = _merge([stores[i] for i in order], tmp_path / f"m{k}.zarr", "shards")
        assert_stores_equal(merged, whole)
        root = _root(merged)
        assert root["merged_kind"] == "shards" and root["n_particles_total"] == 30
        assert root["particle_ranges"] == [[10 * i * 3 // k, 10 * (i + 1) * 3 // k]
                                           for i in range(k)]
        assert sorted(root["merged_from"]) == sorted(_root(s)["store_uuid"] for s in stores)


def test_missing_shard_refused(shards2d, tmp_path):
    s, out = shards2d["shards"], tmp_path / "m.zarr"
    with pytest.raises(ValueError, match=r"\[4, 8\)"):
        _merge([s[0], s[2]], out, "shards")
    with pytest.raises(ValueError, match=r"\[8, 12\)"):
        _merge([s[0], s[1]], out, "shards", expected_particles=12)
    assert not out.exists()
    assert_stores_equal(_merge([s[1], s[2], s[0]], out, "shards", expected_particles=12,
                               manifest=shards2d["manifest"]), shards2d["whole"])


def test_input_of_a_newer_format_refused(shards2d, tmp_path):
    import shutil
    import zarr
    s, out = shards2d["shards"], tmp_path / "m.zarr"
    newer = tmp_path / "newer.zarr"
    shutil.copytree(s[0], newer)
    zarr.open_group(str(newer), mode="r+").attrs["kelp_statistics_format"] = 3
    with pytest.raises(ValueError, match=r"statistics merge \(--kind shards\): the input .*newer\.zarr: "
                                         r"kelp_statistics_format 3: the store was written by a newer KELP "
                                         r"version that reads format 3; this version reads formats 1 and 2"):
        _merge([newer, s[1], s[2]], out, "shards")
    assert not out.exists()


def test_overlapping_shards_refused(tmp_path):
    a = _hand_store(tmp_path, "a.zarr", HAND, n_particles=4, particle_offset=10)
    b = _hand_store(tmp_path, "b.zarr", HAND, n_particles=3, particle_offset=13)
    with pytest.raises(ValueError, match="overlap"):
        _merge([a, b], tmp_path / "m.zarr", "shards", expected_particles=7)
    assert not (tmp_path / "m.zarr").exists()


def test_expected_sources_disagree_refused(shards2d, tmp_path):
    s, out = shards2d["shards"], tmp_path / "m.zarr"
    with pytest.raises(ValueError, match="expected"):
        _merge(s, out, "shards", expected_particles=13)
    other = tmp_path / "shards_meta.npz"
    np.savez(other, n_total=10, first_offset=0, offsets=np.array([0, 5]),
             counts=np.array([5, 5]))
    with pytest.raises(ValueError, match="expected"):
        _merge(s, out, "shards", manifest=str(other))
    assert not out.exists()


def test_shard_without_a_cohort_aligns_by_value(tmp_path):
    # release labels (a 2-D run has no release depth): the first three seeds
    # lie in the west box, the last three in the east box
    section = {"grids": GRID,
               "labels": {"lab": {"grid": "g", "boxes": {"west": [3.0, 4.6, 3.0, 7.0],
                                                         "east": [4.6, 7.0, 3.0, 7.0]}}},
               "cohorts": {"by": ["release_label"], "release_label": {"labels": "lab"}},
               "items": [{"name": "n", "type": "counts", "by": ["cell", "cohort"],
                          "grid": "g"}]}
    seeds = tmp_path / "dseeds.dat"
    seeds.write_text("".join(f"{3.6 + 0.4 * i:.3f} {4.2 + 0.3 * i:.3f}\n" for i in range(6)))
    cfg = synth.case_2d_config(tmp_path, n_steps=4, statistics=section, inicloud=str(seeds))
    whole = _run(_variant(cfg, tmp_path / "whole.nc"))
    files = _split(seeds, 2, tmp_path / "sh")
    stores = [_run(_variant(cfg, tmp_path / f"s{i}.nc", inicloud=f))
              for i, f in enumerate(files)]
    for st, label in zip(stores, (0, 1)):               # one cohort per shard, index 0
        assert _gen(st)["tables"]["_set"]["release_label"][0].tolist() == [label]
    merged = _merge(stores, tmp_path / "m.zarr", "shards")
    gm = _gen(merged)
    assert gm["tables"]["_set"]["cohort"][0].tolist() == [0, 0, 0, 1, 1, 1]
    assert gm["tables"]["_set"]["release_label"][0].tolist() == [0, 1]
    assert gm["coords"]["n"]["release_label"][0].tolist() == [0, 1]
    assert gm["dense"]["n"]["count"][0].sum(axis=0).tolist() == [12, 12]
    assert_stores_equal(merged, whole)


def test_shards_merge_refuses_unequal_coverage(tmp_path):
    base = synth.case_2d_yaml(tmp_path, n_steps=8, statistics=SECTION)
    files = _split(Path(_load(base).data.inicloud), 2, tmp_path / "sh")
    ya = _yaml_variant(base, "a.yaml", data={"inicloud": str(files[0]),
                                            "output_path": str(tmp_path / "a.nc")})
    yb = _yaml_variant(base, "b.yaml", data={"inicloud": str(files[1]),
                                            "output_path": str(tmp_path / "b.nc")})
    outa = chain.run_legs(_load(ya), tmp_path / "wa", every=8, checkpoint_freq=2,
                          kill=(0, 3, "restart"), resume="checkpoint")
    b = chain.run_legs(_load(yb), tmp_path / "wb", every=8)["stores"]
    killed = outa["stores"][0]
    assert _covered(killed) == [0, 5] and _covered(b[0]) == [0, 7]
    with pytest.raises(ValueError, match="--kind legs"):
        _merge([killed, b[0]], tmp_path / "m.zarr", "shards")
    assert not (tmp_path / "m.zarr").exists()
    a = _merge(outa["stores"], tmp_path / "a.zarr", "legs")
    assert_stores_equal(_merge([b[0], a], tmp_path / "m.zarr", "shards"), _uncut(base))


def test_compat_mismatch_names_the_key(tmp_path):
    from kelp.core.config import DiffusionConfig, NumericsConfig

    def num(seed):
        return NumericsConfig(dt=3600.0, integrator="euler", diffusion=DiffusionConfig(
            enabled=True, scheme="uniform", kh_zonal=10.0, kh_meridional=10.0, seed=seed))
    a = _hand_store(tmp_path, "a.zarr", HAND, particle_offset=10, numerics=num(3))
    b = _hand_store(tmp_path, "b.zarr", HAND, particle_offset=13, numerics=num(4))
    with pytest.raises(ValueError, match=r"run\.numerics\.diffusion\.seed"):
        _merge([a, b], tmp_path / "m.zarr", "shards", expected_particles=6)

    def boxes(order):
        box = {"A": [3, 6, 3, 6], "B": [4, 7, 4, 7]}
        return dict(HAND, labels={"b": {"grid": "g", "boxes": {k: box[k] for k in order}}},
                    items=[{"name": "n", "type": "counts", "by": ["label"], "labels": "b"}])
    c = _hand_store(tmp_path, "c.zarr", boxes("AB"), particle_offset=10)
    d = _hand_store(tmp_path, "d.zarr", boxes("BA"), particle_offset=13)
    with pytest.raises(ValueError, match=r"statistics\.labels"):
        _merge([c, d], tmp_path / "m.zarr", "shards", expected_particles=6)
    assert not (tmp_path / "m.zarr").exists()


def test_headroom_axes_checked_separately(tmp_path):
    shards = dict(HAND, headroom={"particles": 10, "steps": 100})
    a = _hand_store(tmp_path, "a.zarr", shards, n_particles=10, n_steps=20, particle_offset=10)
    b = _hand_store(tmp_path, "b.zarr", shards, n_particles=10, n_steps=20, particle_offset=20)
    with pytest.raises(ValueError, match=r"particles.*20.*10"):
        _merge([a, b], tmp_path / "m.zarr", "shards", expected_particles=20)
    assert not (tmp_path / "m.zarr").exists()
    jobs = dict(HAND, headroom={"particles": 100, "steps": 30})
    c = _hand_store(tmp_path, "c.zarr", dict(jobs, job=0), n_particles=5, n_steps=24)
    d = _hand_store(tmp_path, "d.zarr", dict(jobs, job=1), n_particles=5, n_steps=24,
                    t_g0=24 * 3600.0)
    with pytest.raises(ValueError, match=r"steps.*48.*30"):
        _merge([c, d], tmp_path / "n.zarr", "jobs")
    assert not (tmp_path / "n.zarr").exists()


# ---------------------------------------------------------------------------
# legs
# ---------------------------------------------------------------------------

def test_two_legs_equal_the_uncut_run(tmp_path, ref16):
    y = synth.case_2d_yaml(tmp_path, n_steps=16, statistics=SECTION)
    out = chain.run_legs(_load(y), tmp_path / "w", every=4, cuts=(8,))
    assert len(out["stores"]) == 4
    merged = _merge(out["stores"], tmp_path / "m.zarr", "legs")
    assert_stores_equal(merged, ref16)
    root = _root(merged)
    assert root["legs"] == [[0, 3], [4, 7], [8, 11], [12, 15]]
    assert root["covered_span"] == [0, 15] and root["merged_kind"] == "legs"
    assert _rows(merged, "x")["g"].tolist() == [3, 6]


def test_exhausted_run_and_short_legs_have_the_same_windows(tmp_path):
    section = {"grids": GRID, "windows": {"d": {"every": "1D"}},
               "items": [{"name": "n", "type": "counts", "by": ["cell", "window"], "grid": "g",
                          "window": "d"},
                         {"name": "x", "type": "crossings", "by": ["line", "window"],
                          "window": "d", "per_particle": True, "log": True,
                          "lines": {"inline": [{"name": "cap", "coords": CAP}]}}]}
    # a 72-hour request on 12 hours of forcing
    y = synth.case_2d_yaml(tmp_path, n_steps=72, n_time=12, statistics=section)
    direct = _uncut(y)
    out = chain.run_legs(_load(y), tmp_path / "w", every=6)
    merged = _merge(out["stores"], tmp_path / "m.zarr", "legs")
    for store in (direct, merged):
        for item in ("n", "x"):
            assert _gen(store)["coords"][item]["window"][0].tolist() == [20010131], item
    assert_stores_equal(merged, direct)


def _init():
    """Five particles; three released at step 0, two later (steps 1 and 5)."""
    from kelp.core.particles import ParticleStatus, make_state
    rs = np.array([0, 2, 0, 5, 1], dtype=np.int32)
    st = make_state(np.array([4.0, 4.5, 5.0, 3.6, 4.05]), np.array([5.0, 4.4, 5.6, 3.7, 5.0]))
    status = np.where(rs > 0, int(ParticleStatus.NOT_RELEASED), int(ParticleStatus.ALIVE))
    return st.replace(release_step=rs, status=status.astype(np.int32))


def _discrete_run(case, init, numerics, *, start_time_idx, n_steps, start_step_i=0,
                  stats=None, restart_path=None, checkpoint_freq=0):
    """One discrete-mode call on cycled forcing (the cycle case of the restart tests)."""
    from kelp.tracking import run_single_realization
    n_time = int(case.ds.sizes["time"])
    kw = dict(start_time_idx=start_time_idx, n_steps=n_steps, n_time_total=n_time,
              on_exhausted="cycle", checkpoint_freq=checkpoint_freq, temporal_interp=False,
              file_times=case.file_times, file_dt=case.file_dt, start_step_i=start_step_i)
    if stats is not None:
        stats.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=numerics,
                        ds=case.ds, sim_time_start=None, start_time_idx=start_time_idx,
                        file_times=case.file_times, n_time_total=n_time,
                        on_exhausted="cycle", temporal_interp=False, dt=float(numerics.dt),
                        direction=1, start_step_i=start_step_i, n_steps=n_steps,
                        particle_offset=0, realization_id=0)
        kw.update(stats=stats, restart_path=restart_path)
    run_single_realization(case.mesh, case.ds, case.reader, init, case.mode, numerics, **kw)


def test_checkpoint_index_after_a_cycle_wrap(tmp_path, monkeypatch):
    from kelp.core.config import NumericsConfig
    from kelp.statistics import store as sstore
    from kelp.writers import load_restart
    case = synth.case_2d(n_time=6)
    # a velocity that changes from record to record: the record read matters
    u = 0.1 + 0.05 * np.arange(6)[:, None] * np.ones((1, case.ds.sizes["elem"]))
    case = dataclasses.replace(case, ds=case.ds.assign(u=(("time", "elem"), u)))
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=False)
    section = {"cohorts": {"by": ["release_time"]},
               "items": [{"name": "n", "type": "counts", "by": ["cohort"],
                          "min_follow_up_days": 0.1},
                         {"name": "x", "type": "crossings", "by": ["line"],
                          "per_particle": True, "log": True,
                          "lines": {"inline": [{"name": "cap", "coords": [
                              [4.03, 4.9], [4.03, 5.1], [4.12, 5.1], [4.12, 4.9]]}]}}]}
    uncut, restart = tmp_path / "a.zarr", tmp_path / "r.nc"
    seen = {}

    def fault(p):          # the checkpoint of step 7, after the first wrap of the records
        if p == "retire" and not seen:
            seen["copied"] = True
            shutil.copy(restart, tmp_path / "r7.nc")
            shutil.copytree(uncut, tmp_path / "a7.zarr")
    monkeypatch.setattr(sstore, "_fault", fault)
    s = synth.stats_for(section, case, tmp_path, n_particles=5, planned_steps=10,
                        numerics=numerics, output_path=str(uncut))
    _discrete_run(case, _init(), numerics, start_time_idx=0, n_steps=10, stats=s,
                  restart_path=str(restart), checkpoint_freq=4)
    monkeypatch.setattr(sstore, "_fault", lambda p: None)
    r7 = load_restart(str(tmp_path / "r7.nc"))
    assert r7["step_i"] == 7 and r7["file_idx"] == 7
    s2 = synth.stats_for(section, case, tmp_path, n_particles=5, planned_steps=10,
                         numerics=numerics, output_path=str(tmp_path / "b.zarr"),
                         start_step_i=8, restart=r7["statistics"])
    _discrete_run(case, r7["state"], numerics, start_time_idx=r7["file_idx"] + 1, n_steps=2,
                  start_step_i=8, stats=s2, restart_path=str(tmp_path / "b_r.nc"),
                  checkpoint_freq=4)
    leg1 = tmp_path / "a7.zarr"
    assert [_covered(leg1), _covered(tmp_path / "b.zarr")] == [[0, 7], [8, 9]]
    merged = _merge([tmp_path / "b.zarr", leg1], tmp_path / "m.zarr", "legs")
    assert_stores_equal(merged, uncut)
    assert _gen(merged)["dense"]["x"]["count"][0].sum() > 0


def test_driver_chain_equals_the_uncut_run(tmp_path):
    y = synth.case_2d_yaml(tmp_path, n_steps=8, statistics=SECTION)
    seg = tmp_path / "seg"
    chain.exec_driver(y, seg, tmp_path / "rst", every=4)
    stores = sorted(seg.glob("stats_*.zarr"))
    assert [p.name for p in stores] == ["stats_00000000.zarr", "stats_00000004.zarr"]
    assert_stores_equal(_merge(stores, tmp_path / "m.zarr", "legs"), _uncut(y))


@pytest.mark.parametrize("point", ["rows", "snapshot", "record", "restart", "retire"])
def test_resume_after_each_kill_point_equals_the_uncut_run(point, tmp_path, ref16):
    from kelp.statistics.store import complete_generations, read_record
    y = synth.case_2d_yaml(tmp_path, n_steps=16, statistics=SECTION)
    out = chain.run_legs(_load(y), tmp_path / "w", every=8, checkpoint_freq=2,
                         kill=(0, 3, point), resume="checkpoint")
    job = out["jobs"][1]
    assert job["restart"] is not None, "the job after the kill started afresh"
    assert Path(job["restart"]).name == "part_00000000.restart.nc"
    killed = out["stores"][0]
    S = job["first_step"]
    used = [n for n in complete_generations(str(killed))
            if read_record(str(killed), n)["covered_steps"][1] == S - 1]
    assert used
    if point in ("rows", "snapshot"):
        # killed while a generation was written, before its record: it is not
        # complete, so a reader of the killed store sees the generation the
        # resume continued from, never one with rows or arrays missing
        assert complete_generations(str(killed))[-1] == used[-1]
    before = _gen(killed, used[-1])
    assert before["dense"]["n"]["count"][0].sum() > 0          # counts before the kill
    assert sum(e[1] for e in before["record"]["rows"]["x"]) > 0  # a logged crossing too
    merged = _merge(out["stores"], tmp_path / "m.zarr", "legs")
    assert_stores_equal(merged, ref16)


def test_legs_gap_and_overlap_refused(tmp_path):
    cfg = _load(synth.case_2d_yaml(tmp_path, n_steps=16, statistics=SECTION))
    s = chain.run_legs(cfg, tmp_path / "w1", every=4)["stores"]
    t = chain.run_legs(cfg, tmp_path / "w2", every=4)["stores"]
    u = chain.run_legs(cfg, tmp_path / "w3", every=8)["stores"]
    out = tmp_path / "m.zarr"
    with pytest.raises(ValueError, match="gap"):
        _merge([s[0], s[2], s[3]], out, "legs")
    with pytest.raises(ValueError, match="twice") as exc:
        _merge([s[0], s[1], s[1], s[2], s[3]], out, "legs")
    assert "drop" in str(exc.value) and str(s[1]) in str(exc.value)
    with pytest.raises(ValueError, match="superseded") as exc:
        _merge([s[0], s[1], t[1], s[2], s[3]], out, "legs")
    assert f"drop {t[1]}" in str(exc.value)
    with pytest.raises(ValueError, match="overlap"):
        _merge([u[0], s[1], s[2], s[3]], out, "legs")
    with pytest.raises(ValueError, match="resumed from"):
        _merge([s[0], t[1], s[2], s[3]], out, "legs")
    assert not out.exists()
    assert_stores_equal(_merge([s[2], s[0], s[3], s[1]], out, "legs"),
                        _merge(t, tmp_path / "t.zarr", "legs"))


def test_merge_with_an_empty_leg(tmp_path):
    seeds = tmp_path / "late.dat"                      # every particle released at step 8
    seeds.write_text("".join(f"{lon:.4f} {lat:.4f} 0 28800\n"
                             for lon, lat in [(3.5, 5.0), (4.2, 4.0), (5.0, 6.0)]))
    y = synth.case_2d_yaml(tmp_path, n_steps=16, statistics=SECTION, inicloud=str(seeds))
    out = chain.run_legs(_load(y), tmp_path / "w", every=4)
    first = _gen(out["stores"][0])
    assert first["dense"]["n"]["count"][0].sum() == 0 and first["record"]["rows"]["x"] == []
    merged = _merge(out["stores"], tmp_path / "m.zarr", "legs")
    assert_stores_equal(merged, _uncut(y))
    assert _gen(merged)["dense"]["n"]["count"][0].sum() > 0


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def _jobs_section(**top):
    """Counts by cell, calendar day and release cohort, crossings of :data:`CAP`
    with the summary and the log; ``top``: further top-level keys."""
    out = {"grids": GRID, "windows": {"d": {"every": "1D"}},
           "cohorts": {"by": ["release_time"]},
           "items": [
               {"name": "n", "type": "counts", "by": ["cell", "window", "cohort"], "grid": "g",
                "window": "d"},
               {"name": "x", "type": "crossings", "by": ["line", "window"], "window": "d",
                "per_particle": True, "log": True,
                "lines": {"inline": [{"name": "cap", "coords": CAP}]}}]}
    out.update(top)
    return out


def test_two_jobs_equal_one_pulsed_run(tmp_path):
    P = 6
    base = synth.case_2d_config(
        tmp_path, n_particles=P, n_steps=96, n_time=98,
        statistics=_jobs_section(headroom={"particles": 4 * P, "steps": 96}),
        n_pulses=2, pulse_interval=86400.0)
    a = _run(_variant(base, tmp_path / "a.nc", job=0))
    b = _run(_variant(base, tmp_path / "b.nc", job=1, start_time_idx=48, n_steps=48))
    whole = _run(_variant(base, tmp_path / "c.nc", n_pulses=4))
    merged = _merge([b, a], tmp_path / "m.zarr", "jobs")
    rows = _rows(merged, "x")
    assert sorted(set(rows["job"].tolist())) == [0, 1] and rows["g"].max() >= 72
    assert _gen(merged)["tables"]["_set"]["release_step"][0].tolist() == [0, 24, 48, 72]
    assert_stores_equal(merged, whole,
                        particle_map=lambda job, p: np.where(job == 0, p, 2 * P + p))
    root = _root(merged)
    assert [(j["job"], j["rebase"]) for j in root["jobs"]] == [(0, 0), (1, 48)]
    assert root["covered_span"] == [0, 95] and root["n_particles_total"] == 4 * P


def test_jobs_event_at_midnight_equals_the_combined_run(tmp_path):
    from kelp.statistics.clock import StatsClock
    a_mid = 0.6399999999999996                 # the kernel's frac is exactly this
    a = np.array([0.5, 0.75, a_mid])
    section = {"windows": {"d": {"every": "1D"}}, "headroom": {"particles": 6, "steps": 10},
               "items": [{"name": "x", "type": "crossings", "by": ["window"], "window": "d",
                          "log": True, "lines": {"inline": [
                              {"name": "m", "coords": [[0.0, -1.0], [0.0, 1.0]]}]}}]}
    zero, still = np.zeros(3), np.full(3, 5.0)
    ja = _hand_store(tmp_path, "a.zarr", dict(section, job=0), dt=1e4, n_steps=10)
    jb = _hand_store(tmp_path, "b.zarr", dict(section, job=1), t_g0=1e4, dt=1e4, n_steps=9,
                     start=(-a, zero), moves={7: (-a, zero, 1 - a, zero)})
    comb = _hand_store(tmp_path, "c.zarr", section, dt=1e4, n_steps=10, n_particles=6,
                       start=(np.r_[still, -a], np.r_[still, zero]),
                       moves={8: (np.r_[still, -a], np.r_[still, zero],
                                  np.r_[still, 1 - a], np.r_[still, zero])})
    merged = _merge([ja, jb], tmp_path / "m.zarr", "jobs")
    g = _gen(merged)
    count = dict(zip(g["coords"]["x"]["window"][0].tolist(),
                     g["dense"]["x"]["count"][0].tolist()))
    assert count == {20010101: 1, 20010102: 2}
    assert_stores_equal(merged, comb, particle_map=lambda job, p: np.where(job == 0, p, 3 + p))
    rows, ref = _rows(merged, "x"), _rows(comb, "x")
    assert rows["g"].tolist() == [8, 8, 8] and rows["frac"].tolist() == a.tolist()
    root = _root(merged)
    own = {j["job"]: j for j in root["jobs"]}
    times = np.array([StatsClock(float.fromhex(own[int(j)]["t_g0_hex"]), root["dt"],
                                 root["direction"]).time(gg - own[int(j)]["rebase"], fr)
                      for j, gg, fr in zip(rows["job"], rows["g"], rows["frac"])])
    ref_times = StatsClock.from_attrs(_root(comb)).time(ref["g"], ref["frac"])
    assert_bitwise(times, ref_times, "row times")
    assert float.hex(float(times[2])) == "0x1.5180000000000p+16"


def test_jobs_rows_with_overlapping_particle_ids(tmp_path, monkeypatch):
    import zarr
    from kelp.statistics import store as sstore
    from kelp.statistics.store import iter_canonical_rows
    cfg = synth.case_2d_config(tmp_path, n_particles=6, n_steps=8, n_time=18)
    seeds = np.loadtxt(cfg.data.inicloud)
    caps = [{"name": f"c{i}", "coords": [[x + 0.03, y - 0.1], [x + 0.03, y + 0.1],
                                         [x + 0.06, y + 0.1], [x + 0.06, y - 0.1]]}
            for i, (x, y) in enumerate(seeds)]
    section = {"headroom": {"particles": 12, "steps": 16},
               "items": [{"name": "x", "type": "crossings", "by": ["line"], "log": True,
                          "lines": {"inline": caps}}]}
    from kelp.statistics.config import parse_statistics
    cfg = dataclasses.replace(cfg, statistics=parse_statistics(section, tmp_path))
    a = _run(_variant(cfg, tmp_path / "a.nc", job=5))
    b = _run(_variant(cfg, tmp_path / "b.nc", job=2, start_time_idx=8))
    with monkeypatch.context() as m:
        m.setattr(sstore, "EVENT_FLUSH_ROWS", 4)
        merged = _merge([a, b], tmp_path / "m.zarr", "jobs")
    got = _rows(merged, "x", chunk_rows=3)
    parts = []
    for store, job, rebase in ((a, 5, 0), (b, 2, 8)):
        r = _rows(store, "x")
        assert np.array_equal(np.unique(r["particle"]), np.arange(6))   # the same ids
        r["g"] = r["g"] + rebase
        parts.append({"job": np.full(r["g"].size, job, dtype=np.int64), **r})
    cat = {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}
    order = np.lexsort((cat["ordinal"], cat["g"], cat["line"], cat["particle"], cat["job"]))
    assert list(got) == list(cat)
    for c in cat:
        assert_bitwise(got[c], cat[c][order], c)
    assert got["job"][0] == 2                                      # ascending job key
    entries = _gen(merged)["record"]["rows"]["x"]
    assert len(entries) >= 4
    for name, nrows, g0, g1, job in entries:                       # one job per part
        gcol = np.asarray(zarr.open_group(str(merged / "rows" / "x" / name), mode="r")["g"][...])
        lo, hi = (8, 15) if job == 2 else (0, 7)
        assert gcol.size == nrows <= 4 and lo <= gcol.min() and gcol.max() <= hi
        assert (g0, g1) == (int(gcol.min()), int(gcol.max()))
    mixed = tmp_path / "mixed.zarr"
    shutil.copytree(merged, mixed)
    rec = mixed / "gen_000001" / "record" / "zarr.json"
    doc = json.loads(rec.read_text())
    doc["attributes"]["rows"]["x"][0] = doc["attributes"]["rows"]["x"][0][:4]
    rec.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="mix"):
        list(iter_canonical_rows(str(mixed), "x"))


def test_jobs_follow_up_cutoffs_must_agree(tmp_path):
    section = {"grids": GRID, "headroom": {"particles": 12, "steps": 72},
               "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g",
                          "min_follow_up_days": 1}]}
    base = synth.case_2d_config(tmp_path, n_particles=6, n_steps=48, n_time=41,
                                statistics=section)
    a = _run(_variant(base, tmp_path / "a.nc", job=0))
    b = _run(_variant(base, tmp_path / "b.nc", job=1, n_steps=72))
    c = _run(_variant(base, tmp_path / "c.nc", job=2))
    assert _covered(a) == _covered(b) == _covered(c)              # stopped by the forcing
    with pytest.raises(ValueError, match=r"'n'.*23.*47"):
        _merge([a, b], tmp_path / "m.zarr", "jobs")
    assert not (tmp_path / "m.zarr").exists()
    _merge([a, c], tmp_path / "m.zarr", "jobs")


def test_jobs_tables_are_censored_per_job(tmp_path):
    section = {"headroom": {"particles": 12, "steps": 72},
               "items": [{"name": "x", "type": "crossings", "by": ["line"],
                          "per_particle": True,
                          "lines": {"inline": [{"name": "cap", "coords": CAP}]}}]}
    base = synth.case_2d_config(tmp_path, n_particles=6, n_steps=48, n_time=74,
                                statistics=section)
    a = _run(_variant(base, tmp_path / "a.nc", job=0))
    b = _run(_variant(base, tmp_path / "b.nc", job=1, start_time_idx=24))
    merged = _merge([a, b], tmp_path / "m.zarr", "jobs")
    t = _gen(merged)["tables"]
    for item in ("_set", "x"):
        job, last = t[item]["job"][0], t[item]["last_covered_step"][0]
        assert job.tolist() == [0] * 6 + [1] * 6
        assert last.tolist() == [47] * 6 + [71] * 6
    assert t["x"]["count"][0][:, 0].tolist() == [2, 0, 0, 0, 0, 0] * 2
    assert t["x"]["first_g"][0][[0, 6], 0].tolist() == [3, 27]       # rebased with count > 0
    assert t["x"]["first_g"][0][[1, 7], 0].tolist() == [0, 0]        # missing entries stay 0


def test_backward_jobs_one_step_apart(tmp_path):
    seeds = tmp_path / "bseeds.dat"
    seeds.write_text("4.005 5.0\n5.0 4.0\n5.5 6.0\n")
    P = 3
    section = {"grids": GRID, "headroom": {"particles": 2 * P, "steps": 16},
               "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g",
                          "every_steps": 3},
                         {"name": "x", "type": "crossings", "by": ["line"],
                          "per_particle": True, "log": True,
                          "lines": {"inline": [
                              {"name": "w", "coords": [[4.0, 4.9], [4.0, 5.1]]},
                              # crossed twice by the particle from (5 E, 4 N), first in
                              # its first step
                              {"name": "c", "coords": [[4.995, 3.9], [4.995, 4.1],
                                                       [4.985, 4.1], [4.985, 3.9]]}]}}]}
    base = synth.case_2d_config(tmp_path, n_steps=16, n_time=22, statistics=section,
                                inicloud=str(seeds), time_dir=-1.0, start_time_idx=20)
    r = _run(_variant(base, tmp_path / "r.nc", job=0))
    s = _run(_variant(base, tmp_path / "s.nc", job=1, start_time_idx=19, n_steps=15))
    whole = _run(_variant(base, tmp_path / "c.nc", n_pulses=2, pulse_interval=3600.0))
    merged = _merge([s, r], tmp_path / "m.zarr", "jobs")
    root = _root(merged)
    assert [(j["job"], j["rebase"]) for j in root["jobs"]] == [(0, 0), (1, 1)]
    assert root["t_g0_hex"] == _root(r)["t_g0_hex"]            # the larger t_g0
    t = _gen(merged)["tables"]["x"]
    assert (t["job"][0][0], t["count"][0][0, 0], t["first_g"][0][0, 0]) == (0, 1, 0)
    assert (t["count"][0][1, 1], t["first_g"][0][1, 1], t["last_g"][0][1, 1]) == (2, 0, 1)
    assert (t["count"][0][4, 1], t["first_g"][0][4, 1], t["last_g"][0][4, 1]) == (2, 1, 2)
    rows = _rows(merged, "x")
    first = (rows["job"] == 0) & (rows["particle"] == 0)
    assert rows["g"][first].tolist() == [0]
    assert_stores_equal(merged, whole, particle_map=lambda job, p: np.where(job == 0, p, P + p))


def test_jobs_refusals(tmp_path):
    out = tmp_path / "m.zarr"

    def refused(match, a_kw, b_kw, section=HAND):
        a = _hand_store(tmp_path, "a.zarr", dict(section, job=a_kw.pop("job", 0)), **a_kw)
        b = _hand_store(tmp_path, "b.zarr", dict(section, job=b_kw.pop("job", 1)), **b_kw)
        with pytest.raises(ValueError, match=match) as exc:
            _merge([a, b], out, "jobs")
        assert not out.exists()
        return str(exc.value)

    refused("job", {}, {"job": 0, "t_g0": 3600.0})
    refused("calendar", {"epoch": None}, {"epoch": None, "t_g0": 3600.0})
    msg = refused("dt", {"dt": 8640.1}, {"dt": 8640.1, "t_g0": 8640.1})
    assert "t_g0" in msg
    refused("step", {}, {"t_g0": 1800.0})
    origin = dict(HAND, items=[dict(HAND["items"][0], every_steps=2,
                                    every_steps_origin="2001-01-01T00:00")])
    other = dict(HAND, items=[dict(HAND["items"][0], every_steps=2,
                                   every_steps_origin="2001-01-01T01:00")])
    a = _hand_store(tmp_path, "a.zarr", dict(origin, job=0))
    b = _hand_store(tmp_path, "b.zarr", dict(other, job=1), t_g0=3600.0)
    with pytest.raises(ValueError, match="every_steps_origin"):
        _merge([a, b], out, "jobs")
    fixed = dict(HAND, windows={"w": {"every_days": 1}},
                 items=[{"name": "n", "type": "counts", "by": ["cell", "window"], "grid": "g",
                         "window": "w"}])
    refused("origin", {}, {"t_g0": 3600.0}, section=fixed)
    refused("realization", {}, {"t_g0": 3600.0, "realization": 1, "num_runs": 2})
    # cohort time bins without an origin start at each job's own t_g0: refused when the t_g0 differ
    binned = dict(HAND, cohorts={"by": ["release_time"], "release_time": {"bins_days": 1.0}})
    msg = refused("release_time", {}, {"t_g0": 3600.0}, section=binned)
    assert "statistics.cohorts.release_time.origin" in msg
    assert not out.exists()
    anchored = dict(HAND, cohorts={"by": ["release_time"],
                                   "release_time": {"bins_days": 1.0, "origin": "2001-01-01T00:00"}})
    a = _hand_store(tmp_path, "a.zarr", dict(anchored, job=0))
    b = _hand_store(tmp_path, "b.zarr", dict(anchored, job=1), t_g0=3600.0)
    _merge([a, b], out, "jobs")                  # an explicit origin: accepted
    assert out.exists()


def test_kinds_compose(tmp_path):
    """Two jobs, each in two shards, each shard in two legs."""
    section = dict(SECTION, headroom={"particles": 12, "steps": 12})
    base = synth.case_2d_yaml(tmp_path, n_steps=8, n_time=14, statistics=section)
    files = _split(Path(_load(base).data.inicloud), 2, tmp_path / "sh")
    whole, merged = [], []
    for job, start in ((0, "2001-01-31T00:00"), (1, "2001-01-31T04:00")):
        st = dict(section, job=job)
        y = _yaml_variant(base, f"j{job}.yaml", statistics=st, time={"start_date": start},
                          data={"output_path": str(tmp_path / f"j{job}.nc")})
        whole.append(_uncut(y))
        legs = []
        for k, f in enumerate(files):
            ys = _yaml_variant(base, f"j{job}s{k}.yaml", statistics=st,
                               time={"start_date": start}, data={"inicloud": str(f)})
            stores = chain.run_legs(_load(ys), tmp_path / f"w{job}{k}", every=4)["stores"]
            assert len(stores) == 2
            legs.append(_merge(stores, tmp_path / f"l{job}{k}.zarr", "legs"))
        merged.append(_merge(legs, tmp_path / f"s{job}.zarr", "shards"))
    final = _merge(merged, tmp_path / "final.zarr", "jobs")
    assert_stores_equal(final, _merge(whole, tmp_path / "ref.zarr", "jobs"))
    assert [j["rebase"] for j in _root(final)["jobs"]] == [0, 4]


# ---------------------------------------------------------------------------
# snapshots through the merges
# ---------------------------------------------------------------------------

#: Ages of the snapshots items of :data:`SNAP_SECTION`: 3, 6 and 12 steps of 3600 s.
SNAP_AGES = [0.125, 0.25, 0.5]
#: Two snapshots items (positions by cell, six-hour window and cohort on the
#: western grid; at-age connectivity from the source labels to the destination
#: labels) and crossings with the summary and the log.
SNAP_SECTION = {
    "grids": dict(GRID, gw={"lonlat": {"lon": [3, 5.5, 0.5], "lat": [3, 7, 0.5]}}),
    "labels": {"src": {"grid": "g", "boxes": {"south": [3, 7, 3, 5], "north": [3, 7, 5, 6]}},
               "dst": {"grid": "g", "boxes": {"west": [3, 5, 3, 7], "mid": [5, 6, 3, 7]}}},
    "windows": {"w": {"every_days": 0.25, "origin": "2001-01-31T00:00"}},
    "cohorts": {"by": ["release_time", "release_label"], "release_label": {"labels": "src"}},
    "items": [
        {"name": "snap", "type": "snapshots", "by": ["cell", "window", "cohort"], "grid": "gw",
         "window": "w", "ages_days": SNAP_AGES},
        {"name": "conn", "type": "snapshots", "by": ["cohort", "label"], "labels": "dst",
         "ages_days": SNAP_AGES},
        {"name": "x", "type": "crossings", "by": ["line", "window"], "window": "w",
         "per_particle": True, "log": True,
         "lines": {"inline": [{"name": "cap", "coords": CAP},
                              {"name": "m", "coords": [[4.25, 5.3], [4.25, 5.9]]}]}}]}
#: lon, lat, release_sec: release steps 0, 2, 5; two rows north of the labels; two that leave the mesh
SNAP_SEEDS = [(3.50, 5.00, 0), (3.80, 4.20, 7200), (4.40, 4.60, 18000), (4.90, 4.80, 0),
              (5.20, 3.80, 7200), (5.70, 4.40, 18000), (6.30, 5.20, 0), (4.20, 5.60, 7200),
              (3.70, 6.60, 18000), (5.60, 6.70, 0), (6.985, 4.00, 0), (6.990, 5.50, 7200)]


def _snap_seeds(path):
    """:data:`SNAP_SEEDS` as a seed file (``lon lat 0.0 release_sec``)."""
    Path(path).write_text("".join(f"{lon:.6f} {lat:.6f} 0.0 {rel}\n"
                                  for lon, lat, rel in SNAP_SEEDS))
    return Path(path)


def _reach_steps(last_step=15, dt=3600.0):
    """``{global step: ages reached there}`` from the seeds: the step
    ``g = r + n_k - 1`` of every seed and age, up to ``last_step``."""
    out = {}
    for _lon, _lat, rel in SNAP_SEEDS:
        r = int(round(rel / dt))
        for a in SNAP_AGES:
            g = r + int(round(a * 86400.0 / dt)) - 1
            if g <= last_step:
                out[g] = out.get(g, 0) + 1
    return out


def _snap_yaml(tmp, **kw):
    """The YAML configuration of the 16-step run of :data:`SNAP_SECTION` on
    :data:`SNAP_SEEDS`."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    seeds = _snap_seeds(tmp / "snap_seeds.dat")
    kw.setdefault("n_steps", 16)
    return synth.case_2d_yaml(tmp, statistics=SNAP_SECTION, inicloud=str(seeds), **kw)


def _row_sums(gen, item):
    """Per age: ``count`` over its other dims (per label layer) + ``outside``
    + ``ended`` + ``no_cohort`` of a snapshots item, as ``(age, layer)``
    (one layer for an item without labels)."""
    d = gen["dense"][item]

    def per(name, keep):
        a, dims = d[name]
        dims = tuple(dims)
        axes = tuple(i for i, x in enumerate(dims) if x not in keep)
        s = a.sum(axis=axes)
        kept = [x for x in dims if x in keep]
        s = np.transpose(s, [kept.index(x) for x in keep if x in kept])
        return s if "layer" in kept else s[:, None]
    layered = "layer" in d["count"][1]
    keep = ("snapshot_age", "layer") if layered else ("snapshot_age",)
    out = per("count", keep) + per("outside", keep) + per("ended", ("snapshot_age",))
    if "no_cohort" in d:
        out = out + d["no_cohort"][0][:, None]
    return out


def test_snapshots_shards_equal_the_unsharded_run(tmp_path):
    seeds = _snap_seeds(tmp_path / "snap_seeds.dat")
    cfg = synth.case_2d_config(tmp_path, n_steps=16, statistics=SNAP_SECTION,
                               inicloud=str(seeds))
    files = _split(seeds, 3, tmp_path / "sh")
    whole = _run(_variant(cfg, tmp_path / "whole.nc"))
    shards = [_run(_variant(cfg, tmp_path / f"s{i}.nc", inicloud=f))
              for i, f in enumerate(files)]
    g = _gen(whole)
    sums = {item: {k: int(v[0].sum()) for k, v in g["dense"][item].items()}
            for item in ("snap", "conn")}
    assert sums == {"snap": {"count": 17, "outside": 5, "ended": 6, "no_cohort": 5},
                    "conn": {"count": 19, "outside": 3, "ended": 6, "no_cohort": 5}}
    # a shard lacks cohorts: the merge aligns the cohort dims by value
    assert [len(_gen(s)["tables"]["_set"]["release_step"][0]) for s in shards] == [4, 4, 2]
    assert len(g["tables"]["_set"]["release_step"][0]) == 5
    t = g["tables"]["x"]
    assert t["net"][0].sum(axis=0).tolist() == [0, -1]
    assert t["count"][0].sum(axis=0).tolist() == [2, 1]
    merged = _merge([shards[2], shards[0], shards[1]], tmp_path / "m.zarr", "shards")
    assert_stores_equal(merged, whole)


def test_snapshots_legs_equal_the_uncut_run(tmp_path):
    y = _snap_yaml(tmp_path)
    # chunks end at steps 3, 7, 11, 15 (the job ends after step 7: cut at 8); an
    # age is reached at the last step of a chunk (7, also the last step of the
    # first job, and 11) and at the first step of a chunk (4)
    reach = _reach_steps()
    assert {4, 7, 11} <= set(reach)
    out = chain.run_legs(_load(y), tmp_path / "w", every=4, cuts=(8,))
    assert len(out["stores"]) == 4
    assert [j["first_step"] for j in out["jobs"]] == [0, 8]
    merged = _merge(out["stores"], tmp_path / "m.zarr", "legs")
    assert _root(merged)["legs"] == [[0, 3], [4, 7], [8, 11], [12, 15]]
    # each leg holds the ages reached in its own steps, nothing twice
    for store, (g0, g1) in zip(out["stores"], [(0, 3), (4, 7), (8, 11), (12, 15)]):
        want = sum(n for g, n in reach.items() if g0 <= g <= g1)
        assert int(_row_sums(_gen(store), "snap").sum()) == want, (g0, g1)
    assert_stores_equal(merged, _uncut(y))


def test_snapshots_legs_after_a_kill(tmp_path):
    y = _snap_yaml(tmp_path)
    out = chain.run_legs(_load(y), tmp_path / "w", every=8, checkpoint_freq=3,
                         kill=(0, 2, "snapshot"), resume="checkpoint")
    job = out["jobs"][1]
    assert job["restart"] is not None and Path(job["restart"]).name == "part_00000000.restart.nc"
    S = job["first_step"]
    # ages are reached after the step the resume continued from and before the
    # kill (in the lost generation): they are counted once, by the resumed leg
    assert S == 3 and {4, 5} <= set(_reach_steps())
    merged = _merge(out["stores"], tmp_path / "m.zarr", "legs")
    assert_stores_equal(merged, _uncut(y))


def test_snapshots_driver_block(tmp_path):
    y = _snap_yaml(tmp_path)
    seg = tmp_path / "seg"
    chain.exec_driver(y, seg, tmp_path / "rst", 5)
    stores = sorted(seg.glob("stats_*.zarr"))
    assert [p.name for p in stores] == ["stats_00000000.zarr", "stats_00000005.zarr",
                                        "stats_00000010.zarr", "stats_00000015.zarr"]
    assert_stores_equal(_merge(stores, tmp_path / "m.zarr", "legs"), _uncut(y))


def test_snapshots_two_jobs_equal_one_pulsed_run(tmp_path):
    P = 6
    ages = [0.125, 0.5, 1.0, 2.5]
    section = _jobs_section(grids=SNAP_SECTION["grids"],
                            headroom={"particles": 4 * P, "steps": 96})
    section["items"] = section["items"] + [
        {"name": "snap", "type": "snapshots", "by": ["cell", "window", "cohort"], "grid": "gw",
         "window": "d", "ages_days": ages},
        {"name": "all", "type": "snapshots", "by": ["cell"], "grid": "g", "ages_days": ages}]
    base = synth.case_2d_config(tmp_path, n_particles=P, n_steps=96, n_time=98,
                                statistics=section, n_pulses=2, pulse_interval=86400.0)
    a = _run(_variant(base, tmp_path / "a.nc", job=0))
    b = _run(_variant(base, tmp_path / "b.nc", job=1, start_time_idx=48, n_steps=48))
    whole = _run(_variant(base, tmp_path / "c.nc", n_pulses=4))
    # four waves of six; the two waves released at 48 h and 72 h do not reach 2.5 days
    g = _gen(whole)
    assert g["dense"]["all"]["count"][0].sum(axis=0).tolist() == [24, 24, 24, 12]
    merged = _merge([b, a], tmp_path / "m.zarr", "jobs")
    assert_stores_equal(merged, whole,
                        particle_map=lambda job, p: np.where(job == 0, p, 2 * P + p))


def test_snapshots_when_the_forcing_ends_early(tmp_path):
    # a 16-step request on 10 hourly records: the run stops when the forcing ends
    y = _snap_yaml(tmp_path / "short", n_time=10)
    direct = _uncut(y)
    G = _covered(direct)[1]
    assert G < 15
    full = _gen(_uncut(_snap_yaml(tmp_path / "full")))
    rel = np.array([int(round(r / 3600.0)) for _lon, _lat, r in SNAP_SEEDS])
    n_k = np.array([int(round(a * 24)) for a in SNAP_AGES])
    reach_g = rel[None, :] + n_k[:, None] - 1                       # (age, seed)
    want, want_full = (reach_g <= G).sum(axis=1), (reach_g <= 15).sum(axis=1)
    assert (want < want_full).any() and (want > 0).any()
    gen = _gen(direct)
    for item in ("conn", "snap"):
        assert (_row_sums(gen, item) == want[:, None]).all(), item
        assert (_row_sums(full, item) == want_full[:, None]).all(), item
    assert _row_sums(gen, "conn")[-1, 0] < _row_sums(full, "conn")[-1, 0]
    # short legs on the same forcing give the same store
    out = chain.run_legs(_load(y), tmp_path / "w", every=4)
    assert_stores_equal(_merge(out["stores"], tmp_path / "m.zarr", "legs"), direct)


# ---------------------------------------------------------------------------
# The weights record of the compatibility record
# ---------------------------------------------------------------------------

#: :data:`HAND` with its counts item weighted in Sv at quantum 0.5.
WHAND = dict(HAND, weights={"quantum": 0.5, "units": "Sv"},
             items=[dict(HAND["items"][0], weighted=True)])


def _weights_record(store):
    """The ``weights`` record of a store's compatibility record (JSON values)."""
    return json.loads(_root(store)["compat"]["weights"]["text"])


def _triples_digest(triples):
    import hashlib
    return hashlib.sha256(json.dumps(triples, separators=(",", ":")).encode("utf-8")).hexdigest()


def test_shards_merge_writes_the_merged_weights_record(tmp_path):
    """A shards merge compares quantum and units only and writes the merged
    record: the summed particles and ``sum_q``, the digest of the inputs'
    ``(particle_offset, particle_count, digest)`` in particle order; every
    other section is the reference input's."""
    import hashlib
    ws = [np.array([0.5, 1.0, 1.5]), np.array([2.0, -0.5, 0.0]), np.array([4.0, 4.0, 1.0])]
    stores = [_hand_store(tmp_path, f"s{k}.zarr", WHAND, particle_offset=10 + 3 * k,
                          particle_weights=w) for k, w in enumerate(ws)]
    recs = [_weights_record(s) for s in stores]
    assert len({r["sha256"] for r in recs}) == 3
    merged = _merge([stores[2], stores[0], stores[1]], tmp_path / "m.zarr", "shards",
                    expected_particles=9)
    compat = _root(merged)["compat"]
    rec = json.loads(compat["weights"]["text"])
    assert rec["particles"] == 9 and rec["sum_q"] == sum(r["sum_q"] for r in recs) == 27
    assert (rec["quantum"], rec["units"]) == (0.5, "Sv")
    assert rec["sha256"] == _triples_digest([[10 + 3 * k, 3, r["sha256"]]
                                             for k, r in enumerate(recs)])
    assert rec["sha256"] not in {r["sha256"] for r in recs}          # never a part's own
    assert compat["weights"]["sha256"] == hashlib.sha256(
        compat["weights"]["text"].encode("utf-8")).hexdigest()
    ref = _root(stores[0])["compat"]
    assert sorted(compat) == sorted(ref) and all(compat[k] == ref[k] for k in ref
                                                 if k != "weights")
    gen = _gen(merged)["dense"]["n"]                    # four steps of every particle
    assert int(gen["weight"][0].sum() + gen["outside_weight"][0].sum()) == 4 * rec["sum_q"]
    # another quantum in one shard: refused
    odd = _hand_store(tmp_path, "q.zarr", dict(WHAND, weights={"quantum": 0.25, "units": "Sv"}),
                      particle_offset=16, particle_weights=ws[2])
    with pytest.raises(ValueError, match=r"statistics\.weights\.quantum"):
        _merge([stores[0], stores[1], odd], tmp_path / "m2.zarr", "shards",
               expected_particles=9)
    assert not (tmp_path / "m2.zarr").exists()


def test_jobs_merge_writes_the_merged_weights_record(tmp_path):
    """A jobs merge writes the summed particles and ``sum_q`` and a null digest
    (a jobs-merged store is merged no further)."""
    a = _hand_store(tmp_path, "a.zarr", dict(WHAND, job=0),
                    particle_weights=np.array([1.0, 2.0, 3.0]))
    b = _hand_store(tmp_path, "b.zarr", dict(WHAND, job=1), t_g0=3600.0, n_particles=2,
                    particle_weights=np.array([-1.5, 10.0]))
    ra, rb = _weights_record(a), _weights_record(b)
    merged = _merge([b, a], tmp_path / "m.zarr", "jobs")
    rec = _weights_record(merged)
    assert rec["sha256"] is None
    assert rec["particles"] == 5 and rec["sum_q"] == ra["sum_q"] + rb["sum_q"] == 29
    assert (rec["quantum"], rec["units"]) == (0.5, "Sv")


def test_legs_merge_compares_the_weights(tmp_path):
    """A legs merge compares the whole record: legs whose weights are a
    permutation of each other are refused on the digest, also when the legs
    are shard-merged stores (the digest of the triples sees every shard)."""
    wa, wb = np.array([1.0, 2.0, 3.0]), np.array([2.0, 1.0, 3.0])
    a = _hand_store(tmp_path, "a.zarr", WHAND, particle_weights=wa)
    b = _hand_store(tmp_path, "b.zarr", WHAND, particle_weights=wb)
    with pytest.raises(ValueError, match=r"differ in weights\.sha256"):
        _merge([a, b], tmp_path / "m.zarr", "legs")
    assert not (tmp_path / "m.zarr").exists()
    s0 = _hand_store(tmp_path, "s0.zarr", WHAND, particle_offset=10, particle_weights=wa)
    s1 = _hand_store(tmp_path, "s1.zarr", WHAND, particle_offset=13, particle_weights=wa)
    s0b = _hand_store(tmp_path, "s0b.zarr", WHAND, particle_offset=10, particle_weights=wa)
    s1b = _hand_store(tmp_path, "s1b.zarr", WHAND, particle_offset=13, particle_weights=wb)
    A = _merge([s0, s1], tmp_path / "A.zarr", "shards", expected_particles=6)
    B = _merge([s0b, s1b], tmp_path / "B.zarr", "shards", expected_particles=6)
    ra, rb = _weights_record(A), _weights_record(B)
    assert {k: ra[k] for k in ra if k != "sha256"} == {k: rb[k] for k in rb if k != "sha256"}
    with pytest.raises(ValueError, match=r"differ in weights\.sha256"):
        _merge([A, B], tmp_path / "AB.zarr", "legs")
    assert not (tmp_path / "AB.zarr").exists()


# ---------------------------------------------------------------------------
# Weighted items through the merges
# ---------------------------------------------------------------------------

#: :data:`SNAP_SECTION` with every item weighted, at quantum 0.5.
WSNAP_SECTION = dict(SNAP_SECTION, weights={"quantum": 0.5},
                     items=[dict(it, weighted=True) for it in SNAP_SECTION["items"]])
#: The count arrays of an item and their weight twins.
TWINS = {"count": "weight", "outside": "outside_weight", "ended": "ended_weight",
         "no_cohort": "no_cohort_weight"}


def _weighted_rows(path, rows):
    """A seed file ``lon lat 0.0 release_sec weight`` with the weight
    ``0.5 * (i + 1)`` of row ``i`` (``q = i + 1`` at quantum 0.5)."""
    Path(path).write_text("".join(f"{float(lon):.6f} {float(lat):.6f} 0.0 {rel} "
                                  f"{0.5 * (i + 1)!r}\n"
                                  for i, (lon, lat, rel) in enumerate(rows)))
    return Path(path)


def _assert_weighted(gen, items, *, same=()):
    """Every count array of the items has its twin, and each ``weight`` twin
    is not zero and, except for the items in ``same`` (whose counted
    particles all carry ``q = 1``), differs from its count array."""
    for item in items:
        d = gen["dense"][item]
        for count_name, twin in TWINS.items():
            assert (count_name in d) == (twin in d), (item, twin)
        assert np.any(d["weight"][0] != 0), item
        if item not in same:
            assert not np.array_equal(d["weight"][0], d["count"][0]), item


def test_weighted_shards_equal_the_unsharded_run(tmp_path):
    seeds = _weighted_rows(tmp_path / "w_seeds.dat", SNAP_SEEDS)
    cfg = synth.case_2d_config(tmp_path, n_steps=16, statistics=WSNAP_SECTION,
                               inicloud=str(seeds))
    files = _split(seeds, 3, tmp_path / "sh")
    whole = _run(_variant(cfg, tmp_path / "whole.nc"))
    shards = [_run(_variant(cfg, tmp_path / f"s{i}.nc", inicloud=f))
              for i, f in enumerate(files)]
    _assert_weighted(_gen(whole), ("snap", "conn", "x"))
    merged = _merge([shards[2], shards[0], shards[1]], tmp_path / "m.zarr", "shards")
    assert_stores_equal(merged, whole)
    rec = _weights_record(merged)
    assert (rec["particles"], rec["sum_q"]) == (12, 78)
    assert (rec["quantum"], rec["units"]) == (0.5, None)
    # the digest of the shards' (particle_offset, particle_count, digest) in particle order
    assert rec["sha256"] == _triples_digest(
        [[4 * k, 4, _weights_record(s)["sha256"]] for k, s in enumerate(shards)])


def test_weighted_legs_equal_the_uncut_run(tmp_path):
    seeds = _weighted_rows(tmp_path / "w_seeds.dat", SNAP_SEEDS)
    y = synth.case_2d_yaml(tmp_path, n_steps=16, statistics=WSNAP_SECTION,
                           inicloud=str(seeds))
    out = chain.run_legs(_load(y), tmp_path / "w", every=4, cuts=(8,))
    assert len(out["stores"]) == 4 and [j["first_step"] for j in out["jobs"]] == [0, 8]
    merged = _merge(out["stores"], tmp_path / "m.zarr", "legs")
    uncut = _uncut(y)
    _assert_weighted(_gen(uncut), ("snap", "conn", "x"))
    assert_stores_equal(merged, uncut)
    rec = _weights_record(merged)
    assert (rec["particles"], rec["sum_q"]) == (12, 78)
    for store in out["stores"]:                          # a legs merge keeps the common record
        assert _weights_record(store) == rec, store
    assert _weights_record(uncut) == rec


def test_weighted_jobs_equal_one_pulsed_run(tmp_path):
    P = 6
    ages = [0.125, 0.5, 1.0, 2.5]
    section = _jobs_section(grids=SNAP_SECTION["grids"], weights={"quantum": 0.5},
                            headroom={"particles": 4 * P, "steps": 96})
    section["items"] = [dict(it, weighted=True) for it in section["items"]] + [
        {"name": "snap", "type": "snapshots", "by": ["cell", "window", "cohort"], "grid": "gw",
         "window": "d", "ages_days": ages, "weighted": True},
        {"name": "all", "type": "snapshots", "by": ["cell"], "grid": "g", "ages_days": ages,
         "weighted": True}]
    base = synth.case_2d_config(tmp_path, n_particles=P, n_steps=96, n_time=98,
                                statistics=section, n_pulses=2, pulse_interval=86400.0)
    pos = [ln.split()[:2] for ln in Path(base.data.inicloud).read_text().splitlines()
           if ln.strip()]
    _weighted_rows(base.data.inicloud, [(lon, lat, 0) for lon, lat in pos])
    a = _run(_variant(base, tmp_path / "a.nc", job=0))
    b = _run(_variant(base, tmp_path / "b.nc", job=1, start_time_idx=48, n_steps=48))
    whole = _run(_variant(base, tmp_path / "c.nc", n_pulses=4))
    # only the particles of the first seed row (q = 1) cross the cap
    _assert_weighted(_gen(whole), ("n", "x", "snap", "all"), same=("x",))
    merged = _merge([b, a], tmp_path / "m.zarr", "jobs")
    assert_stores_equal(merged, whole,
                        particle_map=lambda job, p: np.where(job == 0, p, 2 * P + p))
    rec = _weights_record(merged)
    assert rec == {"quantum": 0.5, "units": None, "particles": 4 * P, "sum_q": 4 * 21,
                   "sha256": None}
    assert _weights_record(whole)["sum_q"] == 4 * 21


# ---------------------------------------------------------------------------
# field_excursions through the merges
# ---------------------------------------------------------------------------

def _excursion_case(tmp, *, n_steps, n_time, section):
    """The 2-D case with an oscillating zonal velocity that grows to the north
    (the particles cross the levels of a sawtooth field in longitude both ways,
    at their own pace) and a static field of period 0.1 degree in longitude,
    with no value in bands 0.03 degree wide every 0.25 degree (gaps)."""
    import xarray as xr
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    lon = np.arange(3.0025, 7.0, 0.005)
    lat = np.arange(3.0, 7.01, 0.5)
    f = np.abs(np.mod(lon - 3.0, 0.1) - 0.05)
    f = np.where((np.mod(lon - 3.0, 0.25) > 0.21) & (np.mod(lon - 3.0, 0.25) < 0.24), np.nan, f)
    xr.Dataset({"F": (("lat", "lon"), np.repeat(f[None], lat.size, axis=0))},
               coords={"lon": lon, "lat": lat}).to_netcdf(tmp / "saw.nc")
    sec = dict(section)
    sec["grids"] = {"fg": {"lonlat": {"file": str(tmp / "saw.nc")}}}
    sec["fields"] = {"saw": {"grid": "fg", "file": str(tmp / "saw.nc"), "var": "F"}}
    base = synth.case_2d_yaml(tmp, n_steps=n_steps, n_time=n_time, statistics=sec,
                              n_particles=12)
    nc = tmp / "vel.nc"
    with xr.open_dataset(nc, decode_times=False) as ds:
        data = ds.load()
    nx = synth.GRID_AXIS.size
    tri = synth._grid_triangles(nx, nx)
    _gx, gy = np.meshgrid(synth.GRID_AXIS, synth.GRID_AXIS)
    lat_e = gy.ravel()[tri].mean(axis=1)
    t_h = np.arange(int(data.sizes["time"]), dtype=np.float64)
    u_t = 0.3 + 1.2 * np.cos(2.0 * np.pi * t_h / 6.0)
    data["u"] = (("time", "elem"), u_t[:, None] * (0.6 + 0.2 * (lat_e[None, :] - 3.0)))
    data.to_netcdf(nc)
    return base


@pytest.mark.parametrize("path", ["compiled", "python"])
def test_excursions_merge_over_legs_shards_and_jobs(tmp_path, monkeypatch, path):
    """Two jobs, each in two shards, each shard in two legs cut inside open
    intervals: the shards of legs equal each job's whole run, the jobs merge
    of the composed stores equals the jobs merge of the whole runs and holds
    the intervals of both jobs."""
    import yaml

    from kelp.statistics import excursions
    from kelp.statistics.read import open_statistics
    from kelp.writers import load_restart
    if path == "compiled" and not excursions.HAS_NUMBA:
        pytest.skip("no numba")
    monkeypatch.setattr(excursions, "FAST_MIN_PARTICLES", 0 if path == "compiled" else 10 ** 12)
    section = {
        "headroom": {"particles": 24, "steps": 24},
        "windows": {"w": {"every_days": 0.25, "origin": "2001-01-31T00:00"}},
        "items": [{"name": "fx", "type": "field_excursions", "field": "saw",
                   "levels": [0.025], "offsets": [0.006, 0.012, 0.018],
                   "duration_edges_days": [0.0, 1 / 24, 2 / 24, 4 / 24, 8 / 24, 1.0],
                   "by": ["side", "release_side", "window"], "window": "w"}],
    }
    base = _excursion_case(tmp_path, n_steps=12, n_time=20, section=section)
    files = _split(Path(_load(base).data.inicloud), 2, tmp_path / "sh")
    st_doc = yaml.safe_load(Path(base).read_text())["statistics"]
    whole, merged, totals = [], [], []
    for job, start in ((0, "2001-01-31T00:00"), (1, "2001-01-31T04:00")):
        st = dict(st_doc, job=job)
        y = _yaml_variant(base, f"j{job}.yaml", statistics=st, time={"start_date": start},
                          data={"output_path": str(tmp_path / f"j{job}.nc")})
        whole.append(_uncut(y))
        legs = []
        for k, f in enumerate(files):
            ys = _yaml_variant(base, f"j{job}s{k}.yaml", statistics=st,
                               time={"start_date": start}, data={"inicloud": str(f)})
            out = chain.run_legs(_load(ys), tmp_path / f"w{job}{k}", every=6)
            assert len(out["stores"]) == 2
            arrs = load_restart(str(out["restarts"][0]))["statistics"]["arrays"]["fx"]
            assert (arrs["begin_kind"] >= 0).sum() > 0          # cut inside open intervals
            legs.append(_merge(out["stores"], tmp_path / f"l{job}{k}.zarr", "legs"))
        merged.append(_merge(legs, tmp_path / f"s{job}.zarr", "shards"))
        assert_stores_equal(merged[-1], whole[-1])
        ds = open_statistics(str(whole[-1])).items["fx"]
        totals.append(int(ds["intervals"].values.sum()) + int(ds["intervals_outside"].values))
        a = ds["intervals"]
        assert int(a.sum()) > 10
        assert (a.sum([d for d in a.dims if d != "begin"]).values > 0).all()
        assert (a.sel(end=["crossing", "gap"]).sum([d for d in a.dims if d != "end"]).values
                > 0).all()
        assert (a.sum([d for d in a.dims if d != "offset"]).values > 0).sum() >= 3
    final = _merge(merged, tmp_path / "final.zarr", "jobs")
    ref = _merge(whole, tmp_path / "ref.zarr", "jobs")
    assert_stores_equal(final, ref)
    dsf = open_statistics(str(final)).items["fx"]
    assert int(dsf["intervals"].values.sum()) + int(dsf["intervals_outside"].values) == sum(totals)
    assert [j["rebase"] for j in _root(final)["jobs"]] == [0, 4]


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------

def test_cli(tmp_path, capsys):
    from concat_statistics import main
    a = _hand_store(tmp_path, "a.zarr", HAND, particle_offset=10)
    b = _hand_store(tmp_path, "b.zarr", HAND, particle_offset=13)
    out = tmp_path / "m.zarr"
    args = ["--kind", "shards", str(out), str(a), str(b), "--expected-particles", "6"]
    assert main(args) == 0
    assert str(out) in capsys.readouterr().out
    assert _root(out)["merged_kind"] == "shards"
    with pytest.raises(ValueError, match="--force"):
        main(args)
    assert main(args + ["--force"]) == 0
    with pytest.raises(ValueError, match="input"):
        main(["--kind", "shards", str(a), str(a), str(b), "--expected-particles", "6",
              "--force"])
    assert _root(a)["particle_range"] == [10, 13]              # the input is untouched
