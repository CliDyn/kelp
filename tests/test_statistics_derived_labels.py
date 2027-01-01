"""Band labels use step-end field samples and travel with statistics stores."""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import NumericsConfig, load_config
from kelp.core.particles import make_state
from kelp.statistics.merge import concat_statistics
from kelp.statistics.store import read_generation
from kelp.tracking import run_tracking
from kelp.writers import load_restart
from tests import _stats_chain as chain
from tests import _stats_synth as synth

CENTRES = np.arange(3.25, 7.0, 0.5)
GRID = {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}


def _inputs(tmp_path, *, combine="side", grid="g"):
    if grid == "g":
        x, y = np.meshgrid(CENTRES, CENTRES)
        values = np.stack((x - 5.0, y - 5.0, x + np.full_like(x, np.nan)))
        dims = ("field", "lat", "lon")
        coords = {"lon": CENTRES, "lat": CENTRES}
        grids = {"g": GRID}
    else:
        values = np.array([[-0.5, 0.5, 0.0, -0.75, 0.75, np.nan, -0.25, 0.25,
                            -1.0, 1.0, 0.0, np.nan]])
        dims, coords = ("field", "cell"), {"cell": np.arange(12)}
        grids = {"h": {"healpix": 1}}
    xr.Dataset({"distance": (dims, values)}, coords=coords).to_netcdf(tmp_path / "field.nc")
    return {
        "grids": grids,
        "fields": {"dist": {"grid": grid, "file": "field.nc", "var": "distance"}},
        "labels": {"band": {"derived": {"field": "dist", "band_km": 0.5, "combine": combine}}},
        "items": [{"name": "band", "type": "counts", "by": ["label"], "labels": "band"}],
        "headroom": {"particles": 200, "steps": 200},
    }


def _entry_labels(section, tmp_path, layers):
    shape = (layers, CENTRES.size, CENTRES.size)
    data = np.full(shape, 2, dtype=np.int16)
    data[:, :, :3] = 1
    data[:, :, 4] = -1
    xr.Dataset({"segments": (("layer", "lat", "lon"), data)},
               coords={"lon": CENTRES, "lat": CENTRES}).to_netcdf(tmp_path / "labels.nc")
    section["labels"]["segments"] = {"grid": "g", "file": "labels.nc", "var": "segments"}
    section["labels"]["band"]["derived"]["entry_labels"] = "segments"


@pytest.mark.parametrize("combine,segments", [("side", False), ("label", False),
                                             ("2*label+side", False), ("2*label+side", True)])
def test_bilinear_band_counts_and_field_cache(tmp_path, monkeypatch, combine, segments):
    section = _inputs(tmp_path, combine=combine)
    if segments:
        _entry_labels(section, tmp_path, 3)
    section["labels"]["side"] = {"derived": {"field": "dist", "band_km": 0.5, "combine": "side"}}
    section["quantities"] = {"dist": {"quantum": 0.01, "max": 10.0}}
    section["items"].insert(0, {"name": "moments", "type": "age_moments", "ages_days": [1 / 24],
                                "across": "dist"})
    section["items"] += [
        {"name": "side", "type": "counts", "by": ["label"], "labels": "side"},
        {"name": "inside", "type": "regions", "labels": "band", "per_particle": True},
        {"name": "snapshot", "type": "snapshots", "by": ["label"], "labels": "band",
         "ages_days": [1 / 24]},
    ]
    case = synth.case_2d(u=0.0)
    numerics = NumericsConfig(dt=3600, integrator="euler", temporal_interp=True, output_freq=1)
    lon = np.array([4.49, 4.5, 4.51, 4.875, 5.0, 5.125, 5.49, 5.5, 5.51])
    init = make_state(lon, np.full(lon.size, 5.25))
    stats = synth.stats_for(section, case, tmp_path, n_particles=lon.size, planned_steps=1,
                           numerics=numerics)
    field = stats.inputs.fields["dist"]
    entries_at = field.entries_at
    sampled = []

    def record_samples(x, y, idx, out):
        sampled.append(out)
        return entries_at(x, y, idx, out)

    def reject_pick(*args):
        pytest.fail("the picked values must be taken from the shared field cache")

    monkeypatch.setattr(field, "entries_at", record_samples)
    monkeypatch.setattr(field, "pick_at", reject_pick)
    rec = synth.run(case, init, numerics, n_steps=1, stats=stats)["record"].to_arrays()
    x, y = rec["lon"][0], rec["lat"][0]
    assert len(sampled) == 2  # one interpolation per endpoint, shared across items
    assert stats.inputs.labels["band"].nbytes == 0
    values = np.stack([field.at(i, x, y) for i in range(3)])
    np.testing.assert_array_equal(values[0, [1, 4, 7]], [-0.5, 0.0, 0.5])
    assert np.isnan(values[2]).all()
    raw = stats.inputs.labels["segments"].at(stats.inputs.grids["g"].cell_of(x, y)) if segments else None
    dense = stats.item("band").commit()
    want = np.zeros_like(dense["count"].data)
    for entry, row in enumerate(values):
        for p, value in enumerate(row):
            seg = entry if raw is None else raw[entry, p]
            if abs(value) <= 0.5 and seg >= 0:
                side = int(value >= 0)
                label = {"side": side, "label": seg, "2*label+side": 2 * seg + side}[combine]
                want[entry, label] += 1
    np.testing.assert_array_equal(dense["count"].data, want)
    np.testing.assert_array_equal(dense["outside"].data, np.zeros(3, dtype=np.int64))
    snapshot = stats.item("snapshot").commit()
    np.testing.assert_array_equal(snapshot["count"].data.squeeze(), want)
    np.testing.assert_array_equal(snapshot["outside"].data.squeeze(),
                                  lon.size - want.sum(axis=1))
    inside = stats.item("inside").write_open_state()["steps_inside"].data
    np.testing.assert_array_equal(inside.sum(axis=0).reshape(want.shape), want)


def test_band_counts_use_the_moving_step_end(tmp_path):
    section = _inputs(tmp_path)
    case = synth.case_2d(u=6.0)
    numerics = NumericsConfig(dt=3600, integrator="euler", temporal_interp=True, output_freq=1)
    init = make_state(np.array([4.45, 5.42]), np.array([5.25, 5.25]))
    stats = synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=1,
                           numerics=numerics)
    rec = synth.run(case, init, numerics, n_steps=1, stats=stats)["record"].to_arrays()
    field = stats.inputs.fields["dist"]
    before = field.at(0, init.lon, init.lat)
    after = field.at(0, rec["lon"][0], rec["lat"][0])
    np.testing.assert_array_equal(np.abs(before) <= 0.5, [False, True])
    np.testing.assert_array_equal(np.abs(after) <= 0.5, [True, False])
    np.testing.assert_array_equal(stats.item("band").commit()["count"].data[0], [1, 0])


def test_nearest_pixel_equivalence(tmp_path):
    from kelp.statistics.config import parse_statistics
    from kelp.statistics.grids import pix2ang_nest

    section = _inputs(tmp_path, grid="h")
    with xr.open_dataset(tmp_path / "field.nc") as ds:
        f = ds["distance"].values
    expected_map = np.where(np.abs(f) <= 0.5, f >= 0, -1).astype(np.int16)
    xr.Dataset({"labels": (("layer", "cell"), expected_map)},
               coords={"cell": np.arange(12)}).to_netcdf(tmp_path / "labels.nc")
    section["labels"]["map"] = {"grid": "h", "file": "labels.nc", "var": "labels"}
    section["items"].append({"name": "map", "type": "counts", "by": ["label"], "labels": "map"})
    parsed = parse_statistics(section, tmp_path)
    lon, lat = pix2ang_nest(1, np.arange(12))
    stats, state = synth.hand_set(tmp_path, parsed, lon, lat, np.zeros(12, dtype=np.int64))
    stats.update(state, state, 0)
    derived = stats.item("band").commit()
    mapped = stats.item("map").commit()
    np.testing.assert_array_equal(derived["count"].data, mapped["count"].data)
    np.testing.assert_array_equal(derived["count"].data, [[2, 4]])
    np.testing.assert_array_equal(derived["outside"].data, [0])
    np.testing.assert_array_equal(mapped["outside"].data, [6])


@pytest.mark.parametrize("invalid,match", [
    ("field", r"derived.field: unknown field"),
    ("grid", r"derived.entry_labels:.*grid"),
    ("layers", r"derived.entry_labels:.*1 layer.*3 entries"),
    ("zero", r"derived.band_km:.*finite number > 0"),
    ("nan", r"derived.band_km:.*finite number > 0"),
    ("inf", r"derived.band_km:.*finite number > 0"),
    ("combine", r"derived.combine:.*side, label, 2\*label\+side"),
])
def test_configured_band_refusals_before_output(tmp_path, invalid, match):
    import yaml

    section = _inputs(tmp_path)
    derived = section["labels"]["band"]["derived"]
    if invalid == "field":
        derived["field"] = "missing"
    elif invalid in ("grid", "layers"):
        derived["combine"] = "label"
        _entry_labels(section, tmp_path, 1)
        if invalid == "grid":
            section["grids"]["other"] = GRID
            section["labels"]["segments"]["grid"] = "other"
    elif invalid == "combine":
        derived["combine"] = "label+side"
    else:
        derived["band_km"] = {"zero": 0, "nan": float("nan"), "inf": float("inf")}[invalid]
    path = synth.case_2d_yaml(tmp_path, n_steps=4)
    cfg = yaml.safe_load(path.read_text())
    cfg["statistics"] = section
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match=match):
        run_tracking(load_config(path))
    assert not list(tmp_path.glob("*.zarr"))
    assert not (tmp_path / "out.nc").exists()


def _counts(store):
    return read_generation(str(store))["dense"]["band"]["count"][0]


def _merge(paths, out, kind, **kwargs):
    concat_statistics([str(p) for p in paths], str(out), kind=kind, **kwargs)
    return _counts(out)


def test_configured_band_merges(tmp_path):
    section = _inputs(tmp_path)
    cfg = load_config(synth.case_2d_yaml(tmp_path, statistics=section, n_steps=6, n_particles=10))
    uncut = chain.run_legs(cfg, tmp_path / "whole", every=6)["stores"][0]
    pieces = chain.run_legs(cfg, tmp_path / "pieces", every=2)["stores"]
    want = _counts(uncut)
    assert want.sum() > 0
    np.testing.assert_array_equal(_merge(pieces, tmp_path / "legs.zarr", "legs"), want)

    from utils.split_seeds import split_seeds

    shards = split_seeds(cfg.data.inicloud, 2, outdir=tmp_path)
    stores = [chain.run_legs(dataclasses.replace(
        cfg, data=dataclasses.replace(cfg.data, inicloud=str(path))),
        tmp_path / f"part{i}", every=6)["stores"][0] for i, path in enumerate(shards)]
    np.testing.assert_array_equal(_merge(stores, tmp_path / "shards.zarr", "shards"), want)

    other_job = dataclasses.replace(cfg, statistics=dataclasses.replace(cfg.statistics, job=1))
    other = chain.run_legs(other_job, tmp_path / "other", every=6)["stores"][0]
    np.testing.assert_array_equal(_merge([uncut, other], tmp_path / "jobs.zarr", "jobs"), 2 * want)


def test_band_definition_compatibility_and_continuation(tmp_path, capsys):
    from kelp.cli.main import main

    section = _inputs(tmp_path)
    case = synth.case_2d()
    numerics = NumericsConfig(dt=3600, integrator="euler", temporal_interp=True,
                              checkpoint_freq=2)
    state = make_state(np.array([4.5, 5.0, 6.0]), np.full(3, 5.25))
    store, restart, other_store = (tmp_path / n for n in ("count.zarr", "restart.nc", "other.zarr"))

    def stats(out, *, start=0, payload=None, cont=False):
        return synth.stats_for(section, case, tmp_path, n_particles=3, planned_steps=4,
                               numerics=numerics, output_path=str(out), start_step_i=start,
                               restart=payload, continue_store=cont)

    uncut = stats(tmp_path / "whole.zarr")
    synth.run(case, state, numerics, n_steps=4, stats=uncut)
    first = stats(store)
    synth.run(case, state, numerics, n_steps=2, stats=first,
              checkpoint_freq=2, restart_path=str(restart))
    saved = load_restart(str(restart))
    path = synth.case_2d_yaml(tmp_path, statistics=section, n_steps=4)
    assert main(["info", str(path)]) == 0
    assert "labels.band: derived from field dist, band 0.5 km, combine side" in capsys.readouterr().out

    section["labels"]["band"]["derived"]["band_km"] = 0.75
    other = stats(other_store)
    synth.run(case, state, numerics, n_steps=4, stats=other)
    assert first.compat["statistics"]["sha256"] != other.compat["statistics"]["sha256"]
    assert first.compat["provenance"]["sha256"] != other.compat["provenance"]["sha256"]
    with pytest.raises(ValueError, match="statistics|provenance"):
        _merge([store, other_store], tmp_path / "refused.zarr", "legs")

    def resume(s):
        synth.run(case, saved["state"], numerics, n_steps=2, start_step_i=2,
                  sim_time_start=7200.0, stats=s, checkpoint_freq=2, restart_path=str(restart))

    with pytest.raises(ValueError, match="statistics|provenance"):
        resume(stats(store, start=2, payload=saved["statistics"], cont=True))
    section["labels"]["band"]["derived"]["band_km"] = 0.5
    resume(stats(store, start=2, payload=saved["statistics"], cont=True))
    np.testing.assert_array_equal(_counts(store), _counts(tmp_path / "whole.zarr"))
    root = read_generation(str(store))["root_attrs"]
    prov = json.loads(root["input_provenance"])["labels.band"]
    assert prov["derived"] == {"field": "dist", "entry_labels": None, "band_km": 0.5,
                               "combine": "side"}
    assert read_generation(str(store))["item_attrs"]["band"]["derived_label_sha256"] == {
        "band": prov["sha256"],
    }


def test_weighted_derived_band_outside_and_python_fallback(tmp_path):
    from kelp.statistics.grids import _NO_SEGMENT_LABELS, _band_labels_kernel
    from kelp.statistics.items import _add_label_layers

    section = _inputs(tmp_path, combine="2*label+side")
    _entry_labels(section, tmp_path, 3)
    section["age_bins"] = {"a": {"every_days": 0.125, "max_days": 0.25}}
    section["weights"] = {"quantum": 1.0}
    section["items"] = [{
        "name": "band", "type": "counts", "by": ["age", "label"],
        "age_bins": "a", "labels": "band", "weighted": True,
    }]
    lon = np.array([4.49, 4.5, 4.875, 5.0, 5.25, 5.5, 5.51])
    lat = np.full(lon.size, 5.25)
    weights = np.array([5.0, -3.0, 7.0, 11.0, -2.0, 13.0, 17.0])
    release = np.zeros(lon.size, dtype=np.int64)
    stats, state = synth.hand_set(tmp_path, section, lon, lat, release, n_steps=9,
                                  particle_weights=weights)
    # step 0: age bin 0 (in-range); step 6: age = 7 h > 6 h -> age bin -1 (outside)
    stats.update(state, state, 0)
    stats.update(state, state, 6)
    dense = {k: v.data for k, v in stats.item("band").commit().items()}

    field = stats.inputs.fields["dist"]
    vals = np.stack([field.at(e, lon, lat) for e in range(3)])
    segs = stats.inputs.labels["segments"].at(stats.inputs.grids["g"].cell_of(lon, lat))
    want = {k: np.zeros_like(v) for k, v in dense.items()}
    for age_idx in (0, -1):
        for e in range(3):
            for p in range(lon.size):
                v = vals[e, p]
                seg = int(segs[e, p])
                if abs(v) <= 0.5 and seg >= 0:
                    lab = 2 * seg + int(v >= 0.0)
                    if age_idx < 0:
                        want["outside"][e] += 1
                        want["outside_weight"][e] += int(weights[p])
                    else:
                        want["count"][age_idx, e, lab] += 1
                        want["weight"][age_idx, e, lab] += int(weights[p])
    for k in want:
        np.testing.assert_array_equal(dense[k], want[k], err_msg=k)
    assert want["outside"].sum() > 0
    assert want["count"].sum() > 0

    # Pure-Python fallback matches compiled kernels bit-for-bit
    py_band = getattr(_band_labels_kernel, "py_func", _band_labels_kernel)
    out_jit = np.empty(vals.shape, dtype=np.int32)
    out_py = np.empty(vals.shape, dtype=np.int32)
    _band_labels_kernel(vals, segs, 0.5, 2, out_jit)
    py_band(vals, segs, 0.5, 2, out_py)
    np.testing.assert_array_equal(out_jit, out_py)

    py_add = getattr(_add_label_layers, "py_func", _add_label_layers)
    sel = np.arange(lon.size, dtype=np.int64)
    flat = np.array([0, 0, -1, 0, 0, -1, 0], dtype=np.int64)
    q = weights.astype(np.int64)
    shape = (2, 3, int(stats.inputs.labels["band"].n_labels))
    s_lay = shape[2]
    for use_vals in (vals, None):
        c_j = np.zeros(int(np.prod(shape)), dtype=np.int64)
        o_j = np.zeros(3, dtype=np.int64)
        w_j = np.zeros_like(c_j)
        ow_j = np.zeros_like(o_j)
        c_p, o_p, w_p, ow_p = c_j.copy(), o_j.copy(), w_j.copy(), ow_j.copy()
        lab_in = segs if use_vals is None else _NO_SEGMENT_LABELS
        _add_label_layers(c_j, o_j, w_j, ow_j, sel, lab_in, flat, s_lay, 1, q, use_vals, 0.5, 2, True)
        py_add(c_p, o_p, w_p, ow_p, sel, lab_in, flat, s_lay, 1, q, use_vals, 0.5, 2, True)
        np.testing.assert_array_equal(c_j, c_p)
        np.testing.assert_array_equal(o_j, o_p)
        np.testing.assert_array_equal(w_j, w_p)
        np.testing.assert_array_equal(ow_j, ow_p)


@pytest.mark.parametrize("weighted", [False, True])
def test_snapshots_with_derived_band_counts_unmatched_in_outside(tmp_path, weighted):
    """Snapshots with a derived band preserve the at-age denominator in ``outside``."""
    from kelp.statistics.read import open_statistics

    sub = tmp_path / ("w" if weighted else "u")
    sub.mkdir()
    section = _inputs(sub, combine="side")
    case = synth.case_2d(n_time=6)
    # 6 live particles: some fall inside the 0.5 km band, others are out of band (or NaN layer)
    lon = np.array([4.3, 4.4, 4.5, 4.6, 4.7, 5.05], dtype=np.float64)
    lat = np.array([4.3, 4.3, 4.3, 4.3, 4.3, 5.05], dtype=np.float64)
    weights = np.array([2, 3, 5, 7, 11, 13], dtype=np.int64) if weighted else None
    if weighted:
        section["weights"] = {"quantum": 1.0}
    section["items"] = [{
        "name": "snap", "type": "snapshots", "by": ["label"],
        "labels": "band", "ages_days": [synth.FILE_DT / 86400.0],
        "weighted": weighted,
    }]
    stats, state = synth.hand_set(
        sub, section, lon, lat, np.zeros(lon.size, dtype=np.int64), n_steps=2,
        particle_weights=weights.astype(np.float64) if weighted else None,
    )
    stats.update(state, state, 0)
    dense = {k: v.data for k, v in stats.item("snap").commit().items()}
    # Every layer's denominator (count + outside + ended) must equal all 6 particles
    # Dims: count (layer, label, snapshot_age), outside (snapshot_age, layer), ended (snapshot_age, end_state)
    ended = int(dense["ended"][0].sum())
    per_layer_count = dense["count"][:, :, 0].sum(axis=1)
    per_layer_outside = dense["outside"][0]
    np.testing.assert_array_equal(per_layer_count + per_layer_outside + ended,
                                  np.full(3, lon.size, dtype=np.int64))
    assert int(per_layer_outside.sum()) > 0
    if weighted:
        ended_w = int(dense["ended_weight"][0].sum())
        per_layer_w = dense["weight"][:, :, 0].sum(axis=1)
        per_layer_ow = dense["outside_weight"][0]
        np.testing.assert_array_equal(per_layer_w + per_layer_ow + ended_w,
                                      np.full(3, int(weights.sum()), dtype=np.int64))
        assert int(per_layer_ow.sum()) > 0


@pytest.mark.parametrize("weighted", [False, True])
def test_failures_outside_a_derived_band_are_counted_in_outside(tmp_path, weighted):
    """A particle that strands where the field is beyond the band is a loss all the same: it goes to
    ``outside`` of each layer, as with labels from a file. Red when ``failures`` skips it as ``counts`` does."""
    section = _inputs(tmp_path, combine="side")
    if weighted:
        section["weights"] = {"quantum": 1.0}
    section["items"] = [{"name": "lost", "type": "failures", "by": ["label"], "labels": "band",
                         "weighted": weighted}]
    lon = np.array([4.3, 4.9, 5.1, 6.2, 4.8])
    lat = np.array([4.3, 4.9, 6.3, 6.2, 5.2])
    weights = np.array([2.0, 3.0, 5.0, 7.0, 11.0])
    stats, state = synth.hand_set(tmp_path, section, lon, lat, np.zeros(lon.size, dtype=np.int64),
                                  n_steps=2, particle_weights=weights if weighted else None)
    after = state.replace(status=np.array([2, 2, 2, 3, 1], dtype=state.status.dtype))
    stats.update(state, after, 0)
    dense = {k: v.data for k, v in stats.item("lost").commit().items()}
    layers = dense["outside"].size
    per_layer = dense["count"].reshape(layers, -1).sum(axis=1)
    np.testing.assert_array_equal(per_layer + dense["outside"], np.full(layers, 4))
    # layer 0 (x - 5): 4.9 and 5.1 lie in the band of 0.5; layer 2 has no value anywhere
    np.testing.assert_array_equal(dense["outside"], [2, 3, 4])
    if weighted:
        per_layer = dense["weight"].reshape(layers, -1).sum(axis=1)
        np.testing.assert_array_equal(per_layer + dense["outside_weight"], np.full(layers, 17))
