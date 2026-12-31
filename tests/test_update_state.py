"""Stage 2 of the step: the passive samples, the ``update_state`` kernels, ``restart=False``
properties and record-scope integer properties.

The runs are configured 3-D z-level runs on the synthetic FESOM2 case of
``tests/_column_runs`` (nodes on a 5 x 5 grid around (5, 5), levels 0, 10, 25,
50, 100 m, hourly records) with a ``cf_latlon`` auxiliary stream written here,
whose field is linear in longitude, latitude and time (:func:`_field_value`),
so its bilinear value at a point is known without the sampler.  The modules
are ``tests/_update_probe`` (every fixed input echoed into a property) and
``tests/_stage2_modules`` (integer record properties; a passive field read by
a column term and a post_step kernel).
"""
from __future__ import annotations

import datetime as _dt
import io
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from tests._info_refusal import refusal
from tests import _column_runs as cr
from tests import _resume_helpers as rh
from tests._stage2_modules import BedProbe, FieldReader, PhaseModule
from tests._update_probe import UpdateProbe, UpdateProbeFrozen

#: the epoch and calendar of the z-level case (tests/_gen_golden_stores._cf_time)
EPOCH = "seconds since 2001-01-31 00:00:00"
CALENDAR = "proleptic_gregorian"
H = 3600.0
LEVELS = (0.0, 10.0, 25.0, 50.0, 100.0)


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(monkeypatch):
    """No ``KELP_GENERATED_DIR``: each run writes its drivers into its own folder."""
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)


@pytest.fixture
def modules(monkeypatch):
    """The test modules registered for the duration of a test."""
    from kelp.engine import registry
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    for cls in (UpdateProbe, UpdateProbeFrozen, PhaseModule, FieldReader, BedProbe):
        registry.register_module(cls)


def _field_value(t, lon, lat):
    """The stream field at run-clock time ``t`` (s) and the geographic ``(lon, lat)``."""
    return 100.0 + 3.0 * np.asarray(lon) - 2.0 * np.asarray(lat) + 0.5 * (np.asarray(t) / H)


def _stream(path: Path, var: str, n_hours: int) -> str:
    """A cf_latlon file of the field :func:`_field_value` named ``var``, hourly from the
    epoch, on a 0.5-degree grid from 2 to 8 degrees."""
    lon = np.arange(2.0, 8.01, 0.5)
    lat = np.arange(2.0, 8.01, 0.5)
    t = np.arange(n_hours, dtype=np.float64) * H
    vals = _field_value(t[:, None, None], lon[None, None, :], lat[None, :, None])
    xr.Dataset({var: (("time", "lat", "lon"), vals, {"units": "W m-2"})},
               coords={"time": ("time", t, {"units": EPOCH, "calendar": CALENDAR}),
                       "lat": ("lat", lat, {"units": "degrees_north"}),
                       "lon": ("lon", lon, {"units": "degrees_east"})}).to_netcdf(path)
    return str(path)


def _seed_file(path: Path, rows, offset=None) -> Path:
    text = "" if offset is None else f"# kelp particle_offset {int(offset)}\n"
    text += "".join(" ".join(repr(float(x)) for x in row) + "\n" for row in rows)
    path.write_text(text)
    return path


def _case(tmp: Path, *, modules_cfg, seeds=None, offset=None, n_steps=6, dt=1800.0,
          stream=("ocean", "swr"), integrator="rk2", rotation=None, depth=None, eta=None,
          output="out.nc", numerics=None, mode=None, time_=None, n_time=12, zero_w=False):
    """The YAML of a 3-D z-level run in ``tmp`` with the stream ``stream`` (name, variable)."""
    tmp.mkdir(parents=True, exist_ok=True)
    mesh, data = cr.zlevel_case(tmp, n_time=n_time, depth=depth, eta=eta)
    if zero_w:
        ds = xr.load_dataset(data)
        ds["w"] = ds["w"] * 0.0
        data.unlink()
        ds.to_netcdf(data)
    seeds = cr.SEEDS[:4] if seeds is None else seeds
    seed_path = _seed_file(tmp / "seeds.dat", seeds, offset)
    num = {"dt": float(dt)}
    num.update(numerics or {})
    cfg = cr.config(tmp, mesh, data, seeds=seed_path, integrator=integrator,
                    modules=modules_cfg, n_steps=n_steps, numerics=num, mode=mode,
                    output=output, time_=time_)
    doc = yaml.safe_load(cfg.read_text())
    name, var = stream
    if name is not None:
        doc["data"]["aux_streams"] = {name: {
            "reader": "cf_latlon", "path": _stream(tmp / f"{name}.nc", var, n_time + 2),
            "variables": {var: var}, "time_averaging": "instant"}}
    if rotation is not None:
        doc["mesh"]["rotation"] = rotation
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    return cfg


def _run(cfg: Path):
    """Run ``cfg`` uncut in resume mode; the trajectory arrays (``load_trajectories``)."""
    from kelp.writers import load_trajectories
    with redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = cr.run(cfg)
    return load_trajectories(str(out["traj"])), out


def _days_since_j2000(t):
    """``JD - 2451545.0`` of the run-clock time ``t`` (s since the epoch), by datetime."""
    base = (_dt.datetime(2001, 1, 31) - _dt.datetime(2000, 1, 1, 12)).total_seconds()
    return (base + np.asarray(t, dtype=np.float64)) / 86400.0


def _start_values(traj, name, seeds):
    """The step-start value of ``name`` (``lon``, ``lat``, ``z``) of every record: the
    previous record's, the seed for record 0."""
    rec = np.asarray(traj[name], dtype=np.float64)
    col = {"lon": 0, "lat": 1, "z": 2}[name]
    first = np.array([row[col] for row in seeds], dtype=np.float64)
    return np.concatenate([first[:, None], rec[:, :-1]], axis=1)


# ---------------------------------------------------------------------------
# 1. the fixed inputs
# ---------------------------------------------------------------------------

def test_update_state_inputs(tmp_path, modules):
    """The probe copies every fixed input into float64 record properties.

    ``t`` is the step start, ``dt`` is ``|numerics.dt|``, ``lon_geo``/``lat_geo`` the
    un-rotated step-start position under ``mesh.rotation: fesom2``, ``n_j2000`` equals
    ``days_since_j2000`` at ``t``, ``pid`` the global id with the shard offset, and the
    field the bilinear value at the step start with ``field_ok`` 1.  Mutants: passive
    sample at the step end -> red; ``update_state`` after the integrator -> red (the
    property sees the moved position)."""
    seeds = cr.SEEDS[:4]
    cfg = _case(tmp_path, modules_cfg={"update_probe": {"var": "swr", "geo": True}},
                seeds=seeds, offset=100, rotation="fesom2")
    traj, out = _run(cfg)
    n_p, n_rec = np.asarray(traj["lon"]).shape
    assert n_rec == 6
    k = np.arange(n_rec, dtype=np.float64)[None, :] + np.zeros((n_p, 1))
    t = k * 1800.0
    np.testing.assert_array_equal(traj["up_t"], t)
    np.testing.assert_array_equal(traj["up_g"], k)
    np.testing.assert_array_equal(traj["up_dt"], np.full((n_p, n_rec), 1800.0))
    np.testing.assert_array_equal(traj["up_time_dir"], np.ones((n_p, n_rec)))
    np.testing.assert_array_equal(traj["up_age"], t)
    np.testing.assert_array_equal(traj["up_status"], np.ones((n_p, n_rec)))
    np.testing.assert_array_equal(traj["up_pid"], 100.0 + np.arange(n_p)[:, None] + 0 * k)
    np.testing.assert_array_equal(traj["up_module_id"], np.full((n_p, n_rec), 91.0))
    np.testing.assert_allclose(traj["up_n_j2000"], _days_since_j2000(t), rtol=0, atol=1e-9)
    # the geographic step-start position: the output (geographic) of the previous record
    lon0 = _start_values(traj, "lon", seeds)
    lat0 = _start_values(traj, "lat", seeds)
    np.testing.assert_allclose(traj["up_lon_geo"], lon0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(traj["up_lat_geo"], lat0, rtol=0, atol=1e-9)
    # the tracking frame is rotated: lon differs from lon_geo
    assert np.abs(np.asarray(traj["up_lon"]) - lon0).max() > 1.0
    np.testing.assert_allclose(traj["up_field"], _field_value(t, lon0, lat0),
                               rtol=1e-12, atol=0)
    import netCDF4
    with netCDF4.Dataset(str(out["traj"])) as ds:
        missing = np.asarray(ds.variables["up_missing"][:])
    np.testing.assert_array_equal(missing, np.zeros(n_p, dtype=np.int32))
    np.testing.assert_array_equal(traj["up_phase"], np.ones((n_p, n_rec), dtype=np.uint8))


# ---------------------------------------------------------------------------
# 2. layer and layer_dz
# ---------------------------------------------------------------------------

def _reference_layer(z, bed, levels=LEVELS):
    """The layer of the run's 3-D step, from the table: 0 at or above the surface; the
    deepest layer whose lower interface lies at or above the bed, at or below that
    interface or the bed; else the layer ``k`` with ``levels[k] <= z < levels[k + 1]``."""
    levels = np.asarray(levels, dtype=np.float64)
    if z <= levels[0]:
        return 0
    deepest = len(levels) - 2
    for k in range(len(levels) - 1):
        if levels[k + 1] > bed:
            deepest = max(k - 1, 0)
            break
    if z >= bed or z >= levels[deepest + 1]:
        return deepest
    for k in range(deepest + 1):
        if z < levels[k + 1]:
            return k
    return deepest


def test_layer_and_layer_dz(tmp_path, modules):
    """``layer`` and ``layer_dz`` at the step start: table 0, 10, 25, 50, 100 m, bed at
    80 m.  ``z = 0`` -> 0, 10 m; ``z = 12`` -> 1, 15 m; ``z = 25`` (an interface) -> 2,
    25 m; a particle at the bed (80 m) -> 2, 25 m, the deepest layer whose lower
    interface lies above the bed; each equal to ``find_layers`` and the table difference.
    Mutant: a half-open search without the bed clamp -> red on the bed particle (3)."""
    from kelp.numerics.vertical import find_layers
    seeds = [(4.6, 4.8, 0.0), (5.2, 5.1, 12.0), (4.9, 5.3, 25.0), (5.4, 4.7, 80.0)]
    cfg = _case(tmp_path, modules_cfg={"update_probe": {"var": "swr", "layers": True,
                                                        "post": False}},
                seeds=seeds, n_steps=2, depth=lambda lon, lat: np.full(np.shape(lon), 80.0))
    traj, _ = _run(cfg)
    z0 = np.asarray(traj["up_z"])[:, 0]
    np.testing.assert_array_equal(z0, [0.0, 12.0, 25.0, 80.0])
    layer = np.asarray(traj["up_layer"])[:, 0]
    dz = np.asarray(traj["up_layer_dz"])[:, 0]
    np.testing.assert_array_equal(layer, [0.0, 1.0, 2.0, 2.0])
    np.testing.assert_array_equal(dz, [10.0, 15.0, 25.0, 25.0])
    ref = [_reference_layer(z, 80.0) for z in z0]
    np.testing.assert_array_equal(layer, ref)
    lv = np.asarray(LEVELS)
    got = find_layers(lv, z0, np.zeros(4, dtype=np.int32), np.array([80.0]), np.ones(4, bool))
    np.testing.assert_array_equal(layer, got)
    np.testing.assert_array_equal(dz, lv[got + 1] - lv[got])


def test_layer_and_layer_dz_delayed_release(tmp_path, modules):
    """A particle released after the run's start gets the layer of its own step-start
    nearest node on its first step, as one released at the start does: two particles
    at (4.6, 4.8, 45 m), bed 80 m there and 20 m in the north-east corner of the mesh,
    one released at 0 s and one at 1800 s (step 1).  Both read layer 2, 25 m on their
    first step; the delayed particle's dormant record holds no value.  Mutant: the
    carried nearest node of a particle not yet moved (-1) -> the delayed particle reads
    the bed of the last mesh node (20 m), layer 0, 10 m."""
    seeds = [(4.6, 4.8, 45.0, 0.0), (4.6, 4.8, 45.0, 1800.0)]
    cfg = _case(tmp_path, modules_cfg={"update_probe": {"var": "swr", "layers": True,
                                                        "post": False}},
                seeds=seeds, n_steps=3,
                depth=lambda lon, lat: np.where(np.asarray(lon) + np.asarray(lat) > 11.2,
                                                20.0, 80.0))
    traj, _ = _run(cfg)
    layer = np.asarray(traj["up_layer"])
    dz = np.asarray(traj["up_layer_dz"])
    z = np.asarray(traj["up_z"])
    # the first active step of each particle: step 0 for the first, step 1 for the second
    assert z[0, 0] == 45.0 and z[1, 1] == 45.0
    assert np.isnan(layer[1, 0]) and np.isnan(dz[1, 0])
    np.testing.assert_array_equal([layer[0, 0], layer[1, 1]], [2.0, 2.0])
    np.testing.assert_array_equal([dz[0, 0], dz[1, 1]], [25.0, 25.0])
    assert _reference_layer(45.0, 80.0) == 2


def test_on_bed(tmp_path, modules):
    """``on_bed`` of the first step: 1 at the bed (80 m) and below it, 0 a metre above; the same
    for particles released a step later, which carry no nearest node yet, and at the 20 m bed of
    the north-east corner.  Mutants: the carried node of a particle not yet moved (-1: the last
    node, bed 20 m) -> 1 at 79 m; ``z > bed`` -> 0 at the bed; the deepest level (100 m) for the
    bed -> 0."""
    here = [(4.6, 4.8, z, t) for t in (0.0, 1800.0) for z in (80.0, 79.0, 85.0)]
    seeds = here + [(5.9, 5.9, 20.0, 0.0), (5.9, 5.9, 19.0, 1800.0)]
    cfg = _case(tmp_path, modules_cfg={"bed_probe": {}}, seeds=seeds, n_steps=2,
                stream=(None, None),
                depth=lambda lon, lat: np.where(np.asarray(lon) + np.asarray(lat) > 11.2,
                                                20.0, 80.0))
    traj, _ = _run(cfg)
    first = np.array([int(row[3] / 1800.0) for row in seeds])
    got = np.asarray(traj["bp_on_bed"])[np.arange(len(seeds)), first]
    np.testing.assert_array_equal(got, [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0])


def test_on_bed_of_a_held_particle(tmp_path, modules):
    """Grains that sink onto an uneven bed (another depth at every node) and are carried along it:
    a grain the column step holds on the bed at the end of a step is on it at the start of the
    next one, whichever column it has moved into; one that came over a deeper column and has not
    reached its bed yet is not.  The bed is that of the element (the shallowest of its nodes, the
    mesh gives none), searched from the node nearest in a brute-force search.

    Mutant: the bed of the element the grain had one step earlier -> red."""
    from kelp.core.mesh import find_containing_elements
    from tests._gen_golden_3d import _run_mesh

    def depth(lon, lat):
        return 45.0 + 22.0 * np.sin(5.0 * np.asarray(lon)) * np.cos(7.0 * np.asarray(lat))
    seeds = [(x, y, 20.0) for x in np.linspace(4.4, 5.6, 10) for y in np.linspace(4.4, 5.6, 10)]
    sink = {"w_sink": {"source": "constant", "value": 0.0012}, "surface_outcome": "clamp_alive",
            "bed_outcome": "clamp_alive"}
    cfg = _case(tmp_path, modules_cfg={"bed_probe": {}, "buoyancy": sink}, seeds=seeds,
                n_steps=40, n_time=24, stream=(None, None), depth=depth)
    traj, _ = _run(cfg)
    mesh = _run_mesh(depth)
    lon, lat, z = (np.asarray(traj[k]) for k in ("lon", "lat", "z"))
    x, y, d = np.deg2rad(mesh.nodes_lon), np.deg2rad(mesh.nodes_lat), np.asarray(mesh.depth)
    a, b = np.deg2rad(lon)[..., None], np.deg2rad(lat)[..., None]
    node = np.argmax(np.sin(b) * np.sin(y) + np.cos(b) * np.cos(y) * np.cos(a - x), axis=-1)
    alive = np.asarray(traj["status"])[:, 1:] == 1
    on = np.asarray(traj["bp_on_bed"])[:, 1:]
    elem, found = find_containing_elements(mesh, lon.ravel(), lat.ravel(), node.ravel().astype(np.int32))
    assert found.all()
    elem = elem.reshape(lon.shape)
    held = z == np.nextafter(d[mesh.elem_nodes[elem]].min(axis=-1), 0.0)
    np.testing.assert_array_equal(on[alive], held[:, :-1][alive])
    change = (elem[:, 1:-1] != elem[:, :-2]) & alive[:, 1:]
    assert (change & held[:, 1:-1]).sum() > 5 and (change & held[:, :-2] & ~held[:, 1:-1]).sum() > 5


def test_on_bed_is_formed_only_when_read(tmp_path, modules, monkeypatch):
    """A kernel that reads the layer but not ``on_bed`` has no such argument in its driver, and
    the bed is not looked up.  Mutant: ``on_bed`` formed in every run -> red."""
    from kelp.engine.column import UpdateStep

    def never(*args):
        raise AssertionError("on_bed formed for a kernel that does not read it")
    monkeypatch.setattr(UpdateStep, "_bed_array", never)
    drivers = {}
    none = (None, None)
    for name, section, stream in (
            ("update_probe", {"var": "swr", "layers": True, "post": False}, ("ocean", "swr")),
            ("phase_mod", {}, none)):
        cfg = _case(tmp_path / name, modules_cfg={name: section}, n_steps=1, stream=stream)
        _run(cfg)
        drivers[name] = "".join(p.read_text() for p in cfg.parent.rglob("*.py"))
        assert "def drive(" in drivers[name] and "on_bed" not in drivers[name]
    with pytest.raises(AssertionError, match="on_bed formed"):
        _run(_case(tmp_path / "bed", modules_cfg={"bed_probe": {}}, n_steps=1, stream=none))


# ---------------------------------------------------------------------------
# 3. random draws
# ---------------------------------------------------------------------------

def _concat(shards, out):
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "utils"))
    try:
        from concat_trajectories import concat_trajectories
    finally:
        sys.path.pop(0)
    concat_trajectories([str(s) for s in shards], str(out))
    return out


def test_update_state_draws(tmp_path, modules):
    """Stream 1 of the update_state kernel and stream 2 of the post_step kernel differ at
    the same key; two shards give the bytes of one run; 1 and several threads agree; the
    FREEZE_STATE twin draws nothing backward and names itself in
    ``backward_frozen_modules``.  Mutant: the draw keyed by the local particle index ->
    red (the shards differ)."""
    import numba
    from kelp.writers import load_trajectories
    seeds = cr.SEEDS[:4]
    probe = {"update_probe": {"var": "swr"}}
    one, _ = _run(_case(tmp_path / "one", modules_cfg=probe, seeds=seeds, output="out.zarr"))
    draw, post = np.asarray(one["up_draw"]), np.asarray(one["up_post_draw"])
    assert np.all((draw > 0) & (draw < 1)) and np.all((post > 0) & (post < 1))
    assert not np.any(draw == post)
    # two shards
    shard_out = []
    for j, (lo, hi) in enumerate(((0, 2), (2, 4))):
        _t, o = _run(_case(tmp_path / f"s{j}", modules_cfg=probe, seeds=seeds[lo:hi],
                           offset=lo, output="out.zarr"))
        shard_out.append(o["traj"])
    merged = load_trajectories(str(_concat(shard_out, tmp_path / "merged.zarr")))
    for name in ("up_draw", "up_post_draw", "up_pid", "lon", "z"):
        np.testing.assert_array_equal(merged[name], one[name], err_msg=name)
    # threads
    full = numba.config.NUMBA_NUM_THREADS
    try:
        numba.set_num_threads(1)
        serial, _ = _run(_case(tmp_path / "t1", modules_cfg=probe, seeds=seeds,
                               output="out.zarr"))
    finally:
        numba.set_num_threads(full)
    np.testing.assert_array_equal(serial["up_draw"], one["up_draw"])
    np.testing.assert_array_equal(serial["up_post_draw"], one["up_post_draw"])
    # backward: the frozen twin's update_state kernel is skipped
    cfg = _case(tmp_path / "bwd", modules_cfg={"update_probe_frozen": {"var": "swr"}},
                seeds=seeds, n_steps=4, mode={"time_dir": -1.0}, time_={"start_time_idx": 8})
    bwd, out = _run(cfg)
    np.testing.assert_array_equal(bwd["upf_draw"], np.zeros_like(bwd["upf_draw"]))
    np.testing.assert_array_equal(bwd["upf_t"], np.zeros_like(bwd["upf_t"]))
    np.testing.assert_array_equal(bwd["upf_phase"], np.full(np.shape(bwd["upf_phase"]), 255,
                                                            dtype=np.uint8))
    assert np.all(np.asarray(bwd["upf_post_draw"]) > 0)
    import netCDF4
    with netCDF4.Dataset(str(out["traj"])) as ds:
        assert ds.getncattr("backward_frozen_modules") == "update_probe_frozen"


# ---------------------------------------------------------------------------
# 4. statuses and the stored flag
# ---------------------------------------------------------------------------

def _beach_case(tmp, statuses):
    from tests._gen_golden_stores import _BEACH_ETA, _BEACH_SEEDS, _strip_depth
    return _case(tmp, modules_cfg={"update_probe": {"var": "swr", "statuses": statuses,
                                                    "post": False}},
                 seeds=_BEACH_SEEDS, n_steps=12, dt=3600.0, depth=_strip_depth,
                 eta=_BEACH_ETA, n_time=len(_BEACH_ETA),
                 numerics={"beaching": {"enabled": True,
                                        "criteria": ["depth", "coastal_element"],
                                        "depth_min": 0.3, "use_eta": True,
                                        "resuspension": "auto", "min_wet_steps": 1}})


def test_update_state_skips_beached_and_records_fill(tmp_path, modules):
    """A kernel with the default statuses (``ALIVE``) leaves a particle BEACHED at the step
    start unchanged, and its restart=False uint8 record holds the fill 255 there; with
    the statuses (ALIVE, BEACHED) it runs and the record holds its value.  Mutant: the
    stored flag ignored -> red (the record holds the kept value)."""
    from kelp.core.particles import ParticleStatus as S
    traj, _ = _run(_beach_case(tmp_path / "alive", ["ALIVE"]))
    st = np.asarray(traj["status"])
    start = np.concatenate([np.full((st.shape[0], 1), int(S.ALIVE)), st[:, :-1]], axis=1)
    beached = start == int(S.BEACHED)
    alive = start == int(S.ALIVE)
    assert beached.sum() >= 3, st
    phase = np.asarray(traj["up_phase"])
    assert phase.dtype == np.uint8
    np.testing.assert_array_equal(phase[beached], 255)
    np.testing.assert_array_equal(phase[alive], 1)
    t = np.asarray(traj["up_t"])
    prev = np.concatenate([np.zeros((t.shape[0], 1)), t[:, :-1]], axis=1)
    np.testing.assert_array_equal(t[beached], prev[beached])
    both, _ = _run(_beach_case(tmp_path / "both", ["ALIVE", "BEACHED"]))
    st2 = np.asarray(both["status"])
    start2 = np.concatenate([np.full((st2.shape[0], 1), int(S.ALIVE)), st2[:, :-1]], axis=1)
    on = (start2 == int(S.BEACHED)) | (start2 == int(S.ALIVE))
    assert (start2 == int(S.BEACHED)).sum() >= 3
    np.testing.assert_array_equal(np.asarray(both["up_phase"])[on], 1)
    k = np.arange(st2.shape[1], dtype=np.float64)[None, :] * 3600.0 + np.zeros((st2.shape[0], 1))
    np.testing.assert_array_equal(np.asarray(both["up_t"])[on], k[on])


# ---------------------------------------------------------------------------
# 5. restart=False and resumed runs
# ---------------------------------------------------------------------------

def test_restart_false_resume_bytes(tmp_path, modules):
    """One particle released at step 0, one at step 2, a record per step: record 0 holds
    the step-0 value of the first particle and the fill 255 for the second; a run cut by
    ``--stop-every 3`` and resumed gives the bytes of the uncut run; the restart holds no
    variable of the property, and a resumed start gives it its initial value.  Mutants:
    the restart filter removed -> red (``restart_extra_up_phase`` appears); build_extras
    asking for it -> red (the resume refuses)."""
    from kelp.core.properties import build_extras
    from kelp.writers import load_restart
    seeds = [(4.6, 4.8, 20.0, 0.0), (5.2, 5.1, 30.0, 2 * 3600.0)]
    probe = {"update_probe": {"var": "swr", "post": False}}
    run = tmp_path / "run"
    cfg = _case(run, modules_cfg=probe, seeds=seeds, n_steps=7, dt=3600.0)
    traj, out = _run(cfg)
    phase = np.asarray(traj["up_phase"])
    assert phase[0, 0] == 1 and phase[1, 0] == 255 and phase[1, 1] == 255
    assert phase[1, 2] == 1
    ref = tmp_path / "ref"
    rh.move_outputs(run, ref)
    with redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rcs = rh.jobs(cfg, (), extra=["--stop-every", "3"])
    assert rcs[0] == 75 and rcs[-1] == 0 and len(rcs) >= 2
    rh.assert_runs_equal(run, ref)
    import netCDF4
    with netCDF4.Dataset(str(run / Path(out["restart"]).name)) as ds:
        names = list(ds.variables)
    assert not [n for n in names if "up_phase" in n], names
    assert "restart_extra_up_missing" in names
    rs = load_restart(str(run / Path(out["restart"]).name))["state"]
    assert "up_phase" not in rs.extras
    spec = next(s for s in UpdateProbe.parse_config({"var": "swr", "post": False}).properties()
                if s.name == "up_phase")
    got = build_extras((spec,), 2, given={}, resumed=True)
    np.testing.assert_array_equal(got["up_phase"], np.zeros(2, dtype=np.uint8))


# ---------------------------------------------------------------------------
# 6. integer record output
# ---------------------------------------------------------------------------

def _phase_case(tmp, output, **kw):
    seeds = [(4.6, 4.8, 20.0, 0.0), (5.2, 5.1, 30.0, 2 * 3600.0), (4.9, 5.3, 45.0, 0.0)]
    return _case(tmp, modules_cfg={"phase_mod": kw.pop("settings", {})}, seeds=seeds,
                 stream=(None, None), n_steps=5, dt=3600.0, output=output, **kw)


def _attrs(path, name):
    """``(dtype, fill, attrs)`` of the record variable ``name`` of a store."""
    if str(path).endswith(".zarr"):
        import zarr
        arr = zarr.open_group(str(path), mode="r")[name]
        return np.dtype(arr.dtype), np.asarray(arr.fill_value).item(), dict(arr.attrs)
    import netCDF4
    with netCDF4.Dataset(str(path)) as ds:
        v = ds.variables[name]
        attrs = {k: v.getncattr(k) for k in v.ncattrs()}
        return np.dtype(v.dtype), np.asarray(attrs.pop("_FillValue")).item(), attrs


@pytest.mark.parametrize("output", ["out.nc", "out.zarr"])
@pytest.mark.parametrize("f32", [False, True])
def test_integer_record_output(tmp_path, modules, output, f32):
    """A uint8 ``restart=False`` property with flags written by an update_state kernel
    resolves and is written as uint8 with ``_FillValue = 255``, ``flag_values = [0, 1]``
    and ``flag_meanings = "night day"``, on NetCDF and Zarr, also under
    ``numerics.output_float32``; int8 (fill -127) and int32 (fill -2147483647) likewise;
    an int64 value ``2**53 - 1`` (the bound of an int64 property is ``2**53``) comes back exactly; the
    rows of a particle not yet released hold the fill.  Mutants: fill 0 -> red; a float32 cast
    in the record path (2**53 - 1 -> 2**53) -> red; a float cast in the dormant mask -> red (dtype)."""
    from kelp.writers import load_trajectories
    cfg = _phase_case(tmp_path, output,
                      numerics={"output_float32": True} if f32 else None)
    _t, out = _run(cfg)
    traj = load_trajectories(str(out["traj"]))
    path = out["traj"]
    dt_, fill, attrs = _attrs(path, "dvm_phase")
    assert dt_ == np.uint8 and fill == 255
    assert [int(v) for v in np.atleast_1d(attrs["flag_values"])] == [0, 1]
    assert attrs["flag_meanings"] == "night day"
    assert _attrs(path, "i8_val")[:2] == (np.dtype(np.int8), -127)
    assert _attrs(path, "i32_val")[:2] == (np.dtype(np.int32), -2147483647)
    assert _attrs(path, "i64_big")[:2] == (np.dtype(np.int64), -9223372036854775806)
    phase = np.asarray(traj["dvm_phase"])
    assert phase.dtype == np.uint8
    # record k after step k: the phase of step k (1 on odd steps); particle 1 released at
    # step 2 holds the fill before
    np.testing.assert_array_equal(phase[0], [0, 1, 0, 1, 0])
    np.testing.assert_array_equal(phase[1], [255, 255, 0, 1, 0])
    i8 = np.asarray(traj["i8_val"])
    assert i8.dtype == np.int8
    np.testing.assert_array_equal(i8[0], np.full(5, -3, dtype=np.int8))
    np.testing.assert_array_equal(i8[1, :2], [-127, -127])
    i32 = np.asarray(traj["i32_val"])
    assert i32.dtype == np.int32
    np.testing.assert_array_equal(i32[2], 123456 + np.arange(5))
    np.testing.assert_array_equal(i32[1, :2], [-2147483647] * 2)
    big = np.asarray(traj["i64_big"])
    assert big.dtype == np.int64
    assert int(big[0, 0]) == 2 ** 53 - 1 and int(big[2, 4]) == 2 ** 53 - 1
    np.testing.assert_array_equal(big[1, :2], [-9223372036854775806] * 2)
    lon_dtype = np.asarray(traj["lon"]).dtype
    assert lon_dtype == (np.float32 if f32 else np.float64)


_INT_FILLS = {"dvm_phase": 255, "i8_val": -127, "i32_val": -2147483647,
              "i64_big": -9223372036854775806}


@pytest.mark.parametrize("output", ["out.nc", "out.zarr"])
def test_integer_record_cf_fill(tmp_path, modules, output):
    """Every integer record property carries the CF ``_FillValue`` attribute equal to its
    native fill, so default CF decoding (``xarray.open_dataset`` / ``open_zarr``) masks
    the rows of a particle not yet released, while ``load_trajectories`` returns the raw
    integers with the fill.  NetCDF declares it as the variable's ``_FillValue``; Zarr as
    the array's fill value and the ``_FillValue`` attribute.  Mutant: the Zarr attribute
    not written -> red (no ``_FillValue``; ``open_zarr`` returns 255 on the dormant rows)."""
    from kelp.writers import load_trajectories
    _t, out = _run(_phase_case(tmp_path, output))
    path = out["traj"]
    zarr_store = str(path).endswith(".zarr")
    if zarr_store:
        import zarr
        g = zarr.open_group(str(path), mode="r")
        for name, fill in _INT_FILLS.items():
            assert np.asarray(g[name].fill_value).item() == fill, name
            assert "_FillValue" in g[name].attrs, name
            assert g[name].attrs["_FillValue"] == fill, name
    else:
        import netCDF4
        with netCDF4.Dataset(str(path)) as nc:
            for name, fill in _INT_FILLS.items():
                assert nc.variables[name].getncattr("_FillValue").item() == fill, name
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = (xr.open_zarr(str(path)) if zarr_store else xr.open_dataset(str(path)))
        try:
            phase = np.asarray(ds["dvm_phase"].values, dtype=np.float64)
            i8 = np.asarray(ds["i8_val"].values, dtype=np.float64)
        finally:
            ds.close()
    # particle 1 is released at step 2: its first two records are masked
    assert np.isnan(phase[1, :2]).all(), phase[1]
    np.testing.assert_array_equal(phase[1, 2:], [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(phase[0], [0.0, 1.0, 0.0, 1.0, 0.0])
    assert np.isnan(i8[1, :2]).all() and (i8[0] == -3.0).all()
    raw = load_trajectories(str(path))
    assert np.asarray(raw["dvm_phase"]).dtype == np.uint8
    np.testing.assert_array_equal(np.asarray(raw["dvm_phase"])[1], [255, 255, 0, 1, 0])
    np.testing.assert_array_equal(np.asarray(raw["i8_val"])[1, :2], [-127, -127])


def test_integer_record_cf_fill_reuse_refused(tmp_path, modules):
    """A resumed Zarr run whose stored integer property carries another ``_FillValue``
    attribute than its fill value is refused before the store changes, naming the
    variable.  Mutant: the reopen comparison dropped -> red (the run continues)."""
    import kelp.resume
    import zarr
    from kelp.cli.main import main
    cfg = _phase_case(tmp_path, "out.zarr")
    orig = kelp.resume.WallBudget.should_stop
    kelp.resume.WallBudget.should_stop = lambda self, g: int(g) == 2
    try:
        with redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rc = main(["run", str(cfg), "--resume", "--max-wall", "600m"])
    finally:
        kelp.resume.WallBudget.should_stop = orig
    assert rc == kelp.resume.EXIT_BUDGET
    store = tmp_path / "out.zarr"
    g = zarr.open_group(str(store), mode="r+")
    g["dvm_phase"].attrs["_FillValue"] = 0
    n_before = int(g["lon"].shape[1])
    with redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with refusal(ValueError, match=r"dvm_phase.*_FillValue"):
            main(["run", str(cfg), "--resume", "--max-wall", "600m"])
    assert int(zarr.open_group(str(store), mode="r")["lon"].shape[1]) == n_before


# ---------------------------------------------------------------------------
# 7. concat of integer records
# ---------------------------------------------------------------------------

def test_concat_integer_records(tmp_path, modules):
    """Two shards of a run with integer record properties merge into the unsharded run's
    values, dtype, fill value and flags; a shard whose flags differ is refused.  Mutant:
    the flag check dropped -> red (merged)."""
    import zarr
    from kelp.writers import load_trajectories
    seeds = [(4.6, 4.8, 20.0, 0.0), (5.2, 5.1, 30.0, 7200.0), (4.9, 5.3, 45.0, 0.0),
             (5.4, 4.7, 10.0, 3600.0)]
    kw = dict(modules_cfg={"phase_mod": {}}, stream=(None, None), n_steps=4, dt=3600.0,
              output="out.zarr")
    _t, one = _run(_case(tmp_path / "one", seeds=seeds, **kw))
    shards = []
    for j, (lo, hi) in enumerate(((0, 2), (2, 4))):
        _t, o = _run(_case(tmp_path / f"s{j}", seeds=seeds[lo:hi], offset=lo, **kw))
        shards.append(o["traj"])
    merged = _concat(shards, tmp_path / "merged.zarr")
    a, b = load_trajectories(str(merged)), load_trajectories(str(one["traj"]))
    for name in ("dvm_phase", "i8_val", "i32_val", "i64_big"):
        assert np.asarray(a[name]).dtype == np.asarray(b[name]).dtype, name
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)
        assert _attrs(merged, name) == _attrs(one["traj"], name), name
    # a shard whose flags differ
    g = zarr.open_group(str(shards[1]), mode="r+")
    g["dvm_phase"].attrs["flag_meanings"] = "dark light"
    with pytest.raises(ValueError, match="the fill value or the flags of variable 'dvm_phase'"):
        _concat(shards, tmp_path / "bad.zarr")
    # a shard whose CF _FillValue attribute differs (flags restored)
    g["dvm_phase"].attrs["flag_meanings"] = "night day"
    g["i8_val"].attrs["_FillValue"] = 0
    with pytest.raises(ValueError, match="the fill value or the flags of variable 'i8_val'"):
        _concat(shards, tmp_path / "bad2.zarr")


# ---------------------------------------------------------------------------
# 8. nothing runs without the features
# ---------------------------------------------------------------------------

def test_stage2_absent_without_features(tmp_path, monkeypatch):
    """A run with modules but without an update_state kernel or a passive field builds no
    update step and samples nothing.  Mutant: Stage 2 run for every module run -> red
    (the spies are called)."""
    import kelp.engine.column as column
    import kelp.engine.velocity_terms as vt

    def boom(*a, **k):
        raise AssertionError("Stage 2 ran in a run without its features")

    monkeypatch.setattr(column.UpdateStep, "__init__", boom)
    monkeypatch.setattr(vt, "sample_passive", boom)
    cfg = _case(tmp_path, modules_cfg={"buoyancy": {
        "w_sink": {"source": "constant", "value": 1e-4},
        "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}}, stream=(None, None), n_steps=3)
    traj, _ = _run(cfg)
    assert "w_sink" in traj
    from kelp.core.config import load_config
    from kelp.engine.registry import resolve_config
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        resolved = resolve_config(load_config(str(cfg)))
    assert resolved.stream_fields == ()


# ---------------------------------------------------------------------------
# 9. direct calls without a preflight
# ---------------------------------------------------------------------------

def test_direct_call_without_preflight_refused(tmp_path, modules, monkeypatch):
    """Resolved modules with an update_state kernel or a passive field and no preflight
    are refused; a run whose passive field has no stream plan is refused.  Mutant: the
    refusals dropped -> red."""
    import kelp.tracking as tr
    from kelp.core.config import load_config
    from kelp.engine.preflight import _UNPREFLIGHTED, check_preflighted
    from kelp.engine.registry import resolve_config
    cfg = _case(tmp_path, modules_cfg={"update_probe": {"var": "swr", "kernel": "counter",
                                                        "post": False}}, n_steps=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        resolved = resolve_config(load_config(str(cfg)))
    assert resolved.plan is None and resolved.stream_fields
    with pytest.raises(ValueError) as exc:
        check_preflighted(resolved, kick_runs=False)
    assert str(exc.value) == _UNPREFLIGHTED
    real = tr._preflight_run_modules

    def no_streams(*a, **k):
        plans, columns, _streams = real(*a, **k)
        return plans, columns, {}

    monkeypatch.setattr(tr, "_preflight_run_modules", no_streams)
    with redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="aux_streams gives no plan of it"):
            tr.run_tracking(load_config(str(cfg)))


# ---------------------------------------------------------------------------
# 10. the column step and the post step read the held sample
# ---------------------------------------------------------------------------

def test_column_and_post_read_passive_fields(tmp_path, modules):
    """A vertical_velocity term ``w = const.k * field.par`` and a post_step kernel copying
    ``field.par`` read the step-start sample, with no update_state kernel, over two
    sub-steps: the post property equals the bilinear value at the step start, and the
    depth moves by ``k * par * dt`` (the data's w is zero).  Mutants: the sampling only
    with an update_state kernel -> red; the sample re-read at the sub-step time -> red."""
    seeds = cr.SEEDS[:4]
    kcoef = 1e-7
    cfg = _case(tmp_path, modules_cfg={"field_reader": {"k": kcoef}}, seeds=seeds,
                stream=("light", "par"), n_steps=4, zero_w=True)
    traj, _ = _run(cfg)
    n_p, n_rec = np.asarray(traj["lon"]).shape
    t = np.arange(n_rec, dtype=np.float64)[None, :] * 1800.0 + np.zeros((n_p, 1))
    lon0 = _start_values(traj, "lon", seeds)
    lat0 = _start_values(traj, "lat", seeds)
    z0 = _start_values(traj, "z", seeds)
    par0 = _field_value(t, lon0, lat0)
    np.testing.assert_allclose(traj["fr_par_post"], par0, rtol=1e-12, atol=0)
    np.testing.assert_array_equal(traj["fr_ok_post"], np.ones((n_p, n_rec)))
    np.testing.assert_allclose(np.asarray(traj["z"]) - z0, kcoef * par0 * 1800.0,
                               rtol=1e-9, atol=1e-12)


# ---------------------------------------------------------------------------
# 11. kelp info
# ---------------------------------------------------------------------------

def test_info_lines_for_stream_only_module(tmp_path, modules, capsys):
    """``kelp info`` of a run whose only module has an update_state kernel and a passive
    field prints the preflight lines with the driver folder.  Mutant:
    ``_needs_preflight_lines`` without update_state and stream fields -> red."""
    from kelp.cli.main import main
    cfg = _case(tmp_path, modules_cfg={"update_probe": {"var": "swr", "kernel": "counter",
                                                        "post": False}}, n_steps=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rc = main(["info", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "Driver folder:" in out, out
