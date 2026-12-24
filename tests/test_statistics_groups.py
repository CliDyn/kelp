"""Tests for per-particle groups (``statistics.groups``) and ``by: group``."""
from __future__ import annotations

import copy
import dataclasses
import json
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pytest
import xarray as xr

import kelp
from kelp.core.config import AppConfig, BeachingConfig, MeshConfig, NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics.collection import build_statistics_set, compat_record, resolve_inputs
from kelp.statistics.config import GroupsSpec, info_lines, parse_statistics
from kelp.statistics.merge import concat_statistics
from kelp.statistics.read import open_statistics
from kelp.tracking import run_tracking
from tests._stats_chain import exec_driver
from tests._stats_synth import case_2d, case_2d_config, case_2d_yaml, case_3d, run, stats_for


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _groups_file(tmp_path: Path, particle, job, group, *, name: str = "groups.nc",
                 var: str = "group", dim: str = "row", shuffle: bool = True,
                 seed: int = 17, **attrs: Any) -> Path:
    """Write a NetCDF groups file with xarray (rows shuffled by default)."""
    p = np.asarray(particle, dtype=np.int64)
    g = np.asarray(group, dtype=np.int32)
    order = np.arange(p.size)
    if shuffle and p.size > 1:
        order = np.random.default_rng(seed).permutation(p.size)
    data_vars: Dict[str, Any] = {
        "particle": (dim, p[order]),
        var: (dim, g[order]),
    }
    if job is not None:
        j = np.asarray(job, dtype=np.int64)
        data_vars["job"] = (dim, j[order])
    ds_attrs: Dict[str, Any] = {}
    for k, v in attrs.items():
        if v is None:
            continue
        if k == "jobs" and not isinstance(v, str):
            ds_attrs[k] = json.dumps(v, sort_keys=True, separators=(",", ":"))
        else:
            ds_attrs[k] = v
    ds = xr.Dataset(data_vars, attrs=ds_attrs)
    path = Path(tmp_path) / name
    ds.to_netcdf(path)
    return path


def _lonlat_field_file(tmp_path: Path, name: str = "field.nc") -> Path:
    """A small lon-lat scalar field (linear in longitude) for field_events."""
    lon = np.linspace(2.5, 7.5, 21)
    lat = np.linspace(2.5, 7.5, 21)
    ll, _ = np.meshgrid(lon, lat)
    ds = xr.Dataset(
        {"eta_bar": (("lat", "lon"), (ll - 5.0).astype(np.float64))},
        coords={"lon": lon, "lat": lat},
    )
    path = Path(tmp_path) / name
    ds.to_netcdf(path)
    return path


def _replace_cfg(cfg: AppConfig, *, statistics: Optional[dict] = None,
                 base_dir: Optional[Path] = None, **overrides: Any) -> AppConfig:
    """Return a copy of ``cfg`` with section fields overridden without rewriting data files."""
    sections: Dict[str, Any] = {
        "mode": cfg.mode,
        "numerics": cfg.numerics,
        "mesh": cfg.mesh,
        "data": cfg.data,
        "time": cfg.time,
    }
    by_section: Dict[str, Dict[str, Any]] = {}
    for key, value in overrides.items():
        owners = [name for name, obj in sections.items()
                  if key in {f.name for f in dataclasses.fields(obj)}]
        if len(owners) != 1:
            raise TypeError(f"_replace_cfg: override {key!r} matches {owners}")
        by_section.setdefault(owners[0], {})[key] = value
    for name, kw in by_section.items():
        sections[name] = dataclasses.replace(sections[name], **kw)
    if statistics is not None:
        sections["statistics"] = parse_statistics(statistics, base_dir or Path("."))
    else:
        sections["statistics"] = cfg.statistics
    return AppConfig(**sections)


def _compat_of(cfg: AppConfig, mesh) -> Dict[str, dict]:
    """Build a compatibility record for an already-created synthetic configuration."""
    inputs = resolve_inputs(cfg.statistics)
    return compat_record(cfg, mesh, temporal_interp=True, composition=None,
                         time_averaging="instant", inputs=inputs)


def _base_cfg_and_mesh(tmp_path: Path, **kw: Any):
    from kelp.readers import get_reader

    sec = {
        "grids": {"g": {"lonlat": {"lon": [3, 7, 1], "lat": [3, 7, 1]}}},
        "items": [{"name": "c", "type": "counts", "by": ["cell"], "grid": "g"}],
    }
    cfg = case_2d_config(tmp_path, statistics=sec, **kw)
    mesh = get_reader(cfg.mesh.type).load_mesh(cfg.mesh)
    return cfg, mesh


#: the key of ``_record("healpix", ...)`` below, computed by version 1.4.0
HEALPIX_KEY = "ba9402ffb81eff02fc864bcf4a4b9277c93578d74d63e7f4546e21d433293755"


# ---------------------------------------------------------------------------
# File reading, shards, jobs, refusals
# ---------------------------------------------------------------------------

def test_values_come_from_the_whole_file(tmp_path):
    from kelp.statistics.groups import read_group_values

    path = _groups_file(
        tmp_path,
        particle=[0, 1, 2, 0, 1, 2],
        job=[0, 0, 0, 1, 1, 1],
        group=[20, 0, 0, 10, 20, 10],
        group_values=np.array([0, 10, 20], dtype=np.int32),
    )
    spec = GroupsSpec(file=str(path), var="group")
    info = read_group_values(spec)
    assert info["values"].tolist() == [0, 10, 20]
    assert info["values"].dtype == np.int32
    assert info["n_rows"] == 6

    bad_neg = _groups_file(tmp_path, [0, 1], [0, 0], [0, -1], name="neg.nc")
    with pytest.raises(ValueError, match=r"statistics\.groups\.var:.*>= 0"):
        read_group_values(GroupsSpec(file=str(bad_neg), var="group"))

    bad_attr = _groups_file(
        tmp_path, [0, 1], [0, 0], [0, 10], name="bad_attr.nc",
        group_values=np.array([0, 5, 10], dtype=np.int32),
    )
    with pytest.raises(ValueError, match=r"statistics\.groups.*group_values"):
        read_group_values(GroupsSpec(file=str(bad_attr), var="group"))


def test_shards_take_their_range(tmp_path):
    from kelp.statistics.groups import load_groups, read_group_values

    path = _groups_file(
        tmp_path,
        particle=np.arange(7),
        job=np.zeros(7, dtype=np.int64),
        group=[20, 0, 10, 10, 20, 0, 10],
    )
    spec = GroupsSpec(file=str(path), var="group")
    v = read_group_values(spec)["values"]
    whole = load_groups(spec, v, job=0, particle_offset=0, n_particles=7).index
    a = load_groups(spec, v, job=0, particle_offset=0, n_particles=3).index
    b = load_groups(spec, v, job=0, particle_offset=3, n_particles=4).index
    np.testing.assert_array_equal(np.concatenate([a, b]), whole)
    assert v[whole].tolist() == [20, 0, 10, 10, 20, 0, 10]


def test_shard_of_a_later_job_takes_its_rows(tmp_path):
    from kelp.statistics.groups import load_groups, read_group_values

    path = _groups_file(
        tmp_path,
        particle=[0, 1, 2, 3, 4, 0, 1, 2, 3, 4],
        job=[0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        group=[0, 0, 0, 0, 0, 10, 10, 20, 10, 20],
    )
    spec = GroupsSpec(file=str(path), var="group")
    v = read_group_values(spec)["values"]
    pg = load_groups(spec, v, job=1, particle_offset=2, n_particles=3)
    assert v[pg.index].tolist() == [20, 10, 20]


def test_missing_and_doubled_particles_are_refused(tmp_path):
    from kelp.statistics.groups import load_groups, read_group_values

    # Particles 0..5: 1 and 4 are missing (2 missing), 2 is doubled (1 doubled).
    path = _groups_file(
        tmp_path,
        particle=[0, 2, 2, 3, 5],
        job=[0, 0, 0, 0, 0],
        group=[0, 1, 1, 0, 1],
    )
    spec = GroupsSpec(file=str(path), var="group")
    v = read_group_values(spec)["values"]
    with pytest.raises(ValueError) as exc:
        load_groups(spec, v, job=0, particle_offset=0, n_particles=6)
    msg = str(exc.value)
    assert "2 particles of job 0 in [0, 6) have no row" in msg
    assert "1 have more than one" in msg
    assert str(path) in msg


def test_file_without_job_serves_one_job(tmp_path):
    from kelp.statistics.groups import load_groups, read_group_values

    path = _groups_file(
        tmp_path,
        particle=[0, 1, 2, 3],
        job=None,
        group=[5, 1, 5, 2],
    )
    spec = GroupsSpec(file=str(path), var="group")
    v = read_group_values(spec)["values"]
    pg0 = load_groups(spec, v, job=0, particle_offset=0, n_particles=4)
    pg2 = load_groups(spec, v, job=2, particle_offset=1, n_particles=2)
    assert v[pg0.index].tolist() == [5, 1, 5, 2]
    assert v[pg2.index].tolist() == [1, 5]


# ---------------------------------------------------------------------------
# Trajectory key and second-pass checks
# ---------------------------------------------------------------------------

def test_trajectory_key(tmp_path):
    from kelp.statistics.groups import trajectory_key

    cfg0, mesh = _base_cfg_and_mesh(tmp_path / "base")
    base = _compat_of(cfg0, mesh)
    k0 = trajectory_key(base)

    # Another job window and pulses: equal.
    other_job = _compat_of(_replace_cfg(cfg0, start_time_idx=2, n_steps=4, n_pulses=2,
                                        pulse_interval=1), mesh)
    assert trajectory_key(other_job) == k0

    # Different sampling-only settings: equal.
    other_sample = _compat_of(_replace_cfg(cfg0, sample_vars=["thetao"],
                                           sample_interp="nearest"), mesh)
    assert trajectory_key(other_sample) == k0

    # Added scalar store without a dry mask: equal.
    scal_a = tmp_path / "scal_a.nc"
    xr.Dataset({"thetao": (("time", "nod2"), np.zeros((2, 2)))}).to_netcdf(scal_a)
    with_scal = _compat_of(_replace_cfg(cfg0, ncinput_scalars=str(scal_a)), mesh)
    assert trajectory_key(with_scal) == k0

    # Different kelp_version in resolved: equal.
    other_ver = copy.deepcopy(base)
    res = json.loads(other_ver["resolved"]["text"])
    res["kelp_version"] = "0.0.1"
    other_ver["resolved"]["text"] = json.dumps(res, sort_keys=True, separators=(",", ":"))
    assert trajectory_key(other_ver) == k0

    # Trajectory-changing settings: all different.
    assert trajectory_key(_compat_of(_replace_cfg(cfg0, dt=1800.0), mesh)) != k0
    assert trajectory_key(_compat_of(_replace_cfg(cfg0, integrator="euler"), mesh)) != k0
    assert trajectory_key(_compat_of(_replace_cfg(cfg0, on_exhausted="cycle"), mesh)) != k0
    assert trajectory_key(_compat_of(_replace_cfg(cfg0, beaching=BeachingConfig(enabled=True)),
                                     mesh)) != k0

    # Scalar store matters when beaching reads a dry_mask_var.
    scal_b = tmp_path / "scal_b.nc"
    xr.Dataset({"thetao": (("time", "nod2"), np.ones((2, 2)))}).to_netcdf(scal_b)
    beach_dry = BeachingConfig(enabled=True, dry_mask_var="dry_mask")
    dry_a = _compat_of(_replace_cfg(cfg0, beaching=beach_dry, ncinput_scalars=str(scal_a)), mesh)
    dry_b = _compat_of(_replace_cfg(cfg0, beaching=beach_dry, ncinput_scalars=str(scal_b)), mesh)
    assert trajectory_key(dry_a) != trajectory_key(dry_b)


def _record(mesh_type, scalars, **diffusion):
    """A compatibility record written by hand."""
    sections = {
        "run": {"mode": {"Fdrift3D": True, "sample_vars": ["so"]},
                "numerics": {"dt": 600.0, "sample_interp": "nearest", "diffusion": diffusion,
                             "beaching": {"enabled": False, "dry_mask_var": None}},
                "mesh": {"type": mesh_type}, "time": {"n_steps": 4, "on_exhausted": "stop"},
                "data": {"ncinput": "u.nc", "ncinput_scalars": scalars}},
        "resolved": {"kelp_version": "1.4.0", "sample_interp": "nearest", "integrator": "rk4"},
        "data_stat": {"data.ncinput": ["u.nc", 1, 2], "data.ncinput_scalars": [scalars, 3, 4]}}
    return {k: {"text": json.dumps(v), "sha256": ""} for k, v in sections.items()}


def test_the_trajectory_key_keeps_a_field_file():
    """The files of the scalars count where the vertical kick reads its field, which they may
    hold; with a constant, or without the kick, they move no particle.  The key of a HEALPix run
    is the one of version 1.4.0.  Mutant: the files always kept -> red."""
    from kelp.statistics.groups import trajectory_key
    field = {"enabled": True, "az_enabled": True, "var_az": "avt"}
    keys = lambda **diffusion: {trajectory_key(_record("nemo", f, **diffusion))
                                for f in ("W_a.nc", "W_b.nc")}
    assert len(keys(**field)) == 2
    for off in ({"enabled": False}, {"az_enabled": False}, {"var_az": None}):
        assert len(keys(**{**field, **off})) == 1
    healpix = _record("healpix", "t.zarr", enabled=True, az_enabled=True, var_az=None, az_const=1e-3)
    assert trajectory_key(healpix) == HEALPIX_KEY


def test_second_pass_with_an_added_scalar_store_is_accepted(tmp_path):
    from kelp.statistics.groups import trajectory_key

    case_dir = tmp_path / "run"
    scal_a = tmp_path / "scal_a.nc"
    scal_b = tmp_path / "scal_b.nc"
    xr.Dataset({"thetao": (("time", "nod2"), np.zeros((2, 2)))}).to_netcdf(scal_a)
    xr.Dataset({"thetao": (("time", "nod2"), np.ones((2, 2)))}).to_netcdf(scal_b)

    # Key computed from a first pass without ncinput_scalars.
    cfg0, mesh = _base_cfg_and_mesh(case_dir)
    key1 = trajectory_key(_compat_of(cfg0, mesh))
    gpath = _groups_file(
        tmp_path, np.arange(6), np.zeros(6, dtype=np.int64), np.arange(6) % 2,
        group_values=np.array([0, 1], dtype=np.int32),
        trajectory_key=key1,
        kelp_version=kelp.__version__,
        jobs=[{"job": 0, "n_particles": 6, "t_g0_hex": float.hex(0.0)}],
    )
    sec = {
        "groups": {"file": str(gpath), "var": "group"},
        "grids": {"g": {"lonlat": {"lon": [3, 7, 1], "lat": [3, 7, 1]}}},
        "items": [{"name": "c", "type": "counts", "by": ["cell", "group"], "grid": "g"}],
    }
    cfg2 = _replace_cfg(cfg0, statistics=sec, base_dir=case_dir, ncinput_scalars=str(scal_a))
    with xr.open_dataset(cfg2.data.ncinput) as ds:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            s = build_statistics_set(cfg2, mesh, ds, n_particles=6, particle_offset=0,
                                     planned_steps=8)
        assert s.groups is not None
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    # With beaching.dry_mask_var set in both and another scalar store in the second: refused.
    beach_dry = BeachingConfig(enabled=True, dry_mask_var="dry_mask")
    compat_dry1 = _compat_of(_replace_cfg(cfg0, beaching=beach_dry, ncinput_scalars=str(scal_a)),
                             mesh)
    gpath_dry = _groups_file(
        tmp_path, np.arange(6), np.zeros(6, dtype=np.int64), np.arange(6) % 2,
        name="groups_dry.nc",
        group_values=np.array([0, 1], dtype=np.int32),
        trajectory_key=trajectory_key(compat_dry1),
        kelp_version=kelp.__version__,
        jobs=[{"job": 0, "n_particles": 6, "t_g0_hex": float.hex(0.0)}],
    )
    sec_dry = dict(sec, groups={"file": str(gpath_dry), "var": "group"})
    cfg_dry2 = _replace_cfg(cfg0, statistics=sec_dry, base_dir=case_dir,
                            beaching=beach_dry, ncinput_scalars=str(scal_b))
    with xr.open_dataset(cfg_dry2.data.ncinput) as ds:
        with pytest.raises(ValueError, match="written for another flow setup"):
            build_statistics_set(cfg_dry2, mesh, ds, n_particles=6, particle_offset=0,
                                 planned_steps=8)


def test_another_kelp_version_warns_and_runs(tmp_path):
    from kelp.statistics.groups import trajectory_key

    case_dir = tmp_path / "run"
    cfg0, mesh = _base_cfg_and_mesh(case_dir)
    key = trajectory_key(_compat_of(cfg0, mesh))
    gpath = _groups_file(
        tmp_path, np.arange(6), np.zeros(6, dtype=np.int64), np.arange(6) % 2,
        group_values=np.array([0, 1], dtype=np.int32),
        trajectory_key=key,
        kelp_version="0.0.1",
        jobs=[{"job": 0, "n_particles": 6, "t_g0_hex": float.hex(0.0)}],
    )
    sec = {
        "groups": {"file": str(gpath), "var": "group"},
        "grids": {"g": {"lonlat": {"lon": [3, 7, 1], "lat": [3, 7, 1]}}},
        "items": [{"name": "c", "type": "counts", "by": ["cell", "group"], "grid": "g"}],
    }
    cfg = _replace_cfg(cfg0, statistics=sec, base_dir=case_dir)
    with xr.open_dataset(cfg.data.ncinput) as ds:
        with pytest.warns(RuntimeWarning) as rec:
            s = build_statistics_set(cfg, mesh, ds, n_particles=6, particle_offset=0,
                                     planned_steps=8)
    assert s.groups is not None
    msgs = [str(w.message) for w in rec if issubclass(w.category, RuntimeWarning)]
    assert len(msgs) == 1
    assert "0.0.1" in msgs[0] and kelp.__version__ in msgs[0]


def test_one_group_file(tmp_path):
    from kelp.statistics.groups import groups_meta, read_group_values

    gpath = _groups_file(
        tmp_path, np.arange(4), np.zeros(4, dtype=np.int64), np.full(4, 7, dtype=np.int32),
        group_values=np.array([7], dtype=np.int32),
    )
    spec = GroupsSpec(file=str(gpath), var="group")
    rv = read_group_values(spec)
    gm = groups_meta(spec)
    assert rv["values"].tolist() == [7]
    assert gm["values"].tolist() == [7]

    case = case_2d(n_time=6)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    sec = {
        "groups": {"file": str(gpath), "var": "group"},
        "grids": {"g": {"lonlat": {"lon": [3, 7, 1], "lat": [3, 7, 1]}}},
        "items": [{"name": "c", "type": "counts", "by": ["cell", "group"], "grid": "g"}],
    }
    store = tmp_path / "one.zarr"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        st_set = stats_for(sec, case, tmp_path, n_particles=4, planned_steps=3,
                           numerics=num, output_path=str(store))
    init = make_state(np.array([4.0, 4.2, 4.4, 4.6]), np.array([4.0, 4.2, 4.4, 4.6]))
    run(case, init, num, n_steps=3, stats=st_set)
    ds = open_statistics(str(store)).items["c"]
    assert ds["count"].sizes["group"] == 1
    assert ds["group"].values.tolist() == [7]


def test_second_pass_checks_the_key_the_count_and_the_origin(tmp_path):
    from kelp.statistics.groups import release_fingerprint, trajectory_key

    case_dir = tmp_path / "run"
    cfg_ref, mesh = _base_cfg_and_mesh(case_dir, n_particles=6, n_steps=4, dt=3600.0)
    key = trajectory_key(_compat_of(cfg_ref, mesh))

    # Release positions of the 6 seeds of case_2d_config:
    seeds_arr = np.loadtxt(cfg_ref.data.inicloud)
    rfp = release_fingerprint(seeds_arr[:, 0], seeds_arr[:, 1], np.zeros(6), np.zeros(6))

    gpath = _groups_file(
        tmp_path, np.arange(6), np.zeros(6, dtype=np.int64), np.arange(6) % 2,
        group_values=np.array([0, 1], dtype=np.int32),
        trajectory_key=key,
        kelp_version=kelp.__version__,
        jobs=[{"job": 0, "n_particles": 6, "t_g0_hex": float.hex(0.0),
               "release_fingerprint": rfp}],
    )
    sec = {
        "groups": {"file": str(gpath), "var": "group"},
        "grids": {"g": {"lonlat": {"lon": [3, 7, 1], "lat": [3, 7, 1]}}},
        "items": [{"name": "c", "type": "counts", "by": ["cell", "group"], "grid": "g"}],
    }

    # 1. Wrong dt -> refused at build.
    cfg_dt = _replace_cfg(cfg_ref, statistics=sec, base_dir=case_dir, dt=1800.0)
    with xr.open_dataset(cfg_dt.data.ncinput) as ds:
        with pytest.raises(ValueError, match="written for another flow setup"):
            build_statistics_set(cfg_dt, mesh, ds, n_particles=6, particle_offset=0,
                                 planned_steps=4)

    # 2. Wrong particle count (5 vs entry of 6) -> refused at build.
    cfg_n = _replace_cfg(cfg_ref, statistics=sec, base_dir=case_dir)
    with xr.open_dataset(cfg_n.data.ncinput) as ds:
        with pytest.raises(ValueError, match=r"job 0 has 6 particles.*expects 5"):
            build_statistics_set(cfg_n, mesh, ds, n_particles=5, particle_offset=0,
                                 planned_steps=4)

    # 3. Wrong start_time_idx (another t_g0) -> refused in preflight.
    cfg_ok = _replace_cfg(cfg_ref, statistics=sec, base_dir=case_dir)
    init = make_state(seeds_arr[:, 0], seeds_arr[:, 1])
    with xr.open_dataset(cfg_ok.data.ncinput) as ds:
        st_set = build_statistics_set(cfg_ok, mesh, ds, n_particles=6, particle_offset=0,
                                      planned_steps=4)
        with pytest.raises(ValueError, match=r"statistics\.groups: the clock origin of job 0 differs"):
            st_set.preflight(
                state=init, mesh=mesh, mode=cfg_ok.mode, numerics=cfg_ok.numerics, ds=ds,
                sim_time_start=None, start_time_idx=2, file_times=None, n_time_total=6,
                on_exhausted="stop", temporal_interp=True, dt=3600.0, direction=1,
                start_step_i=0, n_steps=4, particle_offset=0, realization_id=0,
            )

        # 4. Different release positions of same size -> refused by release fingerprint, naming job.
        bad_init = make_state(seeds_arr[:, 0] + 0.05, seeds_arr[:, 1])
        with pytest.raises(ValueError, match=r"statistics\.groups: the release fingerprint of job 0 differs"):
            st_set.preflight(
                state=bad_init, mesh=mesh, mode=cfg_ok.mode, numerics=cfg_ok.numerics, ds=ds,
                sim_time_start=None, start_time_idx=0, file_times=None, n_time_total=6,
                on_exhausted="stop", temporal_interp=True, dt=3600.0, direction=1,
                start_step_i=0, n_steps=4, particle_offset=0, realization_id=0,
            )

        # 5. Right run passes without any warning.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            st_set.preflight(
                state=init, mesh=mesh, mode=cfg_ok.mode, numerics=cfg_ok.numerics, ds=ds,
                sim_time_start=None, start_time_idx=0, file_times=None, n_time_total=6,
                on_exhausted="stop", temporal_interp=True, dt=3600.0, direction=1,
                start_step_i=0, n_steps=4, particle_offset=0, realization_id=0,
            )
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_file_without_attributes_warns_once(tmp_path):
    case = case_2d(n_time=6)
    gpath = _groups_file(tmp_path, np.arange(4), np.zeros(4, dtype=np.int64), [0, 1, 0, 1])
    sec = {
        "groups": {"file": str(gpath), "var": "group"},
        "grids": {"g": {"lonlat": {"lon": [3, 7, 1], "lat": [3, 7, 1]}}},
        "items": [{"name": "c", "type": "counts", "by": ["cell", "group"], "grid": "g"}],
    }
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    with pytest.warns(RuntimeWarning, match="has no trajectory_key") as rec:
        stats_for(sec, case, tmp_path, n_particles=4, planned_steps=3, numerics=num)
    rws = [w for w in rec if issubclass(w.category, RuntimeWarning)]
    assert len(rws) == 1


# ---------------------------------------------------------------------------
# by: group across every dense item type
# ---------------------------------------------------------------------------

def test_by_group_splits_every_dense_item(tmp_path):
    case = case_3d(n_time=8, calendar="proleptic_gregorian", node_velocity=True)
    n_p = 12
    groups_arr = np.array([0, 1, 2] * 4, dtype=np.int32)
    gpath = _groups_file(
        tmp_path, np.arange(n_p), np.zeros(n_p, dtype=np.int64), groups_arr,
        group_values=np.array([0, 1, 2], dtype=np.int32),
    )
    field_path = _lonlat_field_file(tmp_path)

    # Spread particles so some cross the meridian line at 5.05, some cross the depth horizon,
    # some exit/enter regions, some cross the field level, and some exit the domain (failures).
    lon = np.array([4.95, 5.00, 5.02, 4.98, 5.01, 6.95,
                    4.96, 5.03, 4.99, 5.00, 6.95, 4.97], dtype=np.float64)
    lat = np.linspace(4.2, 5.8, n_p)
    z = np.array([5.0, 15.0, 25.0, 5.0, 15.0, 10.0,
                  8.0, 18.0, 28.0, 10.0, 10.0, 12.0], dtype=np.float64)
    init = make_state(lon, lat, z=z)

    def _pair(name: str, cfg_item: Dict[str, Any]):
        without = copy.deepcopy(cfg_item)
        without["name"] = f"{name}_no"
        with_g = copy.deepcopy(cfg_item)
        with_g["name"] = f"{name}_grp"
        with_g["by"] = list(cfg_item.get("by", [])) + ["group"]
        return [without, with_g]

    items = []
    items += _pair("cnt", {"type": "counts", "by": ["cell"], "grid": "g"})
    items += _pair("fail", {"type": "failures", "by": ["cell"], "grid": "g"})
    items += _pair("snap", {"type": "snapshots", "by": ["label"], "labels": "reg",
                            "ages_days": [2 / 24, 4 / 24]})
    items += _pair("xing", {"type": "crossings", "by": ["line", "direction"],
                            "lines": {"inline": [{"name": "m",
                                                  "coords": [[5.05, 3.0], [5.05, 7.0]]}]}})
    items += _pair("horz", {"type": "horizon_crossings", "by": ["direction"],
                            "depth": 12.0})
    items += _pair("sum", {"type": "sums", "by": ["cell"], "grid": "g",
                           "quantities": ["u", "v", "z"], "products": [["u", "u"]]})
    items += _pair("fev", {"type": "field_events", "field": "eta",
                           "levels": [0.02],
                           "holds": [{"days": 0.0, "offset": 0.0}],
                           "by": ["hold", "field", "level", "direction"]})
    items += _pair("reg", {"type": "regions", "labels": "reg", "by": ["window"],
                           "window": "w1", "first_entries": True,
                           "duration_bins": "stay"})
    items += _pair("mom", {"type": "age_moments", "ages_days": [2 / 24, 4 / 24],
                           "displacement": True, "velocity": True, "davis": True,
                           "by": []})

    section = {
        "groups": {"file": str(gpath), "var": "group"},
        "grids": {
            "g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}},
            "fg": {"lonlat": {"file": str(field_path)}},
        },
        "labels": {
            "reg": {"grid": "g", "boxes": {"west": [3.0, 5.05, 3.0, 7.0],
                                           "east": [5.05, 7.0, 3.0, 7.0]}},
        },
        "windows": {"w1": {"every_days": 1.0}},
        "age_bins": {"stay": {"every_days": 1.0 / 24.0, "max_days": 4.0 / 24.0}},
        "fields": {"eta": {"grid": "fg", "file": str(field_path), "var": "eta_bar"}},
        "items": items,
    }
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True,
                         uv_interp="barycentric")
    store = tmp_path / "all_dense.zarr"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        st_set = stats_for(section, case, tmp_path, n_particles=n_p, planned_steps=5,
                           numerics=num, output_path=str(store))
    run(case, init, num, n_steps=5, stats=st_set)
    res = open_statistics(str(store))

    for prefix in ("cnt", "fail", "snap", "xing", "horz", "sum", "fev", "reg", "mom"):
        ds_no = res.items[f"{prefix}_no"]
        ds_grp = res.items[f"{prefix}_grp"]
        assert ds_grp["group"].values.tolist() == [0, 1, 2], prefix
        assert ds_grp["group"].dtype == np.int32, prefix
        for vname, da_no in ds_no.data_vars.items():
            if vname.startswith(("steps_in_window", "mean_", "moment_", "cov_", "wmean_",
                                 "wmoment_", "wcov_")):
                continue
            da_grp = ds_grp[vname]
            if "group" in da_grp.dims:
                np.testing.assert_array_equal(da_grp.sum("group").values, da_no.values,
                                              err_msg=f"{prefix}.{vname}")
            else:
                np.testing.assert_array_equal(da_grp.values, da_no.values,
                                              err_msg=f"{prefix}.{vname}")

    # Sanity: every one of the nine dense item types has non-zero counts across groups.
    assert int(res.items["cnt_grp"]["count"].sum()) > 0
    assert int(res.items["fail_grp"]["count"].sum()) > 0
    assert int(res.items["snap_grp"]["count"].sum()) + int(res.items["snap_grp"]["ended"].sum()) > 0
    assert int(res.items["xing_grp"]["count"].sum()) > 0
    assert int(res.items["horz_grp"]["count"].sum()) > 0
    assert int(res.items["sum_grp"]["n"].sum()) > 0
    assert int(res.items["fev_grp"]["count"].sum()) > 0
    assert int(res.items["reg_grp"]["entries"].sum()) > 0
    assert int(res.items["mom_grp"]["n_disp"].sum()) > 0


def test_snapshots_have_a_denominator_per_group(tmp_path):
    case = case_2d(n_time=8, u=0.0, v=0.0)
    n_p = 8
    # Groups: [0, 0, 0, 0, 1, 1, 1, 1].
    # Cohorts via release_step: [0, 0, 1, 1, 0, 0, 1, 1] -> 2 cohorts (r=0, r=1).
    # Positions: some inside box A, some outside every box (lat=6.5).
    lon = np.array([4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0])
    lat = np.array([4.0, 6.5, 4.0, 6.5, 4.0, 6.5, 4.0, 6.5])
    rel = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int32)
    init = make_state(lon, lat)
    init = init.replace(
        release_step=rel,
        status=np.where(rel > 0, int(ParticleStatus.NOT_RELEASED),
                        int(ParticleStatus.ALIVE)).astype(init.status.dtype),
    )
    gpath = _groups_file(
        tmp_path, np.arange(n_p), np.zeros(n_p, dtype=np.int64),
        [0, 0, 0, 0, 1, 1, 1, 1],
        group_values=np.array([0, 1], dtype=np.int32),
    )
    section = {
        "groups": {"file": str(gpath), "var": "group"},
        "weights": {"quantum": 0.1},
        "cohorts": {"by": ["release_time"]},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "labels": {"reg": {"grid": "g", "boxes": {"a": [3.0, 5.0, 3.0, 5.0]}}},
        "items": [
            {"name": "s_no", "type": "snapshots", "by": ["label"], "labels": "reg",
             "ages_days": [1 / 24, 2 / 24], "weighted": True},
            {"name": "s_g", "type": "snapshots", "by": ["label", "group"], "labels": "reg",
             "ages_days": [1 / 24, 2 / 24], "weighted": True},
            {"name": "sc_no", "type": "snapshots", "by": ["cohort", "label"], "labels": "reg",
             "ages_days": [1 / 24, 2 / 24], "weighted": True},
            {"name": "sc_g", "type": "snapshots", "by": ["cohort", "group", "label"],
             "labels": "reg", "ages_days": [1 / 24, 2 / 24], "weighted": True},
        ],
    }
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    store = tmp_path / "snap_grp.zarr"
    weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        st_set = stats_for(section, case, tmp_path, n_particles=n_p, planned_steps=4,
                           numerics=num, output_path=str(store), particle_weights=weights)
    st_set.begin(mesh=case.mesh, state=init, mode=case.mode, numerics=num, t_g0=0.0,
                 on_axis=True, epoch=None, dt=3600.0, direction=1, start_step_i=0,
                 n_steps=4, particle_offset=0, realization_id=0)

    # Step 0..3: particle 0 ALIVE (in), 1 ALIVE (out), 2 BEACHED at step 1, 3 OUTSIDE at step 2,
    # 4 BEACHED at step 0, 5 ALIVE (out), 6 ALIVE (in), 7 OUTSIDE at step 1.
    statuses = [
        [ParticleStatus.ALIVE, ParticleStatus.ALIVE, ParticleStatus.NOT_RELEASED, ParticleStatus.NOT_RELEASED,
         ParticleStatus.BEACHED, ParticleStatus.ALIVE, ParticleStatus.NOT_RELEASED, ParticleStatus.NOT_RELEASED],
        [ParticleStatus.ALIVE, ParticleStatus.ALIVE, ParticleStatus.BEACHED, ParticleStatus.ALIVE,
         ParticleStatus.BEACHED, ParticleStatus.ALIVE, ParticleStatus.ALIVE, ParticleStatus.OUTSIDE],
        [ParticleStatus.ALIVE, ParticleStatus.ALIVE, ParticleStatus.BEACHED, ParticleStatus.OUTSIDE,
         ParticleStatus.BEACHED, ParticleStatus.ALIVE, ParticleStatus.ALIVE, ParticleStatus.OUTSIDE],
        [ParticleStatus.ALIVE, ParticleStatus.ALIVE, ParticleStatus.BEACHED, ParticleStatus.OUTSIDE,
         ParticleStatus.BEACHED, ParticleStatus.ALIVE, ParticleStatus.ALIVE, ParticleStatus.OUTSIDE],
    ]
    prev = init
    for g, st_row in enumerate(statuses):
        cur = init.replace(status=np.array(st_row, dtype=init.status.dtype))
        st_set.update(prev, cur, g)
        prev = cur
    st_set.commit(3)

    res = open_statistics(str(store))
    s_no, s_g = res.items["s_no"], res.items["s_g"]
    sc_no, sc_g = res.items["sc_no"], res.items["sc_g"]

    assert s_g["outside"].dims == ("snapshot_age", "group", "layer")
    assert s_g["ended"].dims == ("snapshot_age", "group", "end_state")
    assert s_g["outside_weight"].dims == ("snapshot_age", "group", "layer")
    assert s_g["ended_weight"].dims == ("snapshot_age", "group", "end_state")

    assert sc_g["outside"].dims == ("snapshot_age", "cohort", "group", "layer")
    assert sc_g["ended"].dims == ("snapshot_age", "cohort", "group", "end_state")
    assert sc_g["no_cohort"].dims == ("snapshot_age",)

    np.testing.assert_array_equal(s_g["outside"].sum("group").values, s_no["outside"].values)
    np.testing.assert_array_equal(s_g["ended"].sum("group").values, s_no["ended"].values)
    np.testing.assert_array_equal(sc_g["outside"].sum("group").values, sc_no["outside"].values)
    np.testing.assert_array_equal(sc_g["ended"].sum("group").values, sc_no["ended"].values)

    # Row-sum identity per age and group (all 8 particles reach ages 1 and 2 in 4 steps):
    # 4 particles in group 0, 4 particles in group 1.
    row_sum_g = (s_g["count"].sum("label").isel(layer=0)
                 + s_g["outside"].isel(layer=0)
                 + s_g["ended"].sum("end_state"))
    np.testing.assert_array_equal(row_sum_g.values, np.full((2, 2), 4))

    # Row-sum identity per age, cohort, and group: 2 particles per (cohort, group).
    row_sum_cg = (sc_g["count"].sum("label").isel(layer=0)
                  + sc_g["outside"].isel(layer=0)
                  + sc_g["ended"].sum("end_state"))
    np.testing.assert_array_equal(row_sum_cg.values, np.full((2, 2, 2), 2))

    # Non-zero ended and outside in both groups (so a missing group stride must fail!).
    assert int(s_g["outside"].sel(group=0).sum()) > 0
    assert int(s_g["outside"].sel(group=1).sum()) > 0
    assert int(s_g["ended"].sel(group=0).sum()) > 0
    assert int(s_g["ended"].sel(group=1).sum()) > 0


def test_group_coordinate_is_the_files_in_a_shard(tmp_path):
    case = case_2d(n_time=6)
    # Whole file has groups [0, 1, 2], but shard [2, 5) only holds group 1.
    gpath = _groups_file(
        tmp_path, np.arange(6), np.zeros(6, dtype=np.int64),
        [0, 2, 1, 1, 1, 2],
        group_values=np.array([0, 1, 2], dtype=np.int32),
    )
    sec = {
        "groups": {"file": str(gpath), "var": "group"},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "items": [{"name": "c", "type": "counts", "by": ["cell", "group"], "grid": "g"}],
    }
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    store = tmp_path / "shard.zarr"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        st_set = stats_for(sec, case, tmp_path, n_particles=3, planned_steps=3,
                           particle_offset=2, numerics=num, output_path=str(store))
    init = make_state(np.array([4.0, 4.5, 5.0]), np.array([4.0, 4.5, 5.0]))
    run(case, init, num, n_steps=3, stats=st_set, particle_offset=2)
    ds = open_statistics(str(store)).items["c"]
    assert ds["group"].values.tolist() == [0, 1, 2]
    assert ds["count"].sizes["group"] == 3
    assert int(ds["count"].sel(group=0).sum()) == 0
    assert int(ds["count"].sel(group=1).sum()) == 9
    assert int(ds["count"].sel(group=2).sum()) == 0


def test_groups_are_not_checkpointed_and_are_read_on_every_leg(tmp_path):
    case = case_2d(n_time=8)
    gpath = _groups_file(
        tmp_path, np.arange(4), np.zeros(4, dtype=np.int64), [0, 1, 0, 1],
        group_values=np.array([0, 1], dtype=np.int32),
    )
    sec = {
        "groups": {"file": str(gpath), "var": "group"},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "items": [{"name": "c", "type": "counts", "by": ["cell", "group"], "grid": "g"}],
    }
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    store1 = tmp_path / "leg1.zarr"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        st1 = stats_for(sec, case, tmp_path, n_particles=4, planned_steps=6,
                        numerics=num, output_path=str(store1))
    init = make_state(np.array([4.0, 4.2, 4.4, 4.6]), np.array([4.0, 4.2, 4.4, 4.6]))
    run(case, init, num, n_steps=3, stats=st1)
    payload = st1.commit(2)
    assert "group" not in payload["arrays"].get("_set", {})
    for item_arrs in payload["arrays"].values():
        assert "group" not in item_arrs

    # Edit the groups file on disk before leg 2 -> provenance refuses resume.
    _groups_file(
        tmp_path, np.arange(4), np.zeros(4, dtype=np.int64), [1, 0, 1, 0],
        group_values=np.array([0, 1], dtype=np.int32),
    )
    store2 = tmp_path / "leg2.zarr"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        st2 = stats_for(sec, case, tmp_path, n_particles=4, planned_steps=6,
                        start_step_i=3, restart=payload, numerics=num, output_path=str(store2))
    with pytest.raises(ValueError, match=r"provenance\.groups"):
        st2.preflight(
            state=init, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
            sim_time_start=3 * 3600.0, start_time_idx=0, file_times=case.file_times,
            n_time_total=8, on_exhausted="stop", temporal_interp=True, dt=3600.0,
            direction=1, start_step_i=3, n_steps=3, particle_offset=0, realization_id=0,
        )


def test_leg_driver_runs_a_config_with_groups(tmp_path):
    gpath = _groups_file(
        tmp_path, np.arange(6), np.zeros(6, dtype=np.int64), [0, 1, 2, 0, 1, 2],
        group_values=np.array([0, 1, 2], dtype=np.int32),
    )
    sec = {
        "groups": {"file": str(gpath), "var": "group"},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "items": [{"name": "c", "type": "counts", "by": ["cell", "group"], "grid": "g"}],
    }
    yaml_path = case_2d_yaml(tmp_path / "case", n_particles=6, n_steps=6, statistics=sec)

    # Single run reference.
    from kelp.core.config import load_config
    cfg = load_config(str(yaml_path))
    ref_store = tmp_path / "ref.zarr"
    cfg = dataclasses.replace(
        cfg, statistics=dataclasses.replace(cfg.statistics, output_path=str(ref_store)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        run_tracking(cfg, verbose=False)

    # Two chunks via the leg driver, merged with concat_statistics --kind legs.
    seg_dir = tmp_path / "segments"
    rst_dir = tmp_path / "restarts"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        exec_driver(yaml_path, seg_dir, rst_dir, every=3)

    leg_stores = sorted(seg_dir.glob("stats_*.zarr"),
                        key=lambda p: int(p.stem.split("_")[1]))
    assert len(leg_stores) == 2
    merged = tmp_path / "merged.zarr"
    concat_statistics([str(p) for p in leg_stores], str(merged), kind="legs")

    ds_ref = open_statistics(str(ref_store)).items["c"]
    ds_m = open_statistics(str(merged)).items["c"]
    np.testing.assert_array_equal(ds_m["count"].values, ds_ref["count"].values)
    np.testing.assert_array_equal(ds_m["outside"].values, ds_ref["outside"].values)
    np.testing.assert_array_equal(ds_m["group"].values, ds_ref["group"].values)


def test_realizations_share_one_index(tmp_path, monkeypatch):
    from kelp.statistics import groups as groups_mod

    gpath = _groups_file(
        tmp_path, np.arange(6), np.zeros(6, dtype=np.int64), [0, 1, 0, 1, 0, 1],
        group_values=np.array([0, 1], dtype=np.int32),
    )
    sec = {
        "groups": {"file": str(gpath), "var": "group"},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "items": [{"name": "c", "type": "counts", "by": ["cell", "group"], "grid": "g"}],
    }
    cfg = case_2d_config(tmp_path / "run", n_particles=6, n_steps=3, num_runs=2,
                         run_interval=1, statistics=sec)
    calls = []
    real_load = groups_mod.load_groups

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(groups_mod, "load_groups", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        run_tracking(cfg, verbose=False)
    assert len(calls) == 1


def test_groups_do_not_change_a_store_without_the_key(tmp_path):
    case = case_2d(n_time=6)
    gpath = _groups_file(
        tmp_path, np.arange(4), np.zeros(4, dtype=np.int64), [0, 1, 0, 1],
        group_values=np.array([0, 1], dtype=np.int32),
    )
    base_sec = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "items": [{"name": "c", "type": "counts", "by": ["cell"], "grid": "g"}],
    }
    grp_sec = dict(base_sec, groups={"file": str(gpath), "var": "group"})
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    init = make_state(np.array([4.0, 4.2, 4.4, 4.6]), np.array([4.0, 4.2, 4.4, 4.6]))

    store_a = tmp_path / "a.zarr"
    store_b = tmp_path / "b.zarr"
    st_a = stats_for(base_sec, case, tmp_path, n_particles=4, planned_steps=3,
                     numerics=num, output_path=str(store_a))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        st_b = stats_for(grp_sec, case, tmp_path, n_particles=4, planned_steps=3,
                         numerics=num, output_path=str(store_b))
    run(case, init, num, n_steps=3, stats=st_a)
    run(case, init, num, n_steps=3, stats=st_b)

    ds_a = open_statistics(str(store_a)).items["c"]
    ds_b = open_statistics(str(store_b)).items["c"]
    np.testing.assert_array_equal(ds_b["count"].values, ds_a["count"].values)
    np.testing.assert_array_equal(ds_b["outside"].values, ds_a["outside"].values)
    assert ds_b["count"].dims == ds_a["count"].dims


def test_kelp_info_runs_with_by_group(tmp_path):
    g_with = _groups_file(
        tmp_path, np.arange(4), np.zeros(4, dtype=np.int64), [0, 1, 2, 0],
        name="with_attr.nc", group_values=np.array([0, 1, 2], dtype=np.int32),
    )
    g_without = _groups_file(
        tmp_path, np.arange(4), np.zeros(4, dtype=np.int64), [0, 1, 2, 0],
        name="without_attr.nc",
    )
    for gpath, known in ((g_with, True), (g_without, False)):
        sec = {
            "groups": {"file": str(gpath), "var": "group"},
            "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
            "items": [{"name": "c", "type": "counts", "by": ["cell", "group"], "grid": "g"}],
        }
        cfg = case_2d_config(tmp_path / f"info_{known}", n_particles=4, n_steps=4,
                             statistics=sec)
        with xr.open_dataset(cfg.data.ncinput) as ds:
            lines = info_lines(cfg, ds)
        item_lines = [ln for ln in lines if "item c " in ln]
        assert len(item_lines) == 1
        if known:
            # 16 cells x 3 groups = 48 bins
            assert "48 bins" in item_lines[0]
        else:
            assert "bins: known at run start" in item_lines[0]


# ---------------------------------------------------------------------------
# Memory estimate, format-1 invariance and kelp info lines
# ---------------------------------------------------------------------------

def test_group_index_is_in_the_estimate(tmp_path):
    """``memory_estimate`` adds ``4 * P`` for the per-particle group index to
    ``particle state`` and leaves ``checkpoint copies`` unchanged."""
    from kelp.statistics.config import memory_estimate

    p = 250
    gpath = _groups_file(
        tmp_path, np.arange(p), np.zeros(p, dtype=np.int64), np.arange(p) % 3,
        name="grp.nc", group_values=np.array([0, 1, 2], dtype=np.int32),
    )
    base_sec = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "items": [{"name": "c", "type": "counts", "by": ["cell"], "grid": "g"}],
    }
    grp_sec = dict(base_sec, groups={"file": str(gpath), "var": "group"})

    parsed_base = parse_statistics(base_sec, tmp_path)
    parsed_grp = parse_statistics(grp_sec, tmp_path)
    shapes = {"c": {"count": (("cell",), (16,)), "outside": ((), ())}}

    mem_base = dict(memory_estimate(parsed_base, n_particles=p, shapes=shapes,
                                    n_generations=1, inputs_bytes=0))
    mem_grp = dict(memory_estimate(parsed_grp, n_particles=p, shapes=shapes,
                                   n_generations=1, inputs_bytes=0))
    assert mem_grp["particle state"] == mem_base["particle state"] + 4 * p
    assert mem_grp["checkpoint copies"] == mem_base["checkpoint copies"]
    assert mem_grp["total"] == mem_base["total"] + 4 * p

    # End-to-end through StatisticsSet.preflight and summary_lines
    case = case_2d(n_time=4)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    init = make_state(np.full(p, 4.5), np.full(p, 4.5))
    st_base = stats_for(base_sec, case, tmp_path / "b", n_particles=p, planned_steps=3,
                        numerics=num)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        st_grp = stats_for(grp_sec, case, tmp_path / "g", n_particles=p, planned_steps=3,
                           numerics=num)
    for st in (st_base, st_grp):
        st.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
                     sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                     n_time_total=4, on_exhausted="stop", temporal_interp=True, dt=3600.0,
                     direction=1, start_step_i=0, n_steps=3, particle_offset=0, realization_id=0)
    mb = dict(st_base.memory)
    mg = dict(st_grp.memory)
    assert mg["particle state"] == mb["particle state"] + 4 * p
    assert mg["checkpoint copies"] == mb["checkpoint copies"]
    assert f"    groups: {gpath}, 3 groups" in st_grp.summary_lines()
    assert not any("groups:" in ln for ln in st_base.summary_lines())


def test_format1_estimate_is_unchanged(tmp_path):
    """The literal ``memory_estimate`` list for the format-1 golden section is unchanged."""
    from kelp.statistics.config import memory_estimate
    from tests import _gen_statistics_golden as gen

    case, init, numerics = gen._case()
    parsed = parse_statistics(gen.SECTION, tmp_path)
    store = tmp_path / "golden_stats.zarr"
    stats = stats_for(parsed, case, tmp_path, n_particles=init.n_particles,
                      planned_steps=gen.N_STEPS, numerics=numerics,
                      output_path=str(store), particle_weights=gen.WEIGHTS)
    stats.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=numerics,
                    ds=case.ds, sim_time_start=None, start_time_idx=0,
                    file_times=case.file_times, n_time_total=gen.N_TIME,
                    on_exhausted="stop", temporal_interp=True, dt=numerics.dt,
                    direction=1, start_step_i=0, n_steps=gen.N_STEPS,
                    particle_offset=0, realization_id=0)
    expected = [
        ("inputs", 3004),
        ("presence.count", 128000),
        ("presence.outside", 8),
        ("presence.weight", 128000),
        ("presence.outside_weight", 8),
        ("strips.count", 64),
        ("strips.outside", 8),
        ("lost.count", 1920),
        ("lost.outside", 8),
        ("sections.count", 32),
        ("sections.outside", 8),
        ("h40.count", 160),
        ("h40.outside", 8),
        ("at_age.count", 256),
        ("at_age.outside", 16),
        ("at_age.ended", 32),
        ("scratch", 1330),
        ("prev_state", 320),
        ("event buffers", 65000000),
        ("particle state", 1360),
        ("checkpoint copies", 259808),
        ("total", 65524350),
        ("write volume", 258528),
    ]
    assert stats.memory == expected
    direct = memory_estimate(
        parsed, n_particles=init.n_particles, shapes=stats.plan.shapes,
        n_generations=1, inputs_bytes=int(stats.inputs.nbytes),
        state_bytes={n: int(it.state_bytes(init.n_particles))
                     for n, it in stats._items.items()},
        row_bytes={"sections": 65}, rotated=False,
        scratch_bytes={n: 0 for n in stats._items},
    )
    assert direct == expected
    got_summary = "\n".join(stats.summary_lines()).replace(str(store), "<store>") + "\n"
    assert got_summary == (gen.DATA / "summary.txt").read_text()


def test_kelp_info_lines(tmp_path, capsys):
    """``kelp info`` prints the ``regions``, ``age_moments`` and ``groups`` line forms
    and imports neither ``kelp.tracking``, ``kelp.statistics.sampler``, nor
    ``kelp.numerics.sampling``."""
    import os
    import subprocess
    import sys

    from kelp.cli.main import main
    from kelp.core.config import load_config
    from kelp.statistics.config import format_bytes

    # Field file for age_moments (across: cross)
    lon_c = np.arange(2.5, 8.0, 1.0)
    lat_c = np.arange(2.5, 8.0, 1.0)
    fpath = tmp_path / "cross.nc"
    xr.Dataset(
        {"c": (("lat", "lon"), np.zeros((lat_c.size, lon_c.size), dtype=np.float64))},
        coords={"lon": lon_c, "lat": lat_c},
    ).to_netcdf(fpath)

    # Groups files: with and without group_values attribute
    g_with = _groups_file(
        tmp_path, np.arange(4), np.zeros(4, dtype=np.int64), [0, 1, 2, 0],
        name="fates_with.nc", group_values=np.array([0, 1, 2], dtype=np.int32),
    )
    g_without = _groups_file(
        tmp_path, np.arange(4), np.zeros(4, dtype=np.int64), [0, 1, 2, 0],
        name="fates_without.nc",
    )

    def _section(gpath: Path) -> Dict[str, Any]:
        return {
            "groups": {"file": str(gpath), "var": "group"},
            "grids": {
                "g": {"lonlat": {"lon": [2.0, 8.0, 1.0], "lat": [2.0, 8.0, 1.0]}},
            },
            "labels": {
                "sectors": {"grid": "g", "boxes": {
                    "A": [3.0, 5.0, 3.0, 7.0],
                    "B": [5.0, 7.0, 3.0, 7.0],
                }},
                "gates": {"grid": "g", "boxes": {"west": [2.0, 3.0, 3.0, 7.0]}},
            },
            "fields": {"cross": {"grid": "g", "file": str(fpath), "var": "c"}},
            "quantities": {"cross": {"quantum": 50.0, "max": 5.0e6}},
            "age_bins": {"a1": {"every_days": 1.0 / 24.0, "max_days": 2.0 / 24.0}},
            "cohorts": {"by": ["release_time"]},
            "items": [
                {
                    "name": "meander", "type": "regions",
                    "labels": "sectors", "source_labels": "gates",
                    "by": ["cohort", "age"], "age_bins": "a1",
                    "per_particle": True, "log": True,
                },
                {
                    "name": "disp", "type": "age_moments",
                    "by": ["cohort"],
                    "ages_days": [1.0, 2.0, 5.0, 10.0, 25.0, 40.0, 60.0, 90.0, 120.0],
                    "displacement": True, "across": "cross", "velocity": True, "davis": True,
                },
                {
                    "name": "by_grp", "type": "counts",
                    "grid": "g", "by": ["cell", "group"],
                },
            ],
        }

    yml_with = case_2d_yaml(tmp_path / "with_attr", n_particles=4, n_steps=4,
                            statistics=_section(g_with))
    cfg_with = load_config(str(yml_with))
    lines = info_lines(cfg_with, None)

    (rline,) = [ln for ln in lines if ln.lstrip().startswith("item meander ")]
    want_r_bytes = (16 + 12 + 16 + 6) * 8
    assert rline == (
        f"    item meander (regions, by [cohort, age]): 2 regions x 4 sources, "
        f"16 bins ({format_bytes(want_r_bytes)}), "
        "state 16 B per particle and layer + 1 B per 8 regions "
        "+ 50 B per particle and region (needs the particle count), "
        "rows 63 B + 8 per property"
    ), rline

    (aline,) = [ln for ln in lines if ln.lstrip().startswith("item disp ")]
    want_a_bytes = (45 * 9 + 9 * 2 + 9) * 8
    assert aline == (
        "    item disp (age_moments, by [cohort]): 9 ages, "
        "blocks displacement, across, velocity, davis, "
        f"9 bins, 47 arrays, {format_bytes(want_a_bytes)} ({want_a_bytes} B), "
        "state 10 B per particle; quanta dx 100, cross 50, u 0.001"
    ), aline

    assert f"    groups: {g_with}, 3 groups" in lines, lines
    (gitem,) = [ln for ln in lines if ln.lstrip().startswith("item by_grp ")]
    assert "108 bins" in gitem, gitem

    # CLI kelp info prints all three forms
    capsys.readouterr()
    rc = main(["info", str(yml_with)])
    out = capsys.readouterr().out
    assert rc == 0
    assert rline in out
    assert aline in out
    assert f"    groups: {g_with}, 3 groups" in out

    # Without group_values attribute: groups line + by_grp item says known at run start
    yml_without = case_2d_yaml(tmp_path / "without_attr", n_particles=4, n_steps=4,
                               statistics=_section(g_without))
    lines_no = info_lines(load_config(str(yml_without)), None)
    assert (f"    groups: {g_without}, groups known at run start "
            "(no group_values attribute)") in lines_no, lines_no
    (gitem_no,) = [ln for ln in lines_no if ln.lstrip().startswith("item by_grp ")]
    assert "bins: known at run start" in gitem_no, gitem_no

    # Subprocess import isolation: kelp info imports neither tracking nor sampler
    code = (
        "import sys\n"
        "from kelp.cli.main import main\n"
        f"rc = main(['info', {str(yml_with)!r}])\n"
        "assert rc == 0, f'rc={rc}'\n"
        "print([m for m in ('kelp.tracking', 'kelp.statistics.sampler', "
        "'kelp.numerics.sampling') if m in sys.modules])\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert proc.stdout.strip().endswith("[]"), proc.stdout

