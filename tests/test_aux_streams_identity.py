"""Runs without auxiliary streams and velocity terms write what they wrote before either existed.

Every run without ``data.aux_streams`` and without an ``update_state`` or ``velocity_add``
kernel must be byte-identical to the last commit before the auxiliary streams (63ed0ab):
the trajectory, statistics and restart stores, the run record, the statistics compatibility
record, the ``kelp info`` text, the shared-fields tag and every rendered driver.  The
literals below were produced by running the builders of this file on that commit (the same
file, the same helpers, the same environment) and are compared here with the current source.

1. :func:`test_identity_runs` -- five configured runs through ``kelp run --resume`` (uncut),
   each with a statistics section, on synthetic stores written into ``tmp_path``:

   * ``healpix_2d``: a 2-D HEALPix run (``nside`` 8, u and v varying by cell and record),
     RK2 with the linear time blend, Zarr; ``counts``, ``failures``, a ``crossings`` line,
     cohorts by release time and the end record;
   * ``healpix_3d``: the same store in 3-D with ``w`` on the interfaces (columns of one, two
     and three wet layers), RK2, NetCDF; ``counts`` by depth, ``failures`` and ``snapshots``;
   * ``fesom2_3d``: a FESOM2 z-level run (UGRID mesh diagnostic, node velocities) with the
     constant vertical ``A_z`` kick, depth and coastal-element beaching on a falling and
     rising tide with ``resuspension: auto``, two pulses, a maximum age, RK4, NetCDF;
     ``budget``, ``counts``, ``failures``, ``snapshots``, ``crossings`` and the end record;
   * ``dvm_isolume`` and ``dvm_solar_switch``: the diel vertical migration module on the flat
     column at 5 E, 60 N from 03:00 UT on 2009-05-01 (the sunrise at 03:45:40 falls inside
     the run), the isolume rule with the solar light and the ``A_z`` kick, and the solar
     switch without it; ``counts`` by depth and the end record.

2. :func:`test_checkpoint_of_previous_version_resumes` -- the ``fesom2_3d`` run cut after
   global step 5 on 63ed0ab: its inputs, configuration, partial trajectory store, statistics
   store and standalone restart are committed under ``tests/data/identity_checkpoint`` (the
   work folder written as ``<work>``).  The current source resumes it and must write the
   records of the uncut run of test 1 and the stores of :data:`RESUMED` and
   :data:`RESUMED_DATA`.

3. :func:`test_driver_fingerprints_unchanged` -- the init, column and post-step drivers that
   the preflight of ``kelp info`` renders for buoyancy (with and without re-entrainment), the
   three diel-migration rules and the sea-ice module (pure, and with LANDFAST and the year
   class): the SHA-256 of each driver's text, and its fingerprint.

The ``.data`` and ``stats.meta`` digests of ``fesom2_3d`` were taken again when a step of the bed
became a wall (:mod:`kelp.engine.bed`): particles of this case met the bed of their element.
Without that rule the source gives the digests of 63ed0ab.

What a digest covers.  The stores are described by ``tests/_gen_golden_stores.describe``
(after its raw checks): NetCDF variables in creation order, Zarr arrays, their dims, dtypes,
fill values and attributes, the global attributes, the statistics manifest; the engine
version, the work folder (``<work>``) and the run records' ``data_stat`` (file sizes and
modification times: reduced to the keys) are normalised there.  Each store gives two
digests: ``<role>.meta`` (the structure and every attribute) and ``<role>.data`` (the raw
bytes of every array; for the statistics store the SHA-256 of every array).  ``run_record``
is the trajectory store's ``kelp_run_record`` and ``compat`` the statistics store's
compatibility record, both normalised the same way.  ``info`` is the standard output of
``kelp info`` with the work folder written as ``<work>``.  ``tag`` is the shared-fields tag
of the configuration with the engine version written as ``<version>``, the work folder as
``<work>`` and each input path's file stats reduced to the file names (the generation is
``identity``).

The ``.data`` digests hold only where the floats are the same bits: they are compared when
the environment fingerprint (``tests/_bitwise.env_fingerprint``, the JIT flag left out: the
JIT and ``NUMBA_DISABLE_JIT=1`` wrote the same bits on 63ed0ab) equals the generating
environment's; every other digest is compared everywhere.  A fingerprint hashes the
library versions and walks other code without the JIT, so the fingerprints are compared only
with :data:`FINGERPRINT_VERSIONS` and the JIT on; the driver texts always.

Each test names the mutant that turns it red in its docstring.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import os
import re
import shutil
import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import numpy as np
import pytest
import yaml

#: The committed checkpoint of the ``fesom2_3d`` run cut after global step 5.
CHECKPOINT_DIR = Path(__file__).resolve().parent / "data" / "identity_checkpoint"
#: The placeholder of the work folder in the committed checkpoint.
WORK = "<work>"
#: The global step after which the checkpoint run stopped.
CUT_STEP = 5
#: The modification time (ns) of every input file of the checkpoint run: the run record
#: holds each input's size and modification time, and a resume compares them.
INPUT_MTIME_NS = 1_700_000_000_000_000_000
#: The generation of the shared-fields tag.
TAG_GENERATION = "identity"


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(monkeypatch):
    """No ``KELP_GENERATED_DIR``: each run writes its drivers into its own folder."""
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    monkeypatch.delenv("KELP_SHARED_FIELDS_GENERATION", raising=False)


# ---------------------------------------------------------------------------
# the runs
# ---------------------------------------------------------------------------

def _yaml(path: Path, doc: Dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return path


def _seed_file(path: Path, rows) -> Path:
    path.write_text("".join(" ".join(repr(float(x)) for x in row) + "\n" for row in rows),
                    encoding="utf-8")
    return path


def _healpix_store(path: Path, *, with_w: bool) -> Path:
    """A HEALPix store of ``nside`` 8 (``tests/test_healpix_reader._make_uv_store``): wet
    below 60 N, columns of three wet layers south of the equator, two north of it and one at
    every fifth pixel, ``avg_zos`` 0.25 m, with ``w`` 1e-4 m/s up on the interfaces; u and v
    rewritten to vary by level, cell and record (``tests/_gen_golden_3d._rewrite_healpix_uv``),
    three daily records from 2020-01-02."""
    from tests._gen_golden_3d import _rewrite_healpix_uv
    from tests.test_healpix_reader import _make_uv_store, _pix_lonlat, _wet
    nside = 8
    plon, plat = _pix_lonlat(nside, "nest")
    nfin = np.where(_wet(plat), np.where(plat < 0, 3, 2), 0)
    nfin[::5] = np.where(_wet(plat[::5]), 1, 0)
    store = _make_uv_store(path, nside=nside, with_eta=True, with_w=with_w,
                           n_finite_levels=nfin, w_value=1.0e-4)
    _rewrite_healpix_uv(store, plon, plat)
    return store


def _healpix_2d(workdir: Path) -> Path:
    """2-D HEALPix, RK2, 24 hourly steps, Zarr; seeds south and north of the equator, one
    beside the line ``m005`` (lon 0.05)."""
    store = _healpix_store(workdir / "hp.nc", with_w=False)
    seeds = _seed_file(workdir / "seeds.dat", [
        (-150.0, -8.0), (-60.0, -2.0), (0.0, 3.0), (-0.1, -4.0), (45.0, 51.0),
        (120.0, 10.0), (170.0, -20.0), (30.0, 45.0)])
    return _yaml(workdir / "config.yaml", {
        "mode": {"Fdrift2D": True, "Fdrift3D": False, "time_dir": 1.0},
        "numerics": {"dt": 3600.0, "integrator": "rk2", "temporal_interp": True,
                     "uv_interp": "barycentric", "output_freq": 1},
        "mesh": {"type": "healpix", "meshpath": str(store)},
        "data": {"ncinput": str(store), "inicloud": str(seeds),
                 "output_path": str(workdir / "out.zarr"), "time_averaging": "instant"},
        "time": {"start_time_idx": 0, "n_steps": 24},
        "statistics": {
            "grids": {"g": {"lonlat": {"lon": [-180.0, 180.0, 30.0],
                                       "lat": [-60.0, 60.0, 20.0]}}},
            "windows": {"day": {"every": "1D"}},
            "cohorts": {"by": ["release_time"]},
            "end_record": True,
            "items": [
                {"name": "presence", "type": "counts", "grid": "g", "window": "day",
                 "by": ["cell", "window", "cohort"]},
                {"name": "lost", "type": "failures", "grid": "g", "by": ["cell"]},
                {"name": "sec", "type": "crossings", "by": ["line", "direction"],
                 "per_particle": True,
                 "lines": {"inline": [{"name": "m005",
                                       "coords": [[0.05, -10.0], [0.05, 10.0]]}]}},
            ],
        },
    })


def _healpix_3d(workdir: Path) -> Path:
    """3-D HEALPix on the interface table 0, 10, 30, 70 m, RK2 with barycentric u, v and w,
    24 hourly steps, NetCDF."""
    from tests.test_healpix_reader import LEVELS_M
    store = _healpix_store(workdir / "hp3d.nc", with_w=True)
    lon = np.repeat([-150.0, -60.0, 0.0, 120.0], 3)
    lat = np.tile([-8.0, 3.0, 40.0], 4)
    z = np.array([6.3, 15.0, 25.0, 29.5, 2.0, 47.6] * 2)
    seeds = _seed_file(workdir / "seeds.dat", list(zip(lon, lat, z)))
    return _yaml(workdir / "config.yaml", {
        "mode": {"Fdrift2D": False, "Fdrift3D": True, "time_dir": 1.0},
        "numerics": {"dt": 3600.0, "integrator": "rk2", "temporal_interp": True,
                     "uv_interp": "barycentric", "w_interp": "barycentric",
                     "output_freq": 1},
        "mesh": {"type": "healpix", "meshpath": str(store), "levels": list(LEVELS_M)},
        "data": {"ncinput": str(store), "inicloud": str(seeds),
                 "output_path": str(workdir / "out.nc"), "time_averaging": "instant"},
        "time": {"start_time_idx": 0, "n_steps": 24},
        "statistics": {
            "grids": {"g": {"lonlat": {"lon": [-180.0, 180.0, 60.0],
                                       "lat": [-60.0, 60.0, 30.0]}}},
            "depth_bins": {"layers": [0.0, 15.0, 70.0]},
            "cohorts": {"by": ["release_depth"]},
            "items": [
                {"name": "presence", "type": "counts", "grid": "g",
                 "depth_bins": "layers", "by": ["cell", "depth", "cohort"]},
                {"name": "lost", "type": "failures", "grid": "g", "by": ["cell"]},
                {"name": "at_age", "type": "snapshots", "grid": "g", "by": ["cell"],
                 "ages_days": [0.25, 0.5]},
            ],
        },
    })


def _fesom2_3d(workdir: Path) -> Path:
    """The z-level case of ``tests/_gen_golden_stores._beach_maxage_run`` (its mesh, tide,
    seeds and statistics section) with RK4: the ``A_z`` kick, depth and coastal-element
    beaching with ``resuspension: auto``, two pulses four steps apart, a maximum age of six
    steps; 12 steps of one hour, NetCDF."""
    from tests import _gen_golden_stores as gs
    mesh, data = gs._zlevel_files(workdir, depth=gs._strip_depth, eta=gs._BEACH_ETA,
                                  n_time=len(gs._BEACH_ETA))
    return gs._yaml3d(
        workdir, mesh={"type": "fesom2", "meshpath": str(mesh)}, data=data,
        seeds=gs._BEACH_SEEDS, mode=gs._ZMODE,
        numerics={**gs._ZNUM, "integrator": "rk4",
                  "diffusion": {"enabled": True, "az_enabled": True,
                                "az_const": 5.0e-3, "seed": 7},
                  "beaching": {"enabled": True, "criteria": ["depth", "coastal_element"],
                               "depth_min": 0.3, "use_eta": True,
                               "resuspension": "auto", "min_wet_steps": 1}},
        time_={"start_time_idx": 0, "n_steps": 12, "n_pulses": 2,
               "pulse_interval": 4 * gs.DT, "max_age_days": 6 * gs.DT / 86400.0},
        statistics=copy.deepcopy(gs._STATS_3D), output="out.nc")


#: The interfaces of the diel-migration column, m.
DVM_LEVELS = (0.0, 10.0, 20.0, 50.0, 100.0, 200.0, 300.0)
#: The grid centre that puts ``tests._column_mesh.seed_rows`` at 5 E, 60 N.
DVM_CENTER = (4.95, 60.05)
DVM_SOLAR = {"rule": "solar_switch", "w_down": 0.01, "night_band": [0.0, 30.0],
             "day_band": [100.0, 150.0]}
DVM_ISOLUME = {"rule": "isolume", "w_down": 0.01, "i_pref": 5.0e-3,
               "light": {"source": "solar", "i_zen": 1.0, "epsilon": 1.0e-3}}
DVM_FIXED = {"rule": "fixed_band", "w_down": 0.01, "band": [50.0, 80.0]}
#: The statistics section of the column runs.
DVM_STATS = {
    "grids": {"g": {"lonlat": {"lon": [4.0, 6.0, 1.0], "lat": [59.0, 61.0, 1.0]}}},
    "depth_bins": {"layers": [0.0, 30.0, 100.0, 150.0, 300.0]},
    "end_record": True,
    "items": [{"name": "presence", "type": "counts", "grid": "g", "depth_bins": "layers",
               "by": ["cell", "depth"]}],
}


def _dvm(workdir: Path, settings, diffusion) -> Path:
    """The flat column of ``tests/_column_mesh`` (no flow), hourly records from 2009-05-01
    00:00 UT, the run from record 3 for 24 steps of 300 s; seeds at 60, 80, 200 and 250 m."""
    from tests import _column_mesh as cm
    mesh, data = cm.column_files(workdir / "data", DVM_LEVELS, n_time=8, center=DVM_CENTER,
                                 t0="2009-05-01 00:00:00")
    rows = cm.seed_rows((60.0, 80.0, 200.0, 250.0), center=DVM_CENTER)
    return cm.column_config(workdir, mesh, data, rows, dt=300.0, n_steps=24,
                            modules={"dvm": copy.deepcopy(settings)}, diffusion=diffusion,
                            numerics={"output_float32": False},
                            time_={"start_time_idx": 3},
                            statistics=copy.deepcopy(DVM_STATS))


def _dvm_isolume(workdir: Path) -> Path:
    return _dvm(workdir, DVM_ISOLUME, {"enabled": True, "az_enabled": True,
                                       "az_const": 1.0e-3, "seed": 9})


def _dvm_solar_switch(workdir: Path) -> Path:
    return _dvm(workdir, DVM_SOLAR, {"az_enabled": False})


#: name -> builder of the configuration in a work folder (returns the YAML path)
CASES: Dict[str, Callable[[Path], Path]] = {
    "healpix_2d": _healpix_2d,
    "healpix_3d": _healpix_3d,
    "fesom2_3d": _fesom2_3d,
    "dvm_isolume": _dvm_isolume,
    "dvm_solar_switch": _dvm_solar_switch,
}


# ---------------------------------------------------------------------------
# the digests
# ---------------------------------------------------------------------------

def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha_json(obj) -> str:
    return _sha_text(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str))


def _quiet(fn, *args):
    """``fn(*args)`` with warnings ignored and its standard output and error captured:
    ``(result, stdout)``."""
    out, err = io.StringIO(), io.StringIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            result = fn(*args)
    return result, out.getvalue()


def _work_prefixes(workdir: Path):
    return sorted({str(Path(workdir)), str(Path(workdir).resolve())}, key=len, reverse=True)


def _sub_work(text: str, workdir: Path) -> str:
    for p in _work_prefixes(workdir):
        text = text.replace(p, WORK)
    return text


#: the elapsed times the mesh reader prints, e.g. ``(0.0s)``
_ELAPSED = re.compile(r"\(\d+(?:\.\d+)?s\)")


def info_text(cfg: Path) -> str:
    """The standard output of ``kelp info <cfg>`` (exit status 0), the work folder written as
    ``<work>`` and the elapsed times of the mesh reader as ``(<s>)``; without the ``Seeds:``, ``Run:``
    and ``Velocity:`` lines, which 63ed0ab did not print."""
    from kelp.cli.main import main
    rc, out = _quiet(main, ["info", str(cfg)])
    assert rc == 0, out
    for label in ("Seeds:", "Run:", "Velocity:"):
        out, n = re.subn(rf"^ *{label} .*\n", "", out, flags=re.MULTILINE)
        assert n == 1, (label, out)
    out = re.sub(r"^ *Diffusion: .*\n", "", out, flags=re.MULTILINE)      # of a run with diffusion, later than 63ed0ab
    return _ELAPSED.sub("(<s>)", _sub_work(out, Path(cfg).parent))


def normalised_tag(cfg: Path) -> str:
    """The shared-fields tag of ``cfg`` with the engine version ``<version>``, the work folder
    ``<work>`` and each input's stats reduced to the file names, generation ``identity``."""
    import kelp.tracking as tracking
    from kelp.core.config import load_config
    config = load_config(str(cfg))
    config.numerics.shared_fields_generation = TAG_GENERATION
    workdir = Path(cfg).parent
    real_dumps, real_stat, real_version = json.dumps, tracking._path_fingerprint, \
        tracking._kelp_version

    def dumps(obj, *a, **k):
        return _sub_work(real_dumps(obj, *a, **k), workdir)

    def names(path):
        return [e[0] if isinstance(e, list) else e for e in real_stat(path)]

    json.dumps, tracking._path_fingerprint = dumps, names
    tracking._kelp_version = lambda: "<version>"
    try:
        return tracking._shared_fields_tag(config)
    finally:
        json.dumps, tracking._path_fingerprint = real_dumps, real_stat
        tracking._kelp_version = real_version


#: the ``long_name`` of ``vel_w`` in a run whose module moves the particle up or down, and the
#: text 63ed0ab wrote for every run
_VEL_W_NOW = ("vertical velocity of the water at the particle, positive down (sigma meshes: the "
              "dia-sigma flux), without the particle's own speed (")
_VEL_W_63ED0AB = ("vertical flow velocity at the particle, positive down (sigma meshes: the "
                  "dia-sigma flux)")


def _vel_w_of_63ed0ab(meta):
    """``meta`` of a trajectory store with the ``long_name`` of ``vel_w`` as 63ed0ab wrote it."""
    text = json.dumps(meta)
    return json.loads(re.sub(re.escape(json.dumps(_VEL_W_NOW)[1:-1]) + r"[^)]*\)",
                             _VEL_W_63ED0AB, text))


def store_digests(paths: Dict[str, Path], workdir: Path) -> Dict[str, str]:
    """``<role>.meta`` and ``<role>.data`` of the trajectory store, the restart and the
    statistics store (``tests/_gen_golden_stores.describe``), ``run_record`` and ``compat``."""
    from tests._gen_golden_stores import describe
    desc = describe(paths, workdir)
    out: Dict[str, str] = {}
    for role in ("traj", "restart"):
        meta = json.loads(str(desc[f"{role}/meta"]))
        out[f"{role}.meta"] = _sha_json(_vel_w_of_63ed0ab(meta) if role == "traj" else meta)
        h = hashlib.sha256()
        for key in sorted(k for k in desc if k.startswith(f"{role}/data__")):
            h.update(key.encode("utf-8"))
            h.update(np.ascontiguousarray(desc[key]).tobytes())
        out[f"{role}.data"] = h.hexdigest()
        if role == "traj":
            attrs = meta["attrs"] if meta["format"] == "netcdf" else meta["groups"]["/"]
            out["run_record"] = _sha_text(attrs["kelp_run_record"][0])
    manifest = json.loads(str(desc["stats/manifest"]))
    arrays = {k: v.pop("sha256") for k, v in manifest.items() if "sha256" in v}
    out["stats.meta"] = _sha_json(manifest)
    out["stats.data"] = _sha_json(arrays)
    out["compat"] = _sha_json(manifest["/"]["attrs"]["compat"])
    return out


def run_outputs(workdir: Path) -> Dict[str, Path]:
    """``traj``, ``stats`` and ``restart`` of a resume-mode run in ``workdir``."""
    from tests import _resume_helpers as rh
    traj, stats, restart = rh._discover_outputs(Path(workdir))
    assert traj is not None and stats is not None and restart is not None, (traj, stats,
                                                                            restart)
    return {"traj": traj, "stats": stats, "restart": restart}


def case_digests(name: str, workdir: Path) -> Dict[str, str]:
    """Build case ``name`` in ``workdir``, take its ``kelp info`` text and tag, run it uncut
    and digest its outputs."""
    from tests import _resume_helpers as rh
    workdir.mkdir(parents=True, exist_ok=True)
    cfg = CASES[name](workdir)
    out = {"info": _sha_text(info_text(cfg)), "tag": normalised_tag(cfg)}
    _quiet(rh.uncut, cfg)
    out.update(store_digests(run_outputs(workdir), workdir))
    return out


# ---------------------------------------------------------------------------
# the checkpoint fixture
# ---------------------------------------------------------------------------

def _sha_pairs(obj, found) -> None:
    """Collect every ``{"text": ..., "sha256": ...}`` of a JSON value (a compatibility record's
    sections), also inside JSON text held in a string."""
    if isinstance(obj, dict):
        if set(obj) == {"text", "sha256"} and isinstance(obj["text"], str):
            found.append((obj["text"], obj["sha256"]))
        for v in obj.values():
            _sha_pairs(v, found)
    elif isinstance(obj, list):
        for v in obj:
            _sha_pairs(v, found)
    elif isinstance(obj, str) and obj[:1] in "{[":
        try:
            _sha_pairs(json.loads(obj), found)
        except ValueError:
            pass


def relocate_text(text: str, old: str, new: str) -> str:
    """``text`` with the folder ``old`` written as ``new``, and the SHA-256 of every record
    section whose text changed recomputed (the text is JSON, or a string holding JSON)."""
    if old not in text:
        return text
    pairs: list = []
    try:
        _sha_pairs(json.loads(text), pairs)
    except ValueError:
        pass
    out = text.replace(old, new)
    for sec_text, sha in pairs:
        if old in sec_text:
            out = out.replace(sha, _sha_text(sec_text.replace(old, new)))
    return out


def relocate(folder: Path, old: str, new: str) -> None:
    """Write the folder ``old`` as ``new`` in every file of ``folder`` that names it: the
    text files (the configuration), the attributes of the NetCDF files and the metadata of
    the Zarr stores (``zarr.json``); record sections get their SHA-256 again."""
    import netCDF4
    for path in sorted(Path(folder).rglob("*")):
        if path.is_dir():
            continue
        if path.suffix == ".nc":
            with netCDF4.Dataset(str(path), "r+") as ds:
                for obj in [ds, *ds.variables.values()]:
                    for key in obj.ncattrs():
                        val = obj.getncattr(key)
                        if isinstance(val, str) and old in val:
                            obj.setncattr(key, relocate_text(val, old, new))
            continue
        if path.name == "zarr.json" or path.suffix in (".yaml", ".dat", ".txt"):
            text = path.read_text(encoding="utf-8")
            if old in text:
                path.write_text(relocate_text(text, old, new), encoding="utf-8")


def set_input_mtimes(folder: Path) -> None:
    """Give every input file of the checkpoint run (the mesh diagnostic, the data file, the
    seed file) the modification time :data:`INPUT_MTIME_NS`."""
    for name in ("fesom.mesh.diag.nc", "data.nc", "seeds.dat"):
        os.utime(Path(folder) / name, ns=(INPUT_MTIME_NS, INPUT_MTIME_NS))


#: The files of the checkpoint: the inputs and configuration, then what the cut job wrote.
CHECKPOINT_FILES = ("config.yaml", "data.nc", "fesom.mesh.diag.nc", "seeds.dat", "out.nc",
                    "out_stats.zarr", "out_stats_restart.nc")


# ---------------------------------------------------------------------------
# the drivers
# ---------------------------------------------------------------------------

BUOYANCY = {"w_sink": {"source": "constant", "value": 1.0e-3},
            "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}
BUOYANCY_REENTRAIN = {"w_sink": {"source": "lognormal", "median": 1e-3, "sigma_ln": 0.5},
                      "surface_outcome": "to_surfaced", "bed_outcome": "to_settled",
                      "reentrain": {"tau": 3600.0, "depth": [2.0, 3.2]}}


def _column_driver_config(workdir: Path, modules) -> Path:
    from tests import _column_mesh as cm
    mesh, data = cm.column_files(workdir / "data", DVM_LEVELS, n_time=8, center=DVM_CENTER,
                                 t0="2009-05-01 00:00:00")
    rows = cm.seed_rows((60.0, 80.0), center=DVM_CENTER)
    return cm.column_config(workdir, mesh, data, rows, dt=300.0, n_steps=4, modules=modules,
                            diffusion={"az_enabled": False}, time_={"start_time_idx": 3})


def _sea_ice_driver_config(workdir: Path, settings) -> Path:
    from tests._sea_ice_meshes import lonlat_mesh
    from tests._sea_ice_synth import fesom2_ice_case, sea_ice_yaml
    case = fesom2_ice_case(workdir, lonlat_mesh(0.0, 2.0, 70.0, 72.0, 0.5))
    return sea_ice_yaml(workdir, mesh={"type": "fesom2", "meshpath": str(case.mesh_path)},
                        data={"ncinput": str(case.data_dir), "inicloud": str(case.seeds)},
                        modules={"sea_ice": dict(settings)})


#: name -> (builder, module section); the sea-ice cases need the sea-ice module
DRIVER_CASES: Dict[str, Tuple[Callable[[Path, Any], Path], Dict[str, Any]]] = {
    "buoyancy": (_column_driver_config, {"buoyancy": BUOYANCY}),
    "buoyancy_reentrain": (_column_driver_config, {"buoyancy": BUOYANCY_REENTRAIN}),
    "dvm_solar_switch": (_column_driver_config, {"dvm": DVM_SOLAR}),
    "dvm_isolume": (_column_driver_config, {"dvm": DVM_ISOLUME}),
    "dvm_fixed_band": (_column_driver_config, {"dvm": DVM_FIXED}),
    "sea_ice_pure": (_sea_ice_driver_config, {"mode": "pure", "conc_var": "a_ice"}),
    "sea_ice_landfast_year_class": (_sea_ice_driver_config,
                                    {"mode": "pure", "conc_var": "a_ice", "landfast": True,
                                     "year_class": True}),
}


def driver_digests(name: str, workdir: Path) -> Dict[str, Any]:
    """``{kind: [fingerprint, text sha256]}`` of the drivers the preflight of ``kelp info``
    renders for case ``name`` (``init``, ``column``, ``post``), and the names of the other
    driver slots of the plan that hold a driver (none expected)."""
    import kelp.engine.preflight as pf
    workdir.mkdir(parents=True, exist_ok=True)
    build, modules = DRIVER_CASES[name]
    cfg = build(workdir, modules)
    plans: list = []
    real = pf.preflight_realizations

    def spy(*a, **k):
        out = real(*a, **k)
        plans.extend(out)
        return out

    pf.preflight_realizations = spy
    try:
        info_text(cfg)
    finally:
        pf.preflight_realizations = real
    assert plans, name
    plan = plans[0].plan
    out: Dict[str, Any] = {}
    for kind in ("init", "column", "post"):
        drv = getattr(plan, kind)
        if drv is not None:
            out[kind] = [drv[1], _sha_text(drv[0])]
    extra = sorted(k for k in ("add", "update") if getattr(plan, k, None))
    out["other"] = extra
    return out


# ---------------------------------------------------------------------------
# the literals (63ed0ab)
# ---------------------------------------------------------------------------

#: the environment the ``.data`` digests were computed in (``tests/_bitwise.env_fingerprint``
#: without ``numba_disable_jit``: the JIT and ``NUMBA_DISABLE_JIT=1`` gave the same bits)
ENV: Dict[str, Any] = {
    'libc': ['glibc', '2.28'],
    'llvmlite': '0.47.0',
    'machine': 'x86_64',
    'numba': '0.65.1',
    'numpy': '2.4.6',
    'numpy_avx512f': False,
    'python': '3.13',
}
#: the library versions of the fingerprints (``sys.version``, numba, llvmlite, numpy)
FINGERPRINT_VERSIONS: Tuple[str, ...] = (
    '3.13.13 | packaged by conda-forge | (main, Apr  8 2026, 02:00:33) [GCC 14.3.0]',
    '0.65.1', '0.47.0', '2.4.6')
#: case -> every digest but ``.data`` (compared everywhere); ``info`` and ``traj.meta`` of
#: ``dvm_isolume`` without the attribute ``column_az_guard_f`` of that version
DIGESTS: Dict[str, Dict[str, str]] = {
    'dvm_isolume': {
        'compat': 'bfc0c7bd41f6f48a9ac4d776108c0846a363aebad2903916d1fe7523422771f4',
        'info': '52175a5e70855af06985425661177ee0e35f198fa923d99b4312c4d2904e6bc8',
        'restart.meta': 'a0ef3120c2d9109ee374f61bf20cbd60635b658e0bac1677427f4ce5c9b5fba1',
        'run_record': '82b9bad81e9af47a75689b2fbbdd411a873b742288f524272716eaf606ab78ca',
        'stats.meta': '4e821153cbfffa3126834745bf9be7a7cbaede7a70577d6632056d5a1f559821',
        'tag': 'c405df1db121b0b3',
        'traj.meta': '5041de54814f1f5e6cb379a2dacebab28dbf0cbb525babe0c91b975c27f7b922',
    },
    'dvm_solar_switch': {
        'compat': '5f8ab10f2ac34ac863f3538ba7bc01c0aaf42e219ed1d970977219173fea75e5',
        'info': 'c0bc9e1f220f23fc85b30b8e0a28bfcd414846c4085b437605b1cefd139e7098',
        'restart.meta': 'a2c65384985459b890203250213e2e96c1d2a07a1e83a168c3782e55dc630d75',
        'run_record': 'b2b5334b7f17ad0b3079bf4cef7933d766b2e9a536c2b79426e88d77206c02e2',
        'stats.meta': 'e4c1ed7d354c7911cafb3a18304f80d50e49d880e2706ce77151e8243c218869',
        'tag': 'cf52ddf14f2ba381',
        'traj.meta': 'e557294286a48fc401d8dff0f0718342a1823bbfa04ee412d7d6d96916db4657',
    },
    'fesom2_3d': {
        'compat': 'c051a4b41c2e115acc7742926e4929d0410c44bb6e89767cde644cb7638d18ff',
        'info': '9763fc3d32c1f2996802f762f23e84198ca561e21f4d5059daf7dbb35aacd2ab',
        'restart.meta': 'bc505e44a780691d14d88705ff8744f656c5521e8a652d6119e7271e682ac4d4',
        'run_record': '4ebeede73fd354ce034ca42ab3cd459b7d00d6f92b646195175c1638a837f5ab',
        'stats.meta': 'a0e7bab4e324787acd0806b831a4e2653c6b093e26ab54fcd235e6f985e5a1ac',
        'tag': 'd2fc90b64187c312',
        'traj.meta': '92030588bc7e1e829a80167a399a46483682e25c8a6170f5f9348442ef6b52cd',
    },
    'healpix_2d': {
        'compat': '53f3691e679eb6d78ead03cb4a8aeb76e98f937fdb13698d20236521f01b5384',
        'info': '6749b740ce51fa64e0277a049fb25c4de5583d40c85c014d7580b45f08b0f27e',
        'restart.meta': '5f3ec4489f6a653265be3c47b437b31436cb0e026d4d31b6d15809b301448f01',
        'run_record': '5a783d29b6b6fb2687dec2306d4a95aae62b58f14dec926baaaa93b2f5d79f6e',
        'stats.meta': '1fc2e07f95002f76077eb87f4baa581cc7d820aeaae32faee490a9e99f3aeb58',
        'tag': '6240e227e8b8c9f1',
        'traj.meta': '4106da18c5e54928acb2709e65c72ac3b3110de7b929b4b94688975ad3646e03',
    },
    'healpix_3d': {
        'compat': '7bca0075a951714ac9054828a8ccc37c3292cac85f43f958109b145085b38a4d',
        'info': '9793fd776353ea768d7a68ed3d6ef13f875e47afcf138ac8ebe1b3584915b84e',
        'restart.meta': '10e3c23f71a6da9b33d97516d5f8fffde31067bc609eb36656c4dc5cbe5da814',
        'run_record': 'fe5ae6b5ffef1065b49ae69bd3a6c86fb23c9caae7be2bce56b80b17df1b682d',
        'stats.meta': '5e725dc617a40d016b5be639c5b6e132e362e9b997a34ff6c423b56540a122a0',
        'tag': 'f456a22b32dde1c3',
        'traj.meta': '4aabc5ebdd7ab10256a59f6bd87583199b5118bc491dc34984ee5ca21734ae78',
    },
}
#: case -> ``.data`` digests (compared in the environment :data:`ENV`)
DATA: Dict[str, Dict[str, str]] = {
    'dvm_isolume': {
        'restart.data': 'fcb29168c1f9fa832aa2b4cb9782df11f4cfebb62beb82ca4a1d4e8ad14db850',
        'stats.data': '94dd88b2aa928bd846e278364359ec30942bddf09a0788d444e795616b79ff8d',
        'traj.data': '1559bb20746275facc3793dc1ca71b35b2e40a94fb98f24ea7b5228e8f802033',
    },
    'dvm_solar_switch': {
        'restart.data': '81cc738c9b61cedd0f82532ebaae5a4a0aa6bd7e48c5df08cbafe0893745d775',
        'stats.data': 'a57dba3ff17181566084ae8b74cf5c58b5825749568e13c6aa27a6e1d2923687',
        'traj.data': '6828a4df46d198b887185e90fb4144bf1607f9ea35ff7576bbc6db3d671a9a15',
    },
    'fesom2_3d': {
        'restart.data': '5b1aba011e9ca561e4f54bc675b51ae77965fccc18d0a507f5c4946cdce407fa',
        'stats.data': '01f81d474225c30b4b3b79ca938a08489a23e6e6df0df5d2e74c70a9e565070b',
        'traj.data': 'c56ea88970bc7ca219390449f8b2e5adbe4ffd14ceff126f25eaee7f4e7ed806',
    },
    'healpix_2d': {
        'restart.data': '362102d2dba07d66a02aacd3ca470c851db0cca791cfd45200dd05a0243d012a',
        'stats.data': '22a0fd8871343568fd40a068f9b40a64aaf57a5513c2dbf29aeb820273b4a503',
        'traj.data': '1d9eb12ad0f9b86366ca394a5b42444f3be1a65a2e85543560ad54139564fd15',
    },
    'healpix_3d': {
        'restart.data': '36a3ea9a12802e90985174eba1cc5a79d63a4eff9a11f23d7653a0267a52fa80',
        'stats.data': 'd0faf618a391177f0af425561bb344024e143ea843841650e5ae0f8db39c291d',
        'traj.data': '2eb846551019f1d902595b9f7b25af3b4c2335a70a8b7a8f9e1c83b2230ccf7e',
    },
}
#: the ``fesom2_3d`` run cut after global step 5 on 63ed0ab and resumed here: a statistics store of
#: two generations, and the depths that 63ed0ab gave particles below the bed of their element before
#: the cut, so not the uncut run's digests (the other digests of that run equal the uncut run's)
RESUMED: Dict[str, str] = {
    "stats.meta": "de7ad59f192883dfb813d5db686ef56f217f650f9efb97ed94efc0f78c8999b4"}
RESUMED_DATA: Dict[str, str] = {
    "restart.data": "59b03a7370efced332a36151a54fd5281078fd973e31e697250ee4cb591cf050",
    "stats.data": "76d662bce4ab9af436069b6a9b2bfe62527bab2c2553795cbf2458cec23f6e7b",
    "traj.data": "11a43bfc9c2c296875bc6590c4655f998b1cd88e5b7ec0d6ff05de4bf72992fe"}
#: case -> drivers (``kind -> [fingerprint, text sha256]``, ``other``); the column drivers with
#: the present kick in an ``A_z`` field
DRIVERS: Dict[str, Dict[str, Any]] = {
    'buoyancy': {
        'column': ['56e7772ea13f7b63cd321a31a4e44bc9',
                     '70114f8bc08370b4cd0ee327f7d228106a12589255cf09948d81b5bddc1bfd30'],
        'init': ['655edcbc4a2017046e97a8e93c162789',
                   'cb276004f6d4e2b622ab11c80a3f0c8b7ba7ef1e386ce65951b17ee77c1459da'],
        "other": [],
    },
    'buoyancy_reentrain': {
        'column': ['56e7772ea13f7b63cd321a31a4e44bc9',
                     '70114f8bc08370b4cd0ee327f7d228106a12589255cf09948d81b5bddc1bfd30'],
        'init': ['55c16ee79dfc69517c0e560c94318953',
                   'd69bfdd7c1decc35a5b9b07ee1559edd2f7b04b4cc4f9a771559c61b7ff75f81'],
        "other": [],
        'post': ['ed46bd876525879bdffca4af56be0604',
                   '9eede48e6206a8434d43e2e8648fa4eed8e246e6af36b2b26ed72902b6716e71'],
    },
    'dvm_fixed_band': {
        'column': ['9828ddb35b85d989d24a3d5194a6f345',
                     'd621f37a26ff31d87924f15bf5d8cbcd263fef1bb7797c5c38d7d5a0f5285211'],
        "other": [],
    },
    'dvm_isolume': {
        'column': ['830d7a656a87ed9a302b3741f0fd4b11',
                     'b993d88bdfd066f80eb795392097e81ee091c5c7d343bd8f3ac95723bc8be80d'],
        "other": [],
    },
    'dvm_solar_switch': {
        'column': ['f9994d94fa2cfb6ed7e9a78e877b643f',
                     '1bf1c3f6e764883cb954dd662527537c215eb7d4abb47ea8b76aa0b27460fcab'],
        "other": [],
    },
    'sea_ice_landfast_year_class': {
        "other": [],
        'post': ['e347ad5e0ae4af510c5a2a7b36cff6b2',
                   'f4229e753fcf963687fee2ab8fd3e86410dc23291eccf8b46feab532d9a7facc'],
    },
    'sea_ice_pure': {
        "other": [],
        'post': ['e347ad5e0ae4af510c5a2a7b36cff6b2',
                   'f4229e753fcf963687fee2ab8fd3e86410dc23291eccf8b46feab532d9a7facc'],
    },
}


def _jit_off() -> bool:
    from tests._bitwise import _numba_disable_jit
    return _numba_disable_jit()


def _same_bits() -> bool:
    """Whether this environment is the one of :data:`ENV` (the JIT on or off): the ``.data``
    digests are compared only there."""
    from tests._bitwise import env_fingerprint
    env = dict(env_fingerprint())
    env.pop("numba_disable_jit")
    return env == ENV


def _expected(name: str) -> Dict[str, str]:
    want = dict(DIGESTS[name])
    if _same_bits():
        want.update(DATA[name])
    return want


def _check(got: Dict[str, str], want: Dict[str, str]) -> None:
    """Assert ``got`` holds ``want``, naming the digests that differ."""
    differ = sorted(k for k in want if got.get(k) != want[k])
    assert not differ, f"digests differ from 63ed0ab: {differ}"


# ---------------------------------------------------------------------------
# the tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(CASES))
def test_identity_runs(name, tmp_path):
    """The run of case ``name`` writes the stores, records, ``kelp info`` text and tag of
    63ed0ab (the ``.data`` digests in the generating environment).

    Mutants: the run record without its ``aux_streams`` omission rule -> red (``run_record``
    and the stores that carry it); the same in the compatibility record -> red (``compat`` and
    the statistics store); ``data.aux_streams`` in the shared-fields identity -> red
    (``tag``); a streams line printed by ``kelp info`` without streams -> red (``info``); the
    downward speed cap of the DVM band velocity lowered -> red (``traj.data``)."""
    got = case_digests(name, tmp_path / name)
    _check(got, _expected(name))


def test_checkpoint_of_previous_version_resumes(tmp_path, monkeypatch):
    """The checkpoint of the ``fesom2_3d`` run cut after global step 5 on 63ed0ab (the
    committed inputs, configuration, partial trajectory store, statistics store and
    standalone restart, the work folder moved to ``tmp_path``) resumes with ``kelp run
    --resume`` to the records of the uncut run and to the stores of :data:`RESUMED` and
    :data:`RESUMED_DATA`.

    Mutant: the run record of a run without streams given an ``aux_streams`` key -> red
    (the resume is refused: the run differs from the checkpoint)."""
    from tests import _resume_helpers as rh
    import kelp
    # a run is continued by the version that began it only; the arrays are what is compared here
    monkeypatch.setattr(kelp, "__version__", "1.3.1")
    work = tmp_path / "run"
    work.mkdir()
    for name in CHECKPOINT_FILES:
        src = CHECKPOINT_DIR / name
        (shutil.copytree if src.is_dir() else shutil.copy)(src, work / name)
    relocate(work, WORK, str(work))
    set_input_mtimes(work)
    rcs, _ = _quiet(rh.jobs, work / "config.yaml", ())
    assert rcs == [0], rcs
    got = store_digests(run_outputs(work), work)
    want = {k: v for k, v in _expected("fesom2_3d").items() if k not in ("info", "tag")}
    want.update(RESUMED)
    if _same_bits():
        want.update(RESUMED_DATA)
    _check(got, want)


def test_checkpoint_fixture_names_no_folder():
    """The committed checkpoint names its work folder only as ``<work>`` (relocated), holds
    the files of a cut run and stays below 200 kB.

    Mutant: the fixture written without relocation -> red (no ``<work>`` in the
    configuration)."""
    assert sorted(p.name for p in CHECKPOINT_DIR.iterdir()) == sorted(CHECKPOINT_FILES)
    text = (CHECKPOINT_DIR / "config.yaml").read_text(encoding="utf-8")
    assert f"meshpath: {WORK}/fesom.mesh.diag.nc" in text, text
    total = sum(p.stat().st_size for p in CHECKPOINT_DIR.rglob("*") if p.is_file())
    assert total < 200_000, total


@pytest.mark.parametrize("name", sorted(DRIVER_CASES))
def test_driver_fingerprints_unchanged(name, tmp_path, monkeypatch):
    """The drivers the preflight renders for case ``name`` have the texts of 63ed0ab and,
    with :data:`FINGERPRINT_VERSIONS` and the JIT on, its fingerprints; no update or velocity
    driver is planned.  The fingerprints are compared without the root ``rint``, which came
    later and is in every one.  The two sea-ice cases hold the digests of the post-step driver
    without the ice ends and landfast entries, which are booked after the resolution.

    Mutants: a line added to every rendered column driver -> red (the text); a constant of
    a DVM kernel changed -> red (the fingerprint); a velocity driver slot filled for a run
    without ``velocity_add`` -> red (``other``)."""
    import llvmlite
    import numba
    if name.startswith("sea_ice"):
        pytest.importorskip("kelp.modules.sea_ice")
    from kelp.backends.numba import ops_numba
    roots = ops_numba.fingerprint_roots
    monkeypatch.setattr(ops_numba, "fingerprint_roots", lambda: tuple(
        fn for fn in roots() if fn is not ops_numba._OVERLOADS["rint"]))
    got = driver_digests(name, tmp_path / name)
    want = DRIVERS[name]
    assert sorted(got) == sorted(want)
    assert got["other"] == want["other"] == []
    for kind in want:
        if kind == "other":
            continue
        assert got[kind][1] == want[kind][1], (kind, "text")
    versions = (sys.version, numba.__version__, llvmlite.__version__, np.__version__)
    if versions == FINGERPRINT_VERSIONS and not _jit_off():
        for kind in want:
            if kind != "other":
                assert got[kind][0] == want[kind][0], (kind, "fingerprint")
