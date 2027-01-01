"""Once-per-step samples of scalars of the run's own output (``FieldRequirement`` with
``stream="primary"``, ``role="passive_step"``, ``source_var``).

A module reads temperature, salinity or any other scalar of the run's own files at the start
of every step.  The rule under test is the time of that sample: the records and the weight of
the step-start velocity.  At a record instant it is the record itself, so it equals the value
``mode.sample_vars`` writes there bit for bit; between two records it is ``(1 - a) x_a + a
x_b`` at the step start; in discrete mode it is the step's own record.

The runs are configured runs on synthetic files in ``tmp_path``: a 3 x 3 node FESOM2 patch
around (5, 5) (2-D), the z-level case of ``tests/_column_runs`` (3-D), HEALPix stores and the
FESOM 1.4 level-wise files of ``tests/test_fesom14_tracking``.  The module is
``tests/_primary_probe.PrimaryProbe``: it copies the sample and its validity into the record
properties ``pp_value`` and ``pp_ok``.
"""
from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
import yaml

import kelp
from kelp.api import BackwardPolicy, FieldRequirement, KernelSpec, Resources
from kelp.core.config import load_config
from kelp.engine import registry
from kelp.engine.capabilities import RunFacts
from kelp.writers import load_trajectories
from tests import _primary_probe as pp
from tests._bitwise import assert_bitwise
from tests._info_refusal import info_error
from tests._sea_ice_meshes import lonlat_mesh
from tests._sea_ice_synth import (sea_ice_yaml, write_fesom2_mesh, write_fesom2_single,
                                  write_fesom2_yearly, write_healpix_store)

DAY = 86400.0
SEEDS = [(4.63, 4.81), (5.21, 5.13), (4.92, 5.34), (5.37, 4.71)]


@pytest.fixture(autouse=True)
def _probes(monkeypatch):
    """The two probes registered for a test; the list of their units empty; each run writes
    its drivers into its own folder."""
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    monkeypatch.delenv("KELP_SHARED_FIELDS_GENERATION", raising=False)
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(pp.PrimaryProbe)
    registry.register_module(pp.PrimaryProbeTwo)
    pp.SEEN.clear()


# ---------------------------------------------------------------------------
# files, configurations, runs
# ---------------------------------------------------------------------------

def _patch():
    return lonlat_mesh(4.0, 6.0, 4.0, 6.0, 1.0)


def _varying(k):
    """A node field of record ``k`` without any symmetry in space or time."""
    return 10.0 + 0.7 * k + np.random.default_rng(100 + k).uniform(-3.0, 3.0, 9)


def _seed_file(path: Path, seeds) -> Path:
    path.write_text("".join(" ".join(repr(float(x)) for x in row) + "\n" for row in seeds))
    return path


def _set_units(path: Path, units) -> None:
    """``units`` attributes of the variables of a NetCDF file (rewritten)."""
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    for name, text in units.items():
        ds[name].attrs["units"] = text
    path.unlink()
    ds.to_netcdf(path)


def _fesom2(tmp, *, fields=None, u=0.1, n_records=6, seeds=SEEDS, units=None, modules=None,
            data=None, n_steps=4, **sections) -> Path:
    """The YAML of a 2-D run on one FESOM2 file with daily records (the records at their
    stamps); ``fields`` are the scalars of the file (default ``temp``: :func:`_varying`)."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    mesh = _patch()
    mesh_path = write_fesom2_mesh(tmp / "mesh", mesh)
    if data is None:
        data = write_fesom2_single(
            tmp / "data.nc", {"u": u, "v": 0.0, **({"temp": _varying} if fields is None else fields)},
            n_nodes=mesh.n_nodes, n_records=n_records)
        if units:
            _set_units(data, units)
    sec = {"mode": {}, "numerics": {}, "time": {}, "data": {}, "mesh": {}}
    for name, upd in sections.items():
        sec[name] = dict(upd)
    return sea_ice_yaml(
        tmp, modules={"primary_probe": {}} if modules is None else modules,
        mesh={"type": "fesom2", "meshpath": str(mesh_path), **sec.pop("mesh")},
        data={"ncinput": str(data), "inicloud": str(_seed_file(tmp / "seeds.dat", seeds)),
              "time_averaging": "instant", **sec.pop("data")},
        mode={"var_u": "u", "var_v": "v", **sec.pop("mode")}, numerics=sec.pop("numerics"),
        time={"n_steps": n_steps, **sec.pop("time")}, **sec)


def _healpix(tmp, *, stores=("temp",), modules=None, separate=False, **mesh_kw) -> Path:
    """The YAML of a 2-D HEALPix run (dual geometry, ``nside`` 16); ``temp`` in the main store,
    or with ``separate`` in a store of its own (``data.ncinput_scalars``)."""
    import healpy

    from tests._sea_ice_synth import NPIX, NSIDE, OCEAN_PIX, pixel_field
    tmp = Path(tmp)
    lon, lat = healpy.pix2ang(NSIDE, OCEAN_PIX, nest=True, lonlat=True)

    def temp(k):
        out = np.full(NPIX, np.nan)
        out[OCEAN_PIX] = np.random.default_rng(k).uniform(5.0, 15.0, OCEAN_PIX.size)
        return out

    fields = {"uo": pixel_field({"ocean": 0.1}), "vo": pixel_field({"ocean": 0.0})}
    extra = {name: temp for name in stores}
    data = {"time_averaging": "instant"}
    if separate:
        data["ncinput_scalars"] = str(write_healpix_store(tmp / "scalars.nc", extra, n_records=5))
        _set_units(tmp / "scalars.nc", {n: "K" for n in extra})
    else:
        fields.update(extra)
    store = write_healpix_store(tmp / "store.nc", fields, n_records=5)
    mid = [(float(np.mean(lon)) + dx, float(np.mean(lat)) + dy)
           for dx, dy in ((0.0, 0.0), (1.3, 0.8), (-2.1, 0.4))]
    return sea_ice_yaml(
        tmp, modules={"primary_probe": {}} if modules is None else modules,
        mesh={"type": "healpix", "meshpath": str(store), **mesh_kw},
        data={"ncinput": str(store), "inicloud": str(_seed_file(tmp / "seeds.dat", mid)), **data},
        mode={"var_u": "uo", "var_v": "vo"}, time={"n_steps": 4})


def _edit(cfg: Path, name=None, **sections) -> Path:
    """The YAML ``cfg`` with keys replaced, section by section (``modules`` whole; a section
    given as None removed), written beside it as ``name``."""
    doc = yaml.safe_load(cfg.read_text())
    for sec, upd in sections.items():
        if upd is None:
            doc.pop(sec, None)
        elif sec in ("modules", "statistics"):
            doc[sec] = upd
        else:
            doc.setdefault(sec, {}).update(upd)
    out = cfg.with_name(name or cfg.name)
    out.write_text(yaml.safe_dump(doc, sort_keys=False))
    return out


def _run(cfg, output=None) -> dict:
    """The trajectory arrays of the configured run (a YAML path or an ``AppConfig``)."""
    from kelp.tracking import run_tracking
    config = load_config(str(cfg)) if isinstance(cfg, Path) else cfg
    if output is not None:
        config.data.output_path = str(output)
    with contextlib.redirect_stdout(io.StringIO()):
        run_tracking(config)
    return load_trajectories(config.data.output_path)


def _info(cfg: Path) -> str:
    from kelp.cli.main import main
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = main(["info", str(cfg)])
    assert rc == 0, err.getvalue()
    return out.getvalue()


def _assert_step_start_equals_previous_record(traj, name="temp"):
    """``pp_value`` of step ``g`` is what the record write sampled at the end of step ``g - 1``
    (one instant, one position), bit for bit, and it varies in time and between particles."""
    value, ok, written = traj["pp_value"], traj["pp_ok"], traj[name]
    assert value.shape == written.shape and value.shape[1] >= 3
    np.testing.assert_array_equal(ok, 1.0)
    assert_bitwise(value[:, 1:], written[:, :-1], "the step-start sample")
    assert np.all(np.abs(value[:, 1:] - written[:, 1:]) > 1e-6)
    assert np.unique(value[:, 1]).size == value.shape[0]


# ---------------------------------------------------------------------------
# the time rule
# ---------------------------------------------------------------------------

def _zlevel(tmp) -> Path:
    """The 3-D z-level case (hourly records, ``dt`` one hour) with a layer field ``temp``."""
    from tests import _column_runs as cr
    mesh, data = cr.zlevel_case(tmp, n_time=6)
    with xr.open_dataset(data) as ds:
        ds = ds.load()
    shape = ds["unod"].shape
    noise = np.random.default_rng(3).uniform(-1.0, 1.0, shape)
    ds["temp"] = (ds["unod"].dims, 12.0 - 2.0 * np.arange(shape[1])[None, :, None]
                  + 0.9 * np.arange(shape[0])[:, None, None] + noise)
    data.unlink()
    ds.to_netcdf(data)
    return cr.config(tmp, mesh, data, modules={"primary_probe": {}}, n_steps=4,
                     mode={"sample_vars": ["temp"]})


def _healpix_3d(tmp) -> Path:
    """A 3-D HEALPix run with a layer field ``avg_thetao``, ``dt`` the record interval."""
    from tests.test_aux_streams_identity import _healpix_store
    tmp.mkdir(parents=True, exist_ok=True)
    store = _healpix_store(tmp / "hp.nc", with_w=True)
    with xr.open_dataset(store) as ds:
        ds = ds.load()
    noise = np.random.default_rng(5).uniform(-1.0, 1.0, ds["avg_uoe"].shape)
    ds["avg_thetao"] = (ds["avg_uoe"].dims,
                        np.where(np.isfinite(ds["avg_uoe"]), 280.0 + noise, np.nan))
    store.unlink()
    ds.to_netcdf(store)
    seeds = [(-150.0, -8.0, 5.0), (-60.0, -2.0, 12.0), (-0.1, -4.0, 8.0)]
    text = {
        "mode": {"Fdrift2D": False, "Fdrift3D": True, "time_dir": 1.0,
                 "sample_vars": ["avg_thetao"]},
        "numerics": {"dt": DAY, "integrator": "euler", "temporal_interp": True,
                     "uv_interp": "barycentric", "w_interp": "barycentric", "output_freq": 1},
        "mesh": {"type": "healpix", "meshpath": str(store), "levels": [0.0, 10.0, 25.0, 50.0]},
        "data": {"ncinput": str(store), "inicloud": str(_seed_file(tmp / "seeds.dat", seeds)),
                 "output_path": str(tmp / "out.nc"), "time_averaging": "instant"},
        "time": {"start_time_idx": 0, "n_steps": 3},
        "modules": {"primary_probe": {"source_var": "avg_thetao"}},
    }
    cfg = tmp / "config.yaml"
    cfg.write_text(yaml.safe_dump(text, sort_keys=False))
    return cfg


@pytest.mark.parametrize("case", ["fesom2_2d", "healpix_2d", "fesom2_3d", "healpix_3d"])
def test_record_instant_equals_sample_vars(tmp_path, case):
    """With ``dt`` the record interval every step starts on a record: the sample of step ``g``
    is, bit for bit, the value ``mode.sample_vars`` wrote after step ``g - 1``.

    Mutant: the sample taken at the step end (the record ahead) -> red."""
    if case == "fesom2_2d":
        cfg = _fesom2(tmp_path, mode={"sample_vars": ["temp"]})
    elif case == "healpix_2d":
        cfg = _edit(_healpix(tmp_path), mode={"sample_vars": ["temp"]})
    elif case == "fesom2_3d":
        cfg = _zlevel(tmp_path)
    else:
        cfg = _healpix_3d(tmp_path)
    traj = _run(cfg)
    _assert_step_start_equals_previous_record(
        traj, "avg_thetao" if case == "healpix_3d" else "temp")


def test_first_step_samples_the_start_record(tmp_path):
    """Step 0 samples the start record at the seed positions, as ``sample_field`` does there.

    Mutant: the anchors of the state taken as they are with the start re-anchor off -> red."""
    from kelp.numerics.sampling import sample_field
    from kelp.readers import get_reader
    cfg = _fesom2(tmp_path, mesh={"exact_nearest": False})
    traj = _run(cfg)
    mesh = get_reader("fesom2").load_mesh(load_config(str(cfg)).mesh)
    lon, lat = np.array(SEEDS).T
    want = sample_field(_varying(0).astype(np.float32).astype(np.float64), mesh, lon, lat)
    assert_bitwise(traj["pp_value"][:, 0], want, "the first sample")


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("direction", [1, -1])
def test_between_records_blend(tmp_path, exact, direction):
    """Daily records with the uniform values 10, 14, 18, ``dt`` 6 h, particles at rest: a step
    that starts ``j`` quarters into a day reads ``(1 - j/4) x_a + (j/4) x_b``, forward and
    backward.  The particle released at step 2 reads the same from its first step on; it has no
    anchor there, nor has any particle at step 0 without ``mesh.exact_nearest``.

    Mutants: the sample at the step end -> red; ``state.nearest_node`` passed as it is -> red
    (no value at step 0 or at step 2)."""
    x = (10.0, 14.0, 18.0)
    seeds = [(*SEEDS[0], 0.0, 0.0), (*SEEDS[1], 0.0, 2 * 21600.0)]
    cfg = _fesom2(tmp_path, u=0.0, fields={"temp": lambda k: x[k]}, n_records=3, seeds=seeds,
                  n_steps=8, mesh={"exact_nearest": exact},
                  mode={"time_dir": float(direction)},
                  time={"start_time_idx": 0 if direction > 0 else 2},
                  numerics={"dt": 21600.0, "sample_interp": "nearest", "integrator": "euler"})
    traj = _run(cfg)
    want = []
    for g in range(8):
        q = g if direction > 0 else 8 - g
        day, j = divmod(q, 4)
        a = j / 4
        want.append(x[day] if j == 0 else (1.0 - a) * x[day] + a * x[day + 1])
    np.testing.assert_array_equal(traj["pp_ok"][0], 1.0)
    assert_bitwise(traj["pp_value"][0], np.array(want), "every step")
    np.testing.assert_array_equal(traj["pp_ok"][1, 2:], 1.0)
    assert_bitwise(traj["pp_value"][1, 2:], np.array(want[2:]), "from the release step")


def test_discrete_mode_reads_the_steps_record(tmp_path):
    """``temporal_interp: false`` (one record per step): step ``g`` reads record ``g`` alone.

    Mutant: the discrete step blended with the record ahead -> red."""
    x = (10.0, 14.0, 18.0, 25.0)
    cfg = _fesom2(tmp_path, u=0.0, fields={"temp": lambda k: x[k]}, n_records=4, n_steps=3,
                  numerics={"temporal_interp": False, "sample_interp": "nearest"})
    traj = _run(cfg)
    np.testing.assert_array_equal(traj["pp_value"], np.tile(x[:3], (len(SEEDS), 1)))
    np.testing.assert_array_equal(traj["pp_ok"], 1.0)


# ---------------------------------------------------------------------------
# the sampler
# ---------------------------------------------------------------------------

def _payload(a, b=None, alpha=0.0, eta=(None, None)):
    from kelp.core.io import LazyLerpField, VelocityField
    n = 9

    def snap(value, e):
        return VelocityField(u=np.zeros(n), v=np.zeros(n), eta=np.zeros(n) if e is None else e,
                             uv_layout="node", scalars=value)

    first = snap(a, eta[0])
    return first if b is None else LazyLerpField(first, snap(b, eta[1]), alpha)


def _field_of(mid, role, var):
    return registry.PrimaryField(module="m", module_id=mid, role=role, source_var=var)


def test_sample_primary_statuses_and_missing_values():
    """Every status with a live position is sampled, the others give 0 with ``ok`` 0, and so
    does a value that is not finite; two requirements of one variable share one sample; the
    state keeps its anchors.

    Mutants: ``BEACHED`` left out -> red; the anchors written into the state -> red."""
    from kelp.core.particles import ParticleStatus as S
    from kelp.core.particles import make_state
    from kelp.numerics.stream_sampling import sample_primary
    mesh = _patch()
    status = [S.ALIVE, S.SURFACED, S.SETTLED, S.BEACHED, S.OUTSIDE, S.NOT_RELEASED, S.EXPIRED,
              S.RETIRED, S.ALIVE]
    n = len(status)
    lon = np.linspace(4.2, 4.9, n)
    lon[-1] = 5.95
    state = make_state(lon, np.linspace(4.3, 4.8, n))
    state = state.replace(status=np.array([int(s) for s in status], dtype=state.status.dtype))
    before = state.nearest_node.copy()
    assert np.all(before == -1)
    temp = _varying(0)
    temp[np.argmin(np.hypot(mesh.nodes_lon - 6.0, mesh.nodes_lat - 5.0))] = np.nan
    got = sample_primary([_field_of(7, "temp", "T"), _field_of(8, "t", "T"),
                          _field_of(7, "salt", "S")],
                         _payload({"T": temp, "S": np.full(9, 35.0)}), mesh, state,
                         sample_interp="nearest", Dmin=0.5, three_d=False)
    assert list(got) == [("primary", 7, "temp"), ("primary", 8, "t"), ("primary", 7, "salt")]
    field, ok = got[("primary", 7, "temp")]
    np.testing.assert_array_equal(ok, [1, 1, 1, 1, 0, 0, 0, 0, 0])
    assert np.all(field[:4] > 0) and np.all(field[4:] == 0)
    assert field.dtype == ok.dtype == np.float64
    assert got[("primary", 8, "t")][0] is field
    np.testing.assert_array_equal(got[("primary", 7, "salt")][1], [1, 1, 1, 1, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(state.nearest_node, before)
    from kelp.engine.velocity_terms import PASSIVE_STATUSES
    assert {int(s) for s, o in zip(status[:-1], ok) if o} == set(PASSIVE_STATUSES)


def test_live_rows_do_not_depend_on_the_chunks():
    """The slots come in ascending order whatever the number of chunks, more chunks than
    particles included.  Mutant: the fill started at the chunk's own count -> red."""
    from kelp.numerics.stream_sampling import _live_rows
    live = np.array([False, True, True, False, True])
    rng = np.random.default_rng(0)
    for n in (0, 1, 5, 97):
        status = rng.integers(0, live.size, n).astype(np.int32)
        nearest = rng.integers(-1, 2, n).astype(np.int32)
        want = np.nonzero(live[status])[0]
        for chunks in (1, 3, 8):
            rows, bare = _live_rows(status, live, nearest, chunks)
            np.testing.assert_array_equal(rows, want)
            assert bare == np.count_nonzero(nearest[want] < 0)


def test_sample_primary_sigma_column():
    """On a sigma mesh between two records each snapshot is read in the column of its own
    surface elevation; a column thinner than ``Dmin`` (node (4, 5), first particle) is read
    with the depth ``Dmin``.  Mutants: the first record's elevation for both -> red;
    ``Dmin`` 0 in ``sample_primary`` -> red."""
    from kelp.core.particles import make_state
    from kelp.numerics.sampling import sample_field
    from kelp.numerics.stream_sampling import sample_primary
    mesh = _patch()
    mesh.sigma = np.array([1.0, 0.75, 0.4, 0.0])
    mesh.vertical_coord = "sigma"
    mesh.depth = np.full(9, 10.0)
    state = make_state(np.array([4.4, 5.3]), np.array([4.6, 5.2]), np.array([0.15, 6.0]))
    rng = np.random.default_rng(1)
    a, b = rng.uniform(0, 10, (3, 9)), rng.uniform(0, 10, (3, 9))
    eta = (np.full(9, -1.0), np.full(9, 2.0))
    shallow = np.argmin(np.hypot(mesh.nodes_lon - 4.0, mesh.nodes_lat - 5.0))
    mesh.depth[shallow], eta[0][shallow] = 0.8, -0.6
    got = sample_primary([_field_of(7, "temp", "T")], _payload({"T": a}, {"T": b}, 0.3, eta),
                         mesh, state, sample_interp="leastsq", Dmin=0.5, three_d=True)
    xa, xb = (sample_field(f, mesh, state.lon, state.lat, zs=state.z, eta=e, Dmin=0.5)
              for f, e in zip((a, b), eta))
    assert_bitwise(got[("primary", 7, "temp")][0], (1.0 - 0.3) * xa + 0.3 * xb, "sigma")


def test_sample_primary_needs_the_scalar():
    """A payload without the variable (a direct caller that left it out of ``sample_vars``) is
    refused by name."""
    from kelp.core.particles import make_state
    from kelp.numerics.stream_sampling import sample_primary
    with pytest.raises(ValueError, match="hold no scalar 'T'"):
        sample_primary([_field_of(7, "temp", "T")], _payload({"S": np.zeros(9)}), _patch(),
                       make_state(np.array([5.0]), np.array([5.0])), sample_interp="nearest",
                       Dmin=0.5, three_d=False)


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------

_HEAD = "modules.primary_probe: a once-per-step sample of 'temp' from the run's own output is not "
_CONFIG_REFUSALS = {
    "pchip": (dict(numerics={"temporal_reconstruction": "pchip"}),
              "defined with temporal_reconstruction: pchip in this version; valid: linear"),
    "pixel": (dict(mesh={"type": "healpix", "healpix_geometry": "pixel"}),
              "available on the HEALPix pixel geometry in this version; valid: "
              "mesh.healpix_geometry: dual, or the module's settings that read no field"),
}


@pytest.mark.parametrize("case", sorted(_CONFIG_REFUSALS))
def test_configuration_refusals(tmp_path, monkeypatch, case):
    """PCHIP in time and the HEALPix pixel geometry are refused from the configuration, by
    ``load_config``, the resolution and ``kelp info``, before a dataset is opened.  Mutant: a
    fact not checked -> red on its row."""
    from kelp import readers, tracking

    def never(*a, **k):
        raise AssertionError("a dataset was opened")

    monkeypatch.setattr(readers, "_open_run_dataset", never)
    monkeypatch.setattr(tracking, "_open_run_dataset", never)
    sections, tail = _CONFIG_REFUSALS[case]
    cfg = _fesom2(tmp_path, data="no_such_data.nc")
    doc = yaml.safe_load(cfg.read_text())
    for sec, upd in sections.items():
        doc[sec].update(upd)
        doc[sec] = {k: v for k, v in doc[sec].items() if v is not None}
    cfg.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError) as exc:
        load_config(str(cfg))
    assert str(exc.value).endswith(_HEAD + tail)
    assert info_error(cfg).endswith(_HEAD + tail)


def test_velocities_on_the_cell_sides_are_accepted(tmp_path):
    """The 2-D configuration of a C-grid run with a scalar of its own output loads (the runs:
    ``tests/test_side_modules.py``).  Red while the mesh was refused."""
    cfg = _edit(_fesom2(tmp_path, data="no_such_data.nc"),
                mesh={"type": "nemo", "nemo_grid": "cgrid"}, numerics={"uv_interp": "side"})
    assert load_config(str(cfg)).numerics.uv_interp == "side"


def _missing(name, there, role="temp"):
    """The key of the probe's section that names the variable is ``ask``."""
    return (f"modules.primary_probe: ask: the variable '{name}' is not in the run's dataset (needed "
            f"once per step for {role}); valid: a variable of data.ncinput or "
            f"data.ncinput_scalars (there: {there})")


@pytest.mark.parametrize("mesh", ["fesom2", "healpix"])
def test_missing_variable_refused_before_preflight(tmp_path, monkeypatch, mesh):
    """A ``source_var`` the dataset does not hold is refused by ``kelp run`` and ``kelp info``
    before the module's ``preflight`` is called, and before any output.

    Mutant: the presence probe after the modules' preflight -> red."""
    called = []
    real = pp.PrimaryProbe.preflight
    monkeypatch.setattr(pp.PrimaryProbe, "preflight",
                        lambda self, context: (called.append(1), real(self, context))[1])
    if mesh == "fesom2":
        cfg = _fesom2(tmp_path, fields={"salt": 35.0})
    else:
        cfg = _healpix(tmp_path, stores=())
    with pytest.raises(ValueError) as exc:
        _run(cfg)
    want = _missing("temp", "salt, u, v" if mesh == "fesom2" else "crs, uo, vo")
    assert str(exc.value) == want
    assert info_error(cfg) == want
    assert called == []
    assert not Path(load_config(str(cfg)).data.output_path).exists()


def test_unreadable_variable_refused_before_preflight(tmp_path, monkeypatch):
    """A variable that is present but no node field is refused by the run at the probe of the
    start record, before the module's ``preflight`` and any output.  Mutant: the probe of the
    start record dropped -> red (the first step fails, after the output was opened)."""
    called = []
    monkeypatch.setattr(pp.PrimaryProbe, "preflight", lambda self, context: called.append(1))
    cfg = _fesom2(tmp_path)
    data = Path(load_config(str(cfg)).data.ncinput)
    with xr.open_dataset(data) as ds:
        ds = ds.load()
    ds["temp"] = (("time", "elem"), np.zeros((ds.sizes["time"], 8)))
    data.unlink()
    ds.to_netcdf(data)
    with pytest.raises(ValueError, match="temp"):
        _run(cfg)
    assert called == []
    assert not Path(load_config(str(cfg)).data.output_path).exists()


def _module(name, mid, fields, kernels=None):
    """A module class with the field requirements ``fields``, one kernel reading them."""
    reads = tuple(x for r in dict.fromkeys(f.var for f in fields)
                  for x in (f"field.{r}", f"field_ok.{r}"))
    prop = f"{name}_out"

    def kernel(*args):
        return args[0] + 0.0

    from kelp.api import PropertySpec
    body = dict(
        name=name, version="1.0", module_id=mid,
        parse_config=classmethod(lambda cls, raw: cls()), canonical_config=lambda self: {},
        properties=lambda self: (PropertySpec(prop, "float64", initial=0.0),),
        required_fields=lambda self: tuple(fields), resources=lambda self: Resources(),
        backward_policy=lambda self: BackwardPolicy.ALLOW, rng_streams=lambda self: {},
        kernels=lambda self: ((KernelSpec("update_state", kernel, reads, (prop,)),)
                              if kernels is None else kernels))
    return type(name, (), body)


def _facts(**kw):
    kw = {"aux_streams": (("ocean", "fesom2", ("temp",)),), **kw}
    return RunFacts(backend="numba", mesh="fesom2", vertical="2d", integrator="rk2",
                    diffusion="off", composition=None, time_dir=1.0, **kw)


def test_source_var_rules():
    """The rules of ``source_var``: a non-empty name, on the primary stream only, required for a
    once-per-step sample; a known units class; one sample per role within a module; the older
    primary forms take none.  Mutants: each rule dropped -> red on its line."""
    text = "FieldRequirement.source_var: {!r}; valid: a variable name of the run's dataset"
    with pytest.raises(TypeError) as exc:
        FieldRequirement("primary", "temp", "passive_step", source_var=3)
    assert str(exc.value) == text.format(3)
    with pytest.raises(ValueError) as exc:
        FieldRequirement("primary", "temp", "passive_step", source_var="")
    assert str(exc.value) == text.format("")
    with pytest.raises(ValueError) as exc:
        FieldRequirement("ocean", "temp", "passive_step", source_var="temp")
    assert str(exc.value) == (
        "FieldRequirement.source_var: valid only with stream='primary' (an auxiliary stream "
        "names its variables in data.aux_streams.<stream>.variables)")

    def refusal(*fields, facts=None, **kw):
        registry._RUNTIME_MODULES.pop("f", None)
        registry.register_module(_module("f", 50, fields, **kw))
        with pytest.raises(ValueError) as exc:
            registry.resolve_modules({"f": {}}, facts or _facts(aux_streams=()))
        return str(exc.value)

    def req(**kw):
        return FieldRequirement("primary", "temp", "passive_step", **kw)

    bare = req()
    assert refusal(bare) == (
        f"modules.f: field requirement {bare!r} reads the run's own output and needs source_var "
        "(the variable's name in the run's dataset)")
    bogus = req(source_var="T", units="bogus")
    assert refusal(bogus).startswith(
        f"modules.f: field requirement {bogus!r}: the units class 'bogus' is not known; valid: ")
    later = "arrives in a later version of KELP"
    for kw in (dict(level="top"), dict(north="salt"), dict(params={"a": 1.0})):
        assert refusal(req(source_var="T", **kw)).endswith(later), kw
    for form in (FieldRequirement("primary", "temp", "active_stage", source_var="T"),
                 FieldRequirement("primary", "a", "active_stage", evaluator="masked_uv",
                                  params={"floor": 0.01}, source_var="a"),
                 FieldRequirement("primary", "h", "passive_step", evaluator="conc_at",
                                  params={"volume": 0}, source_var="h")):
        assert refusal(form).endswith(later), form
    two = (req(source_var="temp"), FieldRequirement("ocean", "temp", "passive_step"))
    assert refusal(*two, facts=_facts()) == (
        "modules.f: two passive_step requirements of the module give the role 'temp' (the run's "
        "dataset (variable 'temp') and data.aux_streams.ocean), so field.temp would name two "
        "samples; valid: one")
    assert "no kernel" in refusal(req(source_var="T"), kernels=())


def test_resolved_primary_fields():
    """The resolution lists the primary samples in run order and their distinct variables, and
    keeps them out of the stream fields.  Mutant: a name listed once per requirement -> red."""
    registry.register_module(_module("f", 50, (
        FieldRequirement("primary", "salt", "passive_step", source_var="S", units="m"),
        FieldRequirement("primary", "temp", "passive_step", source_var="T"),
        FieldRequirement("primary", "again", "passive_step", source_var="S"))))
    got = registry.resolve_modules({"f": {}}, _facts(aux_streams=()))
    P = registry.PrimaryField
    assert got.primary_fields == (P("f", 50, "salt", "S", "m"), P("f", 50, "temp", "T", None),
                                  P("f", 50, "again", "S", None))
    assert got.primary_scalars == ("S", "T")
    assert got.stream_fields == () and got.primary_mask is None


# ---------------------------------------------------------------------------
# where the variable comes from
# ---------------------------------------------------------------------------

def test_info_lists_separate_store(tmp_path):
    """A variable of ``data.ncinput_scalars`` that only a module reads is joined, listed with
    its store by ``kelp info``, its units reach the preflight, and the run samples it.
    Mutant: the names not among the scalars the stores are searched for -> red."""
    cfg = _healpix(tmp_path, separate=True)
    text = _info(cfg)
    lines = text.splitlines()
    assert f"    temp: {tmp_path / 'scalars.nc'}" in lines, text
    assert pp.SEEN == [("primary_probe", "K")]
    traj = _run(cfg)
    joined = _run(_edit(cfg, "b.yaml", mode={"sample_vars": ["temp"]},
                        data={"output_path": str(tmp_path / "b.nc")}))
    assert_bitwise(traj["pp_value"], joined["pp_value"], "pp_value")
    _assert_step_start_equals_previous_record(joined)


@pytest.mark.parametrize("layout", ["yearly", "gap"])
def test_multiyear_sample_vars_route(tmp_path, layout):
    """FESOM2 folders: the yearly files of ``temp`` are assembled as those of
    ``mode.sample_vars`` are, across the year; over a gap between the years with
    ``data.fill_gaps``, as the run without the module.

    Mutant: the name opened as a pure-ice run's concentration is -> red (the gap refused)."""
    mesh = _patch()
    folder = tmp_path / "data"
    years = {2005: 3, (2006 if layout == "yearly" else 2007): 3}
    for name, value in (("u", 0.1), ("v", 0.0), ("temp", _varying)):
        write_fesom2_yearly(folder, name, years, value, n_nodes=mesh.n_nodes, epoch=2005)
    cfg = _edit(_fesom2(tmp_path, data=folder), "filled.yaml", data={"fill_gaps": layout == "gap"})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        traj = _run(cfg)
    gaps = [w for w in caught if "gap" in str(w.message)]
    assert bool(gaps) == (layout == "gap")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = _run(_edit(cfg, "plain.yaml", modules=None,
                           data={"output_path": str(tmp_path / "plain.nc")}))
        both = _run(_edit(cfg, "both.yaml", mode={"sample_vars": ["temp"]},
                          data={"output_path": str(tmp_path / "both.nc")}))
    for name in ("lon", "lat", "status", "time"):
        assert_bitwise(traj[name], plain[name], name)
    assert "temp" not in traj
    assert_bitwise(traj["pp_value"], both["pp_value"], "pp_value")
    _assert_step_start_equals_previous_record(both)


def test_folder_without_yearly_names(tmp_path):
    """A folder of split files without the yearly names opens as for the run that lists the
    variable in ``mode.sample_vars``, with its values.

    Mutant: the name opened as a pure-ice run's concentration is -> red (the folder refused for
    the layout pure ice needs)."""
    mesh = _patch()
    folder = tmp_path / "data"
    for name, value in (("u", 0.1), ("v", 0.0), ("temp", _varying)):
        write_fesom2_single(folder / f"{name}_all.nc", {name: value}, n_nodes=mesh.n_nodes,
                            n_records=6)
    cfg = _fesom2(tmp_path, data=folder)
    traj = _run(cfg)
    both = _run(_edit(cfg, "both.yaml", mode={"sample_vars": ["temp"]},
                      data={"output_path": str(tmp_path / "both.nc")}))
    assert_bitwise(traj["pp_value"], both["pp_value"], "pp_value")
    _assert_step_start_equals_previous_record(both)


def test_fesom14_opens_primary_name(tmp_path):
    """FESOM 1.4 opens only the variables a run names: the module's variable is opened and
    sampled without ``mode.sample_vars``, with the values of the run that lists it.
    Mutant: the open mode without the module's names -> red (the variable is missing)."""
    pytest.importorskip("cftime")
    from tests import test_fesom14_tracking as f14

    def theta(t, z, lon, lat):
        return 15.0 + 0.8 * t - 0.05 * z + 0.3 * lon * np.sin(lat) + 0.02 * lat ** 2

    data = f14._data(tmp_path / "data", {**f14.FIELDS, "thetao": theta})
    out = {}
    for name, mode in (("probe", {}), ("both", {"sample_vars": ["thetao"]})):
        cfg = f14._cfg(tmp_path, data=data, out=f"{name}.nc", mode=mode, n_steps=4)
        cfg.modules = {"primary_probe": {"source_var": "thetao"}}
        out[name] = _run(cfg)
    assert "thetao" not in out["probe"]
    assert_bitwise(out["probe"]["pp_value"], out["both"]["pp_value"], "pp_value")
    _assert_step_start_equals_previous_record(out["both"], "thetao")


def test_role_not_source_name(tmp_path, monkeypatch):
    """The kernel reads ``field.temp`` whatever the dataset calls the variable: a run on ``T``
    writes the drivers of a run on ``temp`` (names, which hold the fingerprint, and sources) and
    the same samples.  Mutant: the kernel input named after the variable -> red."""
    drivers, value = {}, {}
    for var in ("temp", "T"):
        gen = tmp_path / f"gen_{var}"
        monkeypatch.setenv("KELP_GENERATED_DIR", str(gen))
        traj = _run(_fesom2(tmp_path / var, fields={var: _varying},
                            modules={"primary_probe": {"source_var": var}}))
        value[var] = traj["pp_value"]
        drivers[var] = {p.name: p.read_text() for p in sorted(gen.rglob("*.py"))}
    assert drivers["temp"] and drivers["temp"] == drivers["T"]
    assert_bitwise(value["T"], value["temp"], "pp_value")
    assert np.all(value["T"] > 0)


# ---------------------------------------------------------------------------
# units
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("units", ["K", "degC", None])
def test_field_units(tmp_path, units):
    """``context.field_units`` of a primary field is the variable's attribute (None without
    one), in the run and in ``kelp info``.  Mutant: the attribute not passed on -> red."""
    cfg = _fesom2(tmp_path, units=None if units is None else {"temp": units})
    _info(cfg)
    _run(cfg)
    assert pp.SEEN == [("primary_probe", units)] * 2


def test_field_units_are_stripped(tmp_path):
    """Spaces around the units attribute are no part of the units, as on a stream."""
    cfg = _fesom2(tmp_path, units={"temp": "K "})
    _info(cfg)
    _run(cfg)
    assert pp.SEEN == [("primary_probe", "K")] * 2


def test_primary_units_read_only(tmp_path, monkeypatch):
    """The units a module's ``preflight`` is handed cannot be assigned to, like ``modules``
    and ``stream_fields``."""
    contexts = []
    real = pp.PrimaryProbe.preflight
    monkeypatch.setattr(pp.PrimaryProbe, "preflight",
                        lambda self, context: (contexts.append(context), real(self, context))[1])
    _info(_fesom2(tmp_path, units={"temp": "K"}))
    for context in (contexts[0], dataclasses.replace(contexts[0], _primary_units={"temp": "K"})):
        with pytest.raises(TypeError):
            context._primary_units["temp"] = "degC"


def test_units_class_refused_before_output(tmp_path, monkeypatch):
    """A variable outside the units class a requirement names is refused by ``kelp run`` and
    ``kelp info`` before any output.  Mutant: the class not compared -> red."""
    real = pp.PrimaryProbe.required_fields
    monkeypatch.setattr(pp.PrimaryProbe, "required_fields",
                        lambda self: (dataclasses.replace(real(self)[0], units="m s-1"),))
    cfg = _fesom2(tmp_path, units={"temp": "K"})
    head = ("modules.primary_probe: the variable 'temp' of the run's dataset has the units 'K'; "
            "temp needs m s-1, ")
    assert info_error(cfg).startswith(head)
    with pytest.raises(ValueError) as exc:
        _run(cfg)
    assert str(exc.value).startswith(head)
    assert not Path(load_config(str(cfg)).data.output_path).exists()


def test_field_units_of_a_stream(tmp_path):
    """On an auxiliary stream ``field_units`` gives the units in effect: the ``units:`` entry
    over the file's attribute.  Mutant: the attribute returned -> red."""
    cfg = _fesom2(tmp_path, units={"temp": "K"}, modules={"primary_probe": {"stream": "ocean"}})
    data = load_config(str(_edit(cfg, "x.yaml", modules=None))).data.ncinput
    cfg = _edit(cfg, data={"aux_streams": {"ocean": {
        "reader": "fesom2", "path": data, "time_averaging": "instant",
        "variables": {"temp": {"name": "temp", "units": "degC"}}}}})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _run(cfg)
    assert pp.SEEN == [("primary_probe", "degC")]


def test_field_units_bound_per_module(tmp_path):
    """Two modules give the role ``temp`` to two variables: each sees the units, and gets the
    sample, of its own.  A role the module does not request is refused by name.
    Mutant: one lookup by role for the run -> red."""
    fields = {"temp": 11.0, "T": 284.0}
    mods = {"primary_probe": {}, "primary_probe_two": {"source_var": "T"}}
    cfg = _fesom2(tmp_path, fields=fields, units={"temp": "degC", "T": "K"}, modules=mods,
                  numerics={"sample_interp": "nearest"})
    traj = _run(cfg)
    assert sorted(pp.SEEN) == [("primary_probe", "degC"), ("primary_probe_two", "K")]
    np.testing.assert_array_equal(traj["pp_value"], 11.0)
    np.testing.assert_array_equal(traj["pq_value"], 284.0)
    asks = _edit(cfg, "ask.yaml", modules={"primary_probe": {"ask": "salt"}})
    with pytest.raises(ValueError) as exc:
        _run(asks)
    assert str(exc.value) == (
        "modules.primary_probe: field_units('primary', 'salt'): the module requests no such "
        "field; valid: a role of its field requirements")


def test_field_units_unbound():
    """A context outside a module's preflight has no module to look the field up for."""
    from kelp.api.preflight import _unbound_field_units
    with pytest.raises(ValueError, match="^field_units: no module bound$"):
        _unbound_field_units("primary", "temp")


def test_units_class_checked():
    """A requirement that names a units class refuses a variable outside it.
    Mutant: the class not compared -> red."""
    from kelp.engine.preflight import primary_units
    field = registry.PrimaryField("m", 7, "speed", "V", "m s-1")
    resolved = SimpleNamespace(primary_fields=(field,))

    def ds(**attrs):
        return xr.Dataset({"V": ("x", np.zeros(2), attrs)})

    assert primary_units(resolved, ds(units="m/s")) == {"V": "m/s"}
    for attrs, shown in (({"units": "km h-1"}, "the units 'km h-1'"), ({}, "no units attribute")):
        with pytest.raises(ValueError) as exc:
            primary_units(resolved, ds(**attrs))
        assert str(exc.value).startswith(
            f"modules.m: the variable 'V' of the run's dataset has {shown}; speed needs m s-1, ")


# ---------------------------------------------------------------------------
# the other consumers of the read set
# ---------------------------------------------------------------------------

def test_shared_fields_tag(tmp_path, monkeypatch):
    """The snapshot cache of a run without primary samples keeps its name (a literal computed
    before they existed); runs that read ``temp`` and ``T`` do not share one, and the run
    passes its names.  Mutants: the names always, or never, in the tag -> red."""
    from kelp import tracking
    from tests.test_sea_ice_reading import _record_config
    monkeypatch.setattr(tracking, "_kelp_version", lambda: "x")
    cfg = _record_config("fesom2")
    assert tracking._shared_fields_tag(cfg) == "96543c1aaeeab01f"
    assert tracking._shared_fields_tag(cfg, primary_scalars=()) == "96543c1aaeeab01f"
    tags = {tracking._shared_fields_tag(cfg, primary_scalars=p)
            for p in ((), ("temp",), ("T",), ("temp", "T"))}
    assert len(tags) == 4
    assert (tracking._shared_fields_tag(cfg, primary_scalars=("T", "temp"))
            == tracking._shared_fields_tag(cfg, primary_scalars=("temp", "T")))

    seen = []
    real = tracking._shared_fields_tag

    def spy(*a, **k):
        seen.append(real(*a, **k))
        return seen[-1]

    monkeypatch.setattr(tracking, "_shared_fields_tag", spy)
    run = _fesom2(tmp_path, fields={"temp": _varying, "T": 1.0},
                  numerics={"shared_fields_dir": str(tmp_path / "cache"),
                            "shared_fields_generation": "g"})
    a = _run(run)
    _run(_edit(run, "b.yaml", modules={"primary_probe": {"source_var": "T"}}))
    _run(_edit(run, "c.yaml", modules=None))
    assert len(seen) == 3 and len(set(seen)) == 3
    local = _run(_edit(run, "d.yaml", numerics={"shared_fields_dir": None}))
    assert_bitwise(a["pp_value"], local["pp_value"], "pp_value through the cache")


def _groups_case(tmp_path, modules):
    """``(key, build)``: the trajectory key of a configuration with ``modules`` under
    ``sample_interp`` ``s``, and a second pass built with it."""
    import dataclasses

    from kelp.statistics.collection import build_statistics_set
    from kelp.statistics.groups import trajectory_key
    from tests import test_statistics_groups as g
    base, mesh = g._base_cfg_and_mesh(tmp_path / "run", scalars=True)

    def with_(cfg, interp):
        cfg = dataclasses.replace(cfg, numerics=dataclasses.replace(cfg.numerics,
                                                                    sample_interp=interp))
        cfg.modules = modules
        return cfg

    def key(interp):
        return trajectory_key(g._compat_of(with_(base, interp), mesh))

    def second_pass(first, interp):
        path = g._groups_file(tmp_path, np.arange(6), np.zeros(6, dtype=np.int64),
                              np.arange(6) % 2, name=f"{interp}.nc",
                              group_values=np.array([0, 1], dtype=np.int32),
                              trajectory_key=key(first), kelp_version=kelp.__version__,
                              jobs=[{"job": 0, "n_particles": 6, "t_g0_hex": float.hex(0.0),
                                     "release_fingerprint": "0" * 64}])
        sec = {"groups": {"file": str(path), "var": "group"},
               "grids": {"g": {"lonlat": {"lon": [3, 7, 1], "lat": [3, 7, 1]}}},
               "items": [{"name": "c", "type": "counts", "by": ["cell", "group"], "grid": "g"}]}
        cfg = with_(g._replace_cfg(base, statistics=sec, base_dir=tmp_path), interp)
        with xr.open_dataset(cfg.data.ncinput) as ds, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return build_statistics_set(cfg, mesh, ds, n_particles=6, particle_offset=0,
                                        planned_steps=4)

    return key, second_pass


def test_trajectory_key_with_primary_sample(tmp_path):
    """``numerics.sample_interp`` decides what a module samples, so with a primary sample it
    belongs to the trajectories: a second pass under another one is refused; without the module
    it is accepted, as before.  Mutant: the key without the rule -> red."""
    key, second_pass = _groups_case(tmp_path / "with",
                                    {"primary_probe": {"source_var": "thetao"}})
    assert key("leastsq") != key("nearest")
    second_pass("leastsq", "leastsq")
    with pytest.raises(ValueError, match="written for another flow setup"):
        second_pass("leastsq", "nearest")
    key, second_pass = _groups_case(tmp_path / "without", None)
    assert key("leastsq") == key("nearest")
    second_pass("leastsq", "nearest")


def test_trajectory_key_keeps_the_scalar_store():
    """With a primary sample the store it comes from (``data.ncinput_scalars``: its path, its
    stats) and the variable enter the key.  Mutant: the store dropped -> red."""
    from kelp.statistics.groups import trajectory_key

    def key(store, stat, primary):
        resolved = {"dt": 1.0, "sample_interp": "leastsq"}
        if primary:
            resolved["primary_scalars"] = primary
        rec = {"run": {"data": {"ncinput_scalars": store}, "numerics": {}},
               "resolved": resolved, "data_stat": {"data.ncinput_scalars": stat}}
        return trajectory_key({k: {"text": json.dumps(v)} for k, v in rec.items()})

    assert key("a", 1, None) == key("b", 2, None)
    assert len({key("a", 1, ["T"]), key("b", 1, ["T"]), key("a", 2, ["T"]),
                key("a", 1, ["S"])}) == 4


@pytest.mark.parametrize("written", [True, False])
def test_primary_name_shared_with_sample_and_statistics(tmp_path, monkeypatch, written):
    """One variable read by a module, by ``statistics.variables`` and (``written``) by
    ``mode.sample_vars``: read once per record, still written, still summed, and not stripped
    from the step's fields as a statistics-only name.

    Mutants: the name left among the statistics-only ones -> red without ``written`` (the step
    holds no ``temp``); the names appended without the look at the list -> red (``temp`` asked
    for twice)."""
    from kelp.readers.fesom2 import Fesom2Reader
    from kelp.statistics.read import open_statistics
    asked = []
    real = Fesom2Reader.read_scalar_fields

    def spy(ds, index, mesh, names, *a, **k):
        asked.append((int(index), list(names)))
        return real(ds, index, mesh, names, *a, **k)

    monkeypatch.setattr(Fesom2Reader, "read_scalar_fields", staticmethod(spy))
    stats = {"variables": ["temp"],
             "quantities": {"temp": {"quantum": 1.0e-4, "max": 100.0}},
             "grids": {"g": {"lonlat": {"lon": [4, 6, 2], "lat": [4, 6, 2]}}},
             "items": [{"name": "s", "type": "sums", "by": ["cell"], "grid": "g",
                        "quantities": ["temp"]}]}
    cfg = _edit(_fesom2(tmp_path, mode={"sample_vars": ["temp"] if written else []}),
                statistics=stats)
    traj = _run(cfg)
    reads = [r for r in asked if r[0] > 0]          # record 0 is also read by the probes
    assert reads and all(names.count("temp") == 1 for _k, names in asked)
    assert len({k for k, _n in reads}) == len(reads), reads
    np.testing.assert_array_equal(traj["pp_ok"], 1.0)
    end = _run(_edit(_fesom2(tmp_path / "ref", mode={"sample_vars": ["temp"]}),
                     modules=None))["temp"]
    if written:
        assert_bitwise(traj["temp"], end, "temp")
    else:
        assert "temp" not in traj
    assert_bitwise(traj["pp_value"][:, 1:], end[:, :-1], "pp_value")
    store = tmp_path / "out_stats.zarr"
    item = open_statistics(str(store)).items["s"]
    assert int(item["n"].sum()) == end.size
    np.testing.assert_allclose(float(item["mean_temp"].values.ravel()[0]), end.mean(), rtol=1e-6)


#: the ``resolved`` section of the compatibility record of the configuration of
#: :func:`test_no_primary_no_change`, taken before primary samples existed (the version ``x``)
_RESOLVED = (
    '{"diffusion_composition":null,"dt":3600.0,"exact_nearest":true,'
    '"grid_hash_cell":0.8888888888888888,"integrator":"rk2","kelp_version":"x",'
    '"rotation_angles":null,"sample_interp":"leastsq","temporal_interp":true,'
    '"temporal_reconstruction":"linear","time_averaging":"instant",'
    '"track_failure_reason":false,"uv_interp":"leastsq","w_interp":"leastsq"}')


def test_no_primary_no_change(tmp_path, monkeypatch):
    """A run whose modules sample no scalar of its own output, or without modules, is the run
    it was: the dataset opened with the configured mode itself and without the new keyword, the
    sampler never called, the compatibility record of the version before.
    Mutant: the record's key always written -> red."""
    from kelp import tracking
    from kelp.numerics import stream_sampling
    from kelp.readers.fesom2 import Fesom2Reader
    from tests import test_statistics_groups as g

    def never(*a, **k):
        raise AssertionError("sample_primary was called")

    monkeypatch.setattr(stream_sampling, "sample_primary", never)
    keywords, modes = [], []
    real_open, real_read = tracking._open_run_dataset, Fesom2Reader.open_dataset

    def spy_open(reader, mesh, config, *a, **k):
        keywords.append(sorted(k))
        ds = real_open(reader, mesh, config, *a, **k)
        assert modes[-1] is config.mode
        return ds

    def spy_read(*a, **k):
        modes.append(k["mode_cfg"])
        return real_read(*a, **k)

    monkeypatch.setattr(tracking, "_open_run_dataset", spy_open)
    monkeypatch.setattr(Fesom2Reader, "open_dataset", staticmethod(spy_read))
    from tests._stage2_modules import PhaseModule
    registry.register_module(PhaseModule)
    cfg = _fesom2(tmp_path, modules={"phase_mod": {}})
    _run(cfg)
    _run(_edit(cfg, "plain.yaml", modules=None))
    assert keywords == [["extra_vars"]] * 2

    config, mesh = g._base_cfg_and_mesh(tmp_path / "stats")
    record = g._compat_of(config, mesh)
    text = record["resolved"]["text"]
    version = json.dumps(json.loads(text)["kelp_version"])
    assert text.replace(f'"kelp_version":{version}', '"kelp_version":"x"') == _RESOLVED


def test_open_mode_and_names(tmp_path):
    """The module's names follow ``mode.sample_vars`` and the statistics names, each once, and
    precede a pure-ice run's; ``config.mode`` is never changed."""
    from kelp.readers import _open_mode, _scalar_names
    cfg = load_config(str(_fesom2(tmp_path, mode={"sample_vars": ["temp", "so"]})))
    assert _open_mode(cfg) is cfg.mode
    assert _open_mode(cfg, extra=("so",)) is cfg.mode
    got = _open_mode(cfg, extra=("T", "so", "T"))
    assert got.sample_vars == ["temp", "so", "T"] and cfg.mode.sample_vars == ["temp", "so"]
    assert _scalar_names(cfg) == ["temp", "so"]
    assert _scalar_names(cfg, extra=("a_ice",), passive=("T", "so")) == ["temp", "so", "T", "a_ice"]
