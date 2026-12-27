"""The solar time argument and the geographic position of the vertical column step.

The ``vertical_velocity`` hook has three more inputs: ``lon_geo``, ``lat_geo``
(the particle's geographic position at the end of the step: the post-step
position un-rotated from the mesh frame of ``mesh.rotation``, the position
itself without it) and ``n_j2000`` (the days since 2000-01-01 12:00 UT of each
sub-step, ``JD(UT) - 2451545.0``, formed on the host from the run clock
``t_n + (k·dt_sub)·time_dir`` and the epoch and calendar of the forcing time
axis by :func:`kelp.engine.solar_time.days_since_j2000`).  A kernel that
reads ``lon_geo`` or ``lat_geo`` declares ``KernelSpec(...,
needs_geo_pos=True)``.  A driver gets the argument ``n_j`` and the two
position arrays only when a term reads them, so every existing driver keeps
its text and its fingerprint.  A run whose term reads ``n_j2000`` on a time
axis without a calendar epoch, or with a calendar the solar time does not
map, is refused before any output.

The probe module of ``tests/_module_solar.py`` runs on the one-column case of
``tests/_column_mesh.py`` (no flow, so only the column step moves a
particle).  Only synthetic data written into ``tmp_path``; the generated
drivers go beside each run (``KELP_GENERATED_DIR`` is unset).  Each test names
in its docstring the mutant of the source that turns it red.
"""
from __future__ import annotations

import dataclasses
import hashlib
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

import kelp.api as api
from kelp.api import KernelSpec
from kelp.backends.numba import hook_drivers as hd
from kelp.backends.numba.driver_gen import bind_kernel, fingerprint
from kelp.core.config import load_config
from kelp.engine import registry
from kelp.engine.solar_time import days_since_j2000
from tests import _column_mesh as cm
from tests import _module_solar as solar
from tests._module_probe import make_module

LEVELS = (0.0, 10.0, 20.0, 50.0, 100.0)
DT = 3600.0
EPOCH = "2009-05-01 00:00:00"
UNITS = "seconds since " + EPOCH
SOLAR_REFUSAL = ("the solar time argument n_j2000 needs a time axis with a calendar epoch "
                 "(units 'seconds since …')")


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with the probe module only, restored after the test; no
    ``KELP_GENERATED_DIR`` (the drivers go beside the run)."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    registry.register_module(solar.SolarProbe)
    return monkeypatch


def kern(*args):
    """A stand-in kernel: the resolution never calls a kernel."""
    return 0.0


def _yaml(tmp_path, modules):
    """A configuration file with only what ``load_config`` needs to resolve ``modules``."""
    doc = {"mode": {"Fdrift2D": False, "Fdrift3D": True, "time_dir": 1.0},
           "mesh": {"type": "fesom2"}, "numerics": {"integrator": "euler"}, "data": {}, "time": {},
           "modules": modules}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(doc))
    return str(path)


def _resolve_refusals(tmp_path, modules):
    """The messages of the refusal of ``modules`` by ``load_config``, ``kelp info`` and
    ``kelp run`` (``load_config`` and ``kelp run`` raise the resolution's ValueError,
    ``kelp info`` prints it as one error line and exits with status 1)."""
    from kelp.cli.main import main
    from tests._info_refusal import info_error
    cfg = _yaml(tmp_path, modules)
    messages = []
    for call in (lambda: load_config(cfg), lambda: main(["run", cfg])):
        with pytest.raises(ValueError) as exc:
            call()
        messages.append(str(exc.value))
    messages.insert(1, info_error(cfg))
    return messages


def _run(cfg: Path) -> None:
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(load_config(str(cfg)))


def _traj(path: Path) -> dict:
    """The records ``(particle, record)``: record ``g`` is the state after step ``g``."""
    import xarray as xr
    with xr.open_dataset(str(path), decode_times=False) as ds:
        out = {k: np.asarray(ds[k].values) for k in ("lon", "lat", "z", "status")}
        out["attrs"] = dict(ds.attrs)
        return out


def _info(cfg, capsys):
    from kelp.cli.main import main
    capsys.readouterr()
    rc = main(["info", str(cfg)])
    captured = capsys.readouterr()
    return rc, captured.out, captured.err


def _case(tmp_path, *, calendar="proleptic_gregorian", t0=EPOCH, time_units=None,
          center=(5.0, 5.0), n_time=6):
    return cm.column_files(tmp_path / "data", LEVELS, n_time=n_time, center=center, t0=t0,
                           calendar=calendar, time_units=time_units)


def _config(tmp_path, data, modules, *, n_steps=4, center=(5.0, 5.0), depths=(10.0, 30.0),
            name="run"):
    mesh, nc = data
    return cm.column_config(tmp_path / name, mesh, nc, cm.seed_rows(depths, center=center),
                            dt=DT, n_steps=n_steps, modules=modules,
                            diffusion={"az_enabled": False},
                            numerics={"output_float32": False})


# ---------------------------------------------------------------------------
# 1. the vocabulary and the kernel flag
# ---------------------------------------------------------------------------

def test_hook_vocabulary_and_kernel_flag():
    """``vertical_velocity`` ends with ``lon_geo``, ``lat_geo``, ``n_j2000``, ``under_ice``;
    ``init_particles`` reads none of them and ``post_step`` the geographic position but not ``n_j2000`` (its
    other inputs: ``tests/test_module_post_contract.py``); ``KernelSpec.needs_geo_pos`` is the
    fifth field, default False.

    Mutant: ``n_j2000`` added to ``post_step`` too -> red."""
    vertical = api.HOOK_INPUTS["vertical_velocity"]
    assert vertical[-4:] == ("lon_geo", "lat_geo", "n_j2000", "under_ice")
    assert vertical[:-4] == ("t", "age", "dt", "time_dir", "lon", "lat", "z_refl", "dt_sub",
                             "sub_step", "z_top", "z_bot")
    assert not {"lon_geo", "lat_geo", "n_j2000"} & set(api.HOOK_INPUTS["init_particles"])
    assert {"lon_geo", "lat_geo"} <= set(api.HOOK_INPUTS["post_step"])
    assert "n_j2000" not in api.HOOK_INPUTS["post_step"]
    assert len(api.HOOK_INPUTS["init_particles"]) == 13
    assert len(api.HOOK_INPUTS["post_step"]) == 44
    assert KernelSpec("vertical_velocity", kern).needs_geo_pos is False
    assert [f.name for f in dataclasses.fields(KernelSpec)][4] == "needs_geo_pos"
    # positional construction of the four older fields is unchanged
    spec = KernelSpec("vertical_velocity", kern, ("lon",), ("dw",))
    assert (spec.inputs, spec.outputs, spec.needs_geo_pos) == (("lon",), ("dw",), False)


# ---------------------------------------------------------------------------
# 2. the rules of needs_geo_pos
# ---------------------------------------------------------------------------

def _module(hook, inputs, flag, *, outputs=("dw",), props=(), writes=("velocity.vertical",),
            name="g", module_id=52):
    cls = make_module(name, module_id, props=props, writes=writes,
                      kernels=(KernelSpec(hook, kern, tuple(inputs), tuple(outputs),
                                          needs_geo_pos=flag),))
    if hook == "post_step":
        cls.proposals = lambda self: ((1, 0),)      # (ALIVE, NONE)
    return cls


@pytest.mark.parametrize("hook,inputs,flag,want", [
    ("vertical_velocity", ("lon_geo",), False,
     "modules.g: kernel kern: reads lon_geo, which needs KernelSpec(..., needs_geo_pos=True)"),
    ("vertical_velocity", ("z_refl", "lat_geo"), False,
     "modules.g: kernel kern: reads lat_geo, which needs KernelSpec(..., needs_geo_pos=True)"),
    ("init_particles", ("lon",), True,
     "modules.g: kernel kern: needs_geo_pos is driven for vertical_velocity, post_step, "
     "update_state, velocity_add and post_resolve kernels only in this version of KELP"),
    ("post_step", ("status",), True,
     "modules.g: kernel kern: needs_geo_pos=True, but the kernel reads neither lon_geo nor "
     "lat_geo; valid: needs_geo_pos=False, or the inputs lon_geo, lat_geo"),
    ("vertical_velocity", ("lon", "n_j2000"), True,
     "modules.g: kernel kern: needs_geo_pos=True, but the kernel reads neither lon_geo nor "
     "lat_geo; valid: needs_geo_pos=False, or the inputs lon_geo, lat_geo"),
    ("vertical_velocity", ("lon_geo",), 1,
     "modules.g: kernel kern: needs_geo_pos 1; valid: True or False"),
    ("vertical_velocity", ("z_refl",), 0,
     "modules.g: kernel kern: needs_geo_pos 0; valid: True or False"),
], ids=["lon_geo", "lat_geo", "init", "post", "no_geo_input", "int_1", "int_0"])
def test_needs_geo_pos_rules(sandbox, tmp_path, hook, inputs, flag, want):
    """Refused, naming the module and the kernel, through ``load_config``, ``kelp info`` and
    ``kelp run``: ``lon_geo``/``lat_geo`` without the flag, the flag on another hook, the flag
    on a kernel that reads neither, a flag that is not a bool.

    Mutants: each rule dropped -> red on its row (the run is accepted, or refused later with
    another message)."""
    outputs = {"init_particles": ("k_a",), "post_step": ("status", "reason"),
               "vertical_velocity": ("dw",)}[hook]
    writes = ("status.proposal",) if hook == "post_step" else ("velocity.vertical",)
    registry.register_module(_module(hook, inputs, flag, outputs=outputs, props=("k_a",),
                                     writes=writes))
    for message in _resolve_refusals(tmp_path, {"g": {}}):
        assert message == want


def test_needs_geo_pos_accepted(sandbox, tmp_path):
    """``numpy.bool_(True)`` is a flag; ``n_j2000`` alone needs no flag; both geo names with
    the flag are accepted.

    Mutant: the flag checked with ``type(flag) is bool`` -> red (``numpy.bool_`` refused)."""
    for j, (inputs, flag) in enumerate(((("lon_geo", "lat_geo"), np.bool_(True)),
                                        (("n_j2000",), False),
                                        (("n_j2000", "lat_geo", "z_refl"), True))):
        registry.register_module(_module("vertical_velocity", inputs, flag, name=f"g{j}",
                                         module_id=52 + j))
        cfg = load_config(_yaml(tmp_path, {f"g{j}": {}}))
        got = registry.resolve_config(cfg)
        assert got.modules[0].kernels[0].inputs == inputs


# ---------------------------------------------------------------------------
# 3. reserved property names
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("prop", ["n_j2000", "lon_geo", "lat_geo"])
def test_reserved_property_names(sandbox, tmp_path, prop):
    """A module property of a new input's name is refused as reserved.

    Mutant: the three names in a tuple of their own that the reserved names do not read ->
    red."""
    registry.register_module(make_module("g", 52, props=(prop,), writes=("velocity.vertical",)))
    for message in _resolve_refusals(tmp_path, {"g": {}}):
        assert message == (f"modules.g: property {prop!r}: the name is reserved (an input of a "
                           "hook, or seed_column_<k>)")


# ---------------------------------------------------------------------------
# 4. every existing driver keeps its text and its fingerprint
# ---------------------------------------------------------------------------

#: sha256 of the driver texts rendered before the three inputs existed, by the
#: preflight's own rendering (``engine.preflight._render``); the column drivers with the
#: present kick in an ``A_z`` field
TEXT_SHA256 = {
    "buoyancy column": "70114f8bc08370b4cd0ee327f7d228106a12589255cf09948d81b5bddc1bfd30",
    "echo and sinker column": "cddc521f5959f9360adb8c6344c55e3264093686ca5b40782104135ec9ad38ea",
    "kick column": "752e2c9bf43f580160bd3380fa9ad84800c97ad8aa7c2e5d192931d822728649",
    "buoyancy reentrain init": "d69bfdd7c1decc35a5b9b07ee1559edd2f7b04b4cc4f9a771559c61b7ff75f81",
    "buoyancy reentrain post": "9eede48e6206a8434d43e2e8648fa4eed8e246e6af36b2b26ed72902b6716e71",
}


def _existing_drivers():
    from kelp.modules.buoyancy import Buoyancy
    from tests._module_column import ColumnEcho, Sinker

    def bound(module, hook):
        return tuple(bind_kernel(k, module.module_id) for k in module.kernels() if k.hook == hook)

    buoy = Buoyancy.parse_config({"w_sink": {"source": "constant", "value": 1e-3},
                                  "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"})
    reen = Buoyancy.parse_config({"w_sink": {"source": "lognormal", "median": 1e-3,
                                             "sigma_ln": 0.5},
                                  "surface_outcome": "to_surfaced", "bed_outcome": "to_settled",
                                  "reentrain": {"tau": 3600.0, "depth": [2.0, 3.2]}})
    echo, sink = ColumnEcho.parse_config({}), Sinker.parse_config({})
    return {
        "buoyancy column": (bound(buoy, "vertical_velocity"), "vertical_velocity", "column"),
        "echo and sinker column": (bound(echo, "vertical_velocity")
                                   + bound(sink, "vertical_velocity"), "vertical_velocity",
                                   "column"),
        "kick column": ((), "vertical_velocity", "column"),
        "buoyancy reentrain init": (bound(reen, "init_particles"), "init_particles", "init"),
        "buoyancy reentrain post": (bound(reen, "post_step"), "post_step", "post"),
    }


def test_existing_drivers_unchanged():
    """The column driver of the buoyancy term, of the echo term with the sinker, of the kick
    alone, and the init and post_step drivers of buoyancy with ``reentrain`` have the texts of
    before the three inputs existed (sha256 pinned); none takes ``n_j`` or a geographic array.  The fingerprint
    hashes the library versions, the text and the code walk of the kernels and the template
    roots (unchanged), so with the text it is the fingerprint of that commit too, and so is
    the driver's file name.

    Mutants: ``n_j`` always in the column signature -> red; ``lon_geo`` always listed in the
    column layout -> red."""
    from kelp.engine.preflight import _render
    for name, (kernels, hook, kind) in _existing_drivers().items():
        source, fp, layout, _ = _render(kernels, hook, kind)
        assert hashlib.sha256(source.encode("utf-8")).hexdigest() == TEXT_SHA256[name], name
        assert "n_j" not in source and "lon_geo" not in source and "lat_geo" not in source
        assert not {"lon_geo", "lat_geo"} & set(layout.particle), name
        assert fp == fingerprint(source, [k.spec.function for k in kernels],
                                 hd.TEMPLATE_ROOTS[kind]), name
    assert [getattr(f, "__name__", f) for f in hd.TEMPLATE_ROOTS["column"]] == [
        "_standard_normal", "reflect_depth", "az_field_kick"]
    assert hd.TEMPLATE_ROOTS["init"] == () and hd.TEMPLATE_ROOTS["post"] == ()


def test_new_inputs_rendered_only_when_read():
    """A term that reads ``n_j2000`` gives the column driver the argument ``n_j`` after
    ``consts`` and reads ``n_j[k]``; a term that reads ``lon_geo``, ``lat_geo`` lists them in
    the layout as particle arrays.

    Mutant: ``n_j`` never added to the signature -> red."""
    n_term = bind_kernel(KernelSpec("vertical_velocity", solar.probe_n,
                                    ("n_j2000", "const.c", "const.n0"), ("dw",)), 63)
    geo_term = bind_kernel(KernelSpec("vertical_velocity", solar.probe_geo,
                                      ("lon_geo", "lat_geo", "const.c"), ("dw",),
                                      needs_geo_pos=True), 63)
    layout = hd.layout_of((n_term,), "vertical_velocity")
    source = hd.render_column_driver((n_term,), layout)
    assert layout.particle == ()
    assert "consts, n_j, z_out" in source
    assert "_k0(n_j[k], consts[0], consts[1])" in source
    layout = hd.layout_of((geo_term,), "vertical_velocity")
    source = hd.render_column_driver((geo_term,), layout)
    assert layout.particle == ("lon_geo", "lat_geo")
    assert "consts, p_0, p_1, z_out" in source and "n_j" not in source
    assert "_k0(p_0[i], p_1[i], consts[0])" in source


# ---------------------------------------------------------------------------
# 5. the driver reads n_j[k] in sub-step k
# ---------------------------------------------------------------------------

def _driver(fn, inputs, folder):
    term = bind_kernel(KernelSpec("vertical_velocity", fn, inputs, ("dw",)), 63)
    return hd.ColumnDriver((term,), hd.layout_of((term,), "vertical_velocity"), folder=folder)


def _drive(driver, z, *, n_sub, n_j2000, dt=None):
    n = z.shape[0]
    dt = float(n_sub) if dt is None else dt
    return driver(np.ones(n, bool), z, np.full(n, 1.0e5), np.zeros(n, np.int32),
                  np.zeros(n, np.uint64), pid_offset=0, seed=1, real_id=0, g=3, t_n=0.0,
                  time_dir=1.0, dt=dt, dt_sub=dt / n_sub, n_sub=n_sub, kick=False,
                  zlevel=True, has_field=False, az_field=None, az_const=0.0, z_levels=None,
                  z_top=0.0, top=(1, 0, False), bottom=(1, 0, False),
                  consts=None, particle={}, n_j2000=n_j2000)


def test_driver_reads_n_j_per_substep(tmp_path):
    """``n_j2000`` of sub-step ``k`` is ``n_j[k]``: with ``dt_sub = 1`` s the term
    ``n_j2000 − z_refl`` ends one sub-step at ``n_j[0]``, and ``n_j2000`` in sub-step 2 only
    adds ``n_j[2]``; a missing array, one of another length and one given to a driver that
    does not read it are refused.

    Mutants: ``n_j[0]`` for every ``k`` -> red; ``n_j[k + 1]`` -> red."""
    z = np.array([0.0, 1.0, 2.5, 40.0])
    one = _driver(solar.n_minus_z, ("n_j2000", "z_refl"), tmp_path / "g1")
    assert one.reads_n_j2000 is True
    nj = np.array([3407.5])
    z_out, status, _ = _drive(one, z, n_sub=1, n_j2000=nj)
    assert (z_out == nj[0]).all() and (status == 0).all()
    two = _driver(solar.n_at_two, ("sub_step", "n_j2000"), tmp_path / "g2")
    nj = np.array([3407.0, 3407.25, 3407.5, 3407.75])
    z_out, _, _ = _drive(two, z, n_sub=4, n_j2000=nj)
    np.testing.assert_array_equal(z_out, z + nj[2])
    with pytest.raises(ValueError, match="n_j2000 must be a 1-D float64 array"):
        _drive(two, z, n_sub=4, n_j2000=None)
    with pytest.raises(ValueError, match=r"n_j2000 has length 3, one value per sub-step "
                                         r"\(n_sub = 4\)"):
        _drive(two, z, n_sub=4, n_j2000=nj[:3].copy())
    no_n = hd.ColumnDriver((), hd.HookLayout(particle=(), constants=()), folder=tmp_path / "g4")
    assert no_n.reads_n_j2000 is False
    with pytest.raises(ValueError, match="n_j2000: no term of this driver reads n_j2000"):
        _drive(no_n, z, n_sub=1, n_j2000=np.array([1.0]))
    z_out, _, _ = _drive(no_n, z, n_sub=1, n_j2000=None)
    np.testing.assert_array_equal(z_out, z)


# ---------------------------------------------------------------------------
# 6. n_j2000 follows the run clock in a configured run
# ---------------------------------------------------------------------------

def _replay_n(z0, *, units, calendar, c, n0, n_steps, n_sub):
    """The depths of every record: ``z <- z + (c·(n_k − n0))·dt_sub`` with ``n_k`` the solar
    time argument of ``t_n + (k·dt_sub)·1``, ``t_n = g·dt``."""
    dt_sub = DT / n_sub
    z = np.array(z0, dtype=np.float64)
    out = []
    for g in range(n_steps):
        t_n = g * DT
        n_k = days_since_j2000(t_n + (np.arange(n_sub, dtype=np.float64) * dt_sub) * 1.0,
                               units, calendar)
        for k in range(n_sub):
            z = z + (c * (n_k[k] - n0)) * dt_sub
        out.append(z.copy())
    return np.stack(out, axis=1)


@pytest.mark.parametrize("calendar", ["proleptic_gregorian", "360_day"])
def test_configured_n_follows_the_run_clock(sandbox, tmp_path, calendar):
    """A configured run (``N_sub = 3`` from the probe, ``A_z`` off, 4 steps of 1 h) on an
    axis ``seconds since 2009-05-01`` in ``calendar``: every written depth equals, bit for bit,
    the replay with ``n_k = days_since_j2000(t_n + (k·dt_sub)·1)`` on the axis's epoch.

    Mutants: ``t_n`` for every sub-step (host side) -> red; the epoch of the run replaced by
    none -> refused (the refusal of test 7)."""
    n0 = float(days_since_j2000(0.0, UNITS, calendar))
    c = 1e-3
    data = _case(tmp_path, calendar=calendar)
    cfg = _config(tmp_path, data, {"solar_probe": {"read": "n", "c": c, "n0": n0, "n_sub": 3}})
    _run(cfg)
    t = _traj(tmp_path / "run" / "out.nc")
    want = _replay_n([10.0, 30.0], units=UNITS, calendar=calendar, c=c, n0=n0, n_steps=4,
                     n_sub=3)
    assert t["z"].shape == (2, 4)
    np.testing.assert_array_equal(t["z"], want)
    assert (t["z"][:, -1] > np.array([10.0, 30.0]) + 0.1).all()


# ---------------------------------------------------------------------------
# 7. the refusals of n_j2000
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("axis,want", [
    ({"time_units": "seconds", "t0": None}, SOLAR_REFUSAL),
    ({"calendar": "julian"},
     "time axis calendar 'julian': the solar time argument n_j2000 supports standard, "
     "gregorian, proleptic_gregorian, noleap, 365_day, 360_day, all_leap, 366_day"),
], ids=["no_epoch", "julian"])
def test_n_j2000_refusals(sandbox, tmp_path, capsys, axis, want):
    """A term that reads ``n_j2000`` on an axis without a calendar epoch, or on a ``julian``
    axis, is refused by the core before any output (no store, no driver folder), by
    ``run_tracking`` and by ``kelp info`` (exit 1, the message on stderr); the same probe
    reading only the geographic position runs on those axes.

    Mutant: the core check only when the calendar is None -> red on ``julian``."""
    data = _case(tmp_path, **axis)
    message = f"modules.solar_probe: kernel probe_n: {want}"
    cfg = _config(tmp_path, data, {"solar_probe": {"read": "n"}})
    with pytest.raises(ValueError) as exc:
        _run(cfg)
    assert str(exc.value) == message
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["config.yaml", "seeds.dat"]
    rc, out, err = _info(cfg, capsys)
    assert rc == 1 and err.strip() == f"error: {message}"
    geo = _config(tmp_path, data, {"solar_probe": {"read": "geo", "c": 1e-6}}, name="geo")
    _run(geo)
    assert (tmp_path / "geo" / "out.nc").exists()


# ---------------------------------------------------------------------------
# 8. the geographic position, with and without a rotated frame
# ---------------------------------------------------------------------------

def _rotated(cfg: Path) -> Path:
    doc = yaml.safe_load(cfg.read_text())
    doc["mesh"]["rotation"] = "fesom2"
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    return cfg


def test_geo_position_identity_and_rotation(sandbox, tmp_path):
    """Without ``mesh.rotation`` the term reads the particle's own position: the depths equal
    the replay with ``lon_geo = lon``, ``lat_geo = lat`` bit for bit.  With ``mesh.rotation:
    fesom2`` (the column at 60° N, 5° E, no flow) the term reads the un-rotated position: the
    depths equal the unrotated run to 1e-9 m.

    Mutants: ``lon_geo`` from the rotated ``state.lon`` -> red (about 1 m in depth);
    ``rotate_lonlat`` in place of ``unrotate_lonlat`` -> red."""
    c = 1e-6
    center = (4.95, 60.05)
    data = _case(tmp_path, center=center)
    modules = {"solar_probe": {"read": "geo", "c": c, "n_sub": 2}}
    plain = _config(tmp_path, data, modules, center=center, name="plain")
    _run(plain)
    t = _traj(tmp_path / "plain" / "out.nc")
    lon, lat = t["lon"][:, 0], t["lat"][:, 0]
    assert np.abs(lat - 60.0).max() < 1e-9 and np.abs(lon - 5.0).max() < 1e-9
    assert (t["lon"] == lon[:, None]).all() and (t["lat"] == lat[:, None]).all()
    z = np.array([10.0, 30.0])
    want = []
    for _g in range(4):
        for _k in range(2):
            z = z + (c * (lon + 2.0 * lat)) * (DT / 2)
        want.append(z.copy())
    np.testing.assert_array_equal(t["z"], np.stack(want, axis=1))
    rotated = _rotated(_config(tmp_path, data, modules, center=center, name="rotated"))
    _run(rotated)
    r = _traj(tmp_path / "rotated" / "out.nc")
    assert list(r["attrs"]["rotation_angles"]) == [50.0, 15.0, -90.0]
    assert "rotation_angles" not in t["attrs"]
    np.testing.assert_allclose(r["lon"], t["lon"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(r["lat"], t["lat"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(r["z"], t["z"], rtol=0, atol=1e-9)


def test_geo_position_after_horizontal_step(sandbox, tmp_path):
    """The term reads the position at the END of the step, after horizontal advection: with
    a constant eastward flow (``unod = 1`` m/s, one 600 s step) the recorded depth equals
    ``z0 + c·(lon + 2·lat)·dt`` from the recorded end position to 1e-12 m, without and with
    ``mesh.rotation: fesom2`` (the un-rotated end position).

    Mutant: the position before the step (``state_pre``) -> red (about 3e-4 m in depth)."""
    import xarray as xr
    c, dt = 1e-4, 600.0
    mesh, nc = _case(tmp_path)
    with xr.open_dataset(nc, decode_times=False) as ds:
        moving = ds.load().copy()
    moving["unod"][:] = 1.0
    eastward = nc.with_name("eastward.nc")
    moving.to_netcdf(eastward)
    modules = {"solar_probe": {"read": "geo", "c": c}}
    seeds = cm.seed_rows((10.0, 30.0))
    for name in ("plain", "rotated"):
        cfg = cm.column_config(tmp_path / name, mesh, eastward, seeds, dt=dt, n_steps=1,
                               modules=modules, diffusion={"az_enabled": False},
                               numerics={"output_float32": False})
        if name == "rotated":
            _rotated(cfg)
        _run(cfg)
        t = _traj(tmp_path / name / "out.nc")
        lon, lat, z = t["lon"][:, -1], t["lat"][:, -1], t["z"][:, -1]
        assert (t["status"][:, -1] == 1).all()
        moved = lon - np.array([row[0] for row in seeds])
        assert (moved > 4e-3).all() and (moved < 7e-3).all()
        want = np.array([10.0, 30.0]) + c * (lon + 2.0 * lat) * dt
        np.testing.assert_allclose(z, want, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# 9. the Solar time line of kelp info
# ---------------------------------------------------------------------------

def test_info_solar_line(sandbox, tmp_path, capsys):
    """``kelp info`` of a run whose term reads ``n_j2000`` prints ``Solar time: calendar
    proleptic_gregorian, mapping exact`` (360_day: ``mapping day_of_year``); a run whose term
    reads only the geographic position, and a buoyancy run, print no such line.

    Mutant: the line for every running column step -> red on buoyancy."""
    line = "  Solar time:        calendar proleptic_gregorian, mapping exact"
    data = _case(tmp_path)
    rc, out, err = _info(_config(tmp_path, data, {"solar_probe": {"read": "n"}}, name="n"),
                         capsys)
    assert rc == 0, err
    assert line in out.splitlines()
    rc, out, err = _info(_config(tmp_path, data, {"solar_probe": {"read": "geo"}}, name="geo"),
                         capsys)
    assert rc == 0, err
    assert "Solar time:" not in out and "Column step:" in out
    buoy = {"buoyancy": {"w_sink": {"source": "constant", "value": 1e-4},
                         "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}}
    rc, out, err = _info(_config(tmp_path, data, buoy, name="buoy"), capsys)
    assert rc == 0, err
    assert "Solar time:" not in out and "Column step:" in out
    data360 = cm.column_files(tmp_path / "data360", LEVELS, n_time=6, t0=EPOCH,
                              calendar="360_day")
    rc, out, err = _info(_config(tmp_path, data360, {"solar_probe": {"read": "both"}},
                                 name="n360"), capsys)
    assert rc == 0, err
    assert "  Solar time:        calendar 360_day, mapping day_of_year" in out.splitlines()
