"""Small core hooks a physics module may use.

- ``refuses_resuspension()``: a module that refuses the resuspension of beached particles;
- the step-end ice inputs of a ``post_resolve`` kernel in a run without a ``post_step`` one;
- ``PreflightContext.release_z`` and ``PreflightContext.statistics_weights()``;
- ``RunShape.uv_vertical``;
- ``PATH_KEYS``: the path settings of a module, resolved against the configuration's folder.

The module is ``tests/_core_probe.py``.  The runs are synthetic, written into ``tmp_path``:
the flat 2-D equator patch of ``tests/test_velocity_add.py`` (nodes every 0.5 degrees, 3 W to
3 E) and the 3-D z-level case of ``tests/_column_runs.py``.  Each test names the old
behaviour, or the mutant of the source, that turns it red.
"""
from __future__ import annotations

import io
import os
import re
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import kelp.api as api
from kelp.core.config import load_config
from kelp.engine import capabilities, registry
from tests import _column_runs as cr
from tests import _core_probe as probe
from tests import _resume_helpers as rh
from tests._core_probe import CoreProbe
from tests._info_refusal import info_error

ALIVE, BEACHED, OUTSIDE, EXPIRED, SURFACED = 1, 2, 3, 5, 6
#: one hour, s
H = 3600.0


@pytest.fixture
def sandbox(monkeypatch):
    """A registry holding only the probe, its lists empty; no ``KELP_GENERATED_DIR`` (the
    drivers go beside each run)."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    monkeypatch.setattr(probe, "SEEN", [])
    monkeypatch.setattr(probe, "PARSED_RECORDS", [])
    registry.register_module(CoreProbe)
    return monkeypatch


def _main(*args) -> tuple:
    """``kelp <args>``: the exit code and the text of both outputs."""
    from kelp.cli.main import main
    out = io.StringIO()
    with warnings.catch_warnings(), redirect_stdout(out), redirect_stderr(out):
        warnings.simplefilter("ignore")
        rc = main([str(a) for a in args])
    return rc, out.getvalue()


def _run(cfg: Path) -> None:
    from kelp.tracking import run_tracking
    with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        run_tracking(load_config(str(cfg)))


def _edit(cfg: Path, **sections) -> Path:
    """``cfg`` with the keys of each section updated (a value None removes the key)."""
    doc = yaml.safe_load(Path(cfg).read_text())
    for name, keys in sections.items():
        for key, value in keys.items():
            if value is None:
                doc[name].pop(key, None)
            else:
                doc.setdefault(name, {})[key] = value
    Path(cfg).write_text(yaml.safe_dump(doc, sort_keys=False))
    return cfg


# ---------------------------------------------------------------------------
# 1. refuses_resuspension
# ---------------------------------------------------------------------------

def test_resuspension_refusal(sandbox, tmp_path):
    """A module with a reason: beaching off (its keys dormant) and ``resuspension: never``
    are accepted; beaching on with ``auto`` or ``stochastic`` is refused by ``load_config``
    and ``kelp info`` with the module, the key, its value and the reason.  A module whose
    method returns None is accepted with ``auto``, and a value that is not a text is a
    ``TypeError`` whatever the beaching.

    Red on the old source: accepted.  Mutant: ``numerics.beaching.enabled`` ignored -> red
    (the dormant section refused)."""
    mesh, data = cr.zlevel_case(tmp_path / "data")
    reason = "a beached probe would forget its size"

    def case(name, beaching, section):
        return cr.config(tmp_path / name, mesh, data, modules={"core_probe": section},
                         numerics={"beaching": beaching}, n_steps=2)

    refuse = {"refuse": reason}
    load_config(str(case("off", {"enabled": False, "resuspension": "auto"}, refuse)))
    load_config(str(case("never", {"enabled": True, "resuspension": "never"}, refuse)))
    load_config(str(case("none", {"enabled": True, "resuspension": "auto"}, {})))
    for value, extra in (("auto", {}), ("stochastic", {"t_resuspend": 3600.0})):
        cfg = case(value, {"enabled": True, "resuspension": value, **extra}, refuse)
        text = (f"modules.core_probe: numerics.beaching.resuspension: {value} is refused with "
                f"this module: {reason}; valid: never")
        with pytest.raises(ValueError) as exc:
            load_config(str(cfg))
        assert str(exc.value) == text
        assert info_error(cfg) == text
    for bad, shown in ((1, "int"), ("", "str")):
        with pytest.raises(TypeError) as exc:
            load_config(str(case(f"bad_{shown}", {"enabled": False}, {"refuse_bad": bad})))
        assert str(exc.value) == ("modules.core_probe: refuses_resuspension must return None "
                                  f"or a non-empty str, got {shown}")


# ---------------------------------------------------------------------------
# 2. the step-end ice inputs of post_resolve
# ---------------------------------------------------------------------------

def _ice(lon, hours):
    """The concentration of the stream: linear in longitude and time, 0 west of 1 W."""
    return np.where(np.asarray(lon) < -0.75, 0.0, 0.5 + 0.05 * np.asarray(lon) + 0.02 * hours)


def test_post_resolve_ice_coverage(sandbox, tmp_path):
    """Particles that start ``SURFACED`` (2-D, the ice on a stream) and a module whose only
    kernel of the step is ``post_resolve``.  At every step the kernel reads the
    concentration at the post-hook position and the step end for every particle that is
    ``ALIVE``, ``SURFACED`` or ``BEACHED`` after the hooks (here the field itself, linear in
    longitude and time), ``ice_end_all_masked`` 1 over nodes without ice, and
    ``ice_conc_ok`` 0 for the particle that leaves the mesh and for one that expires in
    the step (its step-start status is ``EXPIRED``).  One evaluation per step.

    Mutants: the evaluation only in a run with a ``post_step`` kernel -> red (the run fails:
    the kernels read the ice and get none); the particles that left evaluated too -> red
    (``ice_conc_ok`` 1 at the exit)."""
    from kelp.engine import primary_ice
    from kelp.engine.column import ResolveStep
    from tests.test_ice_stream_eval import _ice_file, _ice_stream
    from tests.test_velocity_add import _case, _mesh
    lon = np.asarray(_mesh().nodes_lon)
    ice = _ice_file(tmp_path / "ice.nc", 6, conc=lambda k: _ice(lon, k))
    # in the ice (expires at the start of step 4); in a coastal element (beaches in step 0);
    # near the east edge (leaves in step 0); over nodes without ice; released at 1 h
    seeds = [(0.1, 0.1, 0.0, 0.0), (2.6, 0.1, 0.0, 0.0), (2.99, 0.1, 0.0, 0.0),
             (-2.2, 0.1, 0.0, H), (0.6, -0.4, 0.0, H)]
    cfg = _case(tmp_path, u0=1.0, seeds=seeds, streams=_ice_stream(str(ice)),
                modules={"core_probe": {"ice_resolve": True}},
                beaching={"enabled": True, "criteria": ["coastal_element"]},
                numerics={"dt": 0.5 * H}, time={"n_steps": 5, "max_age_days": 2.0 / 24.0})
    calls, steps = [], []
    evaluate, book = primary_ice.stream_ice_inputs, ResolveStep.run

    def counted(state, mesh, records, t_end, *a, **k):
        calls.append(float(t_end))
        return evaluate(state, mesh, records, t_end, *a, **k)

    def spied(self, state, status_base, reason_base, status0, reason0, **k):
        out = book(self, state, status_base, reason_base, status0, reason0, **k)
        steps.append(SimpleNamespace(
            g=k["g"], t_end=k["t_end"], lon=np.array(state.lon), status=np.array(state.status),
            status0=np.array(status0), **{n: np.array(v) for n, v in out.items()}))
        return out

    sandbox.setattr(primary_ice, "stream_ice_inputs", counted)
    sandbox.setattr(ResolveStep, "run", spied)
    _run(cfg)
    assert [s.g for s in steps] == [0, 1, 2, 3, 4]
    assert calls == [s.t_end for s in steps] == [0.5 * H * (g + 1) for g in range(5)]
    held = {ALIVE: 0, SURFACED: 0, BEACHED: 0}
    for s in steps:
        for p in np.flatnonzero(np.isin(s.status, list(held))):
            held[int(s.status[p])] += 1
            assert s.cp_ok[p] == 1.0, (s.g, p)
            want = float(_ice(s.lon[p], s.t_end / H))
            assert abs(s.cp_conc[p] - want) < 1e-12, (s.g, p, s.cp_conc[p], want)
            assert s.cp_endm[p] == (1.0 if p == 3 else 0.0), (s.g, p)
    assert held[SURFACED] >= 8 and held[BEACHED] >= 3, held
    assert steps[0].lon[0] > 0.1 and [int(x) for x in steps[0].status[:3]] == [
        SURFACED, BEACHED, OUTSIDE]
    assert steps[0].status0[2] == SURFACED and steps[0].cp_ok[2] == 0.0
    assert steps[0].cp_conc[2] == 0.0
    assert steps[4].status0[0] == EXPIRED and steps[4].status[0] == EXPIRED
    assert steps[3].cp_ok[0] == 1.0 and steps[4].cp_ok[0] == 0.0


# ---------------------------------------------------------------------------
# 3. release_z and statistics_weights
# ---------------------------------------------------------------------------

def _only_seen(want) -> None:
    """Every context the probe saw since the last call holds the release depths ``want``."""
    assert probe.SEEN
    for release_z, weights in probe.SEEN:
        assert release_z.dtype == np.float64 and not release_z.flags.writeable
        np.testing.assert_array_equal(release_z, np.asarray(want, dtype=np.float64))
        assert weights is None
    probe.SEEN.clear()


def test_context_release_z(sandbox, tmp_path):
    """``context.release_z`` is column 3 of the seed file repeated as the release repeats
    the seeds, in ``kelp info``, a fresh leg and a resumed one after the particles moved
    in depth: for one release, two pulses and three release dates; zeros for a seed file of
    two columns, empty without a seed file.  A direct ``build_context`` that is given no
    depths reads the seed file.

    Red on the old source: the context has no ``release_z``.  Mutants: the seed column not
    repeated -> red (two pulses); the depths of the checkpoint on a resumed leg -> red."""
    mesh, data = cr.zlevel_case(tmp_path / "data")
    z = [20.0, 30.0, 45.0]
    seeds = [(5.0, 5.1, z[0]), (5.2, 4.9, z[1]), (4.8, 5.0, z[2])]
    dates = ["2001-01-31T00:00", "2001-01-31T01:00", "2001-01-31T03:00"]
    cases = {"one": ({}, 1), "pulses": ({"n_pulses": 2, "pulse_interval": H}, 2),
             "dates": ({"release_dates": dates}, 3)}
    for name, (time_, n) in cases.items():
        cfg = cr.config(tmp_path / name, mesh, data, seeds=seeds, time_=time_,
                        modules={"core_probe": {"context": True}}, n_steps=6)
        assert _main("info", cfg)[0] == 0
        _only_seen(z * n)
        assert rh.jobs(cfg, [3], extra=("--stop-every", "1000")) == [75, 0]
        assert len(probe.SEEN) >= 2
        _only_seen(z * n)
        moved = cr.restart_arrays(rh._discover_outputs(tmp_path / name)[2])["z"]
        assert np.abs(moved - np.asarray(z * n)).max() > 1e-3, moved
    flat = tmp_path / "flat.dat"
    flat.write_text("5.0 5.1\n5.2 4.9\n")
    cfg = cr.config(tmp_path / "flat", mesh, data, seeds=flat, n_steps=2,
                    modules={"core_probe": {"context": True}})
    assert _main("info", cfg)[0] == 0
    _only_seen([0.0, 0.0])
    _edit(cfg, data={"inicloud": str(tmp_path / "none.dat")})
    assert _main("info", cfg)[0] == 0
    _only_seen([])
    # a direct caller
    direct = _context(load_config(str(tmp_path / "pulses" / "config.yaml")), 6)
    np.testing.assert_array_equal(direct.release_z, z * 2)


def _context(config, n_particles, **kw):
    """``build_context`` of ``config`` on the 3-D case's mesh, as a direct caller forms it."""
    from kelp.engine.preflight import build_context
    from kelp.readers import get_reader
    mesh = get_reader("fesom2").load_mesh(config.mesh)
    return build_context(config, mesh, dt=H, time_dir=1.0, integrator="rk2",
                         time_units="seconds", calendar=None, t_first=0.0, t_last=H,
                         n_particles=n_particles, particle_offset=0, release_step=None,
                         seed_path=config.data.inicloud, first_record=None, **kw)


def test_context_statistics_weights(sandbox, tmp_path):
    """``context.statistics_weights()``: None without a statistics section and with one
    without weights, else the read-only mapping of ``statistics.weights`` with exactly the
    keys ``property``, ``quantum``, ``max`` and ``units`` (None where not set).

    Red on the old source: the context has no ``statistics_weights``."""
    from kelp.statistics.config import StatisticsConfig, WeightsSpec
    mesh, data = cr.zlevel_case(tmp_path / "data")
    cfg = load_config(str(cr.config(tmp_path / "run", mesh, data, n_steps=2)))
    assert _context(cfg, 8).statistics_weights() is None
    cfg.statistics = StatisticsConfig()
    assert _context(cfg, 8).statistics_weights() is None
    cfg.statistics = StatisticsConfig(weights=WeightsSpec(quantum=1e-3, units="kg"))
    assert dict(_context(cfg, 8).statistics_weights()) == {
        "property": None, "quantum": 1e-3, "max": None, "units": "kg"}
    # a section whose weights come from a module's property
    cfg.statistics = SimpleNamespace(weights=SimpleNamespace(
        property="probe_mass", quantum=1e-3, max=25.0, units="kg"))
    got = _context(cfg, 8).statistics_weights()
    assert dict(got) == {"property": "probe_mass", "quantum": 1e-3, "max": 25.0, "units": "kg"}
    with pytest.raises(TypeError):
        got["quantum"] = 1.0


def test_context_release_z_read_only(sandbox, tmp_path):
    """The depths a caller gives are kept as a read-only view and no seed file means none.
    Mutant: the array not made read-only -> red."""
    mesh, data = cr.zlevel_case(tmp_path / "data")
    cfg = load_config(str(cr.config(tmp_path / "run", mesh, data, n_steps=2)))
    depths = np.arange(8.0)
    got = _context(cfg, 8, release_z=depths).release_z
    np.testing.assert_array_equal(got, np.arange(8.0))
    with pytest.raises(ValueError):
        got[0] = 1.0
    assert depths.flags.writeable
    cfg.data.inicloud = ""
    assert _context(cfg, 8, release_z=depths).release_z.shape == (0,)


# ---------------------------------------------------------------------------
# 5. RunShape.uv_vertical
# ---------------------------------------------------------------------------

def test_run_shape_uv_vertical(sandbox):
    """``RunShape.uv_vertical`` is ``"layer"`` by default, and a module's ``for_run`` gets
    the value of ``mode.uv_vertical``.

    Red on the old source: no such field.  Mutant: ``_apply_for_run`` leaves it out -> red
    (``"layer"`` in a run with ``linear``)."""
    from kelp.core.config import AppConfig, MeshConfig, ModeConfig, NumericsConfig
    from tests._shape_probe import ShapeEcho
    assert api.RunShape("z_level").uv_vertical == "layer"
    registry.register_module(ShapeEcho)
    for value in ("linear", "layer"):
        config = AppConfig(
            mode=ModeConfig(Fdrift2D=False, Fdrift3D=True, uv_vertical=value),
            numerics=NumericsConfig(), mesh=MeshConfig(type="fesom2"),
            modules={"shape_echo": {}})
        shape = registry.resolve_config(config).modules[0].module._shape
        assert shape == api.RunShape("z_level", None, False, value)
        assert shape.uv_vertical == capabilities.run_facts(config).uv_vertical == value


# ---------------------------------------------------------------------------
# 6. PATH_KEYS
# ---------------------------------------------------------------------------

def test_module_paths_resolved_in_place(sandbox, tmp_path):
    """A setting listed in the class's ``PATH_KEYS`` is resolved as the other paths of the
    configuration are: against its folder, not the working one, with ``~`` expanded; in
    place, so ``kelp info``, a run and its resumed leg from other folders and every later
    resolution parse the same absolute path.

    Red on the old source: the relative path stays.  Mutant: resolved on a copy inside
    ``load_config``'s own resolution only -> red (a later one parses the relative path)."""
    from kelp import resume
    mesh, data = cr.zlevel_case(tmp_path / "data")
    places = [tmp_path / n for n in ("here", "there", "elsewhere")]
    for p in places:
        p.mkdir()
    cfg_path = cr.config(tmp_path / "cfg", mesh, data, n_steps=6,
                         modules={"core_probe": {"record": "sub/r.json"}})
    want = str((tmp_path / "cfg" / "sub" / "r.json").resolve())
    sandbox.chdir(places[0])
    cfg = load_config(str(cfg_path))
    assert cfg.modules["core_probe"]["record"] == want
    resolved = registry.resolve_config(cfg)
    assert resolved.modules[0].config == {"record": "r.json"}
    assert resume.modules_section(cfg)["core_probe"]["config"] == {"record": "r.json"}
    assert _main("info", cfg_path)[0] == 0
    sandbox.chdir(places[1])
    n = len(probe.PARSED_RECORDS)
    rcs = []
    for place in places[1:]:
        sandbox.chdir(place)
        rcs.append(_main("run", cfg_path, "--resume", "--stop-every", "3")[0])
    assert rcs == [75, 0]
    assert len(probe.PARSED_RECORDS) >= n + 4     # each leg: the load and later resolutions
    assert set(probe.PARSED_RECORDS) == {want}
    # ~ and an absolute path
    sandbox.setenv("HOME", str(tmp_path / "home"))
    _edit(cfg_path, modules={"core_probe": {"record": str(Path("~") / "r.json")}})
    assert load_config(str(cfg_path)).modules["core_probe"]["record"] == str(
        tmp_path / "home" / "r.json")
    _edit(cfg_path, modules={"core_probe": {"record": str(tmp_path / "abs.json")}})
    assert load_config(str(cfg_path)).modules["core_probe"]["record"] == str(
        tmp_path / "abs.json")


def test_module_paths_left_for_their_own_refusal(sandbox, tmp_path):
    """What ``resolve_module_paths`` cannot resolve stays as it is, and the resolution or the
    module refuses it with its own message: a section that is no mapping, an unknown module,
    module settings that are no mapping, a path that is not a text; an empty text, a missing
    key and a module without ``PATH_KEYS`` are left alone too.

    Red on the old source: no ``resolve_module_paths``.  Mutant: an unknown module looked up
    -> red (``KeyError``)."""
    from tests._shape_probe import ShapeEcho
    registry.register_module(ShapeEcho)
    registry.resolve_module_paths(["core_probe"], tmp_path)
    registry.resolve_module_paths(None, tmp_path)
    raw = {"nope": {"record": "r.json"}, "core_probe": {"record": 5}, "shape_echo": {"record": "x"}}
    registry.resolve_module_paths(raw, tmp_path)
    assert raw == {"nope": {"record": "r.json"}, "core_probe": {"record": 5},
                   "shape_echo": {"record": "x"}}
    for section in (None, "r.json", {}, {"record": ""}, {"refuse": "r.json"}):
        raw = {"core_probe": section}
        registry.resolve_module_paths(raw, tmp_path)
        assert raw == {"core_probe": section}
    given = {"record": "r.json", "refuse": "sub/x"}
    raw = {"core_probe": given}
    registry.resolve_module_paths(raw, tmp_path)
    assert raw == {"core_probe": {"record": str(tmp_path.resolve() / "r.json"),
                                  "refuse": "sub/x"}}
    assert given["record"] == "r.json"                 # the given section is not changed
    mesh, data = cr.zlevel_case(tmp_path / "data")
    for modules, text in (({"nope": {"record": "r.json"}}, "modules: unknown module 'nope'"),
                          ({"core_probe": {"record": 5}},
                           "modules.core_probe: record 5; valid: a path")):
        cfg = cr.config(tmp_path / "bad", mesh, data, modules=modules, n_steps=2)
        with pytest.raises(ValueError, match=re.escape(text)):
            load_config(str(cfg))


# ---------------------------------------------------------------------------
# 7. runs whose modules use none of it
# ---------------------------------------------------------------------------

def test_seed_file_read_once(sandbox, tmp_path):
    """A run with physics modules and its ``kelp info`` read the seed file's positions once
    each, as before the context had the release depths; a run record holds nothing new.

    Mutant: ``build_context`` reads the file whenever there is one -> red (one more read)."""
    from kelp.core import release
    mesh, data = cr.zlevel_case(tmp_path / "data")
    cfg = cr.config(tmp_path / "run", mesh, data, n_steps=2, modules={
        "buoyancy": {"w_sink": {"source": "constant", "value": 1.0e-3},
                     "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}})
    reads, original = [], release.read_seeds_with_release

    def counted(path):
        reads.append(os.fspath(path))
        return original(path)

    sandbox.setattr(release, "read_seeds_with_release", counted)
    _run(cfg)
    assert len(reads) == 1
    reads.clear()
    assert _main("info", cfg)[0] == 0
    assert len(reads) == 1
    record = registry.resolve_config(load_config(str(cfg))).record
    assert set(record) == {"buoyancy"} and set(record["buoyancy"]) == {"config", "id", "version"}
