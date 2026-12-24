"""Two-state sea ice (``modules.sea_ice``, ``mode: two_state``) and the diagnostics of both
modes: the configuration and its refusals, the declarations per option, the run constants, the
``kelp info`` lines and the global attributes.

A pure-ice configuration without ``diagnostics`` declares, prints and writes exactly what it did
before the two-state mode; its own tests (``test_sea_ice_module.py``) run unchanged beside the
pins here.  The kernels are tested in ``test_sea_ice_two_state_kernels.py``.
"""
from __future__ import annotations

import hashlib
import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from kelp.api import BackwardPolicy, RunShape
from kelp.api.preflight import StreamFieldInfo
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason as R
from kelp.engine import registry
from kelp.engine.capabilities import RunFacts
from kelp.engine.preflight import preflight_lines, preflight_modules
from kelp.modules import sea_ice
from kelp.modules.sea_ice import SeaIce

FROZEN = (int(S.SURFACED), int(R.FROZEN_IN))
WATER = (int(S.ALIVE), int(R.NONE))
FAST = (int(S.BEACHED), int(R.LANDFAST))
MELTED = (int(S.RETIRED), int(R.ICE_ABSENT))

DEFAULTS = {
    "mode": "two_state", "stream": "ice", "conc_floor": 0.01, "A_in": 0.40, "A_out": 0.15,
    "n_in": 1, "N_out": 1, "N_res_water": 1, "N_res_ice": 1, "z_entrain": None,
    "H_entrain": None, "z_release": 0.0, "initial_state": "water", "backward": "refuse",
    "landfast": False, "u_fast": 0.01, "A_fast": 0.85, "n_fast": None, "release_steps": 1,
    "landfast_gate": "coastal_element", "depth_max": 25.0, "diagnostics": False,
    "thickness_source": None, "counts": False}


def _parse(**raw):
    return SeaIce.parse_config({"mode": "two_state", "stream": "ice", **raw})


def _raw(settings):
    """A ``modules.sea_ice`` section: two-state settings unless ``conc_var`` is given."""
    if "conc_var" in settings:
        return dict(settings)
    return {"mode": "two_state", "stream": "ice", **settings}


def _facts(settings, vertical="2d", mesh="fesom2", time_dir=1.0, **kw):
    raw = _raw(settings)
    source = raw.get("thickness_source")
    roles = ("u", "v", "conc") + (() if source is None else (source,))
    fields = dict(backend="numba", mesh=mesh, vertical=vertical, integrator="rk4",
                  diffusion="off", composition=None, time_dir=time_dir, uv_interp="barycentric",
                  clock_declared=True, var_uv_set=True, healpix_geometry="dual",
                  aux_streams=(("ice", mesh, roles),) if raw.get("mode") == "two_state" else ())
    fields.update(kw)
    return RunFacts(**fields)


def _resolve(settings, **kw):
    return registry.resolve_modules({"sea_ice": _raw(settings)}, _facts(settings, **kw))


def _preflight(settings, *, vertical="2d", mesh="fesom2", time_dir=1.0, dt=21600.0,
               z_levels=(0.0, 10.0, 25.0), depth=(100.0, 40.0), units="fraction"):
    from tests.test_module_hooks import _context
    resolved = _resolve(settings, vertical=vertical, mesh=mesh, time_dir=time_dir)
    info = StreamFieldInfo(stream="ice", role="conc", source_names=("a_ice",), units=None,
                           has_depth=False, ice_units=units)
    context, _calls = _context(mesh_type=mesh, vertical=vertical, dt=dt, time_dir=time_dir,
                               z_levels=np.asarray(z_levels, dtype=np.float64),
                               depth=np.asarray(depth, dtype=np.float64),
                               time_units="seconds since 2005-06-01 00:00:00",
                               calendar="standard", stream_fields={("ice", "conc"): info})
    return preflight_modules(resolved, context)


def _module(resolved):
    (m,) = resolved.modules
    return m


def _notes(resolved):
    return [line for line in preflight_lines(resolved) if line.startswith("  modules.sea_ice:")]


# ---------------------------------------------------------------------------
# the configuration
# ---------------------------------------------------------------------------

def test_defaults_and_canonical_config():
    """Every key with its default; the values as given (numbers as floats, counts as integers);
    the text of a run record is that of the whole configuration, so a changed threshold, mode or
    stream is a changed run.

    Red before the two-state mode: ``mode: two_state arrives in a later version``."""
    assert _parse().canonical_config() == DEFAULTS
    assert list(_parse().canonical_config()) == list(sea_ice.TWO_STATE_KEYS)
    given = dict(conc_floor=0.02, A_in=0.5, A_out=0.2, n_in=2, N_out=3, N_res_water=4,
                 N_res_ice=5, z_entrain=20, H_entrain=30, z_release=2, initial_state="ice",
                 backward="symmetric", landfast=True, u_fast=0.02, A_fast=0.9, n_fast=6,
                 release_steps=7, landfast_gate="depth", depth_max=15, diagnostics=True,
                 thickness_source="volume", counts=True)
    module = _parse(**given)
    assert module.canonical_config() == {**DEFAULTS, **given}
    assert (module.name, module.version, module.module_id) == ("sea_ice", "3", 34)
    assert _parse(A_out=0.9, A_in=0.95).A_fast == 0.85      # A_fast bounded only with landfast
    assert _parse(conc_floor=0.15).conc_floor == 0.15


@pytest.mark.parametrize("raw,message", [
    ({"mode": "x"}, "mode: 'x'; valid: pure, two_state"),
    ({"stream": None}, "stream is required in mode: two_state; valid: the name of a "
                       "data.aux_streams entry with the roles u, v and conc"),
    ({"stream": 3}, "stream: 3; valid: the name of a data.aux_streams entry with the roles u, v "
                    "and conc"),
    ({"A_in": 0.1}, "A_in 0.1 is below A_out 0.15; valid: conc_floor <= A_out <= A_in < 1"),
    ({"A_in": 1.0}, "A_in: 1.0; valid: conc_floor <= A_out <= A_in < 1"),
    ({"conc_floor": 0.2}, "conc_floor 0.2 is above A_out 0.15; valid: 0 < conc_floor <= A_out"),
    ({"conc_floor": 0.0}, "conc_floor: 0.0; valid: 0 < conc_floor <= A_out"),
    ({"n_in": 0}, "n_in: 0; valid: an integer >= 1"),
    ({"N_out": 1.5}, "N_out: 1.5; valid: an integer >= 1"),
    ({"N_res_water": True}, "N_res_water: True; valid: an integer >= 1"),
    ({"N_res_ice": -1}, "N_res_ice: -1; valid: an integer >= 1"),
    ({"landfast": True, "n_fast": 0}, "n_fast: 0; valid: an integer >= 1"),
    ({"landfast": True, "release_steps": 0}, "release_steps: 0; valid: an integer >= 1"),
    ({"z_release": 15.0, "z_entrain": 10.0},
     "z_release 15.0 is deeper than z_entrain 10.0; valid: 0 <= z_release <= z_entrain (metres, "
     "positive down)"),
    ({"z_release": -1.0}, "z_release: -1.0; valid: 0 <= z_release <= z_entrain (metres, positive "
                          "down)"),
    ({"z_entrain": -1.0}, "z_entrain: -1.0; valid: a finite number >= 0 (metres, positive down), "
                          "or null (the top layer)"),
    ({"z_entrain": math.inf}, "z_entrain: inf; valid: a finite number (metres), or null"),
    ({"H_entrain": 0.0}, "H_entrain: 0.0; valid: a finite number > 0 (metres), or null (no "
                         "gate)"),
    ({"backward": "freeze_state"}, "backward: 'freeze_state'; valid: refuse, symmetric (a frozen "
                                   "state is an ocean-only or pure-ice run)"),
    ({"initial_state": "x"}, "initial_state: 'x'; valid: water, ice"),
    ({"thickness_source": "h"}, "thickness_source: 'h'; valid: thickness, volume"),
    ({"thickness_source": "volume"}, "thickness_source has no effect without diagnostics: true"),
    ({"counts": 1}, "counts: 1; valid: true or false"),
    ({"landfast": True, "A_fast": 0.1}, "A_fast: 0.1 with A_out 0.15; valid: A_out <= A_fast < 1"),
    ({"u_fast": 0.02}, "u_fast: has no effect without landfast: true; valid: landfast: true, or "
                       "leave the key out"),
    ({"bogus": 1}, "unknown key bogus; valid: " + ", ".join(DEFAULTS)),
    *[({key: value}, f"{key} belongs to mode: pure; in mode: two_state the stream's roles name "
                     "the variables")
      for key, value in (("conc_var", "a_ice"), ("conc_min", 0.15), ("min_ice_free_steps", 1),
                         ("year_class", True), ("thickness_var", "h"), ("volume_var", "m"))],
    ({"mode": "pure", "stream": None, "conc_var": "a_ice", "diagnostics": True,
      "thickness_var": "h", "volume_var": "m"},
     "stream belongs to mode: two_state; valid: mode: two_state, or leave the key out"),
], ids=lambda x: next((k for k in x if k != "mode"), "mode") if isinstance(x, dict) else "")
def test_refused_settings(raw, message):
    """Each refused setting with its message, through the registry with the section's prefix.

    Mutants: ``A_in >= A_out`` not checked, a key of the other mode taken as unknown, a boolean
    taken as a count -> red."""
    section = {"mode": "two_state", "stream": "ice", **raw}
    with pytest.raises(ValueError) as exc:
        SeaIce.parse_config(section)
    assert str(exc.value) == message
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"sea_ice": section}, _facts({}))
    assert str(exc.value) == f"modules.sea_ice: {message}"


def test_refused_pure_settings():
    """The keys of ``diagnostics`` in pure mode: a thickness without it, both sources, a name that
    is none; a key of the other mode; ``diagnostics: false`` is the configuration without it."""
    for raw, message in (
            ({"thickness_var": "h"}, "thickness_var has no effect without diagnostics: true"),
            ({"volume_var": "m", "diagnostics": False},
             "volume_var has no effect without diagnostics: true"),
            ({"thickness_var": "h", "volume_var": "m", "diagnostics": True},
             "thickness_var and volume_var are both given; valid: at most one (a thickness in m, "
             "or a volume per area in m)"),
            ({"thickness_var": 3, "diagnostics": True},
             "thickness_var: 3; valid: the name of a variable of the primary dataset, or null"),
            ({"diagnostics": 1}, "diagnostics: 1; valid: true or false"),
            ({"A_in": 0.4}, "A_in belongs to mode: two_state; valid: mode: two_state, or leave "
                            "the key out"),
            ({"counts": True}, "counts belongs to mode: two_state; valid: mode: two_state, or "
                               "leave the key out")):
        with pytest.raises(ValueError) as exc:
            SeaIce.parse_config({"conc_var": "a_ice", **raw})
        assert str(exc.value) == message
    plain = SeaIce.parse_config({"conc_var": "a_ice"})
    off = SeaIce.parse_config({"conc_var": "a_ice", "diagnostics": False, "volume_var": None})
    assert off.canonical_config() == plain.canonical_config()
    assert set(plain.canonical_config()) == set(sea_ice.KEYS)
    on = SeaIce.parse_config({"conc_var": "a_ice", "diagnostics": True, "volume_var": "m"})
    assert on.canonical_config() == {**plain.canonical_config(), "diagnostics": True,
                                     "thickness_var": None, "volume_var": "m"}


def test_equal_thresholds_warn():
    """``A_in = A_out`` is accepted with one warning; a hysteresis band without one."""
    with pytest.warns(UserWarning) as record:
        _parse(A_in=0.15)
    assert [str(w.message) for w in record] == [
        "modules.sea_ice: A_in equals A_out (0.15): entry and release share one threshold, so "
        "particles near it may switch at every step; set A_in above A_out for a hysteresis band"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _parse(A_in=0.16)


# ---------------------------------------------------------------------------
# the shape of the run
# ---------------------------------------------------------------------------

_LEVEL = ("mode: two_state follows ice at the sea surface, and this 2-D run tracks another "
          "level; valid: mode.sigma_layer null or 0 and no depth mean")


@pytest.mark.parametrize("settings,facts,message", [
    ({"z_entrain": 5.0}, {}, "z_entrain is a depth and this run is 2-D; valid: leave it out "
                             "(every particle is in the entrainment window)"),
    ({"z_release": 5.0}, {}, "z_release is a depth and this run is 2-D; valid: leave it out"),
    ({"z_release": 0.0}, {}, "z_release is a depth and this run is 2-D; valid: leave it out"),
    ({}, {"sigma_layer": 2}, _LEVEL), ({}, {"sigma_mean": True}, _LEVEL),
], ids=["z_entrain", "z_release", "z_release_0", "sigma_layer", "sigma_mean"])
def test_refused_in_2d(settings, facts, message):
    """A 2-D run refuses the depth keys (a given 0 too) and a tracked level that is not the
    surface, at the resolution; layer 0 and a 3-D run accept them.

    Mutant: ``for_run`` without its checks -> red (accepted)."""
    with pytest.raises(ValueError) as exc:
        _resolve(settings, **facts)
    assert str(exc.value) == f"modules.sea_ice: {message}"
    _resolve({}, sigma_layer=0)
    _resolve(settings, vertical="z_level")


def test_for_run():
    """``for_run`` gives a module of the run's dimension with the same configuration and leaves
    the parsed one alone; the kernels need it; pure mode is its own result."""
    module = _parse(z_release=5.0)
    with pytest.raises(RuntimeError, match="call for_run first"):
        module.kernels()
    shaped = module.for_run(RunShape("z_level"))
    assert type(shaped) is SeaIce and shaped is not module
    assert shaped.canonical_config() == module.canonical_config()
    with pytest.raises(RuntimeError):
        module.kernels()
    pure = SeaIce.parse_config({"conc_var": "a_ice"})
    assert pure.for_run(RunShape("2d")) is pure


# ---------------------------------------------------------------------------
# the declaration
# ---------------------------------------------------------------------------

_BASE = {  # name: (dtype, initial, scope, to_write, restart)
    "ice_res_steps": ("int32", 0, "record", False, True),
    "ice_entry_streak": ("int32", 0, "record", False, True),
    "ice_free_streak": ("int32", 0, "record", False, True),
    "landfast_streak": ("int32", 0, "record", False, True),
    "release_streak": ("int32", 0, "record", False, True),
    "landfast_entries": ("int32", 0, "record", False, True),
    "landfast_first_n": ("int32", -1, "record", False, True),
    "landfast_first_lon": ("float64", None, "record", False, True),
    "landfast_first_lat": ("float64", None, "record", False, True),
    "ice_entry_n": ("int32", -1, "trajectory", True, True),
    "ice_entry_lon": ("float64", None, "trajectory", True, True),
    "ice_entry_lat": ("float64", None, "trajectory", True, True),
    "ice_exit_n": ("int32", -1, "trajectory", True, True),
    "ice_exit_lon": ("float64", None, "trajectory", True, True),
    "ice_exit_lat": ("float64", None, "trajectory", True, True),
    "ice_forced": ("uint8", 0, "record", False, False)}
_COUNTS = ("ice_entries", "ice_releases", "ice_forced_releases", "ice_deferred_entries",
           "ice_deferred_releases", "landfast_exits", "water_to_other", "ice_to_other",
           "other_to_water")
_SUMMARY = ("trajectory", True, True)


def _table(specs):
    return {p.name: (p.dtype, None if math.isnan(p.initial) else p.initial, p.scope, p.to_write,
                     p.restart) for p in specs}


def _bytes(specs, kept=False):
    return sum(np.dtype(p.dtype).itemsize for p in specs if p.restart or not kept)


def test_properties_two_state():
    """The properties per option with their type, initial value, scope and restart flag, and the
    bytes per particle in memory and in a checkpoint: 85 / 84; with ``counts`` 122 / 120; with
    ``diagnostics`` 16 more, with a thickness 24.  The ``LANDFAST`` summaries are written with
    ``landfast`` only; ``ice_forced`` and ``ice_deferred`` are not checkpointed.

    Mutants: one of the two flags checkpointed -> red; the counts declared without ``counts`` -> red."""
    counts = {"ice_deferred": ("uint8", 0, "record", False, False),
              **{name: ("int32", 0) + _SUMMARY for name in _COUNTS}}
    samples = {"ice_time_in": ("float64", 0.0) + _SUMMARY,
               "ice_conc_min": ("float64", -1.0) + _SUMMARY}
    thick = {"ice_thick_max": ("float64", -1.0) + _SUMMARY}
    written = {k: v[:2] + _SUMMARY if k in ("landfast_entries", "landfast_first_n",
                                            "landfast_first_lon", "landfast_first_lat") else v
               for k, v in _BASE.items()}
    for settings, want, total in (
            ({}, _BASE, 85), ({"counts": True}, {**_BASE, **counts}, 122),
            ({"landfast": True}, written, 85),
            ({"diagnostics": True}, {**_BASE, **samples}, 101),
            ({"diagnostics": True, "thickness_source": "thickness"},
             {**_BASE, **samples, **thick}, 109),
            ({"diagnostics": True, "thickness_source": "volume", "counts": True},
             {**_BASE, **counts, **samples, **thick}, 146)):
        specs = _parse(**settings).properties()
        assert _table(specs) == want, settings
        assert (_bytes(specs), _bytes(specs, kept=True)) == (
            total, total - 1 - ("counts" in settings)), settings
    by_name = {p.name: p for p in _parse(diagnostics=True, thickness_source="volume").properties()}
    assert by_name["ice_entry_n"].comment == sea_ice._END_COMMENT == by_name["ice_exit_n"].comment
    assert by_name["ice_conc_min"].comment == "-1: no sample in ice"
    assert by_name["ice_thick_max"].comment == "-1: no sample in ice"
    assert [by_name[n].units for n in ("ice_time_in", "ice_conc_min", "ice_thick_max",
                                       "ice_entry_lon", "ice_exit_lat")] == [
        "s", "1", "m", "degrees_east", "degrees_north"]


def test_properties_pure():
    """Pure mode: ``diagnostics`` appends its summaries to the properties of the mode (24 bytes,
    48 with a thickness) and changes none; without it there are none."""
    plain = SeaIce.parse_config({"conc_var": "a_ice"}).properties()
    names = ["ice_free_streak", "ice_end_n", "ice_end_conc", "ice_end_kind", "landfast_streak",
             "release_streak", "landfast_entries", "landfast_first_n", "landfast_first_lon",
             "landfast_first_lat", "year_class"]
    assert [p.name for p in plain] == names
    for extra, added, size in (
            ({}, {"ice_time_in": 0.0, "ice_conc_min": -1.0, "ice_conc_release": None}, 24),
            ({"thickness_var": "h"},
             {"ice_time_in": 0.0, "ice_conc_min": -1.0, "ice_conc_release": None,
              "ice_thick_max": -1.0, "ice_thick_release": None, "ice_thick_end": None}, 48)):
        specs = SeaIce.parse_config({"conc_var": "a_ice", "diagnostics": True,
                                     **extra}).properties()
        assert repr(specs[:len(plain)]) == repr(plain)
        assert _table(specs[len(plain):]) == {k: ("float64", v) + _SUMMARY
                                              for k, v in added.items()}
        assert _bytes(specs[len(plain):]) == size


def test_fields_resources_proposals():
    """The stream requirements (the masked velocity with its floor and the one-day record interval of its warning;
    the thickness role with its kind), the resources, the pairs and the capability name per
    option.

    Mutants: the volume passed as a thickness -> red; ``status.initial`` written with
    ``initial_state: water`` -> red."""
    module = _parse(conc_floor=0.02)
    (req,) = module.required_fields()
    assert (req.stream, req.var, req.role, req.evaluator, dict(req.params), req.warn_interval_s) \
        == ("ice", "conc", "active_stage", "masked_uv", {"floor": 0.02}, 86400.0)
    for source, volume in (("thickness", 0.0), ("volume", 1.0)):
        _velocity, req = _parse(diagnostics=True, thickness_source=source).required_fields()
        assert (req.stream, req.var, req.role, req.evaluator, dict(req.params)) \
            == ("ice", source, "passive_step", "conc_at", {"volume": volume})
        key = "thickness_var" if source == "thickness" else "volume_var"
        pure = SeaIce.parse_config({"conc_var": "a_ice", "diagnostics": True, key: "x_ice"})
        velocity, req = pure.required_fields()
        assert (velocity.stream, velocity.var, velocity.warn_interval_s) == ("primary", "a_ice",
                                                                            None)
        assert (req.stream, req.var, req.role, req.evaluator, dict(req.params)) \
            == ("primary", "x_ice", "passive_step", "conc_at", {"volume": volume})
    assert len(_parse(diagnostics=True).required_fields()) == 1
    writes = {"velocity.lock", "diffusion.kh_scale", "status.proposal"}
    assert set(module.resources().writes) == writes and module.initial_pairs() == ()
    iced = _parse(initial_state="ice", landfast=True)
    assert set(iced.resources().writes) == writes | {"status.initial"}
    assert iced.initial_pairs() == (FROZEN,)
    assert module.proposals() == (FROZEN, WATER) == module.backward_proposals()
    assert iced.proposals() == (FROZEN, WATER, FAST) == iced.backward_proposals()
    assert module.backward_policy() is BackwardPolicy.ALLOW and module.rng_streams() == {}
    assert module.capability_name() == "sea_ice/two_state"
    pure = SeaIce.parse_config({"conc_var": "a_ice", "diagnostics": True})
    assert pure.capability_name() == "sea_ice/pure"
    assert pure.proposals() == (MELTED,) and pure.initial_pairs() == ()
    assert set(pure.resources().writes) == {"status.proposal"}


_POST = "sea_ice_two_state_post_"
_BOOK = "sea_ice_two_state_book"


def _options():
    for vertical in ("2d", "z_level"):
        for counts in (False, True):
            for tail, diagnostics in (("", {}), ("_diag", {"diagnostics": True}),
                                      ("_diag_thick", {"diagnostics": True,
                                                       "thickness_source": "thickness"})):
                for initial in ("water", "ice"):
                    count = "_counts" if counts else ""
                    dim = "2d" if vertical == "2d" else "3d"
                    names = {"velocity_lock": "sea_ice_lock", "post_step": _POST + dim + count,
                             "post_resolve": _BOOK + count + tail}
                    if initial == "ice":
                        names["init_particles"] = "sea_ice_init_state"
                    yield (vertical, {"counts": counts, "initial_state": initial, **diagnostics},
                           names)
    for extra, name in (({}, "sea_ice_pure_book"),
                        ({"diagnostics": True}, "sea_ice_pure_book_diag"),
                        ({"diagnostics": True, "volume_var": "m"},
                         "sea_ice_pure_book_diag_thick")):
        yield "2d", {"conc_var": "a_ice", **extra}, {
            "post_step": "sea_ice_post", "post_resolve": name}


def test_kernel_variant_per_option():
    """For every option the module resolves, each hook has the one function whose outputs are
    exactly properties the option declares, and together the kernels write every declared property;
    the lock is of the kind ``state``; the mapping of inputs and outputs has the length of the
    function's.  The dimension: a 3-D kernel reads ``z``, ``z_top``, ``z_bot`` and gives a depth, a
    2-D one neither.

    Mutant: one ``post_resolve`` kernel with every output for every option -> red (refused with
    ``counts: false``: an output that is no property of the module)."""
    seen = set()
    for vertical, settings, names in _options():
        module = _module(_resolve(settings, vertical=vertical))
        kernels = {k.hook: k for k in module.kernels}
        assert {h: k.function.__name__ for h, k in kernels.items()} == names, settings
        declared = {p.name for p in module.properties}
        written = set()
        for hook, kernel in kernels.items():
            code = kernel.function.__code__
            assert code.co_argcount == len(kernel.inputs), names[hook]
            n_out = len(kernel.function(*([1.0] * code.co_argcount)))
            assert n_out == len(kernel.outputs), names[hook]
            if hook in ("post_step", "post_resolve"):
                written |= {o for o in kernel.outputs
                            if o not in ("status", "reason", "z") and not o.startswith("mask.")}
        assert written == declared, settings
        if "velocity_lock" in kernels:
            assert kernels["velocity_lock"].vel_lock_kind == "state"
            depth = {"z", "z_top", "z_bot", "const.z_entrain", "const.z_release"}
            post = kernels["post_step"]
            assert depth & set(post.inputs) == (depth if vertical != "2d" else set())
            assert ("z" in post.outputs) == (vertical != "2d")
        seen |= {k.function for k in module.kernels}
    assert seen == set(sea_ice.KERNEL_FUNCTIONS)
    assert len(sea_ice.KERNEL_FUNCTIONS) == 16


@pytest.mark.parametrize("mesh", ["fesom2", "healpix"])
def test_resolved(mesh):
    """A two-state section resolves on FESOM2 and HEALPix in 2-D and 3-D: the ice source, the lock
    writer, the initial pair and the declared statuses; not on another mesh, nor with the combined
    composition."""
    for vertical in ("2d", "z_level"):
        r = _resolve({"initial_state": "ice", "diagnostics": True, "thickness_source": "volume"},
                     mesh=mesh, vertical=vertical)
        src = r.ice_source
        assert (src.module, src.kind, src.stream, src.conc, src.floor, src.thick,
                src.thick_is_volume) == ("sea_ice", "stream", "ice", "conc", 0.01, "volume", True)
        assert r.primary_mask is None and r.lock_writer == "sea_ice" and r.initial == (FROZEN,)
        assert set(FROZEN[1:]) <= set(r.declared.reasons)
        assert r.restart_free == (("sea_ice", "ice_forced"),)
    with pytest.raises(ValueError, match="combined"):
        _resolve({}, mesh=mesh, diffusion="em", composition="combined")
    with pytest.raises(ValueError, match="sea_ice"):
        _resolve({}, mesh="fesom14", aux_streams=(("ice", "fesom2", ("u", "v", "conc")),))


# ---------------------------------------------------------------------------
# before the run
# ---------------------------------------------------------------------------

_NO_DEPTH = ("H_entrain needs the bed depth and every mesh depth is <= 0 (the mesh has no "
             "bathymetry); valid: a mesh with depths, or leave H_entrain out")
_NO_DEPTH_GATE = ("landfast_gate: depth needs the bed depth of the mesh, and every mesh depth is "
                  "<= 0 (no bathymetry); valid: landfast_gate: coastal_element or none, or a mesh "
                  "with bathymetry")


@pytest.mark.parametrize("settings,run,message", [
    ({}, {"vertical": "z_level", "z_levels": (2.0, 10.0, 25.0)},
     "a frozen-in particle sits at z = 0, and this mesh's top interface is at 2 m; valid: a level "
     "table starting at 0"),
    ({"z_release": 12.0}, {"vertical": "z_level"},
     "z_release 12.0 is deeper than z_entrain 10.0 (z_entrain from the top layer); valid: 0 <= "
     "z_release <= z_entrain (metres, positive down)"),
    ({"H_entrain": 30.0}, {"mesh": "healpix", "depth": (0.0, 0.0)}, _NO_DEPTH),
    ({"landfast": True, "landfast_gate": "depth"}, {"mesh": "healpix", "depth": (0.0, 0.0)},
     _NO_DEPTH_GATE),
    ({}, {"time_dir": -1.0},
     "two-state switching is not time-reversible; valid: backward: symmetric (the same thresholds "
     "applied in backward time), or a forward run"),
], ids=["top", "z_release", "H_entrain", "depth_gate", "backward"])
def test_preflight_refusals(settings, run, message):
    """What needs the mesh or the direction is refused before any output.

    Mutants: each check dropped -> red (accepted)."""
    with pytest.raises(ValueError) as exc:
        _preflight(settings, **run)
    assert str(exc.value) == f"modules.sea_ice: {message}"


def test_preflight_accepts():
    """The accepted neighbours of the refusals: a bathymetry with some dry nodes, ``backward:
    symmetric``, a release at the bottom of the top layer, a level table off the surface in 2-D."""
    _preflight({"H_entrain": 30.0, "landfast": True, "landfast_gate": "depth"}, mesh="healpix",
               depth=(0.0, 15.0))
    _preflight({"backward": "symmetric"}, time_dir=-1.0)
    _preflight({"z_release": 10.0}, vertical="z_level")
    _preflight({}, z_levels=(2.0, 10.0))


def test_constants():
    """The run constants of the kernels: the thresholds and counts, the gates, ``n_fast`` resolved
    from the step (7 days), the initial state, and in 3-D the depths."""
    pf = _module(_preflight({}, vertical="z_level")).preflight
    assert dict(pf.constants) == {
        "a_in": 0.40, "a_out": 0.15, "n_in": 1.0, "n_out": 1.0, "n_res_water": 1.0,
        "n_res_ice": 1.0, "h_gate": 0.0, "h_entrain": 0.0, "init_ice": 0.0, "landfast": 0.0,
        "u_fast": 0.01, "a_fast": 0.85, "n_fast": 28.0, "n_release": 1.0, "gate": 1.0,
        "depth_max": 25.0, "z_entrain": 10.0, "z_release": 0.0}
    got = dict(_module(_preflight(
        {"A_in": 0.5, "A_out": 0.2, "n_in": 2, "N_out": 3, "N_res_water": 4, "N_res_ice": 5,
         "H_entrain": 30.0, "initial_state": "ice", "landfast": True, "n_fast": 6,
         "release_steps": 7, "landfast_gate": "none"})).preflight.constants)
    assert got == {
        "a_in": 0.5, "a_out": 0.2, "n_in": 2.0, "n_out": 3.0, "n_res_water": 4.0,
        "n_res_ice": 5.0, "h_gate": 1.0, "h_entrain": 30.0, "init_ice": 1.0, "landfast": 1.0,
        "u_fast": 0.01, "a_fast": 0.85, "n_fast": 6.0, "n_release": 7.0, "gate": 0.0,
        "depth_max": 25.0}


@pytest.mark.parametrize("levels,resolved,text", [
    ((0.0, 5.0, 15.0), 5.0, "5.0"), ((0.0, 10.0, 25.0), 10.0, "10.0"),
    ((0.0, float(np.float32(1.1)), 3.0), float(np.float32(1.1)), "1.1")])
def test_z_entrain_default_from_table(levels, resolved, text):
    """``z_entrain: null`` is the bottom of the mesh's top layer, whatever its thickness, in the
    constant, the attribute and the ``kelp info`` line; a given depth is not named the top layer.

    Mutant: a fixed 10 m -> red (5 m layers)."""
    run = _preflight({}, vertical="z_level", z_levels=levels)
    pf = _module(run).preflight
    assert pf.constants["z_entrain"] == resolved
    assert run.plan.attributes["sea_ice_z_entrain"] == resolved
    assert f"entrainment window: z <= {text} m (top layer); no bed-depth gate; release at " \
        "z = 0.0 m" in _notes(run)[2]
    given = _preflight({"z_entrain": 7.5}, vertical="z_level", z_levels=levels)
    assert "entrainment window: z <= 7.5 m; no bed-depth gate" in _notes(given)[2]


def test_info_lines():
    """The six ``kelp info`` lines of a 3-D run with the defaults, exactly; the entrainment line in
    2-D; the texts of the options.

    Mutant: continuation lines with their own indent -> red."""
    head = "  modules.sea_ice:   "
    assert _notes(_preflight({}, vertical="z_level")) == [head + text for text in (
        "two-state ice: water <-> frozen in at A_in 0.40 / A_out 0.15 (residence 1 / 1 steps, "
        "streaks 1 / 1)",
        "ice velocity: stream 'ice' (u, v masked where conc < 0.01), concentration 'conc' as a "
        "fraction",
        "entrainment window: z <= 10.0 m (top layer); no bed-depth gate; release at z = 0.0 m",
        "lock: frozen-in particles move with the ice; no horizontal diffusion in ice",
        "initial state: water; backward: refused (forward run)",
        "per particle: 85 bytes (checkpoint 84)")]
    flat = _notes(_preflight({"counts": True}))
    assert flat[2] == head + "entrainment window: every particle (2-D run); no bed-depth gate"
    assert flat[5] == head + "per particle: 122 bytes (checkpoint 120)"
    other = _notes(_preflight(
        {"A_in": 0.405, "n_in": 2, "N_out": 3, "N_res_water": 4, "N_res_ice": 5,
         "H_entrain": 30.0, "initial_state": "ice", "backward": "symmetric"}, time_dir=-1.0,
        units="percent"))
    assert other[0].endswith("at A_in 0.405 / A_out 0.15 (residence 4 / 5 steps, streaks 2 / 3)")
    assert other[1].endswith("concentration 'conc' in percent")
    assert other[2].endswith("every particle (2-D run); bed depth <= 30.0 m")
    assert other[4].endswith("initial state: ice; backward: symmetric (backward run)")
    assert _notes(_preflight({"backward": "symmetric"}))[4].endswith("symmetric (forward run)")


def test_attributes():
    """The global attributes: the settings, the switches as 0 or 1, the resolved depth (3-D only),
    ``H_entrain``, the thickness source and the ``LANDFAST`` keys only when set, and what an entry
    and an exit mean in each direction of time; the units decision is the core's.

    Mutant: the forward meanings in a backward run -> red."""
    base = {"sea_ice_mode": "two_state", "sea_ice_stream": "ice", "sea_ice_conc_floor": 0.01,
            "sea_ice_A_in": 0.4, "sea_ice_A_out": 0.15, "sea_ice_n_in": 1, "sea_ice_N_out": 1,
            "sea_ice_N_res_water": 1, "sea_ice_N_res_ice": 1, "sea_ice_initial_state": "water",
            "sea_ice_backward": "refuse", "sea_ice_landfast": 0, "sea_ice_diagnostics": 0,
            "sea_ice_counts": 0, "sea_ice_entry_meaning": "freeze-in",
            "sea_ice_exit_meaning": "release"}

    def got(*args, **kw):
        return {k: v for k, v in _preflight(*args, **kw).plan.attributes.items()
                if k.startswith("sea_ice_")}
    assert got({}) == base
    assert got({"z_release": 2.0}, vertical="z_level") == {
        **base, "sea_ice_z_entrain": 10.0, "sea_ice_z_release": 2.0}
    full = got({"H_entrain": 30.0, "landfast": True, "landfast_gate": "depth", "counts": True,
                "diagnostics": True, "thickness_source": "volume", "backward": "symmetric",
                "initial_state": "ice"}, time_dir=-1.0)
    assert full == {
        **base, "sea_ice_H_entrain": 30.0, "sea_ice_initial_state": "ice",
        "sea_ice_backward": "symmetric", "sea_ice_landfast": 1, "sea_ice_u_fast": 0.01,
        "sea_ice_A_fast": 0.85, "sea_ice_n_fast": 28, "sea_ice_release_steps": 1,
        "sea_ice_landfast_gate": "depth", "sea_ice_depth_max": 25.0, "sea_ice_diagnostics": 1,
        "sea_ice_thickness_source": "volume", "sea_ice_counts": 1,
        "sea_ice_entry_meaning": "possible melt-out site", "sea_ice_exit_meaning": "formation"}
    assert got({"backward": "symmetric"})["sea_ice_entry_meaning"] == "freeze-in"
    pure = got({"conc_var": "a_ice"})
    assert not [k for k in pure if "diagnostics" in k or "thickness" in k or "volume" in k]
    assert got({"conc_var": "a_ice", "diagnostics": True}) == {**pure, "sea_ice_diagnostics": 1}
    assert got({"conc_var": "a_ice", "diagnostics": True, "thickness_var": "h"}) == {
        **pure, "sea_ice_diagnostics": 1, "sea_ice_thickness_var": "h"}
    assert got({"conc_var": "a_ice", "diagnostics": True, "volume_var": "m"}) == {
        **pure, "sea_ice_diagnostics": 1, "sea_ice_volume_var": "m"}


def test_leg_summary():
    """The run log's line: the sums of the counts over every particle, only with ``counts``."""
    arrays = {name: np.array([k, 2 * k], dtype=np.int32) for k, name in enumerate(_COUNTS)}
    assert _parse(counts=True).leg_summary(arrays) == (
        "sea_ice: entries 0, releases 3, forced 6, deferred in 9, deferred out 12")
    big = {name: np.full(3, 2 ** 31 - 1, dtype=np.int32) for name in _COUNTS}
    assert f"entries {3 * (2 ** 31 - 1)}," in _parse(counts=True).leg_summary(big)
    assert _parse().leg_summary({}) is None
    assert SeaIce.parse_config({"conc_var": "a_ice"}).leg_summary({}) is None


# ---------------------------------------------------------------------------
# pure mode beside it
# ---------------------------------------------------------------------------

def _block(settings):
    from kelp.engine.primary_ice import info_block
    decision = SimpleNamespace(
        module="sea_ice", floor=0.01, conc_var="a_ice", units_attribute=None, scale=1.0,
        units_text="fraction (max 0.9)", frame_text="geographic", discrete=False,
        clock_text="mean", cadence_s=86400.0, n_records=3, wet_mask_text=None,
        on_sides=False)
    config = SimpleNamespace(mode=SimpleNamespace(var_u="uice", var_v="vice"),
                             numerics=SimpleNamespace(dt=3600.0))
    return info_block(decision, config, SeaIce.parse_config({"conc_var": "a_ice", **settings}))


def test_pure_info_row():
    """The pure-ice block of ``kelp info`` ends with a ``diagnostics`` row, with ``diagnostics:
    true`` only; every other row is as without it.

    Red before: ``unknown key diagnostics``."""
    plain = _block({})
    assert plain[-1] == "  year class:    off"
    text = "  diagnostics:   time in ice, smallest concentration"
    assert _block({"diagnostics": True}) == plain + [text]
    assert _block({"diagnostics": True, "thickness_var": "h_ice"}) == plain + [
        text + ", thickness 'h_ice'"]
    assert _block({"diagnostics": True, "volume_var": "m_ice"}) == plain + [
        text + ", volume 'm_ice'"]


def test_pure_driver_unchanged():
    """Pure mode: the ``post_step`` driver has one text (its SHA-256) for every option, beside one
    ``post_resolve`` driver and no driver of another hook; the text of that one changes with
    ``diagnostics`` only."""
    want = "f4229e753fcf963687fee2ab8fd3e86410dc23291eccf8b46feab532d9a7facc"
    booked = []
    for extra in ({}, {"landfast": True, "year_class": True}, {"diagnostics": True}):
        plan = _preflight({"conc_var": "a_ice", **extra}).plan
        assert hashlib.sha256(plan.post[0].encode()).hexdigest() == want
        assert plan.init is None and plan.lock is None
        booked.append(plan.resolve[0])
        assert not [line for line in plan.lines if "modules.sea_ice" in line]
    assert booked[0] == booked[1] != booked[2]
