"""The buoyancy module (``kelp.modules.buoyancy``): its configuration and refusals, its
declaration, its kernels against their formulas, its preflight (the speed warning, the
layer-crossing guards with the count of the fast particles, the refusals), its attributes
and ``kelp info`` lines, its capability rows, and re-entrainment (``reentrain``: its
configuration, declaration, ``post_step`` kernel and refusals).

Parse-time refusals are tested through ``load_config`` on a YAML config, preflight refusals
through ``preflight_modules``, ``run_tracking`` (no output) and ``kelp info`` (``error:
modules:``, exit 1).  The guard numbers are those of a layer-crossing bound ``c_w·Δz /
|w|`` with ``c_w = 0.5`` and ``Δz = 5 m``: 250 s at 0.01 m/s, 10 s at 0.25 m/s, 1080 s at
200 m/day.  The draws of the lognormal source (median 100 m/day, ``sigma_ln = 0.5``, module
id 32) are the published values of the counter-based draws.

Each test names in its docstring the mutant of the source that turns it red.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

from kelp.api import ops as kelp_ops
from kelp.api.preflight import START_DEPTH_TEXT
from kelp.api import (BackwardPolicy, FailureReason, KernelSpec, OuterGuard, ParticleStatus,
                      PropertySpec, SubstepGuard)
from kelp.core.config import load_config
from kelp.engine import capabilities, registry
from kelp.engine import preflight as pre
from kelp.engine.capabilities import RunFacts
from kelp.modules import buoyancy as bu
from tests import _column_mesh as cm

#: 5 m layers down to 50 m
Z5 = np.arange(0.0, 50.0 + 1e-9, 5.0)
DAY = 86400.0
CLAMP = {"surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}
SOURCES = {
    "constant": {"source": "constant", "value": 1.0e-3},
    "seed_column": {"source": "seed_column", "column": 7},
    "uniform": {"source": "uniform", "low": -1.0e-3, "high": 2.0e-3},
    "normal": {"source": "normal", "mean": 5.0e-4, "sd": 1.0e-3},
    "lognormal": {"source": "lognormal", "median": 100.0 / DAY, "sigma_ln": 0.5},
}
KICK = {"enabled": True, "az_enabled": True, "az_const": 1.0e-3}


@pytest.fixture(autouse=True)
def generated(tmp_path_factory, monkeypatch):
    """Drivers built in-process go into a folder of the test's own."""
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))


def _section(source="constant", **settings):
    out = {"w_sink": dict(SOURCES[source]), **CLAMP}
    out.update(settings)
    return out


def _yaml(tmp_path, modules, *, three_d=True, mesh_type="fesom2", time_dir=1.0,
          integrator="euler", diffusion=None, inicloud=None, name="config.yaml"):
    doc = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d, "time_dir": time_dir},
           "mesh": {"type": mesh_type}, "numerics": {"integrator": integrator},
           "data": {}, "time": {}}
    if diffusion is not None:
        doc["numerics"]["diffusion"] = diffusion
    if inicloud is not None:
        doc["data"]["inicloud"] = str(inicloud)
    if modules is not None:
        doc["modules"] = modules
    path = Path(tmp_path) / name
    path.write_text(yaml.safe_dump(doc))
    return path


def _load(tmp_path, modules, **kw):
    return load_config(str(_yaml(tmp_path, modules, **kw)))


def _seed_file(path, n, *, columns=None):
    rows = cm.seed_rows(np.linspace(1.0, 40.0, n), columns=columns)
    Path(path).write_text("".join(" ".join(repr(float(x)) for x in r) + "\n" for r in rows))
    return Path(path)


def _preflight(tmp_path, section, *, n=0, dt=600.0, diffusion=None, z_levels=Z5, mesh=None,
               particle_offset=0, release_step=None, columns=None, mesh_type="fesom2"):
    """``(preflighted modules, UserWarning texts)`` of a 3-D config with ``buoyancy: section``
    and ``n`` seeds (a seed file only when ``n > 0``)."""
    seeds = _seed_file(Path(tmp_path) / "seeds.dat", n, columns=columns) if n else None
    cfg = _load(tmp_path, {"buoyancy": section}, diffusion=diffusion, inicloud=seeds,
                mesh_type=mesh_type)
    resolved = registry.resolve_config(cfg)
    ctx = pre.build_context(
        cfg, cm.column_mesh(z_levels) if mesh is None else mesh, dt=dt, time_dir=1.0,
        integrator="euler", time_units="seconds since 2000-01-01", calendar="standard",
        t_first=0.0, t_last=10 * dt, n_particles=n, particle_offset=particle_offset,
        release_step=release_step, seed_path=seeds, first_record=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = pre.preflight_modules(resolved, ctx, diffusion=cfg.numerics.diffusion)
    return got, [str(w.message) for w in caught if w.category is UserWarning]


def _reference_w(source, params, n, *, seed, offset=0, release=None):
    """``w_sink`` of particles ``0..n-1`` from the kernel's Python reference."""
    fn = {"uniform": bu.init_w_uniform, "normal": bu.init_w_normal,
          "lognormal": bu.init_w_lognormal}[source]
    a, b = (params[p] for p in bu.SOURCES[source])
    rel = np.zeros(n, np.int64) if release is None else np.asarray(release)
    return np.array([fn(a, b, seed, 0, offset + i, max(int(rel[i]), 0), 32) for i in range(n)])


def _info(cfg, capsys):
    from kelp.cli import main as cli
    capsys.readouterr()
    rc = cli.main(["info", str(cfg)])
    out = capsys.readouterr()
    return rc, out.out, out.err


# ---------------------------------------------------------------------------
# 1. the configuration
# ---------------------------------------------------------------------------

def _drop(key):
    def change(section):
        section.pop(key)
    return change


def _set(*path, value):
    def change(section):
        node = section
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = value
    return change


def _source(source, **params):
    def change(section):
        section["w_sink"] = {"source": source, **params}
    return change


_REFUSALS = [
    ("no_surface_outcome", _drop("surface_outcome"),
     "surface_outcome is required; valid: clamp_alive, to_surfaced"),
    ("no_bed_outcome", _drop("bed_outcome"),
     "bed_outcome is required; valid: clamp_alive, to_settled, to_retired"),
    ("surface_to_settled", _set("surface_outcome", value="to_settled"),
     "surface_outcome: 'to_settled'; valid: clamp_alive, to_surfaced"),
    ("unknown_key", _set("speed", value=1.0), "unknown key speed; valid: w_sink"),
    ("dt_vert", _set("dt_vert", value=60.0), "numerics.diffusion.az_dt_sub_max"),
    ("guard_f", _set("guard", "f", value=0.01), "guard: unknown key f; valid: layer_fraction"),
    ("per_group", _source("per_group"), "per_group: KELP has no release groups"),
    ("unknown_source", _source("gamma"), "w_sink.source: 'gamma'; valid: constant, "
     "seed_column, uniform, normal, lognormal"),
    ("column_6", _source("seed_column", column=6), "w_sink.column: 6; valid: an integer >= 7"),
    ("column_float", _source("seed_column", column=7.0), "w_sink.column: 7.0; valid"),
    ("nan_mean", _source("normal", mean=float("nan"), sd=1e-3), "w_sink.mean: nan; valid"),
    ("missing_sd", _source("normal", mean=1e-3), "w_sink.sd is required with source normal"),
    ("sd_negative", _source("normal", mean=1e-3, sd=-1), "w_sink.sd: -1.0; valid: a finite "
     "number >= 0"),
    ("sigma_ln_negative", _source("lognormal", median=1e-3, sigma_ln=-0.1),
     "w_sink.sigma_ln: -0.1; valid"),
    ("high_below_low", _source("uniform", low=2e-3, high=1e-3),
     "w_sink.high: 0.001 is below w_sink.low 0.002"),
    ("value_bool", _source("constant", value=True), "w_sink.value: True; valid: a finite"),
    ("layer_fraction_0", _set("guard", "layer_fraction", value=0),
     "guard.layer_fraction: 0.0; valid: a number in (0, 1]"),
    ("layer_fraction_1.5", _set("guard", "layer_fraction", value=1.5),
     "guard.layer_fraction: 1.5; valid: a number in (0, 1]"),
    ("seed_true", _set("seed", value=True), "seed: True; valid: an integer in [0, 2**64)"),
    ("seed_negative", _set("seed", value=-1), "seed: -1; valid: an integer in [0, 2**64)"),
    ("seed_2_64", _set("seed", value=2 ** 64),
     "seed: 18446744073709551616; valid: an integer in [0, 2**64)"),
    ("w_sink_unknown_key", _source("constant", value=1e-3, speed=1.0),
     "w_sink (constant): unknown key speed; valid: source, value"),
    ("guard_unknown_key", _set("guard", "fraction", value=0.5),
     "guard: unknown key fraction; valid: layer_fraction"),
    ("bed_to_surfaced", _set("bed_outcome", value="to_surfaced"),
     "bed_outcome: 'to_surfaced'; valid: clamp_alive, to_settled, to_retired"),
    ("no_source", _set("w_sink", value={"value": 1e-3}),
     "w_sink.source is required; valid: constant, seed_column, uniform, normal, lognormal"),
]


@pytest.mark.parametrize("name, change, message", _REFUSALS, ids=[r[0] for r in _REFUSALS])
def test_config_refusals(name, change, message, tmp_path):
    """Each refusal of the section from the configured entry (``load_config`` on a YAML config,
    which ``run_tracking`` and ``kelp info`` call first), naming the key and the valid values.

    Mutants: the boolean check of ``_integer`` dropped -> red (``seed: true`` accepted as 1);
    the unknown-key check inside ``w_sink`` or inside ``guard`` dropped -> red; ``to_surfaced``
    among the bed outcomes -> red."""
    section = _section()
    change(section)
    with pytest.raises(ValueError) as exc:
        _load(tmp_path, {"buoyancy": section})
    text = str(exc.value)
    assert text.startswith("modules.buoyancy: "), text
    assert message in text, text


def test_config_accepted_and_canonical(tmp_path):
    """Accepted: a seed at the top of 64 bits (as a NumPy ``uint64`` holds it), ``layer_fraction:
    1``, integer parameters; NumPy numbers through ``parse_config``.  The canonical config
    fills ``layer_fraction`` (0.5 when unset), stores floats, and leaves ``seed`` out when unset.

    Mutants: ``seed`` always written (``None`` when unset) -> red; ``layer_fraction`` left out
    when unset -> red."""
    top = int(np.iinfo(np.uint64).max)
    cfg = _load(tmp_path, {"buoyancy": _section("normal", seed=top,
                                                guard={"layer_fraction": 1})})
    got = registry.resolve_config(cfg).modules[0].config
    assert got == {"w_sink": {"source": "normal", "mean": 5.0e-4, "sd": 1.0e-3},
                   **CLAMP, "guard": {"layer_fraction": 1.0}, "seed": top}
    cfg = _load(tmp_path, {"buoyancy": {"w_sink": {"source": "constant", "value": 0},
                                        **CLAMP}}, name="b.yaml")
    got = registry.resolve_config(cfg).modules[0].config
    assert got == {"w_sink": {"source": "constant", "value": 0.0}, **CLAMP,
                   "guard": {"layer_fraction": 0.5}}
    assert type(got["w_sink"]["value"]) is float

    inst = bu.Buoyancy.parse_config({"w_sink": {"source": "uniform", "low": np.float32(0.0),
                                                "high": np.int64(1)}, **CLAMP,
                                     "seed": np.uint64(top)})
    assert inst.seed == top and type(inst.seed) is int
    assert inst.params == {"low": 0.0, "high": 1.0}
    with pytest.raises(ValueError, match="seed: True"):
        bu.Buoyancy.parse_config({"w_sink": SOURCES["constant"], **CLAMP, "seed": np.bool_(True)})
    col = bu.Buoyancy.parse_config({"w_sink": {"source": "seed_column", "column": np.int16(9)},
                                    **CLAMP})
    assert col.params == {"column": 9} and type(col.params["column"]) is int


@pytest.mark.parametrize("w_sink, seed", [
    ({"source": "uniform", "low": 1e-3, "high": 1e-3}, None),
    ({"source": "normal", "mean": 1e-3, "sd": 0}, None),
    ({"source": "lognormal", "median": 1e-3, "sigma_ln": 0}, None),
    (dict(SOURCES["constant"]), 0),
], ids=["uniform_low_eq_high", "normal_sd_0", "lognormal_sigma_ln_0", "seed_0"])
def test_config_accepted_boundaries(w_sink, seed, tmp_path):
    """The closed ends of the valid ranges are accepted through ``load_config``: ``uniform`` with
    ``low == high``, ``normal`` with ``sd: 0``, ``lognormal`` with ``sigma_ln: 0`` and ``seed:
    0``; the canonical config keeps them (as floats; the seed as the integer 0).

    Mutants: ``uniform`` refused at ``high <= low`` -> red; ``seed`` refused at ``0`` -> red."""
    section = {"w_sink": dict(w_sink), **CLAMP}
    if seed is not None:
        section["seed"] = seed
    got = registry.resolve_config(_load(tmp_path, {"buoyancy": section})).modules[0].config
    want = {"w_sink": {k: (v if k == "source" else float(v)) for k, v in w_sink.items()},
            **CLAMP, "guard": {"layer_fraction": 0.5}}
    if seed is not None:
        want["seed"] = seed
    assert got == want
    if seed is not None:
        assert type(got["seed"]) is int


# ---------------------------------------------------------------------------
# 2. the declaration
# ---------------------------------------------------------------------------

_OUTCOME_PAIRS = [("clamp_alive", "clamp_alive"), ("to_surfaced", "clamp_alive"),
                  ("clamp_alive", "to_settled"), ("clamp_alive", "to_retired"),
                  ("to_surfaced", "to_settled")]
_INIT_KERNELS = {
    "constant": (bu.init_w_constant, ("const.value",)),
    "seed_column": (bu.init_w_column, ("seed_column_7",)),
    "uniform": (bu.init_w_uniform, ("const.low", "const.high", "seed", "real_id", "pid",
                                    "release_g", "module_id")),
    "normal": (bu.init_w_normal, ("const.mean", "const.sd", "seed", "real_id", "pid",
                                  "release_g", "module_id")),
    "lognormal": (bu.init_w_lognormal, ("const.median", "const.sigma_ln", "seed", "real_id",
                                        "pid", "release_g", "module_id")),
}
#: the status and the reason each outcome gives (kelp.api members)
_OUTCOME_CODES = {"to_surfaced": (ParticleStatus.SURFACED, FailureReason.SURFACE_HIT),
                  "to_settled": (ParticleStatus.SETTLED, FailureReason.BOTTOM_HIT),
                  "to_retired": (ParticleStatus.RETIRED, FailureReason.BOTTOM_HIT)}


@pytest.mark.parametrize("source", list(SOURCES))
@pytest.mark.parametrize("surface, bed", _OUTCOME_PAIRS)
def test_declaration(source, surface, bed, tmp_path):
    """Name, version and id; the property ``w_sink``; the writes per outcome pair; the init
    kernel of the source with exactly its inputs and the term ``w_term(w_sink, time_dir)``,
    every kernel a function of ``KERNEL_FUNCTIONS``; the random stream of a drawing source;
    the backward policy; the boundaries; the statuses and reasons the run declares, equal to
    the ``kelp.api`` members; the failure reasons tracked exactly with an absorbing outcome.

    Mutants: ``backward_policy`` always ``ALLOW`` -> red; ``boundary.bottom`` written with
    ``clamp_alive`` -> red (the registry refuses the config); the inputs of the normal source
    in another order -> red."""
    cfg = _load(tmp_path, {"buoyancy": _section(source, surface_outcome=surface,
                                                 bed_outcome=bed)})
    resolved = registry.resolve_config(cfg)
    m = resolved.modules[0]
    assert (m.name, m.version, m.module_id) == ("buoyancy", "1", 32)
    assert m.properties == (PropertySpec("w_sink", "float64", initial=0.0, units="m s-1",
                                         long_name="settling velocity, positive down"),)
    writes = {"velocity.vertical", "extras.w_sink"}
    if surface != "clamp_alive":
        writes.add("boundary.surface")
    if bed != "clamp_alive":
        writes.add("boundary.bottom")
    assert m.writes == frozenset(writes) and m.reads == frozenset()
    init, term = m.kernels
    fn, inputs = _INIT_KERNELS[source]
    assert init == KernelSpec("init_particles", fn, inputs, ("w_sink",))
    assert term == KernelSpec("vertical_velocity", bu.w_term, ("w_sink", "time_dir"), ("dw",))
    assert all(k.function in bu.KERNEL_FUNCTIONS for k in m.kernels)
    assert dict(m.rng_streams) == ({"init_draw": 0} if source in ("uniform", "normal",
                                                                   "lognormal") else {})
    clamp = surface == bed == "clamp_alive"
    assert m.backward is (BackwardPolicy.ALLOW if clamp else BackwardPolicy.REFUSE)
    assert m.module.backward_policy() is m.backward
    bounds = m.optional["boundaries"]
    assert (bounds.surface.name.lower(), bounds.bottom.name.lower()) == (surface, bed)
    assert m.optional["proposals"] == ()
    want_status = {int(ParticleStatus.ALIVE)}
    for outcome in (surface, bed):
        if outcome in _OUTCOME_CODES:
            status, _reason = _OUTCOME_CODES[outcome]
            want_status.add(int(status))
    module_statuses = {int(ParticleStatus.SURFACED), int(ParticleStatus.SETTLED),
                       int(ParticleStatus.RETIRED)}
    assert set(resolved.declared.statuses) & module_statuses == want_status - {1}
    assert resolved.needs_reasons is (not clamp)
    if not clamp:
        assert {int(FailureReason.SURFACE_HIT), int(FailureReason.BOTTOM_HIT)} <= set(
            resolved.declared.reasons)
    assert int(ParticleStatus.SURFACED) == 6 and int(ParticleStatus.SETTLED) == 7
    assert int(ParticleStatus.RETIRED) == 8
    assert int(FailureReason.SURFACE_HIT) == 3 and int(FailureReason.BOTTOM_HIT) == 4


@pytest.mark.parametrize("surface, bed", _OUTCOME_PAIRS)
def test_backward_only_with_clamp_alive(surface, bed, tmp_path):
    """A backward run (``mode.time_dir: -1``) is accepted only with ``clamp_alive`` at both
    boundaries; every absorbing outcome is refused from the configured entry with a message that
    names the side and the outcome (the outcome check runs before the backward policy)."""
    section = _section("lognormal", surface_outcome=surface, bed_outcome=bed)
    if surface == bed == "clamp_alive":
        cfg = _load(tmp_path, {"buoyancy": section}, time_dir=-1.0)
        assert registry.resolve_config(cfg).modules[0].backward is BackwardPolicy.ALLOW
        return
    with pytest.raises(ValueError) as exc:
        _load(tmp_path, {"buoyancy": section}, time_dir=-1.0)
    side, outcome = ("surface", surface) if surface != "clamp_alive" else ("bottom", bed)
    assert str(exc.value) == (f"modules.buoyancy: the {side} outcome {outcome} cannot run "
                              "backward (an absorbing outcome is not time-reversible); valid: "
                              "clamp_alive at both boundaries in a backward run")


# ---------------------------------------------------------------------------
# 3. the kernels
# ---------------------------------------------------------------------------

def _core_u01(seed, real_id, pid, step, code):
    from kelp.numerics.beaching import _u01
    with np.errstate(over="ignore"):    # uint64 wrap-around, intended, without the JIT
        return _u01(seed, real_id, pid, step, code)


def _core_normal(seed, real_id, pid, step, code):
    from kelp.numerics.diffusion import _standard_normal
    fn = getattr(_standard_normal, "py_func", _standard_normal)
    with np.errstate(over="ignore"):    # uint64 wrap-around, intended, without the JIT
        return float(fn(np.uint64(seed), np.uint64(real_id), np.uint64(pid), np.uint64(step),
                        np.uint64(code)))


_KEYS = [(seed, real_id, pid, rel) for seed in (0, 12345, 2 ** 64 - 1)
         for real_id in (0, 3) for pid, rel in ((0, 0), (7, 3), (2 ** 40, 2 ** 31))]


def test_kernels_match_the_spec(tmp_path):
    """Each kernel's Python reference equals its formula, the draws computed by the core's own
    converters (the 53-bit uniform of the beaching draws, the Box-Muller normal of the
    diffusion draws) with the key ``comp_code(0, 0, 32) = 32``; the compiled init driver of
    each source equals the reference bit for bit; the lognormal source of the module gives
    the published values of its first three particles and the uniform source the published
    uniform of particle 0.

    Mutant: ``ops.comp_code(module_id, 0, 0)`` in the draws -> red."""
    assert bu.MODULE_ID == 32
    for seed, real_id, pid, rel in _KEYS:
        u = _core_u01(seed, real_id, pid, rel, 32)
        g = _core_normal(seed, real_id, pid, rel, 32)
        assert bu.init_w_uniform(-1e-3, 2e-3, seed, real_id, pid, rel, 32) == -1e-3 + 3e-3 * u
        assert bu.init_w_normal(5e-4, 1e-3, seed, real_id, pid, rel, 32) == 5e-4 + 1e-3 * g
        assert bu.init_w_lognormal(-2e-3, 0.5, seed, real_id, pid, rel, 32) == \
            -2e-3 * math.exp(0.5 * g)
    for w in (0.0, -0.0, 1e-3, -5e-4):
        assert bu.init_w_constant(w) == w and bu.init_w_column(w) == w
        for d in (1.0, -1.0):
            assert bu.w_term(w, d) == w * d

    from kelp.backends.numba.driver_gen import bind_kernel
    from kelp.backends.numba.hook_drivers import InitDriver, constant_key, layout_of
    rel = np.random.default_rng(5).integers(-3, 50, 1000)
    assert rel[:3].tolist() == [32, 39, -2]
    release_g = np.maximum(rel, 0).astype(np.uint64)
    column = np.linspace(-1e-3, 1e-3, rel.size)
    for source in SOURCES:
        module = bu.Buoyancy.parse_config({"w_sink": SOURCES[source], **CLAMP})
        spec = module.kernels()[0]
        kernel = bind_kernel(spec, 32)
        layout = layout_of([kernel], "init_particles")
        driver = InitDriver([kernel], layout, folder=tmp_path / source)
        consts = {constant_key(32, k): v for k, v in module._constants().items()}
        n = rel.size
        out = {"w_sink": np.zeros(n)}
        driver(np.ones(n, bool), pid_offset=100, release_g=release_g, g=0, real_id=2, t=0.0,
               dt=600.0, time_dir=1.0, seeds=[12345],
               consts=np.array([consts[k] for k in layout.constants]),
               particle={"seed_column_7": column} if source == "seed_column" else {}, out=out)
        if source == "constant":
            want = np.full(n, 1e-3)
        elif source == "seed_column":
            want = column
        else:
            a, b = (module.params[p] for p in bu.SOURCES[source])
            want = np.array([spec.function(a, b, 12345, 2, 100 + i, int(release_g[i]), 32)
                             for i in range(n)])
        assert out["w_sink"].tobytes() == want.tobytes(), source

    # the published values through the module's own sources
    lognormal = bu.Buoyancy.parse_config({"w_sink": SOURCES["lognormal"], **CLAMP})
    a, b = lognormal.params["median"], lognormal.params["sigma_ln"]
    first = [bu.init_w_lognormal(a, b, 12345, 0, i, max(int(r), 0), 32) * DAY
             for i, r in enumerate(rel[:3])]
    for got, want in zip(first, (54.792883825, 74.183965147, 80.719829707)):
        assert abs(got - want) <= 5e-10
    assert abs(bu.init_w_uniform(0.0, 1.0, 12345, 0, 0, 0, 32) - 0.422548966651052) <= 1e-15


# ---------------------------------------------------------------------------
# 4. the preflight
# ---------------------------------------------------------------------------

def test_preflight_surface_needs_a_top_at_zero(tmp_path, capsys):
    """``surface_outcome: to_surfaced`` on a z-level mesh whose first interface is 0.5 m is
    refused: through ``preflight_modules``, by ``run_tracking`` before any output and by ``kelp
    info`` (``error: modules.buoyancy:``, exit 1); with the top at 0 m, or with ``clamp_alive``, accepted.

    Mutant: the refusal tests ``z_levels[0] > 1`` -> red."""
    message = ("modules.buoyancy: surface_outcome: to_surfaced needs the sea surface at the top "
               "interface (z_levels[0] = 0); the mesh's z_levels[0] is 0.5 m; valid: "
               "clamp_alive, or a mesh whose first interface is 0")
    shallow = np.arange(0.5, 10.0 + 1e-9, 0.5)
    section = _section(surface_outcome="to_surfaced")
    with pytest.raises(ValueError) as exc:
        _preflight(tmp_path, section, z_levels=shallow)
    assert str(exc.value) == message
    _preflight(tmp_path, section, z_levels=Z5)
    _preflight(tmp_path, _section(), z_levels=shallow)

    from kelp.tracking import run_tracking
    mesh, data = cm.column_files(tmp_path / "data", shallow)
    cfg = cm.column_config(tmp_path / "run", mesh, data, cm.seed_rows([2.0, 5.0]), dt=600.0,
                           n_steps=2, modules={"buoyancy": section})
    with pytest.raises(ValueError) as exc:
        run_tracking(load_config(str(cfg)))
    assert str(exc.value) == message
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["config.yaml", "seeds.dat"]
    rc, out, err = _info(cfg, capsys)
    assert rc == 1, (out, err)
    assert err.strip() == f"error: {message}", err
    assert not (tmp_path / "run" / "kelp_generated").exists()


@pytest.mark.parametrize("keyed", ["seed_key", "diffusion_seed"])
def test_preflight_speed_warning(keyed, tmp_path):
    """The warning for ``|w_sink| > 0.1 m/s``: the count and the largest speed of the particles
    whose values the init kernel's reference gives with the module seed (its ``seed`` key, else
    ``numerics.diffusion.seed``), realization 0, ``pid = particle_offset + i`` and ``release_g =
    max(release_step, 0)``; the same count from a ``seed`` key and from the diffusion seed set to
    the same value.

    Mutant: the preflight draws keyed by a fixed seed 0 -> red (the count differs)."""
    n, offset = 400, 1000
    release = np.random.default_rng(3).integers(-5, 40, n)
    section = _section("uniform")
    section["w_sink"] = {"source": "uniform", "low": -0.15, "high": 0.12}
    diffusion = None
    if keyed == "seed_key":
        section["seed"] = 777
    else:
        diffusion = {"seed": 777}
    got, warned = _preflight(tmp_path, section, n=n, particle_offset=offset,
                             release_step=release, diffusion=diffusion)
    w = _reference_w("uniform", {"low": -0.15, "high": 0.12}, n, seed=777, offset=offset,
                     release=release)
    fast = int(np.count_nonzero(np.abs(w) > 0.1))
    zero = _reference_w("uniform", {"low": -0.15, "high": 0.12}, n, seed=0, offset=offset,
                        release=release)
    assert fast != int(np.count_nonzero(np.abs(zero) > 0.1))
    largest = float(np.abs(w).max())
    want = (f"modules.buoyancy: |w_sink| > 0.1 m/s for {fast} of {n} particles (the largest "
            f"{largest:g} m/s); w_sink is in m/s, positive down")
    assert [t for t in warned if "0.1 m/s" in t] == [want]
    _, warned = _preflight(tmp_path, _section(), n=n)
    assert not [t for t in warned if "0.1 m/s" in t]


@pytest.mark.parametrize("value", [0.5, -0.25])
def test_preflight_speed_warning_without_particles(value, tmp_path, capsys):
    """A ``constant`` source faster than 0.1 m/s warns once from its value also when the run has
    no particles (no seed file, e.g. ``kelp info`` on a config before its seeds exist), naming
    the value; with particles the warning keeps its count line; a slow constant does not warn.

    Mutant: the warning counted over the particles only -> red (no warning)."""
    section = _section(w_sink={"source": "constant", "value": value})
    want = (f"modules.buoyancy: |w_sink| > 0.1 m/s (the constant value {value:g} m/s); w_sink "
            "is in m/s, positive down")
    _, warned = _preflight(tmp_path, section)
    assert [t for t in warned if "|w_sink| > 0.1" in t] == [want]
    _, warned = _preflight(tmp_path, section, n=3)
    assert [t for t in warned if "|w_sink| > 0.1" in t] == [
        f"modules.buoyancy: |w_sink| > 0.1 m/s for 3 of 3 particles (the largest "
        f"{abs(value):g} m/s); w_sink is in m/s, positive down"]
    _, warned = _preflight(tmp_path, _section(w_sink={"source": "constant", "value": 0.1}))
    assert not [t for t in warned if "|w_sink| > 0.1" in t]

    mesh, data = cm.column_files(tmp_path / "data", Z5)
    cfg = cm.column_config(tmp_path / "info", mesh, data, cm.seed_rows([2.0]), dt=600.0,
                           n_steps=2, modules={"buoyancy": section})
    doc = yaml.safe_load(cfg.read_text())
    doc["data"]["inicloud"] = ""
    cfg.write_text(yaml.safe_dump(doc))
    rc, out, err = _info(cfg, capsys)
    assert rc == 0, (out, err)
    assert [x for x in out.splitlines() if "|w_sink| > 0.1" in x] == [f"  warning: {want}"]


@pytest.mark.parametrize("w, need, outer", [(0.01, 3, True), (0.25, 60, True),
                                            (200.0 / DAY, None, False)],
                         ids=["0.01", "0.25", "200 m per day"])
def test_preflight_layer_crossing_guards(w, need, outer, tmp_path):
    """The layer-crossing guards of a constant source on 5 m layers at ``dt = 600 s``: with the
    kick, the sub-step guard names ``N_sub`` 3, 60 and nothing; the outer-step guard warns for
    the first two (250 s, 10 s) and not at 1080 s; without the kick there is no sub-step guard;
    the module's ``n_sub`` and the run's stay 1; the constant source gives the plain lines.

    Mutants: the sub-step guard without the kick check -> red; ``Δz_min`` from the first layer
    only of a mesh whose thinnest layer is deeper -> red (the stretched mesh)."""
    section = _section(w_sink={"source": "constant", "value": w})
    bound = 0.5 * 5.0 / w
    detail = f"c_w·Δz_min / max|w_sink| = 0.5·5 m / {w:g} m/s"
    got, warned = _preflight(tmp_path, section, diffusion=KICK)
    pf = got.modules[0].preflight
    assert pf.n_sub == 1 and got.plan.n_sub == 1
    assert pf.substep_guards == (SubstepGuard("layer crossing", bound, "warn", detail),)
    why = f"{detail}; {START_DEPTH_TEXT}"
    assert pf.outer_guards == (OuterGuard("layer crossing", bound, why),)
    assert pf.constants == {"value": w}
    sub = [t for t in warned if "sub-step guard" in t]
    out = [t for t in warned if "outer-step guard" in t]
    if need is None:
        assert sub == []
    else:
        assert sub == [f"modules.buoyancy: the sub-step guard 'layer crossing' ({detail}) needs "
                       f"dt_sub <= {bound:g} s; the run's dt_sub is 600 s; N_sub = {need} "
                       "satisfies it"]
    assert out == ([f"modules.buoyancy: the outer-step guard 'layer crossing' ({why}) needs "
                    f"|dt| <= {bound:g} s; the run's dt is 600 s; a dt of at most {bound:g} s that "
                    "fits the records satisfies it (more sub-steps do not help); a second run with "
                    "half the present step shows whether the result needs it"] if outer else [])
    for text in sub + out:
        assert f"  warning: {text}" in got.plan.lines
    got, warned = _preflight(tmp_path, section)
    assert got.modules[0].preflight.substep_guards == ()
    assert not [t for t in warned if "sub-step guard" in t]
    # a mesh with a thick top layer: the thinnest layer is 2 m deeper down
    stretched = np.array([0.0, 10.0, 12.0, 20.0, 40.0])
    got, _ = _preflight(tmp_path, section, z_levels=stretched)
    assert got.modules[0].preflight.outer_guards[0].dt_max == 0.5 * 2.0 / w


@pytest.mark.parametrize("diffusion", [None, KICK], ids=["no_kick", "kick"])
def test_preflight_zero_speed_has_no_guards(diffusion, tmp_path):
    """``w_sink = 0`` (a ``constant`` 0.0, with and without the kick) preflights without a
    division: no sub-step guard, no outer-step guard, no guard or speed warning.

    Mutant: the ``w_max > 0`` check of the guards dropped -> red (division by zero)."""
    section = _section(w_sink={"source": "constant", "value": 0.0})
    for n in (0, 3):
        got, warned = _preflight(tmp_path, section, n=n, diffusion=diffusion)
        pf = got.modules[0].preflight
        assert pf.substep_guards == () and pf.outer_guards == ()
        assert not [t for t in warned if "modules.buoyancy" in t], warned


def test_guard_line_counts_fast_particles(tmp_path):
    """With a source whose values differ per particle (``lognormal``) each guard line also gives
    the number and the share of the particles faster than the bound at the run's step (their
    own bound ``c_w·Δz_min / |w_sink|`` below it): the sub-step line at ``dt_sub = 200 s``
    (``az_dt_sub_max: 200``), the outer line at ``dt = 600 s``; the counts are those of the
    kernel's Python reference.  A ``constant`` source keeps the plain lines.  The stored
    preflight keeps no per-particle bounds.

    Mutant: the lines without the count (``_beyond`` returning "") -> red."""
    n = 500
    section = _section(w_sink={"source": "lognormal", "median": 0.004, "sigma_ln": 0.8}, seed=11)
    got, warned = _preflight(tmp_path, section, n=n,
                             diffusion={**KICK, "az_dt_sub_max": 200.0})
    w = _reference_w("lognormal", {"median": 0.004, "sigma_ln": 0.8}, n, seed=11)
    speed = np.abs(w)
    reach = 0.5 * 5.0
    sub_n = int(np.count_nonzero(speed > reach / 200.0))
    out_n = int(np.count_nonzero(speed > reach / 600.0))
    assert 0 < sub_n < out_n < n
    assert sub_n == int(np.count_nonzero(reach / speed < 200.0))
    assert out_n == int(np.count_nonzero(reach / speed < 600.0))
    assert got.plan.n_sub == 3
    sub = [t for t in warned if "sub-step guard" in t]
    out = [t for t in warned if "outer-step guard" in t]
    assert len(sub) == 1 and len(out) == 1
    assert sub[0].endswith(f"N_sub = {math.ceil(600.0 / (reach / speed.max()))} satisfies it; "
                           f"the dt_sub of 200 s exceeds the own bound of {sub_n} of {n} "
                           f"particles ({sub_n / n:.3%})"), sub[0]
    assert out[0].endswith(f"shows whether the result needs it; the dt of 600 s exceeds the own bound of "
                           f"{out_n} of {n} particles ({out_n / n:.3%})"), out[0]
    for text in sub + out:
        assert f"  warning: {text}" in got.plan.lines
    pf = got.modules[0].preflight
    assert all(g.particle_bounds is None for g in pf.substep_guards + pf.outer_guards)

    constant = _section(w_sink={"source": "constant", "value": 0.02})
    _, warned = _preflight(tmp_path, constant, n=n, diffusion={**KICK, "az_dt_sub_max": 200.0})
    lines = [t for t in warned if "guard" in t]
    assert len(lines) == 2 and not any("own bound" in t for t in lines)


def test_guard_count_excludes_a_particle_on_its_bound(tmp_path):
    """A particle whose own bound ``c_w·Δz_min / |w_sink|`` equals the run's step exactly is
    not counted as beyond it: ``seed_column`` speeds 0, ``2.5 / 600`` (own bound exactly 600 s)
    and 0.02 m/s (125 s) at ``dt = 600 s`` give 1 of 3 particles on the outer-step line.

    Mutant: ``_beyond`` counting ``bound <= step`` -> red (2 of 3)."""
    values = np.array([0.0, 2.5 / 600.0, 0.02])
    assert 0.5 * 5.0 / values[1] == 600.0
    got, warned = _preflight(tmp_path, _section("seed_column"), n=3, columns=[values])
    out = [t for t in warned if "outer-step guard" in t]
    assert len(out) == 1
    assert out[0].endswith("shows whether the result needs it; the dt of 600 s exceeds the own bound of "
                           "1 of 3 particles (33.333%)"), out[0]


def test_preflight_seed_column_and_sources(tmp_path, capsys):
    """The ``seed_column`` source reads its column through the context and gives the guards the
    largest value of the column; without a seed file it is refused with the context's message,
    also by ``kelp info``; a ``constant`` source without a seed file prints its lines in ``kelp
    info``; the run constants are the source's.

    Mutant: the guards of a seed column from its first value -> red."""
    values = np.array([1e-3, -0.02, 5e-3, 0.0])
    got, _ = _preflight(tmp_path, _section("seed_column"), n=4, columns=[values])
    pf = got.modules[0].preflight
    assert pf.constants == {}
    assert pf.outer_guards[0].dt_max == 0.5 * 5.0 / 0.02
    with pytest.raises(ValueError) as exc:
        _preflight(tmp_path, _section("seed_column"))
    message = ("modules.buoyancy: seed_column_7: the run has no seed file (data.inicloud is "
               "empty or the file does not exist); valid: a seed file with at least 7 columns")
    assert str(exc.value) == message
    for source, want in (("uniform", {"low": -1e-3, "high": 2e-3}),
                         ("normal", {"mean": 5e-4, "sd": 1e-3}),
                         ("lognormal", {"median": 100.0 / DAY, "sigma_ln": 0.5})):
        got, _ = _preflight(tmp_path, _section(source), n=3)
        assert got.modules[0].preflight.constants == want

    mesh, data = cm.column_files(tmp_path / "data", Z5)
    for name, section, rc_want in (("const", _section(w_sink={"source": "constant",
                                                              "value": 0.01}), 0),
                                   ("column", _section("seed_column"), 1)):
        cfg = cm.column_config(tmp_path / name, mesh, data, cm.seed_rows([2.0]), dt=600.0,
                               n_steps=2, modules={"buoyancy": section})
        doc = yaml.safe_load(cfg.read_text())
        doc["data"]["inicloud"] = ""
        cfg.write_text(yaml.safe_dump(doc))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            rc, out, err = _info(cfg, capsys)
        assert rc == rc_want, (out, err)
        if rc_want:
            assert err.strip() == f"error: {message}", err
        else:
            assert "Column step:       N_sub 1, dt_sub 600 s, 1 vertical velocity term" in out
            assert ("warning: modules.buoyancy: the outer-step guard 'layer crossing' "
                    f"(c_w·Δz_min / max|w_sink| = 0.5·5 m / 0.01 m/s; {START_DEPTH_TEXT}) needs "
                    "|dt| <= 250 s") in out


def test_preflight_var_az_on_sigma_refused(tmp_path):
    """An ``A_z`` field on a sigma mesh with the kick is refused by the core's preflight (now
    reachable: buoyancy is allowed on FESOM-C in 3-D); the constant ``az_const`` is accepted.

    Mutant: the core's sigma refusal dropped -> red."""
    from tests.test_module_preflight import _mesh
    sigma_mesh = _mesh(20.0, sigma=np.linspace(0.0, 1.0, 11))
    with pytest.raises(ValueError, match="numerics.diffusion.var_az: 'Av': an A_z field is not "
                                         "supported on sigma meshes"):
        _preflight(tmp_path, _section(), mesh=sigma_mesh, mesh_type="fesomc",
                   diffusion={"enabled": True, "az_enabled": True, "var_az": "Av"})
    got, _ = _preflight(tmp_path, _section(), mesh=sigma_mesh, mesh_type="fesomc",
                        diffusion=KICK)
    assert got.plan.kick and got.modules[0].capability.row_id == "buoyancy_sigma"
    # Δz_min on sigma: the smallest Δσ times the median wet depth
    assert got.plan.attributes["buoyancy_dz_min_m"] == pytest.approx(0.1 * 20.0)


def test_preflight_refuses_overflowing_draws(tmp_path):
    """A lognormal source whose draws overflow is refused before any output, naming the source.

    Mutant: the finiteness check dropped -> red (the run would start with infinite speeds)."""
    section = _section(w_sink={"source": "lognormal", "median": 1e-3, "sigma_ln": 400.0})
    with pytest.raises(ValueError, match="modules.buoyancy: w_sink: the lognormal source gives "
                                         "a value that is not finite"):
        _preflight(tmp_path, section, n=50)


# ---------------------------------------------------------------------------
# 5. the attributes and kelp info
# ---------------------------------------------------------------------------

def test_attributes_and_info(tmp_path, capsys):
    """The eight ``buoyancy_*`` attributes with their types (the run's ``N_sub`` and
    ``dt_sub``, the mesh-wide ``Δz_min``); equal for two shards of a drawing source (other
    particles, offsets and release steps); written into the trajectory store of a configured
    run; the ``kelp info`` lines of the module block and of the column step.

    Mutants: ``buoyancy_n_sub`` from the module's own ``n_sub`` (1) -> red (the run's 3);
    ``buoyancy_dz_min_m`` from the shallowest seed's layer -> red (the shards)."""
    got, _ = _preflight(tmp_path, _section("lognormal", bed_outcome="to_settled"), n=300,
                        diffusion={**KICK, "az_dt_sub_max": 200.0})
    attrs = {k: v for k, v in got.plan.attributes.items() if k.startswith("buoyancy_")}
    assert attrs == {
        "buoyancy_surface_outcome": "clamp_alive", "buoyancy_bed_outcome": "to_settled",
        "buoyancy_w_sink_source": "lognormal",
        "buoyancy_w_sink_params": (100.0 / DAY, 0.5), "buoyancy_n_sub": 3,
        "buoyancy_dt_sub_s": 200.0, "buoyancy_guard_layer_fraction": 0.5,
        "buoyancy_dz_min_m": 5.0}
    types = {k: type(v) for k, v in attrs.items()}
    assert types == {"buoyancy_surface_outcome": str, "buoyancy_bed_outcome": str,
                     "buoyancy_w_sink_source": str, "buoyancy_w_sink_params": tuple,
                     "buoyancy_n_sub": int, "buoyancy_dt_sub_s": float,
                     "buoyancy_guard_layer_fraction": float, "buoyancy_dz_min_m": float}
    got, _ = _preflight(tmp_path, _section("seed_column"), n=2, columns=[[1e-3, 2e-3]])
    assert got.plan.attributes["buoyancy_w_sink_params"] == (7.0,)

    # two shards: other particles, other release steps; the same attributes
    section = _section("lognormal", bed_outcome="to_settled", seed=4)
    whole, _ = _preflight(tmp_path, section, n=300)
    first, _ = _preflight(tmp_path, section, n=120, release_step=np.arange(120) % 7)
    second, _ = _preflight(tmp_path, section, n=180, particle_offset=120)
    assert first.plan.attributes == second.plan.attributes == whole.plan.attributes

    # a configured run writes them; kelp info prints the module block and the column step
    from tests.test_modules_run import _global_attrs
    from kelp.tracking import run_tracking
    mesh, data = cm.column_files(tmp_path / "data", Z5)
    cfg = cm.column_config(tmp_path / "run", mesh, data, cm.seed_rows([2.0, 20.0, 49.0]),
                           dt=600.0, n_steps=2,
                           modules={"buoyancy": _section(w_sink={"source": "constant",
                                                                 "value": 1e-3},
                                                         bed_outcome="to_settled")})
    rc, out, err = _info(cfg, capsys)
    assert rc == 0, err
    for line in ("    buoyancy 1 (id 32)",
                 "      properties:    w_sink float64 initial 0.0",
                 "      writes:        boundary.bottom, extras.w_sink, velocity.vertical",
                 "      backward:      refuse",
                 "      capability:    allowed (row default)",
                 "      outcomes:      surface clamp_alive, bottom to_settled",
                 "  Column step:       N_sub 1, dt_sub 600 s, 1 vertical velocity term",
                 "  Attributes:        column_n_sub = 1, column_dt_sub_s = 600, "
                 "buoyancy_surface_outcome = 'clamp_alive', buoyancy_bed_outcome = 'to_settled', "
                 "buoyancy_w_sink_source = 'constant', buoyancy_w_sink_params = (0.001), "
                 "buoyancy_n_sub = 1, buoyancy_dt_sub_s = 600, "
                 "buoyancy_guard_layer_fraction = 0.5, buoyancy_dz_min_m = 5"):
        assert line in out.splitlines(), (line, out)
    run_tracking(load_config(str(cfg)))
    stored = _global_attrs(tmp_path / "run" / "out.nc")
    assert stored["modules"] == "buoyancy:1"
    assert stored["buoyancy_bed_outcome"] == "to_settled"
    assert stored["buoyancy_w_sink_source"] == "constant"
    assert np.atleast_1d(stored["buoyancy_w_sink_params"]).tolist() == [1e-3]
    assert int(stored["buoyancy_n_sub"]) == 1 and float(stored["buoyancy_dt_sub_s"]) == 600.0
    assert float(stored["buoyancy_dz_min_m"]) == 5.0
    assert float(stored["buoyancy_guard_layer_fraction"]) == 0.5


# ---------------------------------------------------------------------------
# 6. the capability rows
# ---------------------------------------------------------------------------

def _facts(mesh="fesom2", vertical="z_level", integrator="rk2"):
    return RunFacts(backend="numba", mesh=mesh, vertical=vertical, integrator=integrator,
                    diffusion="off", composition=None, time_dir=1.0)


def test_capability_rows(tmp_path, monkeypatch):
    """Buoyancy is refused in 2-D (its row, from the configured entry), accepted on FESOM-C
    sigma in 3-D (its own row), on FESOM2, FESOM 1.4 and HEALPix z-levels (the default row);
    a test module on sigma is still refused (``fesomc_sigma``); 3-D with velocities on the cell
    sides has its own row; RK45 refuses buoyancy; the table of ``docs/capabilities.md`` is the
    rendered one.

    Mutants: the ``buoyancy_2d`` row dropped -> red; ``buoyancy_sigma`` placed after
    ``fesomc_sigma`` -> red."""
    with pytest.raises(ValueError) as exc:
        _load(tmp_path, {"buoyancy": _section()}, three_d=False)
    assert str(exc.value).endswith("row 'buoyancy_2d': buoyancy needs a 3-D run "
                                   "(mode.Fdrift3D: true)"), str(exc.value)
    cfg = _load(tmp_path, {"buoyancy": _section()}, mesh_type="fesomc", name="s.yaml")
    assert registry.resolve_config(cfg).modules[0].capability.row_id == "buoyancy_sigma"
    for mesh in ("fesom2", "fesom14", "healpix"):
        row = capabilities.verdict(_facts(mesh=mesh), "buoyancy")
        assert row.row_id == "default" and row.allowed
    resolved = registry.resolve_modules({"buoyancy": _section()}, _facts(mesh="side"))
    assert resolved.modules[0].capability.row_id == "side_3d_buoyancy"
    from tests._module_column import Sinker
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(Sinker)
    with pytest.raises(ValueError, match="row 'fesomc_sigma'"):
        registry.resolve_modules({"sinker": {}}, _facts(mesh="fesomc", vertical="sigma"))
    for facts, row in ((_facts(integrator="rk45"), "rk45"),
                       (_facts(vertical="2d"), "buoyancy_2d")):
        with pytest.raises(ValueError, match=f"row '{row}'"):
            registry.resolve_modules({"buoyancy": _section()}, facts)
    ids = [r.row_id for r in capabilities.ROWS]
    assert ids.index("buoyancy_2d") < ids.index("buoyancy_sigma") < ids.index("fesomc_sigma")
    text = (Path(__file__).parents[1] / "docs" / "capabilities.md").read_text()
    block = text.split("do not edit by hand -->", 1)[1].split("<!-- end of capability-matrix",
                                                              1)[0]
    assert block.strip() == capabilities.render_markdown().strip()


# ---------------------------------------------------------------------------
# 7. re-entrainment
# ---------------------------------------------------------------------------

#: one hour, re-entry between 2.0 and 3.2 m
REENTRAIN = {"tau": 3600.0, "depth": [2.0, 3.2]}
#: the inputs and the outputs of the post_step kernel
_REENTRAIN_INPUTS = ("status0", "reason0", "z_top", "z_bot", "dt", "const.tau", "const.d1",
                     "const.d2", "seed", "real_id", "pid", "g", "module_id")
_REENTRAIN_OUTPUTS = ("status", "reason", "z")
_TAU_VALID = "valid: a finite number of seconds > 0"
_DEPTH_VALID = "valid: [d1, d2] in m with 0 <= d1 < d2"
#: the attributes of a module without re-entrainment, in their order
_ATTRIBUTE_KEYS = ["buoyancy_surface_outcome", "buoyancy_bed_outcome", "buoyancy_w_sink_source",
                   "buoyancy_w_sink_params", "buoyancy_n_sub", "buoyancy_dt_sub_s",
                   "buoyancy_guard_layer_fraction", "buoyancy_dz_min_m"]


def _surfacing(source="constant", **settings):
    """A section with ``surface_outcome: to_surfaced`` (the outcome re-entrainment needs)."""
    return _section(source, surface_outcome="to_surfaced", **settings)


_REENTRAIN_REFUSALS = [
    ("clamp_alive", {"surface_outcome": "clamp_alive"}, REENTRAIN,
     "reentrain: needs surface_outcome: to_surfaced; valid: surface_outcome: to_surfaced, or "
     "leave reentrain out"),
    ("tau_0", {}, {"tau": 0, "depth": [2.0, 3.2]}, f"reentrain.tau: 0.0; {_TAU_VALID}"),
    ("tau_negative", {}, {"tau": -1, "depth": [2.0, 3.2]}, f"reentrain.tau: -1.0; {_TAU_VALID}"),
    ("tau_nan", {}, {"tau": float("nan"), "depth": [2.0, 3.2]}, f"reentrain.tau: nan; {_TAU_VALID}"),
    ("tau_inf", {}, {"tau": float("inf"), "depth": [2.0, 3.2]}, f"reentrain.tau: inf; {_TAU_VALID}"),
    ("tau_true", {}, {"tau": True, "depth": [2.0, 3.2]}, f"reentrain.tau: True; {_TAU_VALID}"),
    ("tau_string", {}, {"tau": "1h", "depth": [2.0, 3.2]}, f"reentrain.tau: '1h'; {_TAU_VALID}"),
    ("no_tau", {}, {"depth": [2.0, 3.2]}, f"reentrain.tau is required; {_TAU_VALID}"),
    ("no_depth", {}, {"tau": 3600.0}, f"reentrain.depth is required; {_DEPTH_VALID}"),
    ("empty", {}, {}, f"reentrain.tau is required; {_TAU_VALID}"),
    ("depth_reversed", {}, {"tau": 3600.0, "depth": [3.2, 2.0]},
     f"reentrain.depth: [3.2, 2.0]; {_DEPTH_VALID}"),
    ("depth_equal", {}, {"tau": 3600.0, "depth": [2.0, 2.0]},
     f"reentrain.depth: [2.0, 2.0]; {_DEPTH_VALID}"),
    ("depth_negative", {}, {"tau": 3600.0, "depth": [-0.1, 1]},
     f"reentrain.depth: [-0.1, 1.0]; {_DEPTH_VALID}"),
    ("depth_one", {}, {"tau": 3600.0, "depth": [2.0]}, f"reentrain.depth: [2.0]; {_DEPTH_VALID}"),
    ("depth_three", {}, {"tau": 3600.0, "depth": [1.0, 2.0, 3.0]},
     f"reentrain.depth: [1.0, 2.0, 3.0]; {_DEPTH_VALID}"),
    ("depth_scalar_nan", {}, {"tau": 3600.0, "depth": float("nan")},
     f"reentrain.depth: nan; {_DEPTH_VALID}"),
    ("depth_nan", {}, {"tau": 3600.0, "depth": [float("nan"), 3.2]},
     "reentrain.depth[0]: nan; valid: a finite number"),
    ("depth_false", {}, {"tau": 3600.0, "depth": [False, 2.0]},
     "reentrain.depth[0]: False; valid: a finite number"),
    ("depth_true", {}, {"tau": 3600.0, "depth": [1.0, True]},
     "reentrain.depth[1]: True; valid: a finite number"),
    ("unknown_key", {}, {"tau": 3600.0, "depth": [2.0, 3.2], "rate": 1.0},
     "reentrain: unknown key rate; valid: tau, depth"),
    ("not_a_mapping", {}, 1, "reentrain: 1; valid: a mapping with tau and depth"),
]


@pytest.mark.parametrize("name, changes, reentrain, message", _REENTRAIN_REFUSALS,
                         ids=[r[0] for r in _REENTRAIN_REFUSALS])
def test_reentrain_refusals(name, changes, reentrain, message, tmp_path):
    """Each refusal of ``reentrain`` from the configured entry (``load_config`` on a YAML config),
    naming the key and the valid values; nothing is written beside the config.

    Mutants: ``d1 > d2`` in place of ``d1 >= d2`` -> red (``[2, 2]`` accepted); the outcome check
    dropped -> red (``clamp_alive``); ``_unknown("reentrain.", ...)`` -> red (``reentrain.unknown
    key rate``); a boolean element taken by ``float()`` -> red (``[False, 2.0]`` accepted)."""
    section = _surfacing()
    section.update(changes)
    section["reentrain"] = reentrain
    with pytest.raises(ValueError) as exc:
        _load(tmp_path, {"buoyancy": section})
    assert str(exc.value) == f"modules.buoyancy: {message}"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.yaml"]


def test_reentrain_parse(tmp_path):
    """Accepted: ``{tau: 3600, depth: [2, 3.2]}`` (integers stored as floats), ``d1 = 0``, a
    tuple and NumPy reals through ``parse_config``.  ``reentrain: null`` is off: the module
    equals one without the key (its canonical config, declaration, constants and attributes).

    Mutant: ``reentrain: null`` refused as not a mapping -> red."""
    cfg = _load(tmp_path, {"buoyancy": _surfacing(reentrain={"tau": 3600, "depth": [2, 3.2]})})
    got = registry.resolve_config(cfg).modules[0].config["reentrain"]
    assert got == {"tau": 3600.0, "depth": [2.0, 3.2]}
    assert type(got["tau"]) is float and [type(d) for d in got["depth"]] == [float, float]
    cfg = _load(tmp_path, {"buoyancy": _surfacing(reentrain={"tau": 1, "depth": [0, 0.5]})},
                name="zero.yaml")
    assert registry.resolve_config(cfg).modules[0].config["reentrain"] == {
        "tau": 1.0, "depth": [0.0, 0.5]}

    inst = bu.Buoyancy.parse_config(_surfacing(reentrain={
        "tau": np.float32(3600.0), "depth": (np.int64(2), np.float64(3.2))}))
    assert inst.reentrain == (3600.0, 2.0, 3.2)
    assert [type(v) for v in inst.reentrain] == [float, float, float]
    assert inst.canonical_config()["reentrain"] == {"tau": 3600.0, "depth": [2.0, 3.2]}

    off = bu.Buoyancy.parse_config(_surfacing(reentrain=None))
    plain = bu.Buoyancy.parse_config(_surfacing())
    assert off.reentrain is None
    for method in ("canonical_config", "kernels", "rng_streams", "resources", "proposals",
                   "backward_policy", "_constants", "boundaries"):
        assert getattr(off, method)() == getattr(plain, method)(), method
    path = _yaml(tmp_path, {"buoyancy": _surfacing(reentrain=None)}, name="null.yaml")
    assert "reentrain: null" in path.read_text()
    cfg = load_config(str(path))
    assert registry.resolve_config(cfg).modules[0].config == plain.canonical_config()
    with_null, _ = _preflight(tmp_path, _surfacing(reentrain=None), n=2)
    without, _ = _preflight(tmp_path, _surfacing(), n=2)
    assert with_null.plan.attributes == without.plan.attributes
    assert with_null.plan.post is None and without.plan.post is None


@pytest.mark.parametrize("source", ["constant", "uniform", "seed_column"])
def test_reentrain_declaration(source, tmp_path):
    """With ``reentrain``: ``status.proposal`` among the writes, the proposal ``(ALIVE, NONE)``,
    the stream ``entrain`` (1) next to ``init_draw`` (0) of a drawing source, the ``post_step``
    kernel last with exactly its inputs and outputs, ``REFUSE`` backward, the key in the canonical
    config, ``tau``, ``d1``, ``d2`` among the run constants and the two attributes after
    ``buoyancy_w_sink_params``.  Without it, each of these as before re-entrainment existed.

    Mutants: ``entrain`` declared without ``reentrain`` -> red; the attributes written without
    it -> red."""
    columns = [[1e-3, 2e-3]]
    plain = bu.Buoyancy.parse_config(_surfacing(source))
    with_key = bu.Buoyancy.parse_config(_surfacing(source, reentrain=REENTRAIN))
    source_constants = {"constant": {"value": 1e-3}, "uniform": {"low": -1e-3, "high": 2e-3},
                        "seed_column": {}}[source]
    init_draw = {"init_draw": 0} if source == "uniform" else {}

    # without reentrain: the values before re-entrainment existed
    assert plain.resources().writes == frozenset({"velocity.vertical", "boundary.surface"})
    assert plain.proposals() == ()
    assert plain.rng_streams() == init_draw
    assert [k.hook for k in plain.kernels()] == ["init_particles", "vertical_velocity"]
    assert plain.backward_policy() is BackwardPolicy.REFUSE
    assert list(plain.canonical_config()) == ["w_sink", "surface_outcome", "bed_outcome", "guard"]
    assert plain._constants() == source_constants
    got, _ = _preflight(tmp_path, _surfacing(source), n=2, columns=columns)
    assert list(got.plan.attributes)[2:] == _ATTRIBUTE_KEYS
    assert got.plan.post is None
    assert got.modules[0].preflight.constants == source_constants

    # with reentrain
    assert with_key.resources().writes == frozenset({"velocity.vertical", "boundary.surface",
                                                     "status.proposal"})
    assert with_key.proposals() == ((1, 0),)
    assert with_key.rng_streams() == {**init_draw, "entrain": 1}
    assert with_key.kernels()[:2] == plain.kernels()
    assert with_key.kernels()[2:] == (KernelSpec("post_step", bu.reentrain, _REENTRAIN_INPUTS,
                                                 _REENTRAIN_OUTPUTS),)
    assert with_key.backward_policy() is BackwardPolicy.REFUSE
    assert with_key.canonical_config() == {**plain.canonical_config(),
                                           "reentrain": {"tau": 3600.0, "depth": [2.0, 3.2]}}
    assert with_key._constants() == {**source_constants, "tau": 3600.0, "d1": 2.0, "d2": 3.2}
    got, _ = _preflight(tmp_path, _surfacing(source, reentrain=REENTRAIN), n=2, columns=columns)
    keys = list(got.plan.attributes)[2:]
    assert keys == _ATTRIBUTE_KEYS[:4] + ["buoyancy_reentrain_tau_s",
                                          "buoyancy_reentrain_depth_m"] + _ATTRIBUTE_KEYS[4:]
    tau, depth = (got.plan.attributes[k] for k in keys[4:6])
    assert (tau, depth) == (3600.0, (2.0, 3.2))
    assert type(tau) is float and type(depth) is tuple and {type(d) for d in depth} == {float}
    assert got.plan.post is not None
    assert got.modules[0].preflight.constants == with_key._constants()

    # resolved from a YAML config
    resolved = registry.resolve_config(_load(tmp_path, {"buoyancy": _surfacing(
        source, reentrain=REENTRAIN)}, name="resolved.yaml"))
    m = resolved.modules[0]
    assert "status.proposal" in m.writes and m.optional["proposals"] == ((1, 0),)
    assert dict(m.rng_streams) == {**init_draw, "entrain": 1}
    assert m.backward is BackwardPolicy.REFUSE and resolved.needs_reasons
    # the run record holds the key (a resumed job with other values is refused)
    assert resolved.record["buoyancy"]["config"]["reentrain"] == {"tau": 3600.0,
                                                                  "depth": [2.0, 3.2]}
    # two shards (other particles, offsets and release steps): the same attributes
    section = _surfacing(source, reentrain=REENTRAIN)
    first, _ = _preflight(tmp_path, section, n=2, columns=columns, release_step=np.array([0, 3]))
    second, _ = _preflight(tmp_path, section, n=1, columns=[[5e-3]], particle_offset=2)
    assert first.plan.attributes == second.plan.attributes


def _entrain_pair(seed, real_id, pid, g, stream=1):
    return kelp_ops.rng_uniform_pair(seed, real_id, pid, g, kelp_ops.comp_code(0, stream, 32))


#: the draw key of the table rows: (seed, real_id, pid, g)
_TABLE_KEY = (12345, 2, 1007, 40)


def _table_rows():
    """``(inputs, (status, reason, z or None))``: ownership, the probability bracket and the
    clip of the depth interval, at the draw key :data:`_TABLE_KEY`."""
    seed, real_id, pid, g = _TABLE_KEY
    u1, u2 = _entrain_pair(*_TABLE_KEY)
    dt = 600.0
    sure = dt / 50.0                         # p = 1 - exp(-50) = 1 to double precision
    rows = []

    def row(status0, reason0, tau, *, z_top=0.0, z_bot=50.0, d1=2.0, d2=3.2):
        return (status0, reason0, z_top, z_bot, dt, tau, d1, d2, seed, real_id, pid, g, 32)

    for status0 in (1, 2, 6, 7):
        for reason0 in range(5):
            fire = (status0, reason0) == (6, 3)
            rows.append((row(status0, reason0, sure),
                         (1 if fire else 0, 0, 2.0 + (3.2 - 2.0) * u2 if fire else None)))
    # tau with p just above u1 (fires) and just below (does not)
    for target, fire in ((u1 + 1e-6, True), (u1 - 1e-6, False)):
        tau = dt / -math.log1p(-target)
        assert (u1 < 1.0 - math.exp(-dt / tau)) is fire
        rows.append((row(6, 3, tau), (1, 0, 2.0 + (3.2 - 2.0) * u2) if fire else (0, 0, None)))
    # the depth interval clipped to the column
    for z_top, z_bot, d1, want in ((0.0, 50.0, 2.0, 2.0 + (3.2 - 2.0) * u2),
                                   (0.0, 2.5, 2.0, 2.0 + (2.5 - 2.0) * u2),
                                   (0.0, 1.0, 2.0, 1.0),
                                   (1.0, 50.0, 0.0, 1.0 + (3.2 - 1.0) * u2),
                                   (0.0, 0.0, 2.0, 0.0)):
        rows.append((row(6, 3, sure, z_top=z_top, z_bot=z_bot, d1=d1), (1, 0, want)))
    return rows


def test_reentrain_kernel_table(tmp_path):
    """The Python reference of ``reentrain`` row by row: it fires exactly for ``SURFACED`` with
    ``SURFACE_HIT`` at the step start when ``p = 1`` to double precision; with ``tau`` chosen so
    that ``p = 1 - exp(-dt/tau)`` lies just above or just below the draw ``u1`` (stream
    ``entrain`` = 1, code ``(1 << 16) | 32``) it fires or not; the depth is ``d1' + (d2' -
    d1')·u2`` with ``d1' = clip(d1, z_top, z_bot)`` and ``d2' = clip(d2, d1', z_bot)``; the reason
    is always 0.  The compiled ``post_step`` driver equals the reference on random particles and
    keys, the depth NaN where nothing is proposed.

    Mutants (each red on a row): ownership by the status alone -> ``(6, 0)``; ownership by
    exclusion ``reason0 != 4`` -> ``(6, 0)``, ``(6, 1)``, ``(6, 2)``; ``p = dt/tau`` -> the
    bracket row below ``u1``; ``b = d2`` -> the ``z_bot = 2.5`` row; no clip -> the ``z_bot = 1``
    row; stream 0 in place of 1 -> a bracket row."""
    assert kelp_ops.comp_code(0, 1, bu.MODULE_ID) == (1 << 16) | 32 == 65568
    u1, u2 = _entrain_pair(*_TABLE_KEY)
    assert 0.05 < u1 < 0.95 and 0.0 < u2 < 1.0
    # the stream-0 draw of the same key lies outside the bracket
    assert abs(_entrain_pair(*_TABLE_KEY, stream=0)[0] - u1) > 1e-6
    for inputs, (status, reason, z) in _table_rows():
        got = bu.reentrain(*inputs)
        assert got[:2] == (status, reason), (inputs, got)
        if z is not None:
            assert got[2] == z, (inputs, got, z)
        assert math.isfinite(got[2])

    # the compiled driver against the reference
    from kelp.backends.numba.driver_gen import bind_kernel
    from kelp.backends.numba.hook_drivers import PostDriver, constant_key, layout_of
    spec = bu.Buoyancy.parse_config(_surfacing(reentrain=REENTRAIN)).kernels()[2]
    kernel = bind_kernel(spec, 32)
    layout = layout_of([kernel], "post_step")
    driver = PostDriver([kernel], layout, folder=tmp_path / "post")
    rng = np.random.default_rng(11)
    n = 2000
    status0 = rng.choice(np.array([1, 6, 6, 6, 7], np.int8), n)
    reason0 = rng.choice(np.array([0, 3, 3, 4], np.int8), n)
    z_bot = np.ascontiguousarray(rng.choice([0.5, 1.0, 2.5, 2.9, 50.0], n))
    release_g = rng.integers(0, 10, n).astype(np.uint64)
    mask = rng.random(n) < 0.9
    for seed, real_id, g, pid_offset, z_top, (tau, d1, d2) in (
            (12345, 2, 40, 1000, 0.0, (900.0, 2.0, 3.2)),
            (2 ** 64 - 1, 0, 2 ** 40, 2 ** 63, 1.0, (60.0, 0.0, 3.2))):
        consts = {constant_key(32, k): v for k, v in {"tau": tau, "d1": d1, "d2": d2}.items()}
        (s, r, z), = driver(mask, status0=status0, reason0=reason0, status=status0.copy(),
                            reason=reason0.copy(), z_top=z_top, z_bot=z_bot,
                            release_g=release_g, pid_offset=pid_offset, seeds=[seed], g=g,
                            real_id=real_id, t=0.0, dt=600.0, time_dir=1.0,
                            consts=np.array([consts[k] for k in layout.constants]), particle={})
        want = [bu.reentrain(int(status0[i]), int(reason0[i]), z_top, float(z_bot[i]), 600.0,
                             tau, d1, d2, seed, real_id, pid_offset + i, g, 32) if mask[i]
                else (0, 0, math.nan) for i in range(n)]
        want_s = np.array([w[0] for w in want], np.int8)
        want_z = np.array([w[2] if w[0] else math.nan for w in want])
        assert 0 < int(want_s.sum()) < n
        np.testing.assert_array_equal(s, want_s)
        np.testing.assert_array_equal(r, np.zeros(n, np.int8))
        assert z.tobytes() == want_z.tobytes()


def test_reentrain_codes_match_the_api():
    """The literals of ``reentrain`` are the ``kelp.api`` codes: the ownership test ``status0 ==
    SURFACED`` and ``reason0 == SURFACE_HIT``, the proposal ``ALIVE`` (else ``NO_CHANGE`` = 0) and
    the reason ``NONE``; the module's ``proposals()`` is ``((ALIVE, NONE),)``."""
    import ast
    import inspect
    import textwrap
    from kelp.engine.status import NO_CHANGE
    tree = ast.parse(textwrap.dedent(inspect.getsource(bu.reentrain)))
    compared = {node.left.id: node.comparators[0].value for node in ast.walk(tree)
                if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name)
                and isinstance(node.comparators[0], ast.Constant)}
    assert compared == {"status0": int(ParticleStatus.SURFACED),
                        "reason0": int(FailureReason.SURFACE_HIT)}
    returned = [node.value for node in ast.walk(tree) if isinstance(node, ast.Return)]
    assert len(returned) == 1 and isinstance(returned[0], ast.Tuple)
    status, reason, _ = returned[0].elts
    assert status.func.attr == "select"
    assert [a.value for a in status.args[1:]] == [int(ParticleStatus.ALIVE), NO_CHANGE]
    assert reason.value == int(FailureReason.NONE)
    module = bu.Buoyancy.parse_config(_surfacing(reentrain=REENTRAIN))
    assert module.proposals() == ((int(ParticleStatus.ALIVE), int(FailureReason.NONE)),)


def test_reentrain_backward_refused(tmp_path):
    """A backward 3-D run with ``reentrain`` is refused with the ``to_surfaced`` outcome message
    (the outcome check comes before the proposals rule); a forward 2-D run with the same section
    keeps the capability message of the ``buoyancy_2d`` row, not the message of a ``post_step``
    kernel in a 2-D run; a backward 2-D run gets the proposals message.

    Mutant: the 2-D refusal of a ``post_step`` kernel checked before the capability rows -> red
    (the forward 2-D case)."""
    section = _surfacing(reentrain=REENTRAIN)
    with pytest.raises(ValueError) as exc:
        _load(tmp_path, {"buoyancy": section}, time_dir=-1.0)
    assert str(exc.value) == ("modules.buoyancy: the surface outcome to_surfaced cannot run "
                              "backward (an absorbing outcome is not time-reversible); valid: "
                              "clamp_alive at both boundaries in a backward run")
    with pytest.raises(ValueError) as exc:
        _load(tmp_path, {"buoyancy": section}, three_d=False, name="2d.yaml")
    assert str(exc.value).endswith("row 'buoyancy_2d': buoyancy needs a 3-D run "
                                   "(mode.Fdrift3D: true)"), str(exc.value)
    assert "post_step" not in str(exc.value)
    with pytest.raises(ValueError) as exc:
        _load(tmp_path, {"buoyancy": section}, three_d=False, time_dir=-1.0, name="2d_bwd.yaml")
    assert str(exc.value) == ("modules.buoyancy: the status proposals alive/none cannot run "
                              "backward (a proposed status change is not time-reversible); "
                              "valid: a forward run")


def test_reentrain_kelp_info(tmp_path, capsys, monkeypatch):
    """``kelp info`` on a configured run with ``reentrain`` prints the module block with its
    proposal, the failure-reason line, the attributes line with the two re-entrainment
    attributes and the driver folder; the run writes the two attributes into the trajectory
    store and its three drivers (init, column step, ``post_step``) beside the run.

    Mutant: the attributes omitted -> red."""
    from tests.test_modules_run import _global_attrs
    from kelp.tracking import run_tracking
    monkeypatch.delenv("KELP_GENERATED_DIR")        # the drivers beside the run
    mesh, data = cm.column_files(tmp_path / "data", Z5)
    section = _surfacing(reentrain=REENTRAIN)
    cfg = cm.column_config(tmp_path / "run", mesh, data, cm.seed_rows([2.0, 20.0]), dt=600.0,
                           n_steps=2, modules={"buoyancy": section})
    rc, out, err = _info(cfg, capsys)
    assert rc == 0, err
    lines = out.splitlines()
    for line in ("      proposals:     alive/none",
                 "    failure reasons: tracked (the modules need them)",
                 "      outcomes:      surface to_surfaced, bottom clamp_alive"):
        assert line in lines, (line, out)
    attributes = [ln for ln in lines if ln.startswith("  Attributes:")]
    assert len(attributes) == 1
    assert ("buoyancy_w_sink_params = (0.001), buoyancy_reentrain_tau_s = 3600, "
            "buoyancy_reentrain_depth_m = (2, 3.2), buoyancy_n_sub = 1") in attributes[0]
    assert [ln for ln in lines if ln.startswith("  Driver folder:")] == [
        f"  {'Driver folder:':<19}{tmp_path / 'run' / 'kelp_generated'}"]
    assert not (tmp_path / "run" / "kelp_generated").exists()

    run_tracking(load_config(str(cfg)))
    stored = _global_attrs(tmp_path / "run" / "out.nc")
    assert float(stored["buoyancy_reentrain_tau_s"]) == 3600.0
    assert np.atleast_1d(stored["buoyancy_reentrain_depth_m"]).tolist() == [2.0, 3.2]
    drivers = sorted(p.name for p in (tmp_path / "run" / "kelp_generated").iterdir()
                     if p.suffix == ".py")
    assert len(drivers) == 3, drivers
