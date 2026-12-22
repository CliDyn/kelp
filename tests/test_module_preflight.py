"""The preflight of physics modules: the sub-steps of the vertical column step,
the guards and their warnings, the ``A_z`` curvature bound, the thinnest
layer, the seed columns, the global attributes, the refusals before any
output, the direct-API refusal of modules without a preflight, and the run
folder of the generated drivers.

The functions of :mod:`kelp.engine.preflight` are called directly, on
contexts from :func:`~kelp.engine.preflight.build_context` with configurations
read by ``load_config`` and synthetic meshes.  Each test names the mutant of
the source that turns it red.

The curvature numbers are those of the published profiles: Visser (1997)
``A_z = 1e-3 + 6e-3·d·exp(-0.5·d)`` and Nordam et al. (2019, Eq. 17)
``0.00636·x·exp(-(0.088·x)^1.54)``, ``x = 1.3 + d``.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from kelp.api import KernelSpec, OuterGuard, Preflight
from kelp.core.config import load_config
from kelp.core.mesh import Mesh, build_node_to_elems
from kelp.core.release import read_seed_column
from kelp.engine import capabilities, registry
from kelp.engine import preflight as pre
from tests import _physics_column as phys
from tests._module_column import ColumnEcho, Sinker
from tests._module_probe import Echo, Outcomes, Probe, make_module

ROOT = Path(__file__).resolve().parents[1]
#: z-levels of the 10 m test column, 0.5 m apart
Z10 = np.arange(0.0, 10.0 + 1e-9, 0.5)
UNPREFLIGHTED = ("modules that need a preflight: call kelp.engine.preflight.preflight_modules "
                 "first; valid: modules=preflight_modules(...)")
KICK = {"enabled": True, "az_enabled": True, "az_const": 1.0e-3}


# --- test modules ------------------------------------------------------------------------------

class OuterSinker(Sinker):
    """A sinker whose ``guard_warn`` setting is an outer-step guard (``dt_max``) instead."""
    name = "outer_sinker"
    module_id = 47

    def preflight(self, context):
        guards = (OuterGuard("layer crossing", self.guard_warn),) if self.guard_warn else ()
        return Preflight(n_sub=self.n_sub, outer_guards=guards, constants={"w": self.w})

    def attributes(self, preflight, run):
        return {}


class ConstSinker(Sinker):
    """A sinker whose run constants are the class attribute ``CONSTS`` (patched by a test)."""
    name = "const_sinker"
    module_id = 48
    CONSTS: dict = {}

    def preflight(self, context):
        return Preflight(constants=type(self).CONSTS)

    def attributes(self, preflight, run):
        return {}


class AttrModule(Echo):
    """Returns its setting ``value`` (a mapping) as its attributes; lists become tuples."""
    name = "attr"
    module_id = 49

    def attributes(self, preflight, run):
        return {k: tuple(v) if isinstance(v, list) else v for k, v in (self.value or {}).items()}


def _term_only():
    return make_module("term_only", 50, props=("w_col",), writes=("velocity.vertical",),
                       kernels=(KernelSpec("vertical_velocity", phys.w_term, ("w_col", "time_dir"),
                                           ("dw",)),))


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with the test modules of this file; restored after the test."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    for cls in (Sinker, ColumnEcho, Outcomes, Probe, OuterSinker, ConstSinker, AttrModule):
        registry.register_module(cls)
    registry.register_module(_term_only())
    return monkeypatch


# --- helpers -------------------------------------------------------------------------------------

def _mesh(depth=10.0, *, z_levels=Z10, sigma=None):
    """The 3x3 node test mesh with the bed ``depth`` (a number or one per node) and z-levels
    (or, with ``sigma``, sigma interfaces)."""
    xs = ys = np.array([4.0, 5.0, 6.0])
    gx, gy = np.meshgrid(xs, ys)
    lon, lat = gx.ravel(), gy.ravel()
    elems = []
    for j in range(2):
        for i in range(2):
            n0 = 3 * j + i
            elems += [[n0, n0 + 1, n0 + 3], [n0 + 1, n0 + 4, n0 + 3]]
    elem_nodes = np.array(elems, dtype=np.int32)
    n2e, n2e_count = build_node_to_elems(9, elem_nodes)
    vertical = "sigma" if sigma is not None else "zlevel"
    levels = np.asarray(sigma if sigma is not None else z_levels, dtype=np.float64)
    return Mesh(name="grid", nodes_lon=lon, nodes_lat=lat,
                depth=np.broadcast_to(np.asarray(depth, dtype=np.float64), (9,)).copy(),
                elem_nodes=elem_nodes,
                elem_center_lon=np.array([lon[e].mean() for e in elem_nodes]),
                elem_center_lat=np.array([lat[e].mean() for e in elem_nodes]),
                node_to_elems=n2e, node_to_elems_count=n2e_count, sigma=levels,
                vertical_coord=vertical)


def _config(tmp_path, modules=None, *, three_d=True, diffusion=None, mesh_type="fesom2",
            n_pulses=1, inicloud=None, name="config.yaml"):
    doc = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d, "time_dir": 1.0},
           "mesh": {"type": mesh_type}, "numerics": {"integrator": "euler"},
           "data": {}, "time": {"n_pulses": n_pulses}}
    if diffusion is not None:
        doc["numerics"]["diffusion"] = diffusion
    if inicloud is not None:
        doc["data"]["inicloud"] = str(inicloud)
    if modules is not None:
        doc["modules"] = modules
    path = tmp_path / name
    path.write_text(yaml.safe_dump(doc))
    return load_config(str(path))


def _context(cfg, mesh=None, *, dt=600.0, seed_path=None, n_particles=4, first_record=None,
             release_step=None, particle_offset=0):
    return pre.build_context(
        cfg, _mesh() if mesh is None else mesh, dt=dt, time_dir=1.0, integrator="euler",
        time_units="seconds since 2000-01-01", calendar="standard", t_first=0.0,
        t_last=10 * dt, n_particles=n_particles, particle_offset=particle_offset,
        release_step=release_step, seed_path=seed_path, first_record=first_record)


def _preflight(tmp_path, modules, *, dt=600.0, three_d=True, diffusion=None, mesh=None,
               seed_path=None, first_record=None, n_pulses=1, mesh_type="fesom2",
               particle_offset=0):
    """``(preflighted modules, warning texts)`` of a configuration with ``modules``."""
    cfg = _config(tmp_path, modules, three_d=three_d, diffusion=diffusion, mesh_type=mesh_type,
                  n_pulses=n_pulses, inicloud=seed_path)
    resolved = registry.resolve_config(cfg)
    ctx = _context(cfg, mesh, dt=dt, seed_path=seed_path, first_record=first_record,
                   particle_offset=particle_offset)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = pre.preflight_modules(resolved, ctx, diffusion=cfg.numerics.diffusion)
    return got, [str(w.message) for w in caught if w.category is UserWarning]


def _visser(d):
    return 1e-3 + 6e-3 * d * np.exp(-0.5 * d)


def _nordam(d):
    x = 1.3 + d
    return 0.00636 * x * np.exp(-(0.088 * x) ** 1.54)


def _reference_curvature(az, z, depth, f, dt_sub=None):
    """The curvature bound by plain loops, written from the rule's text."""
    entries = []
    for n in range(az.shape[1]):
        for k in range(1, len(z) - 1):
            if not z[k + 1] <= depth[n]:
                continue
            s_lo = (az[k, n] - az[k - 1, n]) / (z[k] - z[k - 1])
            s_hi = (az[k + 1, n] - az[k, n]) / (z[k + 1] - z[k])
            c = (s_hi - s_lo) / (0.5 * ((z[k + 1] - z[k]) + (z[k] - z[k - 1])))
            if math.isfinite(c):
                entries.append(abs(c))
    nonzero = [c for c in entries if c > 0.0]
    if not nonzero:
        return math.inf, math.inf, 0.0
    ts = 1.0 / max(nonzero)
    share = 0.0 if dt_sub is None else sum(dt_sub * c > f for c in entries) / len(entries)
    return ts, f * ts, share


# --- 1. N_sub ------------------------------------------------------------------------------------

@pytest.mark.parametrize("settings, diffusion, expected, no_effect", [
    ({}, {**KICK, "az_dt_sub_max": 200.0}, 3, False),
    ({}, {**KICK, "az_dt_sub_max": 250.0}, 3, False),           # 2.4: ceil, never round
    ({"guard_set": 7.0}, None, 86, False),
    ({"guard_set": 250.0}, None, 3, False),
    ({"n_sub": 5}, None, 5, False),
    ({"n_sub": 2, "guard_set": 7.0}, {**KICK, "az_dt_sub_max": 200.0}, 86, False),
    ({}, {"az_dt_sub_max": 200.0}, 1, True),                       # the kick off: no effect
    ({}, {"az_guard_f": 0.5}, 1, True),
], ids=["kick-200", "kick-250", "set-7", "set-250", "module-5", "largest", "key-kick-off",
        "f-kick-off"])
def test_n_sub(sandbox, tmp_path, settings, diffusion, expected, no_effect):
    """``N_sub = max(1, N_Az, every module's n_sub, ceil(|dt| / dt_sub_max) of each "set"
    guard)`` at ``dt = 600``, ``N_Az = ceil(|dt| / az_dt_sub_max)`` only with the kick; a key set
    with the kick off has no effect and says so in one line.

    Mutants: ``round`` for ``ceil`` -> red (``kick-250``, ``set-250``: 2); the key used with the
    kick off -> red (``key-kick-off``: 3)."""
    got, warned = _preflight(tmp_path, {"sinker": settings}, diffusion=diffusion)
    plan = got.plan
    assert plan.n_sub == expected
    assert plan.dt_sub == 600.0 / expected
    assert plan.runs and plan.active
    assert plan.kick == bool(diffusion and diffusion.get("az_enabled"))
    text = ("numerics.diffusion.az_dt_sub_max / az_guard_f: no effect in this run (the A_z kick "
            "is off)")
    assert (text in warned) == no_effect
    assert (f"  warning: {text}" in plan.lines) == no_effect
    assert plan.lines[0] == (f"  Column step:       N_sub {expected}, "
                             f"dt_sub {600.0 / expected:g} s, "
                             + ("the A_z kick and " if plan.kick else "")
                             + "1 vertical velocity term")
    assert got.modules[0].preflight.n_sub == settings.get("n_sub", 1)


# --- 2. the guards' warnings ---------------------------------------------------------------------

@pytest.mark.parametrize("w, need", [(0.01, 3), (0.25, 60), (200.0 / 86400.0, None)],
                         ids=["0.01", "0.25", "200 m per day"])
def test_guard_warnings_g6(sandbox, tmp_path, w, need):
    """The layer-crossing guard ``c_w·Δz / |w|`` with ``c_w = 0.5``, ``Δz = 5 m`` at ``dt = 600``:
    250 s, 10 s and 1080 s; the "warn" guard names ``N_sub`` 3, 60 and nothing (1080 s >= 600 s);
    the run keeps ``N_sub = 1``.

    Mutant: ``floor`` for ``ceil`` in the warning -> red (2 for 3)."""
    bound = 0.5 * 5.0 / w
    got, warned = _preflight(tmp_path, {"sinker": {"w": w, "guard_warn": bound}})
    assert got.plan.n_sub == 1
    guard = [t for t in warned if "sinker_warn" in t]
    if need is None:
        assert guard == []
        return
    assert guard == [f"modules.sinker: the sub-step guard 'sinker_warn' needs dt_sub <= "
                     f"{bound:g} s; the run's dt_sub is 600 s; N_sub = {need} satisfies it"]
    assert f"  warning: {guard[0]}" in got.plan.lines


def test_outer_guard_warning(sandbox, tmp_path):
    """An outer-step guard of 250 s at ``dt = 600`` names ``dt = 250``; at ``dt = 200`` it is
    silent; more sub-steps do not satisfy it (``N_sub`` stays 1).

    Mutant: the outer guard compared with ``dt_sub`` -> red (silent at ``N_sub`` 3)."""
    got, warned = _preflight(tmp_path, {"outer_sinker": {"guard_warn": 250.0, "n_sub": 3}})
    assert warned == ["modules.outer_sinker: the outer-step guard 'layer crossing' needs |dt| <= "
                      "250 s; the run's dt is 600 s; dt = 250 s satisfies it (more sub-steps do "
                      "not)"]
    assert got.plan.n_sub == 3
    _, warned = _preflight(tmp_path, {"outer_sinker": {"guard_warn": 250.0}}, dt=200.0)
    assert warned == []


# --- 3. the A_z curvature bound ------------------------------------------------------------------

def test_curvature_bound(sandbox, tmp_path):
    """``min 1/|A''|`` over the wet interior interfaces: 241.9 s for Visser's profile on 0.5 m
    interfaces of a 10 m column (bound 2.42 s at ``f = 0.01``), 1122.0 s for Nordam's on 1 m
    interfaces of 50 m; infinite for a constant ``A_z``; the surface interface and the interfaces
    at or below the bed never enter; the violating share at ``dt_sub = 300``.

    Mutants: the surface interface counted -> red (53.5 s); ``0.5·(Δz_k + Δz_{k+1})`` -> red
    (the uneven grid); an interface counted when its upper segment is wet (``z_levels[k] <=
    depth``) -> red (the partial bottom layer: the fill enters)."""
    az = _visser(Z10)[:, None]
    ts, bound, share = pre.az_curvature_bound(az, Z10, np.array([10.0]), 0.01)
    assert abs(ts - 241.9) < 0.05 and abs(bound - 2.419) < 0.0005 and share == 0.0
    z50 = np.arange(0.0, 50.0 + 1e-9, 1.0)
    ts, _, _ = pre.az_curvature_bound(_nordam(z50)[:, None], z50, np.array([50.0]), 0.01)
    assert abs(ts - 1122.0) < 0.05
    # constant A_z: no curvature at all
    assert pre.az_curvature_bound(np.full((21, 2), 1e-3), Z10, np.array([10.0, 10.0]),
                                  0.01, 300.0) == (math.inf, math.inf, 0.0)
    # a kink at 8 m dominates a 10 m column; a bed at 7 m leaves it out (and the fill below it)
    kinked = _visser(Z10) + 0.05 * np.maximum(Z10 - 8.0, 0.0)
    deep = pre.az_curvature_bound(kinked[:, None], Z10, np.array([10.0]), 0.01)
    assert deep == pytest.approx(_reference_curvature(kinked[:, None], Z10, [10.0], 0.01))
    assert 9.9 < deep[0] < 10.0                   # 1/(0.05/0.5 + the profile's own curvature)
    filled = np.where(Z10 > 7.5, np.nan, kinked)[:, None]
    shallow = pre.az_curvature_bound(filled, Z10, np.array([7.0]), 0.01)
    assert shallow == pytest.approx(_reference_curvature(filled, Z10, [7.0], 0.01))
    assert abs(shallow[0] - 241.9) < 0.05
    # the share at dt_sub = 300 s, counted here; two nodes, two beds, an uneven grid
    z = np.array([0.0, 1.0, 3.0, 6.0, 7.0, 10.0, 12.0])
    two = np.stack([_visser(z), _nordam(z)], axis=1)
    depth = np.array([12.0, 7.0])
    for f in (0.01, 1.0):
        got = pre.az_curvature_bound(two, z, depth, f, 300.0)
        want = _reference_curvature(two, z, depth, f, 300.0)
        assert got == pytest.approx(want, rel=1e-13)
    partial = pre.az_curvature_bound(az, Z10, np.array([10.0]), 1.0, 300.0)
    assert partial == pytest.approx(_reference_curvature(az, Z10, [10.0], 1.0, 300.0), rel=1e-13)
    assert 0.0 < partial[2] < 1.0
    # a partial bottom layer: the bed at 7.8 m between the interfaces 7.5 and 8.0 m, a large
    # finite fill from 8.0 m down; the interface at 7.5 m (its lower segment reaches below the
    # bed) enters neither the timescale nor the share, so the result is that of a column whose
    # interfaces end at 7.5 m
    fill = np.where(Z10 >= 8.0, 1.0e3, _visser(Z10))[:, None]
    above = Z10 <= 7.5
    cut = pre.az_curvature_bound(fill[above], Z10[above], np.array([7.8]), 1.0, 300.0)
    got = pre.az_curvature_bound(fill, Z10, np.array([7.8]), 1.0, 300.0)
    assert got == cut
    assert got == pytest.approx(_reference_curvature(fill, Z10, [7.8], 1.0, 300.0), rel=1e-13)
    assert abs(got[0] - 241.9) < 0.05 and 0.0 < got[2] < 1.0


@pytest.mark.parametrize("key, value", [("az_guard_f", 0.0), ("az_guard_f", 1.5),
                                        ("az_guard_f", math.inf), ("az_guard_f", math.nan),
                                        ("az_dt_sub_max", math.inf), ("az_dt_sub_max", math.nan),
                                        ("az_dt_sub_max", 0.0), ("az_dt_sub_max", -5.0)])
def test_curvature_keys_refused_when_active(sandbox, tmp_path, key, value):
    """The two keys are range-checked (finiteness first) only when the column step is active:
    refused with the kick in a 3-D ``Sinker`` run, any value accepted in a 2-D ``Sinker`` run and
    a 3-D ``Probe`` run.

    Mutant: ``x > 0`` without ``math.isfinite`` -> red (``az_dt_sub_max: inf`` accepted)."""
    valid = ("a finite number > 0 (s), or null" if key == "az_dt_sub_max"
             else "a finite number in (0, 1], or null")
    with pytest.raises(ValueError) as err:
        _preflight(tmp_path, {"sinker": {}}, diffusion={**KICK, key: value})
    assert str(err.value) == f"numerics.diffusion.{key}: {value!r}; valid: {valid}"
    for modules, three_d in (({"sinker": {}}, False), ({"probe": {}}, True)):
        got, _ = _preflight(tmp_path, modules, three_d=three_d,
                            diffusion=({key: value} if not three_d else {**KICK, key: value}))
        assert not got.plan.active and got.plan.attributes.get("column_n_sub") is None


def test_curvature_in_preflight(sandbox, tmp_path):
    """With the kick and an ``A_z`` field the first record is read once: the attributes carry its
    ``min_timescale`` and ``bound``, ``f`` defaults to 0.01, and a violated bound warns naming the
    ``az_dt_sub_max`` and the ``N_sub`` that keep it; ``az_const`` computes nothing and prints no curvature line."""
    calls = []

    def first():
        calls.append(1)
        return SimpleNamespace(az=np.repeat(_visser(Z10)[:, None], 9, axis=1))

    got, warned = _preflight(tmp_path, {"sinker": {}}, diffusion={**KICK, "var_az": "Kv"},
                             first_record=first)
    plan = got.plan
    assert calls == [1]
    ts, bound, share = plan.curvature
    assert abs(ts - 241.9) < 0.05 and bound == 0.01 * ts and share > 0.0
    assert plan.attributes["column_az_curvature_timescale_s"] == ts
    assert plan.attributes["column_az_dt_sub_bound_s"] == bound
    assert plan.attributes["column_az_guard_f"] == 0.01
    # the step to take, two digits of the bound (2.4187 s)
    assert len(warned) == 1 and "numerics.diffusion.az_dt_sub_max: 2.4 (N_sub = 250 " in warned[0]
    assert any(line.startswith("  A_z curvature:") for line in plan.lines)
    got, warned = _preflight(tmp_path, {"sinker": {}}, diffusion=KICK, first_record=first)
    assert got.plan.curvature is None and calls == [1] and warned == []
    assert not any("curvature" in line for line in got.plan.lines)
    assert "column_az_curvature_timescale_s" not in got.plan.attributes


# --- 4. the thinnest layer -----------------------------------------------------------------------

def test_dz_min(tmp_path):
    """Full layers only: z-levels 0, 5, 10, 20, 50 with the deepest bed 50 give 5; the range
    ``[10, 50]`` gives 10; a bed 0.3 m below the 20 m interface everywhere still gives 5 (the
    partial layer counts with its full 30 m); sigma interfaces with ``Δσ`` 0.1 and 0.05 and the
    median wet depth 20 give 1.0, also through ``build_context`` on a sigma mesh.

    Mutants: the partial layer counted by its wet part -> red (0.3); ``build_context`` not
    binding ``mesh.sigma`` -> red (the sigma call refused)."""
    z = np.array([0.0, 5.0, 10.0, 20.0, 50.0])
    assert pre.dz_min("z_level", z, np.array([50.0, 30.0]), 0.0, 50.0) == 5.0
    assert pre.dz_min("z_level", z, np.array([50.0]), 10.0, 50.0) == 10.0
    assert pre.dz_min("z_level", z, np.full(4, 20.3), 15.0, 50.0) == 10.0
    assert pre.dz_min("z_level", z, np.full(4, 20.3), 0.0, 50.0) == 5.0
    assert pre.dz_min("z_level", z, np.full(4, 20.3), 20.0, 50.0) == 30.0
    assert pre.dz_min("z_level", z, np.array([4.0]), 10.0, 50.0) == math.inf
    sigma = np.array([0.0, 0.1, 0.15, 1.0])
    depth = np.array([20.0, 20.0, 0.0, 10.0, 30.0, 20.0, -1.0, 25.0, 15.0])
    assert pre.dz_min("sigma", None, depth, 0.0, 1.0, sigma=sigma) == pytest.approx(1.0)
    cfg = _config(tmp_path, None, mesh_type="fesomc")
    ctx = _context(cfg, _mesh(depth, sigma=sigma))
    assert ctx.z_levels is None and ctx.vertical == "sigma"
    assert ctx.dz_min(0.0, 30.0) == pytest.approx(1.0)
    zctx = _context(_config(tmp_path, None), _mesh(np.full(9, 20.3), z_levels=z))
    assert zctx.dz_min(0.0, 50.0) == 5.0


# --- 5. seed columns -----------------------------------------------------------------------------

SEED_TEXT = ("# lon lat depth release_sec weight cluster w_a x w_b\n"
             "4.5 4.6 10 0 1 0 0.001 7 0.002\n"
             "\n"
             "# a comment line\n"
             "4.7 4.8 20 0 1 0 0.003 7 0.004  # a trailing comment\n"
             "5.1 5.2 30 0 1 0 0.005 7 0.006\n"
             "5.3 5.4 40 0 1 0 0.007 7 0.008\n")


def test_seed_column(sandbox, tmp_path):
    """Columns 7 and 9 read per data row and tiled for ``n_pulses: 2``; a row without column 9
    refused naming the file, the line (comment lines counted) and the column; ``nan`` refused; a
    shard of ``split_seeds.py`` keeps the columns; without a seed file ``n_particles = 0`` and
    ``seed_column(7)`` refuses.

    Mutant: ``np.loadtxt`` in ``read_seed_column`` -> red (the message names no line)."""
    seeds = tmp_path / "seeds.dat"
    seeds.write_text(SEED_TEXT)
    np.testing.assert_array_equal(read_seed_column(str(seeds), 7), [0.001, 0.003, 0.005, 0.007])
    np.testing.assert_array_equal(read_seed_column(str(seeds), 9), [0.002, 0.004, 0.006, 0.008])
    cfg = _config(tmp_path, None, n_pulses=2, inicloud=seeds)
    ctx = _context(cfg, seed_path=str(seeds), n_particles=8)
    assert ctx.n_particles == 8
    np.testing.assert_array_equal(ctx.seed_column(9), [0.002, 0.004, 0.006, 0.008] * 2)
    ragged = tmp_path / "ragged.dat"
    ragged.write_text(SEED_TEXT.replace("5.1 5.2 30 0 1 0 0.005 7 0.006",
                                        "5.1 5.2 30 0 1 0 0.005 7"))
    with pytest.raises(ValueError) as err:
        read_seed_column(str(ragged), 9)
    assert str(err.value) == (f"seed file {str(ragged)!r}: line 6 has 8 columns, no column 9; "
                              "valid: at least 9 columns on every row")
    bad = tmp_path / "nan.dat"
    bad.write_text(SEED_TEXT.replace("0.003 7 0.004", "nan 7 0.004"))
    with pytest.raises(ValueError, match=r"line 5: column 7: 'nan' is not finite"):
        read_seed_column(str(bad), 7)
    sys.path.insert(0, str(ROOT / "utils"))
    try:
        import split_seeds
    finally:
        sys.path.remove(str(ROOT / "utils"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)      # the tool's note on sharded runs
        shards = split_seeds.split_seeds(seeds, 2, outdir=tmp_path / "shards")
    joined = np.concatenate([read_seed_column(str(p), 9) for p in shards])
    np.testing.assert_array_equal(joined, read_seed_column(str(seeds), 9))
    for missing in (None, str(tmp_path / "absent.dat")):
        ctx = _context(cfg, seed_path=missing, n_particles=8)
        assert ctx.n_particles == 0 and ctx.release_step.shape == (0,)
        with pytest.raises(ValueError) as err:
            ctx.seed_column(7)
        assert str(err.value) == ("seed_column_7: the run has no seed file (data.inicloud is "
                                  "empty or the file does not exist); valid: a seed file with at "
                                  "least 7 columns")


# --- 6. attributes -------------------------------------------------------------------------------

def test_attributes(sandbox, tmp_path):
    """``column_n_sub`` and ``column_dt_sub_s`` exactly when the column step runs; the ``A_z``
    ones with the kick (``column_az_dt_sub_max_s`` only when set); each module's
    ``<module>_*``; nothing for a 3-D outcome module without kick or term."""
    got, _ = _preflight(tmp_path, {"sinker": {}})
    assert dict(got.plan.attributes) == {"column_n_sub": 1, "column_dt_sub_s": 600.0,
                                         "sinker_n_sub": 1, "sinker_w": 0.001}
    assert type(got.plan.attributes["column_n_sub"]) is int
    got, _ = _preflight(tmp_path, {"sinker": {"n_sub": 4}}, three_d=False)
    assert dict(got.plan.attributes) == {"sinker_n_sub": 4, "sinker_w": 0.001}
    assert not got.plan.active and got.plan.column is None and got.plan.init is not None
    got, _ = _preflight(tmp_path, {"outcomes": {"bottom": "to_settled"}})
    assert got.plan.active and not got.plan.runs
    assert dict(got.plan.attributes) == {} and got.plan.lines == ()
    assert got.plan.init is None and got.plan.column is None
    got, _ = _preflight(tmp_path, {"outcomes": {"bottom": "to_settled"}},
                        diffusion={**KICK, "az_dt_sub_max": 200.0, "az_guard_f": 0.05})
    assert dict(got.plan.attributes) == {"column_n_sub": 3, "column_dt_sub_s": 200.0,
                                         "column_az_guard_f": 0.05,
                                         "column_az_dt_sub_max_s": 200.0}
    assert got.plan.kick and got.plan.column is not None and got.plan.column[3] == ()


@pytest.mark.parametrize("value, fragment", [
    ({"x": 1}, "attribute 'x': the name must start with 'attr_'"),
    ({"column_x": 1}, "attribute 'column_x': the name must start with 'attr_'"),
    ({"attr_d": {"a": 1}}, "attribute 'attr_d': dict value"),
    ({"attr_b": True}, "attribute 'attr_b': True is a boolean"),
    ({"attr_t": [1.0, "a"]}, "attribute 'attr_t': the item 'a'"),
])
def test_module_attributes_refused(sandbox, tmp_path, value, fragment):
    """A module attribute outside ``<module>_*`` (``column_x`` included) or of another value type
    is refused naming the module; str, int, float and tuples of floats are accepted.

    Mutant: the prefix check dropped -> red."""
    with pytest.raises(ValueError, match=r"^modules\.attr: ") as err:
        _preflight(tmp_path, {"attr": {"value": value}})
    assert fragment in str(err.value)
    got, _ = _preflight(tmp_path, {"attr": {"value": {"attr_s": "x", "attr_i": 3, "attr_f": 0.5,
                                                      "attr_t": [1, 2.5]}}})
    assert dict(got.plan.attributes) == {"attr_s": "x", "attr_i": 3, "attr_f": 0.5,
                                         "attr_t": (1.0, 2.5)}


def test_attributes_equal_for_shards(sandbox, tmp_path):
    """Two shards of one seed file whose column 7 differs (so ``max|w|`` differs) give the same
    attributes and lines: nothing comes from the particles of a shard.

    Mutant: an attribute from the seed column's ``max|w|`` -> red."""
    seeds = tmp_path / "seeds.dat"
    seeds.write_text(SEED_TEXT)
    sys.path.insert(0, str(ROOT / "utils"))
    try:
        import split_seeds
    finally:
        sys.path.remove(str(ROOT / "utils"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)      # the tool's note on sharded runs
        shards = split_seeds.split_seeds(seeds, 2, outdir=tmp_path / "shards")
    plans = []
    assert read_seed_column(str(shards[0]), 7).max() != read_seed_column(str(shards[1]), 7).max()
    for k, path in enumerate(shards):
        got, _ = _preflight(tmp_path, {"sinker": {"seed_column": 7}},
                            diffusion={**KICK, "az_dt_sub_max": 200.0}, seed_path=str(path),
                            particle_offset=2 * k)
        plans.append(got.plan)
    assert dict(plans[0].attributes) == dict(plans[1].attributes)
    assert plans[0].lines == plans[1].lines
    assert plans[0].init[:3] == plans[1].init[:3] and plans[0].column[:3] == plans[1].column[:3]


# --- 7. refusals ---------------------------------------------------------------------------------

def test_refusals_of_preflight(sandbox, tmp_path):
    """Each refusal of the preflight names the key and the valid values: the two keys (above),
    an ``A_z`` field on a sigma mesh with the kick, a ``const.<name>`` the module does not give,
    a constant that is not a finite real number, a guard bound that is not a finite number > 0,
    a seed column the seed file lacks and a run without a seed file."""
    # an A_z field on a sigma mesh (the capability row of sigma runs is lifted for the test)
    sandbox.setattr(capabilities, "ROWS", tuple(r for r in capabilities.ROWS
                                                if r.row_id != "fesomc_sigma"))
    sigma_mesh = _mesh(20.0, sigma=np.array([0.0, 0.5, 1.0]))
    with pytest.raises(ValueError) as err:
        _preflight(tmp_path, {"sinker": {}}, mesh_type="fesomc", mesh=sigma_mesh,
                   diffusion={**KICK, "var_az": "Kv"})
    assert str(err.value) == ("numerics.diffusion.var_az: 'Kv': an A_z field is not supported on "
                              "sigma meshes; valid: the constant az_const")
    got, _ = _preflight(tmp_path, {"sinker": {}}, mesh_type="fesomc", mesh=sigma_mesh,
                        diffusion=KICK)
    assert got.plan.kick
    # run constants
    sandbox.setattr(ConstSinker, "CONSTS", {})
    with pytest.raises(ValueError) as err:
        _preflight(tmp_path, {"const_sinker": {}})
    assert str(err.value) == ("modules.const_sinker: kernel init_w: const.w is not a run "
                              "constant of the module; valid: the names of its "
                              "Preflight.constants (none)")
    for bad, valid in ((True, "valid: a finite real number (int or float, not a boolean)"),
                       (np.bool_(True), "valid: a finite real number (int or float, not a "
                                        "boolean)"),
                       (2 ** 53 + 1, "valid: an integer of magnitude <= 2**53"),
                       (math.inf, "valid: a finite real number"), ("1", "valid: a finite real")):
        sandbox.setattr(ConstSinker, "CONSTS", {"w": bad})
        with pytest.raises(ValueError, match=r"^modules\.const_sinker: Preflight\.constants"
                                             r"\['w'\]: ") as err:
            _preflight(tmp_path, {"const_sinker": {}})
        assert valid in str(err.value)
    sandbox.setattr(ConstSinker, "CONSTS", {"w": np.int64(3), "v": np.float32(0.5)})
    got, _ = _preflight(tmp_path, {"const_sinker": {}})
    assert dict(got.plan.constants["const_sinker"]) == {"w": 3.0, "v": 0.5}
    # guard bounds
    for key, value in (("guard_warn", 0.0), ("guard_set", -1.0)):
        with pytest.raises(ValueError) as err:
            _preflight(tmp_path, {"sinker": {key: value}})
        guard = "sinker_warn" if key == "guard_warn" else "sinker_set"
        assert str(err.value) == (f"modules.sinker: the sub-step guard {guard!r}: dt_sub_max "
                                  f"{value!r}; valid: a finite number > 0 (s)")
    with pytest.raises(ValueError, match=r"^modules\.outer_sinker: the outer-step guard "
                                         r"'layer crossing': dt_max -250\.0; "):
        _preflight(tmp_path, {"outer_sinker": {"guard_warn": -250.0}})
    # seed columns
    seeds = tmp_path / "seeds.dat"
    seeds.write_text(SEED_TEXT)
    with pytest.raises(ValueError) as err:
        _preflight(tmp_path, {"sinker": {"seed_column": 10}}, seed_path=str(seeds))
    assert str(err.value) == (f"modules.sinker: seed file {str(seeds)!r}: line 2 has 9 columns, "
                              "no column 10; valid: at least 10 columns on every row")
    with pytest.raises(ValueError) as err:
        _preflight(tmp_path, {"sinker": {"seed_column": 7}})
    assert str(err.value) == ("modules.sinker: seed_column_7: the run has no seed file "
                              "(data.inicloud is empty or the file does not exist); valid: a seed "
                              "file with at least 7 columns")
    got, _ = _preflight(tmp_path, {"sinker": {"seed_column": 9}}, seed_path=str(seeds))
    assert got.plan.init is not None


# --- 8. the direct API ---------------------------------------------------------------------------

def test_direct_api_unpreflighted_refused(sandbox, tmp_path):
    """``check_preflighted`` refuses modules without a plan that have an init kernel or a running
    column step (a term, or the kick with an outcome module); a kick-free 3-D outcome module and a
    2-D outcome module with the kick need none; after ``preflight_modules`` all pass.

    Mutant: a recompute in place of the refusal -> red (no ``ValueError``)."""
    cases = [({"sinker": {}}, True, False, True), ({"sinker": {}}, False, False, True),
             ({"term_only": {}}, True, False, True),
             ({"outcomes": {"bottom": "to_settled"}}, True, True, True),
             ({"outcomes": {"bottom": "to_settled"}}, True, False, False),
             ({"outcomes": {"bottom": "to_settled"}}, False, True, False),
             ({"probe": {}}, True, True, False)]
    for modules, three_d, kick_runs, refused in cases:
        cfg = _config(tmp_path, modules, three_d=three_d, diffusion=KICK if kick_runs else None)
        resolved = registry.resolve_config(cfg)
        assert resolved.plan is None
        if refused:
            with pytest.raises(ValueError) as err:
                pre.check_preflighted(resolved, kick_runs=kick_runs)
            assert str(err.value) == UNPREFLIGHTED
        else:
            assert pre.check_preflighted(resolved, kick_runs=kick_runs) is None
        done = pre.preflight_modules(resolved, _context(cfg), diffusion=cfg.numerics.diffusion)
        assert pre.check_preflighted(done, kick_runs=kick_runs) is None
    assert pre.check_preflighted(None, kick_runs=True) is None


# --- 9. the run folder ---------------------------------------------------------------------------

def _stats(output_path, kind="all"):
    return SimpleNamespace(output_path=output_path, trajectories=SimpleNamespace(kind=kind))


def test_run_folder_of(tmp_path, monkeypatch):
    """The parent of the trajectory store (NetCDF file or Zarr store), else of the statistics
    store; the statistics store first when the run writes no trajectories; None without either;
    relative paths resolved; ``resolve_generated_dir`` gives ``<run folder>/kelp_generated``
    without creating it.

    Mutant: the statistics store ignored -> red (None for a statistics-only run)."""
    a, b = tmp_path / "a", tmp_path / "b"
    assert pre.run_folder_of(str(a / "out.nc"), None) == a
    assert pre.run_folder_of(str(a / "out.zarr"), _stats(str(b / "s.zarr"))) == a
    assert pre.run_folder_of(None, _stats(str(b / "s.zarr"), "none")) == b
    assert pre.run_folder_of("", _stats(str(b / "s.zarr"))) == b
    assert pre.run_folder_of(str(a / "out.nc"), _stats(str(b / "s.zarr"), "none")) == b
    assert pre.run_folder_of(str(a / "out.nc"), _stats(None, "none")) == a
    assert pre.run_folder_of(None, None) is None
    assert pre.run_folder_of("", _stats(None)) is None
    monkeypatch.chdir(tmp_path)
    assert pre.run_folder_of("rel/out.nc", None) == tmp_path / "rel"
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    assert pre.resolve_generated_dir(a) == a / "kelp_generated"
    assert not a.exists()
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "gen"))
    assert pre.resolve_generated_dir(a) == tmp_path / "gen"
    assert not (tmp_path / "gen").exists()


# --- the plan's drivers and the import boundary --------------------------------------------------

def test_plan_drivers_are_the_built_drivers(sandbox, tmp_path):
    """The plan's rendered sources and fingerprints are those the init and column drivers build
    from the plan's kernels and layouts; the preflight writes no file.

    Mutant: the column driver rendered without its template roots -> red (fingerprint)."""
    from kelp.backends.numba.hook_drivers import ColumnDriver, InitDriver
    sandbox.delenv("KELP_GENERATED_DIR", raising=False)
    before = sorted(p.name for p in tmp_path.iterdir())
    got, _ = _preflight(tmp_path, {"sinker": {}, "echo_column": {"seed_column": None}},
                        diffusion=KICK)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(before + ["config.yaml"])
    plan = got.plan
    source, fp, layout, kernels = plan.init
    built = InitDriver(kernels, layout, folder=tmp_path / "gen")
    assert (built.source, built.fingerprint) == (source, fp)
    source, fp, layout, kernels = plan.column
    built = ColumnDriver(kernels, layout, folder=tmp_path / "gen")
    assert (built.source, built.fingerprint) == (source, fp)
    assert [k.spec.function.__name__ for k in kernels] == ["echo_term", "w_term"]
    assert "w_col" in layout.particle and "45:w" in plan.init[2].constants
    assert dict(plan.constants["sinker"]) == {"w": 0.001}


def test_preflight_lines(sandbox, tmp_path, monkeypatch):
    """``preflight_lines`` gives the plan's lines and, when asked and only when a driver would be
    built, the folder line (``none: set KELP_GENERATED_DIR`` without a folder); nothing for a
    module without kernels or running column step."""
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    got, _ = _preflight(tmp_path, {"sinker": {}})
    run = tmp_path / "run"
    lines = pre.preflight_lines(got, run_folder=run, folder_line=True)
    assert lines[:-1] == got.plan.lines
    assert lines[-1] == f"  Driver folder:     {run / 'kelp_generated'}"
    assert pre.preflight_lines(got) == got.plan.lines and not run.exists()
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    assert pre.preflight_lines(got, folder_line=True)[-1] == ("  Driver folder:     none: set "
                                                              "KELP_GENERATED_DIR")
    probe, _ = _preflight(tmp_path, {"probe": {}})
    assert pre.preflight_lines(probe, run_folder=run, folder_line=True) == ()
    assert pre.preflight_lines(None) == ()


_BOUNDARY = """
import sys, json
import numpy as np
from kelp.core.config import load_config
from kelp.core.mesh import Mesh
from kelp.engine import registry, preflight
from tests._module_probe import Outcomes, Probe
from tests._module_column import Sinker
for cls in (Outcomes, Probe, Sinker):
    registry.register_module(cls)
out = {}
for path in sys.argv[1:2]:
    cfg = load_config(path)
    mesh = Mesh(name="m", nodes_lon=np.zeros(1), nodes_lat=np.zeros(1), depth=np.ones(1),
                elem_nodes=np.zeros((0, 3), np.int32), elem_center_lon=np.zeros(0),
                elem_center_lat=np.zeros(0), node_to_elems=np.zeros((1, 1), np.int32),
                node_to_elems_count=np.zeros(1, np.int32), sigma=np.array([0.0, 1.0]))
    ctx = preflight.build_context(cfg, mesh, dt=60.0, time_dir=1.0, integrator="euler",
                                  time_units="s", calendar=None, t_first=0.0, t_last=60.0,
                                  n_particles=0, particle_offset=0, release_step=None,
                                  seed_path=None, first_record=None)
    preflight.preflight_modules(registry.resolve_config(cfg), ctx,
                                diffusion=cfg.numerics.diffusion)
    out[path] = any(m == "kelp.backends" or m.startswith("kelp.backends.") for m in sys.modules)
print(json.dumps(out))
"""


def test_backends_imported_only_for_drivers(tmp_path):
    """In a fresh interpreter the preflight of a ``Probe`` run and of a kick-free 3-D outcome run
    loads no ``kelp.backends`` module; a ``Sinker`` run and an outcome run with the kick do.

    Mutant: ``kelp.backends`` imported at the top of ``kelp.engine.preflight`` -> red."""
    import json
    paths = []
    for name, modules, diffusion in (("probe", {"probe": {}}, None),
                                     ("outcomes", {"outcomes": {"bottom": "to_settled"}}, None),
                                     ("sinker", {"sinker": {}}, None),
                                     ("kick", {"outcomes": {"bottom": "to_settled"}}, KICK)):
        doc = {"mode": {"Fdrift2D": False, "Fdrift3D": True}, "mesh": {"type": "fesom2"},
               "numerics": {"integrator": "euler", **({"diffusion": diffusion} if diffusion
                                                       else {})},
               "data": {}, "time": {}, "modules": modules}
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(doc))
        paths.append(str(path))
    script = tmp_path / "boundary.py"
    script.write_text(_BOUNDARY)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT)]),
               PYTHONDONTWRITEBYTECODE="1", KELP_GENERATED_DIR=str(tmp_path / "gen"))
    loaded = []
    for path in paths:       # one fresh interpreter per run
        result = subprocess.run([sys.executable, str(script), path], capture_output=True,
                                text=True, env=env, cwd=str(tmp_path), check=False)
        assert result.returncode == 0, result.stderr
        loaded.append(json.loads(result.stdout.strip().splitlines()[-1])[path])
    assert loaded == [False, False, True, True]
    assert not (tmp_path / "gen").exists()


# --- 10. the run's own refusals, the direct API and the outer guards ------------------------------

def test_var_az_off_fesom2_refused_before_the_first_record(sandbox, tmp_path, monkeypatch,
                                                           capsys):
    """An ``A_z`` field (``var_az``) with the column step's kick on a reader the run refuses it on
    (a 3-D HEALPix run with ``sinker``): ``kelp info`` exits 1 with ``error: modules:`` and the
    run's own refusal text, and ``run_tracking`` raises the same text from the preflight, before
    the first record is read.

    Mutant: the check of the preflight dropped -> red (``kelp info`` exits 0; the run reads the
    first record for the curvature bound, then refuses later)."""
    pytest.importorskip("healpy")
    from kelp.cli.main import main as cli_main
    from kelp.tracking import run_tracking
    from tests.test_healpix_3d import _store_3d
    from tests.test_healpix_reader import LEVELS_M

    store = _store_3d(tmp_path, name="hp.nc")
    seeds = tmp_path / "seeds.dat"
    seeds.write_text("0.0 0.0 10.0\n")
    doc = {"mode": {"Fdrift2D": False, "Fdrift3D": True, "time_dir": 1.0},
           "mesh": {"type": "healpix", "meshpath": str(store), "levels": list(LEVELS_M)},
           "numerics": {"integrator": "rk2", "dt": 3600.0, "uv_interp": "barycentric",
                        "temporal_interp": True,
                        "diffusion": {"enabled": True, "az_enabled": True, "var_az": "Av"}},
           "data": {"ncinput": str(store), "inicloud": str(seeds),
                    "output_path": str(tmp_path / "out.zarr"), "time_averaging": "instant"},
           "time": {"start_time_idx": 0, "n_steps": 2},
           "modules": {"sinker": {"w": 1e-3}}}
    path = tmp_path / "hp.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    message = ("diffusion.var_az is supported on the fesom2 reader only (v1); "
               "mesh.type='healpix' runs must use the constant az_const source")
    reads = []
    build = pre.build_context

    def spied(*args, first_record, **kw):
        def counted():
            reads.append(1)
            return first_record()
        return build(*args, first_record=counted, **kw)

    monkeypatch.setattr(pre, "build_context", spied)
    assert cli_main(["info", str(path)]) == 1
    assert f"error: modules: {message}" in capsys.readouterr().err
    with pytest.raises(ValueError) as err:
        run_tracking(load_config(str(path)))
    assert str(err.value) == message
    assert reads == []
    assert not (tmp_path / "out.zarr").exists()
    # one text, the run's, shared by the run and the preflight
    from kelp.core.config import var_az_refusal
    assert var_az_refusal("healpix") == message
    assert var_az_refusal("fesom2") is None


def test_direct_api_preflighted_for_another_kick_refused(sandbox, tmp_path):
    """Modules preflighted without the ``A_z`` kick and passed to ``run_single_realization`` with
    the kick on are refused (the kick ran nowhere: the core hands it to the column step, whose
    plan has none); the reverse too, at ``check_preflighted``; a plan without an active column
    step and a matching plan pass.

    Mutant: the comparison dropped -> red (no ``ValueError``: the run goes on without any
    ``A_z`` kick)."""
    import numpy as np_
    from kelp.core.particles import make_state
    from kelp.readers import get_reader
    from kelp.tracking import run_single_realization
    from tests import _column_runs as cr

    modules = {"outcomes": {"bottom": "to_settled"}}
    on = {**KICK, "az_const": 1e-2, "seed": 7}
    mesh_path, data_path = cr.zlevel_case(tmp_path / "data")
    cfg_off = load_config(str(cr.config(tmp_path / "off", mesh_path, data_path,
                                        diffusion={"enabled": False}, modules=modules)))
    cfg_on = load_config(str(cr.config(tmp_path / "on", mesh_path, data_path, diffusion=on,
                                       modules=modules)))
    reader = get_reader("fesom2")
    mesh = reader.load_mesh(cfg_off.mesh)
    ctx_off = _context(cfg_off, mesh, dt=3600.0)
    ctx_on = _context(cfg_on, mesh, dt=3600.0)
    off = pre.preflight_modules(registry.resolve_config(cfg_off), ctx_off,
                                diffusion=cfg_off.numerics.diffusion)
    done_on = pre.preflight_modules(registry.resolve_config(cfg_on), ctx_on,
                                    diffusion=cfg_on.numerics.diffusion)
    assert off.plan.active and not off.plan.kick and done_on.plan.kick
    def expected(planned, run):
        return (f"modules preflighted with the A_z kick {planned} for a run with the A_z kick "
                f"{run}: call kelp.engine.preflight.preflight_modules with this run's "
                "numerics.diffusion; valid: modules=preflight_modules(..., diffusion=...)")

    ds = reader.open_dataset(cfg_off.data.ncinput)
    try:
        st = make_state(np_.array([4.8, 5.0, 5.2]), np_.array([4.8, 5.0, 5.2]),
                        z=np_.array([20.0, 30.0, 40.0])).replace(
                            failure_reason=np_.zeros(3, dtype=np_.int8))
        with pytest.raises(ValueError) as err:
            run_single_realization(mesh, ds, reader, st, cfg_on.mode, cfg_on.numerics, 0,
                                   n_steps=3, temporal_interp=True, modules=off)
    finally:
        ds.close()
    assert str(err.value) == expected("off", "on")
    with pytest.raises(ValueError) as err:
        pre.check_preflighted(done_on, kick_runs=False)
    assert str(err.value) == expected("on", "off")
    assert pre.check_preflighted(off, kick_runs=False) is None
    assert pre.check_preflighted(done_on, kick_runs=True) is None
    # 2-D: the column step is not active, the core keeps the kick
    cfg_2d = _config(tmp_path, modules, three_d=False)
    flat = pre.preflight_modules(registry.resolve_config(cfg_2d), _context(cfg_2d),
                                 diffusion=cfg_2d.numerics.diffusion)
    assert not flat.plan.active
    assert pre.check_preflighted(flat, kick_runs=True) is None


class GuardOnly(Echo):
    """An outer-step guard of 60 s and nothing else that runs (no kernel, no column step)."""
    name = "guard_only"
    module_id = 51

    def preflight(self, context):
        return Preflight(outer_guards=(OuterGuard("step limit", 60.0, "a 60 s process"),))


def test_outer_guard_warns_without_the_column_step(sandbox, tmp_path, capsys):
    """An outer-step guard warns whenever ``|dt| > dt_max``, also in a 2-D run where no column
    step runs: once in ``kelp info`` (its line) and once in the run (a UserWarning, not in
    the log again).

    Mutants: the outer guards gated on the column step running -> red (no warning); the line
    printed beside the UserWarning -> red."""
    from kelp.cli.main import main as cli_main
    from kelp.tracking import run_tracking
    from tests import _column_runs as cr

    registry.register_module(GuardOnly)
    text = ("modules.guard_only: the outer-step guard 'step limit' (a 60 s process) needs |dt| "
            "<= 60 s; the run's dt is 3600 s; dt = 60 s satisfies it (more sub-steps do not)")
    mesh_path, data_path = cr.zlevel_case(tmp_path / "data")
    path = cr.config(tmp_path / "run", mesh_path, data_path, n_steps=2,
                     mode={"Fdrift2D": True, "Fdrift3D": False}, modules={"guard_only": {}})
    for call, where in ((lambda: cli_main(["info", str(path)]), "line"),
                        (lambda: run_tracking(load_config(str(path))), "warning")):
        capsys.readouterr()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            call()
        assert [str(w.message) for w in caught if w.category is UserWarning
                and "outer-step guard" in str(w.message)] == [text] * (where == "warning")
        assert (capsys.readouterr().out.splitlines().count(f"  warning: {text}")
                == (where == "line"))
