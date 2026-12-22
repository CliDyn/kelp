"""The generated driver of the vertical column step (``kelp.backends.numba.hook_drivers``).

One sub-step of a particle in the column: the ``A_z`` kick with its Ito drift
(Visser 1997), folded back into the column by specular reflection; the
vertical velocity terms at the folded depth; the advection, never reflected
(Nordam et al. 2019); a strict crossing of the sea surface or the bed puts the
particle on that boundary and, for an absorbing outcome, gives it a status and
a reason and ends its sub-steps.

The rule rows pin one sub-step on the plain-Python reference
(``tests/_column_reference.py``) with an injected normal; the compiled driver
equals that reference bit for bit over many particles, outcomes, sub-step
counts and both time directions; a step without terms and with one sub-step
is the 1.3.1 ``A_z`` kick (``_loop_az_kick_zlevel`` / ``_loop_az_kick_sigma``)
byte for byte, compiled and in plain Python, on 1 and several threads.

Each test names in its docstring the mutant that turns it red.
"""
from __future__ import annotations

import math

import numba
import numpy as np
import pytest

from kelp.api import KernelSpec
from kelp.backends.numba import hook_drivers as hd
from kelp.backends.numba.driver_gen import bind_kernel, fingerprint
from kelp.backends.numba.hook_drivers import (TEMPLATE_ROOTS, ColumnDriver, HookLayout,
                                              constant_key, layout_of, render_column_driver,
                                              render_init_driver)
from kelp.numerics import diffusion as dif
from tests import _column_reference as R
from tests import _physics_column as phys
from tests._module_column import ECHO_TERM_COEFFICIENTS, ColumnEcho, Sinker

JIT_OFF = bool(numba.config.DISABLE_JIT)
THREADS = min(4, numba.config.NUMBA_NUM_THREADS)
AMP = math.sqrt(2.0 * 1e-3 * 60.0)          # the kick amplitude of A_z = 1e-3 m2/s over 60 s


@pytest.fixture(autouse=True)
def generated_folder(tmp_path_factory, monkeypatch):
    """Every test builds into its own folder of generated drivers."""
    folder = tmp_path_factory.mktemp("generated")
    monkeypatch.setenv("KELP_GENERATED_DIR", str(folder))
    return folder


# ---------------------------------------------------------------------------
# The terms and the drivers
# ---------------------------------------------------------------------------


def _echo_term(scale=1.0):
    module = ColumnEcho.parse_config({"scale": scale})
    spec = [k for k in module.kernels() if k.hook == "vertical_velocity"][0]
    consts = module.preflight(None).constants
    return bind_kernel(spec, ColumnEcho.module_id), {constant_key(ColumnEcho.module_id, n): v
                                                     for n, v in consts.items()}


def _sinker_term():
    spec = [k for k in Sinker.parse_config({}).kernels() if k.hook == "vertical_velocity"][0]
    return bind_kernel(spec, Sinker.module_id)


def _build(terms, folder):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KELP_GENERATED_DIR", str(folder))
        layout = layout_of(terms, "vertical_velocity")
        return ColumnDriver(terms, layout, folder=folder)


@pytest.fixture(scope="module")
def kick_only(tmp_path_factory):
    """The driver of the kick alone (no term)."""
    return _build((), tmp_path_factory.mktemp("generated_kick"))


@pytest.fixture(scope="module")
def sinker(tmp_path_factory):
    """One term: the particle's own speed ``w_col`` times ``time_dir``."""
    return _build((_sinker_term(),), tmp_path_factory.mktemp("generated_sinker"))


@pytest.fixture(scope="module")
def echo_sinker(tmp_path_factory):
    """Two terms, summed left to right: every input of the hook, then ``w_col``."""
    echo, _ = _echo_term()
    return _build((echo, _sinker_term()), tmp_path_factory.mktemp("generated_echo"))


def _consts(driver, values):
    return np.array([values[key] for key in driver.layout.constants], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. One sub-step: the rule rows on the reference
# ---------------------------------------------------------------------------

C, S, RET = "clamp_alive", "to_surfaced", "to_retired"
SET = "to_settled"

#: (row, z, w, A_z, dA_z/dz, xi, z_top, z_bot, top, bed, z_out, status, reason); dt_sub = 60 s;
#: status 1 = ALIVE (no change), 6 SURFACED, 7 SETTLED, 8 RETIRED; reason 3 surface, 4 bed
RULE_ROWS = [
    ("interior", 5.0, 1e-3, 1e-3, 0.0, 0.5, 0.0, 10.0, C, C, 5.233205080757, 1, 0),
    ("kick folded at the bed", 9.9, 1e-3, 1e-3, 0.0, 1.0, 0.0, 10.0, C, SET, 9.813589838486, 1, 0),
    ("settling crosses the bed, clamp", 9.97, 1e-3, 1e-3, 0.0, 0.0, 0.0, 10.0, C, C, 10.0, 1, 0),
    ("settling crosses the bed, settled", 9.97, 1e-3, 1e-3, 0.0, 0.0, 0.0, 10.0, C, SET, 10.0, 7, 4),
    ("settling crosses the bed, retired", 9.97, 1e-3, 1e-3, 0.0, 0.0, 0.0, 10.0, C, RET, 10.0, 8, 4),
    ("rise crosses the surface, clamp", 0.03, -1e-3, 1e-3, 0.0, 0.0, 0.0, 10.0, C, C, 0.0, 1, 0),
    ("rise crosses the surface, surfaced", 0.03, -1e-3, 1e-3, 0.0, 0.0, 0.0, 10.0, S, C, 0.0, 6, 3),
    ("rise crosses the surface, retired", 0.03, -1e-3, 1e-3, 0.0, 0.0, 0.0, 10.0, RET, C, 0.0, 8, 3),
    ("kick folded at the surface", 0.1, 1e-3, 1e-3, 0.0, -1.0, 0.0, 10.0, S, SET, 0.306410161514, 1, 0),
    ("w = 0 on the bed", 10.0, 0.0, 1e-3, 0.0, 0.0, 0.0, 10.0, S, SET, 10.0, 1, 0),
    ("w = 0 on the surface", 0.0, 0.0, 1e-3, 0.0, 0.0, 0.0, 10.0, S, SET, 0.0, 1, 0),
    ("rise", 5.0, -1e-3, 1e-3, 0.0, 0.0, 0.0, 10.0, C, C, 4.94, 1, 0),
    ("rise with drift", 5.0, -1e-3, 1e-3, 1e-4, 0.0, 0.0, 10.0, C, C, 4.946, 1, 0),
    ("negative A_z drops the kick", 5.0, 1e-3, -1e-3, 1e-4, 1.0, 0.0, 10.0, C, C, 5.06, 1, 0),
    ("bed above the surface, w = 0", 0.2, 0.0, 1e-3, 0.0, 0.0, 0.5, 0.2, S, SET, 0.5, 1, 0),
    ("bed above the surface, w > 0", 0.2, 1e-3, 1e-3, 0.0, 0.0, 0.5, 0.2, S, SET, 0.5, 7, 4),
]


@pytest.mark.parametrize("row", RULE_ROWS, ids=[r[0] for r in RULE_ROWS])
def test_one_substep_reference(row):
    """One sub-step of the reference with an injected normal: the kick with its drift, the
    fold of the kick alone, the never-reflected advection, the strict crossings and the
    outcomes; a negative ``A_z`` drops drift and noise; a bed above the surface is raised.

    Mutant of the reference: the advection inside the fold (``reflect(z + dz + w·dt_sub)``)
    -> the rows "kick folded at the bed", "settling crosses the bed" and "kick folded at the
    surface" red (settling folded with the kick keeps the particle in the water)."""
    (_, z, w, az, gz, xi, z_top, z_bot, top, bed, z_exp, st_exp, rs_exp) = row
    z_out, status, reason, _ = R.substep(z, w, az, gz, xi, 60.0, z_top, z_bot, R.TOP[top],
                                         R.BED[bed])
    assert abs(z_out - z_exp) <= 1e-12
    assert (status or 1, reason) == (st_exp, rs_exp)


# ---------------------------------------------------------------------------
# 2. The compiled driver equals the reference
# ---------------------------------------------------------------------------

LEVELS = np.array([0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0])


def _column_case(n, seed, *, z_top, field, n_nodes=37):
    """A column set: depths across the column (some on a boundary), beds (some above the
    surface, raised), nearest nodes, release steps, positions and speeds that cross."""
    rng = np.random.default_rng(seed)
    levels = LEVELS + z_top
    levels[0] = z_top                        # keeps a surface at -0.0
    node_depth = rng.uniform(z_top - 3.0, levels[-1] + 5.0, n_nodes)
    nn = rng.integers(0, n_nodes, n).astype(np.int32)
    z_bot = np.maximum(node_depth[nn], z_top)
    frac = rng.uniform(0.0, 1.0, n)
    frac[::17] = 0.0
    frac[5::17] = 1.0
    frac[9::23] = rng.uniform(0.0, 0.01, frac[9::23].size)
    frac[11::23] = 1.0 - rng.uniform(0.0, 0.01, frac[11::23].size)
    z = z_top + frac * (z_bot - z_top)
    alive = rng.uniform(0.0, 1.0, n) > 0.1
    release_g = rng.integers(0, 40, n).astype(np.uint64)
    az_field = None
    if field:
        az_field = np.ascontiguousarray(
            1.0e-4 + 4.0e-5 * levels[:, None] * rng.uniform(0.2, 2.0, (1, n_nodes))
            + np.zeros((levels.size, n_nodes)))
        az_field[2, ::5] = -2.0e-4           # a negative value drops the kick there
    return dict(alive=alive, z=z, z_bot=z_bot, nn=nn, release_g=release_g, z_levels=levels,
                node_depth=node_depth, az_field=az_field,
                lon=rng.uniform(-179.0, 179.0, n), lat=rng.uniform(-80.0, 80.0, n),
                w_col=rng.uniform(-8e-3, 8e-3, n))


def _call(driver, case, *, top, bed, n_sub, time_dir, field, kick=True, z_top, dt=180.0,
          consts=None, pid_offset=1000, seed=7, real_id=3, g=41, t_n=5.0e5, az_const=1.0e-3):
    particle = {name: case[name] for name in driver.layout.particle}
    return driver(case["alive"], case["z"], case["z_bot"], case["nn"], case["release_g"],
                  pid_offset=pid_offset, seed=seed, real_id=real_id, g=g, t_n=t_n,
                  time_dir=time_dir, dt=dt, dt_sub=dt / n_sub, n_sub=n_sub, kick=kick,
                  zlevel=True, has_field=field, az_field=case["az_field"], az_const=az_const,
                  z_levels=case["z_levels"], node_depth=case["node_depth"], z_top=z_top,
                  top=R.TOP[top], bottom=R.BED[bed], consts=consts, particle=particle)


def _reference(case, *, top, bed, n_sub, time_dir, field, z_top, coeffs, kick=True, dt=180.0,
               pid_offset=1000, seed=7, real_id=3, g=41, t_n=5.0e5, az_const=1.0e-3):
    dt_sub = dt / n_sub

    def echo(i, k, z_refl, zb):
        t_k = t_n + (k * dt_sub) * time_dir
        age_k = (np.float64(g) - np.float64(case["release_g"][i])) * dt + k * dt_sub
        return phys.echo_term(t_k, age_k, dt, time_dir, case["lon"][i], case["lat"][i], z_refl,
                              dt_sub, np.uint64(k), z_top, zb, *coeffs)

    def sink(i, k, z_refl, zb):
        return phys.w_term(case["w_col"][i], time_dir)

    return R.column_step(alive=case["alive"], z=case["z"], z_bot=case["z_bot"], nn=case["nn"],
                         pid_offset=pid_offset, seed=seed, real_id=real_id, g=g, n_sub=n_sub,
                         dt_sub=dt_sub, kick=kick, zlevel=True, has_field=field,
                         az_field=case["az_field"], az_const=az_const,
                         z_levels=case["z_levels"], node_depth=case["node_depth"], z_top=z_top,
                         top=R.TOP[top], bed=R.BED[bed], w_of=R.term_sum([echo, sink]))


def _same(a, b):
    za, sa, ra = a
    zb, sb, rb = b
    assert za.tobytes() == zb.tobytes(), np.flatnonzero(za.view(np.uint64) != zb.view(np.uint64))[:5]
    assert sa.tobytes() == sb.tobytes()
    assert ra.tobytes() == rb.tobytes()


OUTCOME_PAIRS = [(t, b) for t in (C, S, RET) for b in (C, SET, RET)]


@pytest.mark.parametrize("field", [False, True], ids=["az_const", "az_field"])
@pytest.mark.parametrize("n_sub", [1, 3])
@pytest.mark.parametrize("time_dir", [1.0, -1.0], ids=["forward", "backward"])
def test_column_driver_equals_the_reference(echo_sinker, field, n_sub, time_dir):
    """The compiled driver of two terms (every input of the hook, then the particle's own
    speed) equals the reference bit for bit: every outcome pair, ``A_z`` constant and
    field, 1 and 3 sub-steps, forward and backward, a surface at 0 and below it.

    Mutants of the template: the fold after the advection; ``z_next <= z_top``
    (non-strict; red on the particles at the surface with no motion); no ``break`` after an
    absorbing outcome; ``k`` missing from the draw key -> red."""
    _, values = _echo_term()
    coeffs = tuple(values[constant_key(ColumnEcho.module_id, f"c_{n}")]
                   for n, _ in ECHO_TERM_COEFFICIENTS)
    consts = _consts(echo_sinker, values)
    for z_top in (0.0, 1.5):
        n = 20000 if (n_sub == 3 and z_top == 0.0) else 1500
        case = _column_case(n, 11 + n_sub, z_top=z_top, field=field)
        seen = set()
        for top, bed in OUTCOME_PAIRS:
            got = _call(echo_sinker, case, top=top, bed=bed, n_sub=n_sub, time_dir=time_dir,
                        field=field, z_top=z_top, consts=consts)
            want = _reference(case, top=top, bed=bed, n_sub=n_sub, time_dir=time_dir,
                              field=field, z_top=z_top, coeffs=coeffs)
            _same(got, want)
            alive = case["alive"]
            assert not got[1][~alive].any()
            assert got[0][~alive].tobytes() == case["z"][~alive].tobytes()
            # both boundaries are crossed in every case, so each absorbing outcome fires
            assert np.any(got[1][alive] != 0) == (top != C or bed != C)
            seen.update(np.unique(got[1]).tolist())
        assert seen == {0, 6, 7, 8}


@pytest.mark.parametrize("w_col", [0.0, -0.0])
def test_column_driver_strict_crossings(sinker, w_col):
    """With no motion (no kick, ``w = 0``) a particle exactly on the sea surface or on the bed
    takes no outcome: the crossing tests are strict.

    Mutants of the template: ``z_next <= z_top`` or ``z_next >= zb`` -> red."""
    z = np.array([0.0, 10.0, 4.0, 0.0])
    case = dict(alive=np.ones(4, bool), z=z, z_bot=np.array([10.0, 10.0, 10.0, 0.0]),
                nn=np.zeros(4, np.int32), release_g=np.zeros(4, np.uint64),
                z_levels=LEVELS, node_depth=np.array([10.0]), az_field=None,
                w_col=np.full(4, w_col))
    z_out, status, reason = _call(sinker, case, top=S, bed=SET, n_sub=2, time_dir=1.0,
                                  field=False, kick=False, z_top=0.0)
    assert z_out.tobytes() == z.tobytes()
    assert not status.any() and not reason.any()


# ---------------------------------------------------------------------------
# 3. Sub-steps
# ---------------------------------------------------------------------------

#: the normals of seed 12345, realization 0, particle 0, step 0 for the sub-step keys 0, 1, 2
SUBSTEP_XI = (-0.484272844273861, -0.609855606772006, -0.765763207854354)


def test_substeps_g7(sinker):
    """Three sub-steps of a 180 s step: the keys ``(k << 32) | 1`` give the pinned normals
    (``k = 0`` is the 1.3.1 key ``COMP_VERTICAL``); with injected normals the rows of the
    rule: interior, settled in sub-step 0 and frozen, the same with ``clamp_alive``; the
    compiled driver with the real draws moves an interior particle by the closed form.

    Mutant of the template: ``dt`` in place of ``dt_sub`` in the kick -> red (the interior
    particle of the driver)."""
    keys = [int(R.vertical_key(k)) for k in range(3)]
    assert keys == [1, 4294967297, 8589934593]
    assert keys[0] == dif.COMP_VERTICAL
    for k, want in enumerate(SUBSTEP_XI):
        python = getattr(dif._standard_normal, "py_func", dif._standard_normal)
        assert abs(python(np.uint64(12345), np.uint64(0), np.uint64(0), np.uint64(0),
                          R.vertical_key(k)) - want) <= 1e-15
        assert abs(dif._standard_normal(np.uint64(12345), np.uint64(0), np.uint64(0),
                                        np.uint64(0), R.vertical_key(k)) - want) <= 1e-15

    def run(z0, xis, bed):
        out = R.column_step(alive=[True], z=[z0], z_bot=[10.0], nn=[0], pid_offset=0, seed=0,
                            real_id=0, g=0, n_sub=3, dt_sub=60.0, kick=True, zlevel=True,
                            has_field=False, az_field=None, az_const=1e-3, z_levels=LEVELS,
                            node_depth=None, z_top=0.0, top=R.TOP[C], bed=R.BED[bed],
                            w_of=lambda i, k, zr, zb: 1e-3, xi_of=lambda i, k: xis[k])
        return float(out[0][0]), int(out[1][0] or 1), int(out[2][0])

    z, st, rs = run(5.0, (0.5, -1.0, 0.25), C)
    assert abs(z - 5.093397459622) <= 1e-12 and (st, rs) == (1, 0)
    assert run(9.97, (0.0, -1.0, -1.0), SET) == (10.0, 7, 4)
    z, st, rs = run(9.97, (0.0, -1.0, -1.0), C)
    assert abs(z - 9.427179676972) <= 1e-12 and (st, rs) == (1, 0)

    case = dict(alive=np.ones(1, bool), z=np.array([5.0]), z_bot=np.array([10.0]),
                nn=np.zeros(1, np.int32), release_g=np.zeros(1, np.uint64), z_levels=LEVELS,
                node_depth=np.array([10.0]), az_field=None, w_col=np.array([1e-3]))
    z_out, status, _ = _call(sinker, case, top=C, bed=SET, n_sub=3, time_dir=1.0, field=False,
                             z_top=0.0, pid_offset=0, seed=12345, real_id=0, g=0)
    want = 5.0
    for xi in SUBSTEP_XI:
        want = want + AMP * xi + 0.06
    assert abs(z_out[0] - want) <= 1e-12 and status[0] == 0


# ---------------------------------------------------------------------------
# 4. The kick alone is the 1.3.1 kick
# ---------------------------------------------------------------------------


def _kick_case(n, seed, z_top):
    """A column set on ``n`` columns; a third of the particles sit on the bed of a shallow
    column without ``A_z`` (negative values: no kick), where the fold gives the rounded
    ``top + (bed - top)``, not always the bed itself; beds above the surface are raised to
    it (a surface at ``-0.0``, as ``-zbar`` gives, is then returned as ``-0.0``)."""
    rng = np.random.default_rng(seed)
    case = _column_case(n, seed, z_top=z_top, field=True, n_nodes=n)
    case["alive"] = rng.uniform(0.0, 1.0, n) > 0.15
    on_bed = rng.uniform(0.0, 1.0, n) < 0.3
    nodes = case["nn"][on_bed]
    case["node_depth"][nodes] = np.exp(rng.uniform(0.0, 1.5, nodes.size)) + z_top - 0.5
    case["az_field"][:, nodes] = -1.0e-4
    case["z_bot"] = np.maximum(case["node_depth"][case["nn"]], z_top)
    case["z"][on_bed] = case["z_bot"][on_bed]
    return case


def _with_threads(n, fn):
    previous = numba.get_num_threads()
    numba.set_num_threads(n)
    try:
        return fn()
    finally:
        numba.set_num_threads(previous)


def _kick_zlevel(kick_only, case, *, field, time_dir, az_const, python=False):
    z_top = float(case["z_levels"][0])
    args = dict(pid_offset=1000, seed=99, real_id=2, g=17, t_n=0.0, time_dir=time_dir,
                dt=600.0, dt_sub=600.0, n_sub=1, kick=True, zlevel=True, has_field=field,
                az_field=case["az_field"] if field else None, az_const=az_const,
                z_levels=case["z_levels"], node_depth=case["node_depth"], z_top=z_top,
                top=R.TOP[C], bottom=R.BED[C], consts=None, particle={})
    z_bot = np.maximum(case["node_depth"][case["nn"]], z_top)
    if not python:
        return kick_only(case["alive"], case["z"], z_bot, case["nn"], case["release_g"], **args)
    drive = getattr(kick_only.drive, "py_func", kick_only.drive)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(kick_only, "drive", drive)
        return kick_only(case["alive"], case["z"], z_bot, case["nn"], case["release_g"], **args)


def _old_zlevel(case, *, field, time_dir, az_const, python=False):
    loop = dif._loop_az_kick_zlevel
    if python:
        loop = getattr(loop, "py_func", loop)
    z_out = np.empty_like(case["z"])
    field_arr = case["az_field"] if field else np.zeros((1, 1))
    loop(case["z"], case["alive"], case["nn"], field, np.ascontiguousarray(field_arr), az_const,
         case["z_levels"], case["node_depth"], time_dir * 600.0, np.uint64(99), np.uint64(2),
         np.uint64(17), z_out, np.uint64(1000))
    return z_out


@pytest.mark.parametrize("z_top", [0.0, -0.0, 1.3], ids=["top0", "top-0", "top1.3"])
@pytest.mark.parametrize("field", [False, True], ids=["az_const", "az_field"])
@pytest.mark.parametrize("time_dir", [1.0, -1.0], ids=["forward", "backward"])
def test_kick_only_equals_the_1_3_1_kick_zlevel(kick_only, z_top, field, time_dir):
    """z-level, ``A_z`` constant and field: no term, one sub-step, the kick on: the driver's
    depths are the bytes of ``_loop_az_kick_zlevel`` (10 000 particles, ``pid_offset = 1000``,
    some not alive, some beds above the surface), compiled and in plain Python, on 1 thread
    and on several; status and reason all zero.

    Mutants of the template: the crossing test rendered without terms (``z_refl + 0.0·dt_sub``
    turns the ``-0.0`` that a raised bed under a surface at ``-0.0`` folds to into ``+0.0``);
    a signed ``dt_sub`` in the kick (NaN in the backward rows) -> red."""
    case = _kick_case(10000, 3, z_top)
    old = _old_zlevel(case, field=field, time_dir=time_dir, az_const=2.5e-3)
    for threads in sorted({1, THREADS}):
        z_out, status, reason = _with_threads(threads, lambda: _kick_zlevel(
            kick_only, case, field=field, time_dir=time_dir, az_const=2.5e-3))
        assert z_out.tobytes() == old.tobytes()
        assert not status.any() and not reason.any()
    old_py = _old_zlevel(case, field=field, time_dir=time_dir, az_const=2.5e-3, python=True)
    z_py, _, _ = _kick_zlevel(kick_only, case, field=field, time_dir=time_dir, az_const=2.5e-3,
                              python=True)
    assert z_py.tobytes() == old_py.tobytes() == old.tobytes()


@pytest.mark.parametrize("time_dir", [1.0, -1.0], ids=["forward", "backward"])
def test_kick_only_equals_the_1_3_1_kick_sigma(kick_only, time_dir):
    """Sigma, ``A_z`` constant: the bed ``max(max(H, Dmin) - z0b_min, 0)`` of the step's end
    column, the surface at 0: the driver's depths are the bytes of ``_loop_az_kick_sigma``,
    compiled and in plain Python, on 1 thread and on several.

    Mutant of the template: a signed ``dt_sub`` in the kick -> red in the backward rows."""
    rng = np.random.default_rng(8)
    n = 10000
    H = rng.uniform(-1.0, 30.0, n)
    H[::13] = 0.3                                   # below Dmin
    Dmin, z0b_min = 0.5, 0.1
    z_bot = np.maximum(np.maximum(H, Dmin) - z0b_min, 0.0)
    z = rng.uniform(0.0, 1.0, n) * z_bot
    alive = rng.uniform(0.0, 1.0, n) > 0.15
    nn = np.zeros(n, np.int32)
    release_g = np.zeros(n, np.uint64)

    def old(python=False):
        loop = dif._loop_az_kick_sigma
        if python:
            loop = getattr(loop, "py_func", loop)
        out = np.empty(n)
        loop(z, alive, H, 2.5e-3, Dmin, z0b_min, time_dir * 600.0, np.uint64(99), np.uint64(2),
             np.uint64(17), out, np.uint64(1000))
        return out

    def new(drive=None):
        with pytest.MonkeyPatch.context() as mp:
            if drive is not None:
                mp.setattr(kick_only, "drive", drive)
            return kick_only(alive, z, z_bot, nn, release_g, pid_offset=1000, seed=99, real_id=2,
                             g=17, t_n=0.0, time_dir=time_dir, dt=600.0, dt_sub=600.0, n_sub=1,
                             kick=True, zlevel=False, has_field=False, az_field=None,
                             az_const=2.5e-3, z_levels=None, node_depth=None, z_top=0.0,
                             top=R.TOP[C], bottom=R.BED[C], consts=None, particle={})

    want = old()
    for threads in sorted({1, THREADS}):
        z_out, status, reason = _with_threads(threads, new)
        assert z_out.tobytes() == want.tobytes()
        assert not status.any() and not reason.any()
    z_py, _, _ = new(getattr(kick_only.drive, "py_func", kick_only.drive))
    assert z_py.tobytes() == old(python=True).tobytes() == want.tobytes()


# ---------------------------------------------------------------------------
# 5. Nothing to do
# ---------------------------------------------------------------------------


def test_kick_off_without_terms_is_the_identity(kick_only):
    """Kick off, no term: every depth leaves bit for bit (``-0.0`` and NaN included), both
    code arrays zero.

    Mutant of the template: the crossing test rendered without terms (``-0.0 + 0.0``
    gives ``+0.0``; a depth beyond the bed is moved) -> red."""
    case = _column_case(500, 5, z_top=0.0, field=False)
    case["z"][:3] = (-0.0, np.nan, 1.0e3)
    z_bot = case["z_bot"]
    z_out, status, reason = kick_only(
        case["alive"], case["z"], z_bot, case["nn"], case["release_g"], pid_offset=0, seed=1,
        real_id=0, g=0, t_n=0.0, time_dir=-1.0, dt=600.0, dt_sub=200.0, n_sub=3, kick=False,
        zlevel=True, has_field=False, az_field=None, az_const=1e-3, z_levels=LEVELS,
        node_depth=case["node_depth"], z_top=0.0, top=R.TOP[S], bottom=R.BED[SET], consts=None,
        particle={})
    assert z_out.tobytes() == case["z"].tobytes()
    assert not status.any() and not reason.any()


# ---------------------------------------------------------------------------
# The fingerprint follows the template roots
# ---------------------------------------------------------------------------


def test_drivers_fingerprint_template_roots(monkeypatch):
    """A change of the code of ``reflect_depth`` (a template root of the column driver)
    changes the column driver's fingerprint, not the init driver's.

    Mutant: the template roots of the column driver omitted -> red."""
    echo, _ = _echo_term()
    terms = (echo,)
    column_layout = layout_of(terms, "vertical_velocity")
    column_source = render_column_driver(terms, column_layout)
    module = ColumnEcho.parse_config({})
    init = [bind_kernel(k, ColumnEcho.module_id) for k in module.kernels()
            if k.hook == "init_particles"]
    init_layout = layout_of(init, "init_particles")
    init_source = render_init_driver(init, init_layout)

    def prints():
        return (fingerprint(column_source, [t.spec.function for t in terms],
                            hd.TEMPLATE_ROOTS["column"]),
                fingerprint(init_source, [k.spec.function for k in init],
                            hd.TEMPLATE_ROOTS["init"]))

    before = prints()
    fn = getattr(dif.reflect_depth, "py_func", dif.reflect_depth)
    namespace = {}
    exec(compile("def reflect_depth(z, top, bot):\n"
                 "    L = bot - top\n"
                 "    if L <= 0.0:\n"
                 "        return bot\n"
                 "    return top\n", "<patched>", "exec"), namespace)
    monkeypatch.setattr(fn, "__code__", namespace["reflect_depth"].__code__)
    after = prints()
    assert after[0] != before[0]
    assert after[1] == before[1]
    assert TEMPLATE_ROOTS["init"] == ()
    monkeypatch.undo()
    assert prints() == before


def test_layout_and_argument_refusals(sinker):
    """The layout and the call refuse what the template cannot take, naming it.

    Mutant: the ``dt_sub`` check removed -> red (a zero sub-step passes)."""
    with pytest.raises(ValueError, match="is a fixed input of the hook"):
        render_column_driver((_sinker_term(),), HookLayout(particle=("w_col", "z_refl"),
                                                            constants=()))
    with pytest.raises(ValueError, match="unknown input 'w_col'"):
        render_column_driver((_sinker_term(),), HookLayout(particle=(), constants=()))
    with pytest.raises(ValueError, match="not '<module id>:<name>'"):
        render_column_driver((_sinker_term(),), HookLayout(particle=("w_col",), constants=("w",)))
    two = bind_kernel(KernelSpec("vertical_velocity", phys.w_term, ("w_col", "time_dir"),
                                 ("a", "b")), 45)
    with pytest.raises(ValueError, match="exactly one output"):
        render_column_driver((two,), HookLayout(particle=("w_col",), constants=()))
    case = dict(alive=np.ones(2, bool), z=np.zeros(2), z_bot=np.ones(2), nn=np.zeros(2, np.int32),
                release_g=np.zeros(2, np.uint64), z_levels=LEVELS, node_depth=np.ones(1),
                az_field=None, w_col=np.zeros(2))
    for key, value, message in (("dt", 0.0, "dt must be a finite number > 0"),
                                ("time_dir", 0.5, "time_dir must be 1.0 or -1.0")):
        kwargs = dict(top=C, bed=C, n_sub=1, time_dir=1.0, field=False, z_top=0.0)
        kwargs[key] = value
        with pytest.raises(ValueError, match=message):
            _call(sinker, case, **kwargs)
    with pytest.raises(ValueError, match="dt_sub must be a finite number > 0"):
        sinker(case["alive"], case["z"], case["z_bot"], case["nn"], case["release_g"],
               pid_offset=0, seed=0, real_id=0, g=0, t_n=0.0, time_dir=1.0, dt=60.0, dt_sub=0.0,
               n_sub=1, kick=True, zlevel=True, has_field=False, az_field=None, az_const=0.0,
               z_levels=None, node_depth=None, z_top=0.0, top=R.TOP[C], bottom=R.BED[C],
               consts=None, particle={"w_col": case["w_col"]})
    with pytest.raises(ValueError, match="needs a z-level mesh"):
        sinker(case["alive"], case["z"], case["z_bot"], case["nn"], case["release_g"],
               pid_offset=0, seed=0, real_id=0, g=0, t_n=0.0, time_dir=1.0, dt=60.0, dt_sub=60.0,
               n_sub=1, kick=True, zlevel=False, has_field=True, az_field=np.zeros((7, 1)),
               az_const=0.0, z_levels=LEVELS, node_depth=np.ones(1), z_top=0.0, top=R.TOP[C],
               bottom=R.BED[C], consts=None, particle={"w_col": case["w_col"]})


def test_constants_of_two_modules_with_one_name(tmp_path):
    """Two vertical velocity terms of two modules (ids 71 and 72) that both read
    ``const.w``: each term reads its own module's value, so the speed is 1e-3 + 2e-3 m/s
    and a particle moves ``3e-3 · dt_sub`` per sub-step (no kick).

    Mutant of the template: the constants not keyed by the module (``_vocabulary`` without
    the module check) -> red (the speed 2·2e-3 m/s)."""
    terms = tuple(bind_kernel(KernelSpec("vertical_velocity", phys.init_w, ("const.w",),
                                         ("dw",)), mid) for mid in (71, 72))
    driver = _build(terms, tmp_path / "two")
    values = {constant_key(71, "w"): 1.0e-3, constant_key(72, "w"): 2.0e-3}
    z = np.array([5.0, 20.0, 33.0])
    case = dict(alive=np.ones(3, bool), z=z, z_bot=np.full(3, 80.0), nn=np.zeros(3, np.int32),
                release_g=np.zeros(3, np.uint64), z_levels=LEVELS, node_depth=np.array([80.0]),
                az_field=None)
    z_out, status, _ = _call(driver, case, top=C, bed=C, n_sub=1, time_dir=1.0, field=False,
                             kick=False, z_top=0.0, dt=60.0, consts=_consts(driver, values))
    assert z_out.tobytes() == (z + (1.0e-3 + 2.0e-3) * 60.0).tobytes()
    assert not status.any()
