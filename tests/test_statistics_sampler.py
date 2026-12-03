"""In-run statistics: the forcing of a step (the hook's ``fields``) and the
endpoint sampler.

A sample is a function of the point and the instant alone: the value the
first stage of the unfused Euler step evaluates at the state's position in
each snapshot of the instant's bracket, blended in time per particle.  The
sampler is tested directly (on the synthetic cases of ``_stats_synth`` with
node velocities and scalars linear in longitude, latitude, depth and time)
and through the step loop (a test-local item, ``_SampleProbe``, that samples
the quantities its options name at both ends of every step).

New names of the source are imported inside the tests, so this file can be
collected on a source without them.  All data is synthetic.
"""
from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import numpy as np
import pytest

from kelp.core.config import NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics.base import Accumulator, DenseArray, Statistic, register_item
from kelp.statistics.config import ItemSpec, parse_statistics
from tests import _stats_synth as synth
from tests._bitwise import assert_bitwise

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)
FILE_DT = synth.FILE_DT
#: Points inside the meshes of both cases, away from the edges.
LON = np.array([4.7, 5.1, 5.3, 4.9, 5.05, 4.85])
LAT = np.array([4.8, 5.2, 4.95, 5.05, 4.9, 5.15])
#: Depths between the uppermost and the lowest mid-layer of the 3-D case
#: (interfaces 0, 10, 25, 50, 100 m), where every field of the case is linear.
Z = np.array([12.0, 30.0, 47.0, 20.0, 60.0, 8.0])


@register_item("test_sample_probe")
class _SampleProbe(Statistic):
    """Samples the quantities of ``options["needs"]`` at the end of every step
    (the particles alive or beached there) and, with ``options["start"]``
    (default true), at the start (the particles alive there)."""

    def __init__(self, spec, inputs):
        super().__init__(spec, inputs)
        self.calls = []

    def sample_needs(self):
        o = self.spec.options
        return frozenset(o.get("needs", ())), bool(o.get("start", True))

    def shapes(self, *, windows, cohort_table, three_d, track_reason):
        return {"calls": ((), ())}

    def accumulators(self, weight_term: int = 1):
        return [Accumulator("calls", 1, 1)]

    def start(self, ctx, state_in):
        self.ctx = ctx
        self._n = np.zeros((), dtype=np.int64)

    def update(self, view):
        needs, start = self.sample_needs()
        m0 = np.asarray(view.status0) == ALIVE
        m1 = np.isin(np.asarray(view.status1), (ALIVE, BEACHED))
        rec = {"g": view.g, "m0": m0, "m1": m1, "start": {}, "end": {}}
        for q in sorted(needs):
            if start:
                rec["start"][q] = view.sample(q, "start", m0)
            rec["end"][q] = view.sample(q, "end", m1)
        self.calls.append(rec)
        self._n += 1

    def commit(self):
        return {"calls": DenseArray(self._n.copy(), ())}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _probe_cfg(tmp_path, needs, *, start=True, **section):
    """A parsed section whose one item is the probe (the parser knows no
    probe type: a parsed ``failures`` item is replaced)."""
    raw = {"items": [{"name": "probe", "type": "failures", "by": []}], **section}
    parsed = parse_statistics(raw, Path(tmp_path))
    return dataclasses.replace(parsed, items=(
        ItemSpec(name="probe", type="test_sample_probe",
                 options={"needs": list(needs), "start": bool(start)}),))


def _set(case, tmp_path, needs, *, n_particles, planned_steps, numerics, start=True,
         section=None, **kw):
    cfg = _probe_cfg(tmp_path, needs, start=start, **(section or {}))
    return synth.stats_for(cfg, case, tmp_path, n_particles=n_particles,
                           planned_steps=planned_steps, numerics=numerics, **kw)


def _numerics(dt=FILE_DT / 4.0, integrator="euler", temporal=True, **kw):
    kw.setdefault("uv_interp", "barycentric")
    kw.setdefault("w_interp", "barycentric")
    kw.setdefault("sample_interp", "barycentric")
    return NumericsConfig(dt=float(dt), integrator=integrator, temporal_interp=temporal, **kw)


def _state(lon, lat, z=None, **kw):
    st = make_state(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64),
                    None if z is None else np.asarray(z, dtype=np.float64))
    return st.replace(**kw) if kw else st


def _run(case, init, numerics, *, n_steps, stats=None, direction=1, sample_vars=None,
         on_exhausted="stop", start_time_idx=None, mode=None, shared_cache=None):
    """One ``run_single_realization`` call with its preflight (when ``stats``)."""
    from kelp.tracking import run_single_realization
    mode = dataclasses.replace(mode or case.mode, time_dir=float(direction))
    if sample_vars is not None:
        mode = dataclasses.replace(mode, sample_vars=list(sample_vars))
    n_time = int(case.ds.sizes["time"])
    if start_time_idx is None:
        start_time_idx = 0 if direction > 0 else n_time - 1
    temporal = bool(numerics.temporal_interp)
    if stats is not None:
        stats.preflight(
            state=init, mesh=case.mesh, mode=mode, numerics=numerics, ds=case.ds,
            sim_time_start=None, start_time_idx=start_time_idx, file_times=case.file_times,
            n_time_total=n_time, on_exhausted=on_exhausted, temporal_interp=temporal,
            dt=float(numerics.dt), direction=int(direction), start_step_i=0,
            n_steps=n_steps, particle_offset=0, realization_id=0)
    return run_single_realization(
        case.mesh, case.ds, case.reader, init, mode, numerics, start_time_idx=start_time_idx,
        n_steps=n_steps, n_time_total=n_time, on_exhausted=on_exhausted,
        shared_cache=shared_cache, temporal_interp=temporal, file_times=case.file_times,
        file_dt=case.file_dt, sample_vars=sample_vars, stats=stats)


def _spy_update(stats):
    """Record ``(args, kwargs)`` of every ``stats.update`` call (passed on)."""
    calls = []
    orig = stats.update

    def spy(*args, **kw):
        calls.append({"args": args, "kw": kw, "g": args[2],
                      "fields": kw.get("fields")})
        return orig(*args, **kw)

    stats.update = spy
    return calls


def _spy_reads(monkeypatch):
    """The record indices of every ``_VelCache.get`` call (passed on)."""
    from kelp import tracking
    seen = []
    orig = tracking._VelCache.get

    def get(self, file_idx, *a, **kw):
        seen.append(int(file_idx))
        return orig(self, file_idx, *a, **kw)

    monkeypatch.setattr(tracking._VelCache, "get", get)
    return seen


def _snap(case, i, mode=None, sample_vars=("thetao", "so")):
    """The run's snapshot of record ``i`` (the reader's field, marked as the
    velocity cache marks it)."""
    from kelp.tracking import _mark_depth_linear, _uv_vertical_option
    mode = mode or case.mode
    kw = {"sample_vars": list(sample_vars)} if sample_vars else {}
    vel = case.reader.read_velocities(case.ds, i, case.mesh, mode, **kw)
    return _mark_depth_linear(vel, _uv_vertical_option(mode), case.mesh)


def _sampler(case, numerics, *, mode=None, three_d=None, R=None, dump=None, variables=()):
    from kelp.statistics.sampler import EndpointSampler
    mode = mode or case.mode
    return EndpointSampler(mesh=case.mesh, mode=mode, numerics=numerics,
                           three_d=bool(mode.Fdrift3D) if three_d is None else three_d,
                           R=R, dump=dump, variables=variables)


def _bound(s, prev, state, start, end=None, g=0):
    from kelp.statistics.base import StepFields
    s.bind(g, prev, state, StepFields(start, start if end is None else end, s.mesh,
                                      s.numerics))
    return s


def _bracket(a, b=None, alpha=0.0):
    from kelp.statistics.base import Bracket
    return Bracket(a, a if b is None else b, float(alpha))


def _case_lin(dim):
    if dim == 2:
        case = synth.case_2d(scalars=True, node_velocity=True)
        mode = dataclasses.replace(case.mode, sample_vars=["thetao", "so"])
    else:
        case = synth.case_3d(scalars=True, node_velocity=True)
        mode = dataclasses.replace(case.mode, sample_vars=["thetao", "so"],
                                   uv_vertical="linear")
    return case, mode


def _same_record(snap, case, k, name="unod"):
    """True when ``snap`` holds the u of record ``k`` of a linear case."""
    lon, lat = np.asarray(case.mesh.nodes_lon), np.asarray(case.mesh.nodes_lat)
    want = synth.linear_value(name, lon, lat, 0.0, k * case.file_dt)
    return np.allclose(np.asarray(snap.u, dtype=np.float64), want, rtol=0, atol=1e-12)


def _record_of(snap, case, n=None):
    n = int(case.ds.sizes["time"]) if n is None else n
    hits = [k for k in range(n) if _same_record(snap, case, k)]
    assert len(hits) == 1, hits
    return hits[0]


# ---------------------------------------------------------------------------
# The sample of one point: space, time, the unfused Euler stage
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dim", [2, 3])
def test_linear_fields_in_space_and_time(dim):
    case, mode = _case_lin(dim)
    num = _numerics()
    a, b = _snap(case, 1, mode), _snap(case, 2, mode)
    z = Z if dim == 3 else None
    st = _state(LON, LAT, z)
    mask = np.array([True, True, False, True, True, False])
    alpha = 0.25
    t = (1.0 + alpha) * case.file_dt
    s = _bound(_sampler(case, num, mode=mode), st, st, _bracket(a, b, alpha))
    zz = Z if dim == 3 else 0.0
    for q, name in (("thetao", "thetao"), ("so", "so"), ("u", "unod"), ("v", "vnod")):
        got = s.sample(q, "end", mask)
        want = synth.linear_value(name, LON, LAT, zz, t)
        np.testing.assert_allclose(got[mask], np.broadcast_to(want, LON.shape)[mask],
                                   rtol=0, atol=1e-11, err_msg=q)
        assert np.isnan(got[~mask]).all(), q


@pytest.mark.parametrize("alpha", [0.0, 1.0, 1e-13, 1.0 - 1e-13])
def test_alpha_0_and_1_take_one_snapshot_bit_for_bit(alpha):
    case, mode = _case_lin(3)
    num = _numerics()
    a, b = _snap(case, 1, mode), _snap(case, 2, mode)
    st = _state(LON, LAT, Z)
    mask = np.ones(LON.size, dtype=bool)
    one = b if alpha > 0.5 else a
    dump = []
    s = _bound(_sampler(case, num, mode=mode, dump=dump), st, st, _bracket(a, b, alpha))
    ref = _bound(_sampler(case, num, mode=mode), st, st, _bracket(one))
    for q in ("u", "v", "w", "thetao"):
        assert_bitwise(s.sample(q, "start", mask), ref.sample(q, "start", mask), q)
    assert dump and all(r["xb"] is None for r in dump)


@pytest.mark.parametrize("variant", ["2d_element", "2d_node", "3d_layer", "3d_linear",
                                     "sigma"])
def test_start_sample_equals_the_unfused_euler_stamp(variant, tmp_path):
    from kelp.numerics.integrators import _euler_step_unfused
    lon, lat, z = LON, LAT, Z
    if variant == "2d_element":
        case = synth.case_2d(u=0.3, v=-0.1)
        mode, num, three_d, z = case.mode, _numerics(uv_interp="leastsq"), False, None
        snap = _snap(case, 1, mode, sample_vars=())
    elif variant == "2d_node":
        case, mode = _case_lin(2)
        num, three_d, z = _numerics(), False, None
        snap = _snap(case, 1, mode)
    elif variant in ("3d_layer", "3d_linear"):
        case, mode = _case_lin(3)
        if variant == "3d_layer":
            mode = dataclasses.replace(mode, uv_vertical="layer")
        num, three_d = _numerics(), True
        snap = _snap(case, 1, mode)
    else:
        from tests.test_fesomc_w_contract import SIG_U, _grid, _mode, _write
        from kelp.readers import get_reader
        from types import SimpleNamespace
        glon, glat, tris, _nv = _grid(lat0=5.0)
        E, K, N = tris.shape[0], SIG_U.size, glon.size
        rng = np.random.default_rng(3)
        u = 0.2 + 0.05 * rng.standard_normal((2, E, K - 1))
        v = -0.1 + 0.05 * rng.standard_normal((2, E, K - 1))
        w = 1e-4 * rng.standard_normal((2, K, N))
        w[:, 0, :] = w[:, -1, :] = 0.0
        eta = 0.3 * rng.standard_normal((2, N))
        p = _write(tmp_path / "sig.nc", [0.0, 3600.0], eta, w, u_elem=u, v_elem=v,
                   depth=40.0)
        reader = get_reader("fesomc")
        mesh = reader.load_mesh(SimpleNamespace(meshpath=str(p)))
        ds = reader.open_dataset(str(p))
        mode = _mode()
        snap = reader.read_velocities(ds, 1, mesh, mode)
        ds.close()
        case = SimpleNamespace(mesh=mesh)
        num, three_d = _numerics(uv_interp="leastsq", w_interp="leastsq"), True
        lon, lat = LON, LAT
        z = np.array([3.0, 12.0, 20.0, 7.0, 30.0, 1.0])
    st = _state(lon, lat, z)
    st = st.replace(status=np.where(np.arange(st.n_particles) == 2, NOT_RELEASED,
                                    ALIVE).astype(st.status.dtype))
    out = _euler_step_unfused(st, snap, case.mesh, num.dt, 1.0, 0, three_d,
                              w_interp=num.w_interp, Dmin=num.Dmin, z0b_min=num.z0b_min,
                              uv_interp=num.uv_interp)
    s = _bound(_sampler(case, num, mode=mode, three_d=three_d), st, st, _bracket(snap))
    mask = st.alive_mask
    u, v = s.sample("u", "start", mask), s.sample("v", "start", mask)
    assert np.isfinite(u[mask]).all() and np.isnan(u[~mask]).all()
    assert_bitwise(u[mask], np.asarray(out.u)[mask], "u")
    assert_bitwise(v[mask], np.asarray(out.v)[mask], "v")
    if three_d and variant != "sigma":
        assert_bitwise(s.sample("w", "start", mask)[mask], np.asarray(out.w)[mask], "w")


def test_w_is_nan_outside_the_mask():
    case, mode = _case_lin(3)
    s = _bound(_sampler(case, _numerics(), mode=mode), *([_state(LON, LAT, Z)] * 2),
               _bracket(_snap(case, 1, mode), _snap(case, 2, mode), 0.5))
    mask = np.array([False, True, False, False, True, False])
    for q in ("w", "u", "v", "thetao"):
        got = s.sample(q, "end", mask)
        assert np.isnan(got[~mask]).all(), q
        assert np.isfinite(got[mask]).all(), q


def _one_step(case, mode, num, tmp_path, needs, *, direction=1):
    tmp_path.mkdir(parents=True, exist_ok=True)
    stats = _set(case, tmp_path, needs, n_particles=LON.size, planned_steps=1, numerics=num)
    _run(case, _state(LON, LAT, Z), num, n_steps=1, stats=stats, mode=mode,
         sample_vars=["thetao", "so"], direction=direction)
    return stats.item("probe").calls[0]


def test_w_is_positive_down_and_refused_on_sigma(tmp_path):
    case, mode = _case_lin(3)
    num = _numerics(dt=FILE_DT / 4.0)
    # one Euler step moves the depth by w dt forward and by -w dt backward:
    # w is the flow's velocity, positive down, in both directions
    for direction in (1, -1):
        c = _one_step(case, mode, num, tmp_path / f"d{direction}", ["w", "z"],
                      direction=direction)
        m = c["m0"]
        w = c["start"]["w"][m]
        assert np.abs(w).max() > 1e-6                    # the case has vertical motion
        dz = (c["end"]["z"] - c["start"]["z"])[m] / num.dt
        np.testing.assert_allclose(w, direction * dz, rtol=1e-9, atol=1e-13)
    # refused on a sigma mesh and in a 2-D run
    from types import SimpleNamespace
    init = _state(LON, LAT, Z)
    sig = SimpleNamespace(mesh=SimpleNamespace(vertical_coord="sigma"))
    s = _bound(_sampler(sig, num, mode=mode, three_d=True), init, init,
               _bracket(_snap(case, 1, mode)))
    with pytest.raises(ValueError, match="w is refused on a sigma mesh"):
        s.sample("w", "start", init.alive_mask)
    case2, mode2 = _case_lin(2)
    st2 = _state(LON, LAT)
    s = _bound(_sampler(case2, num, mode=mode2), st2, st2, _bracket(_snap(case2, 1, mode2)))
    with pytest.raises(ValueError, match="w needs a 3-D run"):
        s.sample("w", "start", st2.alive_mask)


def test_elements_are_searched_for_the_sampled_particles_only(monkeypatch):
    from kelp.core.mesh import find_containing_elements
    from kelp.statistics import sampler as smod
    case, mode = _case_lin(2)
    num = _numerics()
    snap = _snap(case, 1, mode)
    st = _state(LON, LAT)
    nn = smod.find_nearest_nodes(case.mesh, st.lon, st.lat)
    e_all, _ok = find_containing_elements(case.mesh, st.lon, st.lat, nn)
    st = st.replace(elem=np.full(st.n_particles, -1, dtype=np.int32))   # stale elements
    sizes = []

    def spy(mesh, lon, lat, nn):
        sizes.append(np.asarray(lon).size)
        return find_containing_elements(mesh, lon, lat, nn)

    monkeypatch.setattr(smod, "find_containing_elements", spy)
    mask = np.array([False, True, False, False, True, False])
    s = _bound(_sampler(case, num, mode=mode), st, st, _bracket(snap))
    u = s.sample("u", "start", mask)
    assert sizes == [2]
    ref = _bound(_sampler(case, num, mode=mode), st.replace(elem=e_all.astype(np.int32)),
                 st.replace(elem=e_all.astype(np.int32)), _bracket(snap))
    assert_bitwise(u[mask], ref.sample("u", "start", mask)[mask], "u")


def test_beached_end_point_is_sampled():
    case, mode = _case_lin(2)
    num = _numerics()
    snap = _snap(case, 1, mode)
    prev = _state(LON, LAT)
    status = np.full(LON.size, ALIVE, dtype=prev.status.dtype)
    status[[1, 4]] = BEACHED
    nn = np.full(LON.size, 7, dtype=np.int32)         # a node far from every point
    nn[1] = -1
    end = prev.replace(status=status, nearest_node=nn)
    s = _bound(_sampler(case, num, mode=mode), prev, end, _bracket(snap))
    mask = np.isin(status, (ALIVE, BEACHED))
    for q, name in (("thetao", "thetao"), ("u", "unod")):
        got = s.sample(q, "end", mask)
        want = synth.linear_value(name, LON, LAT, 0.0, case.file_dt)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-11, err_msg=q)


def test_release_step_start_sample_searches_the_anchor(tmp_path):
    case, mode = _case_lin(2)
    num = _numerics()
    prev = _state(LON, LAT)
    assert (prev.nearest_node == -1).all()
    s = _bound(_sampler(case, num, mode=mode), prev, prev, _bracket(_snap(case, 2, mode)))
    got = s.sample("thetao", "start", prev.alive_mask)
    np.testing.assert_allclose(got, synth.linear_value("thetao", LON, LAT, 0.0,
                                                       2 * case.file_dt), rtol=0, atol=1e-11)
    # through the loop: a particle released at step 2 is sampled at its
    # release point at the release instant
    rs = np.array([0, 2, 0, 0, 3, 0], dtype=np.int32)
    init = prev.replace(release_step=rs, status=np.where(rs > 0, NOT_RELEASED, ALIVE)
                        .astype(prev.status.dtype))
    stats = _set(case, tmp_path, ["thetao"], n_particles=LON.size, planned_steps=4,
                 numerics=num)
    _run(case, init, num, n_steps=4, stats=stats, mode=mode, sample_vars=["thetao"])
    calls = stats.item("probe").calls
    for i, r in ((1, 2), (4, 3)):
        c = calls[r]
        assert c["m0"][i]
        want = synth.linear_value("thetao", LON[i], LAT[i], 0.0, r * num.dt)
        np.testing.assert_allclose(c["start"]["thetao"][i], want, rtol=0, atol=1e-11)
        assert np.isnan(calls[r - 1]["start"]["thetao"][i])      # not released yet


def test_a_snapshot_without_a_listed_variable_is_refused(tmp_path):
    case, mode = _case_lin(2)
    num = _numerics()
    st = _state(LON, LAT)
    bare = _snap(case, 1, mode, sample_vars=())
    s = _bound(_sampler(case, num, mode=mode, variables=("thetao",)), st, st, _bracket(bare))
    with pytest.raises(ValueError, match=r"holds no scalar 'thetao' \(statistics.variables\)"):
        s.sample("thetao", "end", st.alive_mask)
    # through the loop: a run whose snapshots are read without the variable
    stats = _set(case, tmp_path, ["thetao"], n_particles=LON.size, planned_steps=2,
                 numerics=num, section={"variables": ["thetao"]})
    with pytest.raises(ValueError, match=r"holds no scalar 'thetao' \(statistics.variables\)"):
        _run(case, st, num, n_steps=2, stats=stats, mode=mode)


# ---------------------------------------------------------------------------
# Through the loop: the brackets of the step
# ---------------------------------------------------------------------------

def test_step_start_of_g_equals_step_end_of_g_minus_1(tmp_path):
    case, mode = _case_lin(3)
    num = _numerics(dt=FILE_DT / 4.0)
    dump = []
    stats = _set(case, tmp_path, ["u", "v", "w", "thetao"], n_particles=LON.size,
                 planned_steps=7, numerics=num, sample_dump=dump)
    _run(case, _state(LON, LAT, Z), num, n_steps=7, stats=stats, mode=mode,
         sample_vars=["thetao", "so"])
    by = {(r["g"], r["where"], r["quantity"]): r for r in dump}
    n_pairs = 0
    for g in range(1, 7):
        for q in ("u", "v", "w", "thetao"):
            a, b = by[(g, "start", q)], by[(g - 1, "end", q)]
            assert_bitwise(a["index"], b["index"], f"{q} index at {g}")
            assert_bitwise(a["value"], b["value"], f"{q} at {g}")
            n_pairs += 1
    assert n_pairs == 24


def test_fields_brackets_in_temporal_mode(tmp_path):
    case, mode = _case_lin(2)
    num = _numerics(dt=FILE_DT / 4.0)
    stats = _set(case, tmp_path, ["u"], n_particles=LON.size, planned_steps=8, numerics=num)
    calls = _spy_update(stats)
    _run(case, _state(LON, LAT), num, n_steps=8, stats=stats, mode=mode,
         sample_vars=["thetao"])
    f = [c["fields"] for c in calls]
    assert len(f) == 8
    assert [x.start.alpha for x in f] == [0.0, 0.25, 0.5, 0.75] * 2
    assert [x.end.alpha for x in f] == [0.25, 0.5, 0.75, 0.0] * 2
    for g, x in enumerate(f):
        k = g // 4
        assert _record_of(x.start.a, case) == k
        assert _record_of(x.start.b, case) == (k if g % 4 == 0 else k + 1)
        ke = (g + 1) // 4
        assert _record_of(x.end.a, case) == ke
        assert _record_of(x.end.b, case) == (ke if (g + 1) % 4 == 0 else ke + 1)
        assert x.mesh is case.mesh and x.numerics is num


@pytest.mark.parametrize("direction", [1, -1])
def test_a_bracket_on_a_record_reads_no_other_record(direction, tmp_path, monkeypatch):
    case = synth.case_2d(n_time=8, scalars=True, node_velocity=True)
    num = _numerics(dt=FILE_DT)
    seen = _spy_reads(monkeypatch)
    stats = _set(case, tmp_path, ["u"], n_particles=LON.size, planned_steps=3, numerics=num)
    calls = _spy_update(stats)
    _run(case, _state(LON, LAT), num, n_steps=3, stats=stats, direction=direction)
    k = 3 if direction > 0 else 4                   # the record the last step ends on
    assert k + direction not in seen, seen
    end = calls[-1]["fields"].end
    assert end.a is end.b and end.alpha == 0.0
    assert _record_of(end.a, case) == k


def test_z_and_age_need_no_fields(tmp_path):
    case = synth.case_2d(n_time=8)
    num = _numerics(dt=FILE_DT, uv_interp="leastsq")
    init = _state(LON, LAT)
    rs = np.array([0, 2, 0, 0, 1, 0], dtype=np.int32)
    init = init.replace(release_step=rs, status=np.where(rs > 0, NOT_RELEASED, ALIVE)
                        .astype(init.status.dtype))
    stats = _set(case, tmp_path, ["z", "age"], n_particles=LON.size, planned_steps=4,
                 numerics=num)
    assert stats.sample_needs == frozenset()
    assert stats.needs_start is False
    calls = _spy_update(stats)
    _run(case, init, num, n_steps=4, stats=stats)
    assert stats._sampler is None
    assert all(c["fields"] is None and len(c["args"]) == 3 and not c["kw"] for c in calls)
    probe = stats.item("probe").calls
    for c in probe:
        g = c["g"]
        r = np.maximum(rs, 0)
        np.testing.assert_array_equal(c["start"]["age"][c["m0"]], (g - r)[c["m0"]])
        np.testing.assert_array_equal(c["end"]["age"][c["m1"]], (g + 1 - r)[c["m1"]])
        assert np.isnan(c["start"]["age"][~c["m0"]]).all()
        assert c["start"]["age"].dtype == np.float64
        np.testing.assert_array_equal(c["start"]["z"][c["m0"]], 0.0)


def test_last_step_of_a_stop_run_falls_back_to_the_start_bracket(tmp_path):
    case = synth.case_2d(n_time=4, scalars=True, node_velocity=True)
    num = _numerics(dt=0.75 * FILE_DT)
    stats = _set(case, tmp_path, ["u"], n_particles=LON.size, planned_steps=8, numerics=num)
    calls = _spy_update(stats)
    _run(case, _state(LON, LAT), num, n_steps=8, stats=stats)
    # the steps from t = 0, 0.75 h, ..., 3.0 h: the last starts on the last
    # record (3 h) and ends past it, where no bracket exists
    f = calls[-1]["fields"]
    assert [c["g"] for c in calls] == [0, 1, 2, 3, 4]
    assert f.end is f.start
    assert all(c["fields"].end is not c["fields"].start for c in calls[:-1])


def test_discrete_mode_takes_the_next_record(tmp_path):
    case = synth.case_2d(n_time=6, scalars=True, node_velocity=True)
    num = _numerics(dt=FILE_DT, temporal=False)
    for direction in (1, -1):
        stats = _set(case, tmp_path / str(direction), ["u"], n_particles=LON.size,
                     planned_steps=3, numerics=num)
        calls = _spy_update(stats)
        _run(case, _state(LON, LAT), num, n_steps=3, stats=stats, direction=direction)
        k0 = 0 if direction > 0 else 5
        for g, c in enumerate(calls):
            x = c["fields"]
            assert x.start.a is x.start.b and x.end.a is x.end.b
            assert _record_of(x.start.a, case) == k0 + g * direction
            assert _record_of(x.end.a, case) == k0 + (g + 1) * direction


def test_end_bracket_at_the_cycle_seam(tmp_path):
    case = synth.case_2d(n_time=4, scalars=True, node_velocity=True)
    mode = dataclasses.replace(case.mode, sample_vars=["thetao"])
    num = _numerics(dt=FILE_DT / 2.0)
    dump = []
    stats = _set(case, tmp_path, ["thetao"], n_particles=LON.size, planned_steps=8,
                 numerics=num, sample_dump=dump)
    calls = _spy_update(stats)
    _run(case, _state(LON, LAT), num, n_steps=8, stats=stats, sample_vars=["thetao"],
         on_exhausted="cycle")
    # step 6 runs from 3.0 h (the last record) to 3.5 h: the end bracket is
    # the seam interval (record 3, record 0) at the middle
    x = calls[6]["fields"].end
    assert _record_of(x.a, case) == 3 and _record_of(x.b, case) == 0
    assert x.alpha == pytest.approx(0.5, abs=1e-12)
    rec = next(r for r in dump if r["g"] == 6 and r["where"] == "end")
    P = LON.size
    full_lon = np.full(P, 5.0)
    full_lat = np.full(P, 5.0)
    full_lon[rec["index"]] = rec["lon"]
    full_lat[rec["index"]] = rec["lat"]
    st = _state(full_lon, full_lat)
    m = np.zeros(P, dtype=bool)
    m[rec["index"]] = True
    s3 = _bound(_sampler(case, num, mode=mode), st, st, _bracket(_snap(case, 3, mode)))
    s0 = _bound(_sampler(case, num, mode=mode), st, st, _bracket(_snap(case, 0, mode)))
    x3, x0 = s3.sample("thetao", "end", m)[m], s0.sample("thetao", "end", m)[m]
    want = (1.0 - x.alpha) * x3 + x.alpha * x0
    assert_bitwise(rec["value"], want, "seam sample")


# ---------------------------------------------------------------------------
# The dump, resumes, and samples independent of how the run reads
# ---------------------------------------------------------------------------

def test_dump_equals_direct_interpolator_calls(tmp_path):
    case, mode = _case_lin(2)
    num = _numerics(dt=FILE_DT / 4.0)
    dump = []
    stats = _set(case, tmp_path, ["u", "v", "thetao"], n_particles=LON.size,
                 planned_steps=6, numerics=num, sample_dump=dump)
    _run(case, _state(LON, LAT), num, n_steps=6, stats=stats, mode=mode,
         sample_vars=["thetao"])
    assert len(dump) == 6 * 2 * 3
    P = LON.size
    for rec in dump:
        t = (rec["g"] + (0 if rec["where"] == "start" else 1)) * num.dt
        k, frac = divmod(t, case.file_dt)
        k = int(k)
        alpha = frac / case.file_dt
        assert rec["alpha"] == pytest.approx(alpha, abs=1e-12)
        lon, lat = np.full(P, 5.0), np.full(P, 5.0)
        lon[rec["index"]], lat[rec["index"]] = rec["lon"], rec["lat"]
        st = _state(lon, lat)
        m = np.zeros(P, dtype=bool)
        m[rec["index"]] = True
        q = rec["quantity"]

        def direct(i):
            s = _bound(_sampler(case, num, mode=mode), st, st, _bracket(_snap(case, i, mode)))
            return s.sample(q, "end", m)[m]

        xa = direct(k)
        assert_bitwise(rec["xa"], xa, f"xa {q} at {rec['g']} {rec['where']}")
        if alpha == 0.0:
            assert rec["xb"] is None
            assert_bitwise(rec["value"], xa, "value")
        else:
            xb = direct(k + 1)
            assert_bitwise(rec["xb"], xb, "xb")
            assert_bitwise(rec["value"], (1.0 - rec["alpha"]) * xa + rec["alpha"] * xb,
                           "value")
        name = {"u": "unod", "v": "vnod"}.get(q, q)
        np.testing.assert_allclose(rec["value"], synth.linear_value(name, rec["lon"],
                                                                    rec["lat"], 0.0, t),
                                   rtol=0, atol=1e-11)


def test_a_resumed_leg_gives_the_same_dump(tmp_path):
    from kelp.core.config import AppConfig, MeshConfig, TimeConfig
    from kelp.statistics.collection import build_statistics_set
    from kelp.writers import load_restart
    case = synth.case_2d(n_time=8, node_velocity=True)
    num = _numerics(dt=FILE_DT / 2.0)
    n = 8
    cfg = AppConfig(mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                    time=TimeConfig(start_time_idx=0, n_steps=n),
                    statistics=_probe_cfg(tmp_path, ["u", "v"]))

    def leg(store, restart, init, *, n_steps, dump, start_step_i=0, R=None, wet=None):
        s = build_statistics_set(cfg, case.mesh, case.ds, n_particles=init.n_particles,
                                 planned_steps=n, particle_offset=0, output_path=str(store),
                                 start_step_i=start_step_i, restart=R, sample_dump=dump)
        synth.run(case, init, num, n_steps=n_steps, stats=s, start_step_i=start_step_i,
                  checkpoint_freq=4, restart_path=str(restart), wet_streak=wet,
                  sim_time_start=(start_step_i * num.dt) if start_step_i else None)

    whole, legs = [], []
    leg(tmp_path / "w.zarr", tmp_path / "w_r.nc", _state(LON, LAT), n_steps=n, dump=whole)
    restart = tmp_path / "l_r.nc"
    leg(tmp_path / "l1.zarr", restart, _state(LON, LAT), n_steps=4, dump=legs)
    r = load_restart(str(restart))
    assert r["step_i"] == 3
    leg(tmp_path / "l2.zarr", restart, r["state"], n_steps=n - 4, dump=legs,
        start_step_i=r["step_i"] + 1, R=r["statistics"], wet=r["wet_streak"])
    _same_dump(legs, whole)


def _tracking_cfg(tmp_path, *, n_steps=6, needs=("u", "v", "thetao"), **over):
    cfg = synth.case_2d_config(tmp_path, scalars=True, node_velocity=True, n_steps=n_steps,
                               statistics={"items": [{"name": "probe", "type": "failures",
                                                      "by": []}],
                                           "variables": ["thetao"],
                                           **over.pop("section", {})},
                               **over)
    stats = dataclasses.replace(cfg.statistics, items=(
        ItemSpec(name="probe", type="test_sample_probe",
                 options={"needs": list(needs), "start": True}),))
    return dataclasses.replace(cfg, statistics=stats)


def _tracked_dump(cfg, monkeypatch):
    """``run_tracking(cfg)`` with a sample dump injected into the set."""
    import contextlib
    import io
    from kelp import tracking
    from kelp.statistics import collection
    dump = []
    orig = collection.build_statistics_set

    def build(*a, **kw):
        kw["sample_dump"] = dump
        return orig(*a, **kw)

    monkeypatch.setattr(collection, "build_statistics_set", build)
    with contextlib.redirect_stdout(io.StringIO()):
        tracking.run_tracking(cfg)
    monkeypatch.setattr(collection, "build_statistics_set", orig)
    return dump


def _same_dump(a, b):
    assert [(r["g"], r["where"], r["quantity"]) for r in a] == \
        [(r["g"], r["where"], r["quantity"]) for r in b]
    assert a
    for x, y in zip(a, b):
        for f in ("index", "lon", "lat", "value", "xa"):
            assert_bitwise(x[f], y[f], f"{f} at {x['g']} {x['where']} {x['quantity']}")


def test_samples_do_not_depend_on_the_trajectory_selection(tmp_path, monkeypatch):
    base = _tracked_dump(_tracking_cfg(tmp_path / "all", section={"trajectories": "all"}),
                         monkeypatch)
    none = _tracked_dump(_tracking_cfg(tmp_path / "none", section={"trajectories": "none"}),
                         monkeypatch)
    _same_dump(none, base)


def test_samples_under_prefetch_and_shared_cache(tmp_path, monkeypatch):
    import xarray as xr
    from kelp import tracking
    evictions = []
    orig_evict = tracking._VelCache.evict_except

    def evict(self, keep):
        evictions.append(set(keep))
        return orig_evict(self, keep)

    monkeypatch.setattr(tracking._VelCache, "evict_except", evict)
    base = _tracked_dump(_tracking_cfg(tmp_path / "p1"), monkeypatch)
    n_evict = len(evictions)
    pre = _tracked_dump(_tracking_cfg(tmp_path / "p3", prefetch_size=3), monkeypatch)
    shared_dir = tmp_path / "shm"
    shared_dir.mkdir()
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sh = _tracked_dump(_tracking_cfg(tmp_path / "sh", shared_fields_dir=str(shared_dir),
                                         shared_fields_generation="sampler-test"),
                           monkeypatch)
    assert not [w for w in caught if "shared_fields" in str(w.message)]
    assert any(shared_dir.iterdir())                     # the shared cache was used
    _same_dump(pre, base)
    _same_dump(sh, base)
    # trajectories as without statistics samples
    with xr.open_dataset(tmp_path / "p1" / "out.nc") as a, \
            xr.open_dataset(tmp_path / "p3" / "out.nc") as b, \
            xr.open_dataset(tmp_path / "sh" / "out.nc") as c:
        for name in ("lon", "lat"):
            np.testing.assert_array_equal(a[name].values, b[name].values)
            np.testing.assert_array_equal(a[name].values, c[name].values)
    # the statistics evict nothing: the run of the plain cache evicts as often
    # with and without the sampling item
    evictions.clear()
    _tracked_dump(_tracking_cfg(tmp_path / "p1n", needs=()), monkeypatch)
    assert len(evictions) == n_evict


def test_statistics_never_write_into_a_snapshot(tmp_path, monkeypatch):
    from kelp import tracking
    case, mode = _case_lin(3)
    num = _numerics(dt=FILE_DT / 4.0)
    held = {}
    orig = tracking._VelCache.get

    def digest(snap):
        h = hashlib.sha256()
        for name in ("u", "v", "w", "eta"):
            a = getattr(snap, name, None)
            if a is not None:
                h.update(np.ascontiguousarray(a).tobytes())
        for k in sorted(snap.scalars or {}):
            h.update(np.ascontiguousarray(snap.scalars[k]).tobytes())
        return h.hexdigest()

    def get(self, file_idx, *a, **kw):
        snap = orig(self, file_idx, *a, **kw)
        held.setdefault(id(snap), (snap, digest(snap)))
        return snap

    monkeypatch.setattr(tracking._VelCache, "get", get)
    stats = _set(case, tmp_path, ["u", "v", "w", "thetao", "so"], n_particles=LON.size,
                 planned_steps=6, numerics=num)
    _run(case, _state(LON, LAT, Z), num, n_steps=6, stats=stats, mode=mode,
         sample_vars=["thetao", "so"])
    assert len(held) >= 2
    for snap, d in held.values():
        assert digest(snap) == d


def test_format1_set_gets_no_fields(tmp_path, monkeypatch):
    from kelp import tracking
    case = synth.case_2d(n_time=8)
    num = _numerics(dt=FILE_DT / 2.0, uv_interp="leastsq")
    section = {"grids": {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}},
               "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
    n_brackets = {}
    orig = tracking._resolve_time_bracket

    def spy(*a, **kw):
        n_brackets["n"] = n_brackets.get("n", 0) + 1
        return orig(*a, **kw)

    monkeypatch.setattr(tracking, "_resolve_time_bracket", spy)
    _run(case, _state(LON, LAT), num, n_steps=5)
    without = n_brackets.pop("n")
    stats = synth.stats_for(section, case, tmp_path, n_particles=LON.size, planned_steps=5,
                            numerics=num)
    assert stats.sample_needs == frozenset()
    calls = _spy_update(stats)
    _run(case, _state(LON, LAT), num, n_steps=5, stats=stats)
    assert n_brackets["n"] == without
    assert len(calls) == 5
    assert all(len(c["args"]) == 3 and not c["kw"] for c in calls)
    assert stats._sampler is None


def test_rotated_frame_matches_the_unrotated_run(tmp_path):
    """At the mesh nodes the interpolation gives the node values in both
    frames, so the geographic samples of the rotated mesh equal those of the
    geographic mesh to rounding; a sample left in the rotated frame differs
    by the angle between the frames."""
    import pandas as pd
    import xarray as xr
    from kelp.core.config import MeshConfig, ModeConfig
    from kelp.core.rotation import euler_matrix
    from kelp.readers import get_reader
    from tests.test_rotated_frame import _GRID_ELEMS_0, _grid_coords, _make_fesom2_diag
    lon, lat = _grid_coords(lat_centre=5.0, lon_centre=0.0)
    mp = _make_fesom2_diag(tmp_path, lon, lat, _GRID_ELEMS_0, tag="rot")
    n_time = 3
    t = np.arange(n_time, dtype=np.float64) * FILE_DT
    data = {name: (("time", "nod2"), synth.linear_value(name, lon[None, :], lat[None, :] ,
                                                        0.0, t[:, None]))
            for name in ("unod", "vnod", "thetao")}
    data["ssh"] = (("time", "nod2"), np.zeros((n_time, lon.size)))
    dp = tmp_path / "rot_data.nc"
    xr.Dataset(data, coords={"time": pd.date_range("2001-01-01", periods=n_time,
                                                   freq="3600s")}).to_netcdf(dp)
    reader = get_reader("fesom2")
    mode = ModeConfig(Fdrift2D=True, Fdrift3D=False, var_u="unod", var_v="vnod",
                      sample_vars=["thetao"])
    num = _numerics()
    out = {}
    for rot in (None, "fesom2"):
        mesh = reader.load_mesh(MeshConfig(type="fesom2", meshpath=str(mp), rotation=rot))
        ds = reader.open_dataset(str(dp))
        from types import SimpleNamespace
        c = SimpleNamespace(mesh=mesh, ds=ds, reader=reader, mode=mode, file_dt=FILE_DT)
        a, b = _snap(c, 1, mode, ("thetao",)), _snap(c, 2, mode, ("thetao",))
        ds.close()
        st = _state(np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat))
        R = None if rot is None else euler_matrix(*mesh.rotation_angles)
        s = _bound(_sampler(c, num, mode=mode, three_d=False, R=R), st, st,
                   _bracket(a, b, 0.25))
        m = st.alive_mask
        out[rot] = {q: s.sample(q, "end", m) for q in ("u", "v", "thetao")}
    for q in ("u", "v", "thetao"):
        np.testing.assert_allclose(out["fesom2"][q], out[None][q], rtol=0, atol=1e-9,
                                   err_msg=q)
