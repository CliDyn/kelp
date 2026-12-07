"""In-run statistics: ``delta_<name>`` quantities of a ``sums`` item.

A ``delta_<name>`` quantity sums the per-step change of ``<name>`` (a scalar
of ``statistics.variables``, a derived scalar such as sigma2, or ``z``) over
the steps from ALIVE to ALIVE: ``dI = rint(x1 / q) - rint(x0 / q)`` of the
step's start and end samples, with the quantum ``q`` of ``<name>``.

Tests cover:
- the store equals sums of Python integers formed from the start and end
  samples of every step (3-D, sigma2, theta and depth changes, products, a
  late release whose release step counts);
- which steps count: pre-step and post-step status ALIVE only (the
  stranding, resting, resuspension, OUTSIDE and EXPIRED steps do not; a not
  finite sample is invalid);
- the sum of the changes over an uninterrupted stretch telescopes to the
  difference of the rounded end values;
- ``beyond`` under ``beyond_max: count`` and the refusal under ``refuse``,
  whose message gives the physical change;
- an endpoint whose integer value reaches ``2**53`` is beyond, never invalid;
- the decoded mean uses the quantum of ``<name>``;
- ``every_steps`` and ``min_follow_up_days`` sample single steps;
- the path without Numba gives the same arrays as the compiled path.

All data is synthetic.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from kelp.core.config import NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics import open_statistics
from kelp.statistics import sums as sums_mod
from kelp.statistics.base import Bracket, StepFields
from kelp.statistics.eos import sigma2_teos10
from tests import _stats_synth as synth

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
EXPIRED = int(ParticleStatus.EXPIRED)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)

GRID = {"lonlat": {"lon": [3.0, 7.0, 2.0], "lat": [3.0, 7.0, 2.0]}}
DERIVED = {"sigma2": {"formula": "sigma2_teos10", "theta": "thetao", "salinity": "so"}}


def _num_elem(dt: float = 3600.0) -> NumericsConfig:
    """Numerics of the element-velocity 2-D case."""
    return NumericsConfig(dt=float(dt), integrator="euler", temporal_interp=True,
                          sample_interp="barycentric")


def _num_node(dt: float = 3600.0) -> NumericsConfig:
    """Numerics of the node-velocity cases."""
    return NumericsConfig(dt=float(dt), integrator="euler", temporal_interp=True,
                          uv_interp="barycentric", w_interp="barycentric",
                          sample_interp="barycentric")


def _state(lon, lat, z=None, **kw):
    st = make_state(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64),
                    None if z is None else np.asarray(z, dtype=np.float64))
    return st.replace(**kw) if kw else st


def _run(case, init, num, section, tmp_path, *, n_steps, dump=None, log=None,
         name="stats.zarr"):
    """Build, preflight and run ``run_single_realization`` from record 0;
    ``log`` collects the statuses and depths of every step the set sees."""
    from kelp.tracking import run_single_realization

    store = tmp_path / name
    stats = synth.stats_for(section, case, tmp_path, n_particles=init.n_particles,
                            planned_steps=n_steps, numerics=num, output_path=str(store),
                            sample_dump=dump)
    if log is not None:
        orig = stats.update

        def update(prev, state, g, fields=None):
            log.append({"g": int(g), "s0": np.array(prev.status), "s1": np.array(state.status),
                        "z0": None if prev.z is None else np.array(prev.z),
                        "z1": None if state.z is None else np.array(state.z)})
            return orig(prev, state, g, fields)

        stats.update = update
    n_time = int(case.ds.sizes["time"])
    stats.preflight(
        state=init, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
        sim_time_start=None, start_time_idx=0, file_times=case.file_times,
        n_time_total=n_time, on_exhausted="stop", temporal_interp=True,
        dt=float(num.dt), direction=1, start_step_i=0, n_steps=n_steps,
        particle_offset=0, realization_id=0)
    sample_vars = stats.read_vars() or None
    run_single_realization(
        case.mesh, case.ds, case.reader, init, case.mode, num, start_time_idx=0,
        n_steps=n_steps, n_time_total=n_time, verbose=False, temporal_interp=True,
        file_times=case.file_times, file_dt=case.file_dt, sample_vars=sample_vars,
        stats=stats)
    return open_statistics(str(store))


def _dumped(dump, quantity, where, g, n):
    """The sampler's values of ``quantity`` at the end ``where`` of step ``g``
    (NaN for particles not sampled)."""
    out = np.full(n, np.nan)
    for rec in dump:
        if rec["quantity"] == quantity and rec["where"] == where and rec["g"] == g:
            out[rec["index"]] = rec["value"]
    return out


def _dumped_steps(dump, where="end"):
    return sorted({int(rec["g"]) for rec in dump if rec["where"] == where})


def _iq(x: float, quantum: float) -> int:
    """``rint(x / quantum)`` as a Python integer (half to even, float64 division)."""
    return int(np.rint(np.float64(x) / np.float64(quantum)))


def _total(ds, name) -> int:
    return int(ds[name].values.astype(object).sum())


# ---------------------------------------------------------------------------
# Exact sums against Python integers (3-D, sigma2, theta, z, products)
# ---------------------------------------------------------------------------

def _case_3d_section():
    return {
        "variables": ["thetao", "so"],
        "derived": DERIVED,
        "quantities": {"thetao": {"quantum": 1e-4, "max": 40.0},
                       "so": {"quantum": 1e-4, "max": 45.0},
                       "sigma2": {"quantum": 1e-5, "max": 50.0},
                       "z": {"quantum": 0.05},
                       "delta_sigma2": {"max": 0.5}},
        "grids": {"g": GRID},
        "items": [{
            "name": "d", "type": "sums", "by": ["cell"], "grid": "g",
            "quantities": ["delta_sigma2", "delta_thetao", "delta_z"],
            "products": [["delta_sigma2", "delta_sigma2"], ["delta_sigma2", "delta_z"],
                         ["delta_thetao", "delta_z"], ["delta_z", "delta_z"]],
        }],
    }


def _case_3d_init(n=40, late=(3, 11, 25)):
    rng = np.random.default_rng(11)
    lon = rng.uniform(4.3, 5.7, n)
    lat = rng.uniform(4.3, 5.7, n)
    z = rng.uniform(5.0, 90.0, n)
    release = np.zeros(n, dtype=np.int32)
    release[list(late)] = 2
    status = np.where(release > 0, NOT_RELEASED, ALIVE).astype(np.int8)
    init = _state(lon, lat, z)
    return init.replace(release_step=release, status=status.astype(init.status.dtype))


def _python_sums(log, dump, quantities, products, n, Q):
    """``n``, ``invalid``, ``beyond`` and the sums of Python integers of the
    changes over every ALIVE-to-ALIVE step of ``log``.

    ``Q``: name -> (quantum of the base, i_max of the delta)."""
    n_ok = n_inv = n_bey = 0
    sums = {q: 0 for q in quantities}
    prods = {pair: 0 for pair in products}
    for rec in log:
        g = rec["g"]
        ends = {}
        for where in ("start", "end"):
            th = _dumped(dump, "thetao", where, g, n)
            so = _dumped(dump, "so", where, g, n)
            ends[where] = {"thetao": th, "so": so, "sigma2": sigma2_teos10(th, so),
                           "z": rec["z0"] if where == "start" else rec["z1"]}
        elig = (rec["s0"] == ALIVE) & (rec["s1"] == ALIVE)
        for p in np.flatnonzero(elig):
            vals = {}
            fin = True
            bey = False
            for q in quantities:
                base = q[len("delta_"):]
                x0 = float(ends["start"][base][p])
                x1 = float(ends["end"][base][p])
                if not (np.isfinite(x0) and np.isfinite(x1)):
                    fin = False
                    continue
                quantum, i_max = Q[q]
                i0, i1 = _iq(x0, quantum), _iq(x1, quantum)
                if abs(i0) >= 2 ** 53 or abs(i1) >= 2 ** 53 or abs(i1 - i0) > i_max:
                    bey = True
                vals[q] = i1 - i0
            if not fin:
                n_inv += 1
            elif bey:
                n_bey += 1
            else:
                n_ok += 1
                for q in quantities:
                    sums[q] += vals[q]
                for a, b in products:
                    prods[(a, b)] += vals[a] * vals[b]
    return n_ok, n_inv, n_bey, sums, prods


def test_delta_sums_equal_python_integer_sums(tmp_path):
    case = synth.case_3d(n_time=8, scalars=True)
    init = _case_3d_init()
    section = _case_3d_section()
    dump, log = [], []
    res = _run(case, init, _num_node(), section, tmp_path, n_steps=6, dump=dump, log=log)
    ds = res.items["d"]
    item = section["items"][0]
    quantities = tuple(item["quantities"])
    products = tuple(tuple(p) for p in item["products"])
    attrs = ds.attrs["quantities"]
    assert attrs["delta_sigma2"]["quantum"] == 1e-5
    assert attrs["delta_thetao"]["quantum"] == 1e-4
    assert attrs["delta_z"]["quantum"] == 0.05
    Q = {q: (attrs[q]["quantum"], int(np.rint(attrs[q]["max"] / attrs[q]["quantum"])))
         for q in quantities}
    # the start and end samples are those of the bases, never of the delta names
    assert {rec["quantity"] for rec in dump} == {"thetao", "so"}
    assert _dumped_steps(dump, "start") == _dumped_steps(dump, "end") == list(range(6))
    # a late release: not released before step 2, ALIVE at the start of its release step
    late = 3
    assert log[1]["s0"][late] == NOT_RELEASED and log[2]["s0"][late] == ALIVE
    n_ok, n_inv, n_bey, sums, prods = _python_sums(log, dump, quantities, products,
                                                   init.n_particles, Q)
    # the late particles count from their release step on: 3 particles miss 2 steps
    assert n_ok + n_inv + n_bey == 40 * 6 - 3 * 2
    assert n_ok > 200 and n_inv == 0 and n_bey == 0
    assert _total(ds, "n") == n_ok
    assert _total(ds, "invalid") == n_inv
    assert _total(ds, "beyond") == n_bey
    assert int(ds["outside"].values) == 0
    for q in quantities:
        assert _total(ds, f"sum_{q}") == sums[q], q
        assert sums[q] != 0, q
    for a, b in products:
        assert _total(ds, f"sum_{a}__{b}") == prods[(a, b)], (a, b)


# ---------------------------------------------------------------------------
# Which steps count
# ---------------------------------------------------------------------------

def _hand_set(tmp_path, n, dump):
    """A begun set with a ``delta_thetao`` item on :func:`synth.case_2d`
    with scalars, thetao NaN on the nodes east of 6.4; returns the set and
    the forcing of a step."""
    case = synth.case_2d(n_time=4, u=0.0, v=0.3, scalars=True)
    ds = case.ds.copy(deep=True)
    lon_nodes = np.asarray(case.mesh.nodes_lon)
    th = ds["thetao"].values.copy()
    th[:, lon_nodes > 6.4] = np.nan
    ds["thetao"].values = th
    case = dataclasses.replace(case, ds=ds)
    num = _num_elem()
    section = {"variables": ["thetao"],
               "quantities": {"thetao": {"quantum": 1e-3, "max": 50.0}},
               "grids": {"g": GRID},
               "items": [{"name": "d", "type": "sums", "by": ["cell"], "grid": "g",
                          "quantities": ["delta_thetao"]}]}
    stats = synth.stats_for(section, case, tmp_path, n_particles=n, planned_steps=4,
                            numerics=num, sample_dump=dump)
    init = _state(np.full(n, 5.0), np.full(n, 5.0))
    stats.begin(mesh=case.mesh, state=init, mode=case.mode, numerics=num, t_g0=0.0,
                on_axis=True, epoch=None, dt=float(num.dt), direction=1, start_step_i=0,
                n_steps=4, particle_offset=0, realization_id=0)
    s0 = case.reader.read_velocities(case.ds, 0, case.mesh, case.mode, sample_vars=["thetao"])
    s1 = case.reader.read_velocities(case.ds, 1, case.mesh, case.mode, sample_vars=["thetao"])
    fields = StepFields(Bracket(s0, s1, 0.0), Bracket(s0, s1, 0.5), case.mesh, num)
    return stats, fields


def test_delta_eligibility_alive_to_alive(tmp_path):
    # (pre-step status, post-step status) per particle; every particle moves 0.01
    # degrees north; particle 8 ends on the NaN part of thetao (a gap)
    pairs = [(ALIVE, ALIVE),            # 0: counts (also the release step: ALIVE after activation)
             (ALIVE, BEACHED),          # 1: stranding step
             (BEACHED, BEACHED),        # 2: resting
             (BEACHED, ALIVE),          # 3: resuspension step
             (ALIVE, OUTSIDE),          # 4: ends outside
             (EXPIRED, EXPIRED),        # 5: a step after the expiry
             (NOT_RELEASED, NOT_RELEASED),  # 6: not released
             (ALIVE, ALIVE),            # 7: counts, does not move: the field's change in time
             (ALIVE, ALIVE),            # 8: a NaN end sample: invalid
             (ALIVE, EXPIRED)]          # 9: the step that ends expired
    n = len(pairs)
    dump = []
    stats, fields = _hand_set(tmp_path, n, dump)
    lon0 = np.array([4.2, 4.4, 4.6, 4.8, 5.0, 5.2, 5.4, 5.6, 5.8, 4.0])
    lat0 = np.full(n, 5.0)
    lon1 = lon0.copy()
    lon1[8] = 6.8
    lat1 = lat0 + 0.01
    lat1[7] = lat0[7]
    s0 = np.array([a for a, _ in pairs])
    s1 = np.array([b for _, b in pairs])
    prev = _state(lon0, lat0)
    prev = prev.replace(status=s0.astype(prev.status.dtype))
    post = _state(lon1, lat1)
    post = post.replace(status=s1.astype(post.status.dtype))
    stats.update(prev, post, 0, fields)
    item = stats._items["d"]
    # the integer scratch and the float64 changes, integer and physical, per quantity
    assert item.scratch_bytes(10) == 24 * 10
    out = item.commit()
    x0 = _dumped(dump, "thetao", "start", 0, n)
    x1 = _dumped(dump, "thetao", "end", 0, n)
    # only the ALIVE-to-ALIVE particles are sampled, at both ends
    assert np.flatnonzero(np.isfinite(x0)).tolist() == [0, 7, 8]
    assert np.flatnonzero(np.isfinite(x1)).tolist() == [0, 7]
    want = sum(_iq(x1[p], 1e-3) - _iq(x0[p], 1e-3) for p in (0, 7))
    assert x1[7] != x0[7]
    assert int(out["n"].data.sum()) == 2
    assert int(out["invalid"].data.sum()) == 1
    assert int(out["beyond"].data.sum()) == 0
    assert int(out["outside"].data) == 0
    assert int(out["sum_delta_thetao"].data.sum()) == want


# ---------------------------------------------------------------------------
# Telescoping, decoding, beyond and refusal (one 2-D track family)
# ---------------------------------------------------------------------------

def _case_2d(n_time=10):
    return synth.case_2d(n_time=n_time, u=0.0, v=0.3, scalars=True)


def _section_2d(max_delta=None, beyond_max=None, **item):
    q = {"thetao": {"quantum": 0.01, "max": 50.0}}
    if max_delta is not None:
        q["delta_thetao"] = {"max": max_delta}
    sec = {"variables": ["thetao"], "quantities": q, "grids": {"g": GRID},
           "items": [{"name": "d", "type": "sums", "by": ["cell"], "grid": "g",
                      "quantities": ["delta_thetao"], **item}]}
    if beyond_max is not None:
        sec["beyond_max"] = beyond_max
    return sec


LON3 = [4.4, 5.0, 5.6]
LAT3 = [4.4, 4.9, 5.3]


def test_delta_sums_telescope_over_a_stretch(tmp_path):
    dump = []
    n_steps = 6
    res = _run(_case_2d(), _state(LON3, LAT3), _num_elem(), _section_2d(), tmp_path,
               n_steps=n_steps, dump=dump)
    ds = res.items["d"]
    first = _dumped(dump, "thetao", "start", 0, 3)
    last = _dumped(dump, "thetao", "end", n_steps - 1, 3)
    # the end sample of a step is the start sample of the next, bit for bit
    for g in range(n_steps - 1):
        assert (_dumped(dump, "thetao", "end", g, 3).tobytes()
                == _dumped(dump, "thetao", "start", g + 1, 3).tobytes())
    want = sum(_iq(last[p], 0.01) - _iq(first[p], 0.01) for p in range(3))
    assert _total(ds, "n") == 3 * n_steps
    assert _total(ds, "sum_delta_thetao") == want
    # the change of one step is ~7.7 quanta, so the rounded change of each step
    # (8 per step) would not telescope
    assert want < 8 * 3 * n_steps


def test_delta_mean_decoded_with_the_true_quantum(tmp_path):
    dump = []
    n_steps = 6
    res = _run(_case_2d(), _state(LON3, LAT3), _num_elem(), _section_2d(), tmp_path,
               n_steps=n_steps, dump=dump)
    ds = res.items["d"]
    attrs = ds.attrs["quantities"]["delta_thetao"]
    assert attrs == {"quantum": 0.01, "max": 100.0, "units": "degC"}
    n = ds["n"].values
    s = ds["sum_delta_thetao"].values
    m = ds["mean_delta_thetao"].values
    has = n > 0
    np.testing.assert_array_equal(m[has], s[has] * 0.01 / n[has])
    # the mean change per step is that of the samples (to the rounding of the ends)
    first = _dumped(dump, "thetao", "start", 0, 3)
    last = _dumped(dump, "thetao", "end", n_steps - 1, 3)
    mean = float(np.sum(m[has] * n[has]) / n.sum())
    want = float(np.sum(last - first)) / (3 * n_steps)
    assert abs(mean - want) <= 0.01 / n_steps
    assert 0.07 < mean < 0.085


@pytest.mark.parametrize("jit", [True, False], ids=["compiled", "numpy"])
def test_delta_beyond_and_refuse(tmp_path, monkeypatch, jit):
    if not jit:
        monkeypatch.setattr(sums_mod, "_HAVE_NUMBA", False)
    # max 0.05 = 5 quanta; every step changes thetao by ~7.7 quanta
    res = _run(_case_2d(), _state(LON3, LAT3), _num_elem(),
               _section_2d(max_delta=0.05, beyond_max="count"), tmp_path, n_steps=4,
               name="count.zarr")
    ds = res.items["d"]
    assert _total(ds, "beyond") == 12
    assert _total(ds, "n") == 0 and _total(ds, "invalid") == 0
    assert _total(ds, "sum_delta_thetao") == 0
    dump = []
    with pytest.raises(ValueError) as exc:
        _run(_case_2d(), _state(LON3, LAT3), _num_elem(), _section_2d(max_delta=0.05),
             tmp_path, n_steps=4, dump=dump, name="refuse.zarr")
    change = float(_dumped(dump, "thetao", "end", 0, 3)[0]
                   - _dumped(dump, "thetao", "start", 0, 3)[0])
    msg = str(exc.value)
    assert f"quantity 'delta_thetao' = {change!r} at step 0 (particle 0)" in msg
    assert "max = 0.05" in msg and "statistics.quantities.delta_thetao.max" in msg


HUGE = 1.5 * 2.0 ** 53


def _case_huge():
    """thetao = 1.5 * 2**53 + 4 k at record k, the same on every node."""
    case = _case_2d(n_time=6)
    ds = case.ds.copy(deep=True)
    k = np.arange(ds.sizes["time"], dtype=np.float64)[:, None]
    ds["thetao"].values = np.broadcast_to(HUGE + 4.0 * k, ds["thetao"].shape).copy()
    return dataclasses.replace(case, ds=ds)


def _section_huge(beyond_max=None):
    sec = {"variables": ["thetao"], "quantities": {"thetao": {"quantum": 1.0, "max": 10.0}},
           "grids": {"g": GRID},
           "items": [{"name": "d", "type": "sums", "by": ["cell"], "grid": "g",
                      "quantities": ["delta_thetao"]}]}
    if beyond_max is not None:
        sec["beyond_max"] = beyond_max
    return sec


@pytest.mark.parametrize("jit", [True, False], ids=["compiled", "numpy"])
def test_delta_huge_endpoint_is_beyond_not_invalid(tmp_path, monkeypatch, jit):
    if not jit:
        monkeypatch.setattr(sums_mod, "_HAVE_NUMBA", False)
    # both ends finite with an integer value of ~1.5 * 2**53 and a change of ~4 quanta,
    # well inside the bound of delta_thetao (20): beyond, not invalid and not counted
    dump = []
    res = _run(_case_huge(), _state(LON3, LAT3), _num_elem(), _section_huge("count"),
               tmp_path, n_steps=3, dump=dump, name="count.zarr")
    x0 = _dumped(dump, "thetao", "start", 0, 3)
    x1 = _dumped(dump, "thetao", "end", 0, 3)
    assert np.isfinite(x0).all() and (np.abs(x0) >= 2.0 ** 53).all()
    assert (np.abs(x1 - x0) <= 20.0).all()
    ds = res.items["d"]
    assert _total(ds, "beyond") == 9
    assert _total(ds, "invalid") == 0 and _total(ds, "n") == 0
    dump = []
    with pytest.raises(ValueError) as exc:
        _run(_case_huge(), _state(LON3, LAT3), _num_elem(), _section_huge(), tmp_path,
             n_steps=3, dump=dump, name="refuse.zarr")
    change = float(_dumped(dump, "thetao", "end", 0, 3)[0]
                   - _dumped(dump, "thetao", "start", 0, 3)[0])
    msg = str(exc.value)
    assert f"quantity 'delta_thetao' = {change!r} at step 0 (particle 0)" in msg
    assert "1e+300" not in msg


# ---------------------------------------------------------------------------
# every_steps and min_follow_up_days
# ---------------------------------------------------------------------------

def test_delta_every_steps_and_follow_up(tmp_path):
    case = synth.case_2d(n_time=12, u=0.1, v=0.2, scalars=True, calendar="proleptic_gregorian")
    sched = {"window": "d", "every_steps": 2, "min_follow_up_days": 0.1}
    section = {"variables": ["thetao"],
               "quantities": {"thetao": {"quantum": 0.01, "max": 50.0}},
               "grids": {"g": GRID}, "windows": {"d": {"every": "1D"}},
               "items": [{"name": "c", "type": "counts", "by": ["cell", "window"],
                          "grid": "g", **sched},
                         {"name": "d", "type": "sums", "by": ["cell", "window"],
                          "grid": "g", "quantities": ["delta_thetao"], **sched}]}
    dump = []
    n_steps = 8
    res = _run(case, _state(LON3, LAT3), _num_elem(), section, tmp_path, n_steps=n_steps,
               dump=dump)
    dc, ds = res.items["c"], res.items["d"]
    np.testing.assert_array_equal(ds["n"].values, dc["count"].values)
    assert ds.attrs["sample_phase"] == dc.attrs["sample_phase"]
    assert ds.attrs["last_counted_g"] == dc.attrs["last_counted_g"]
    steps = _dumped_steps(dump, "end")
    assert steps == _dumped_steps(dump, "start")
    assert 0 < len(steps) < n_steps
    assert all((g - steps[0]) % 2 == 0 for g in steps)
    assert _total(ds, "n") == 3 * len(steps)
    # each sampled step adds its own change, not the change since the last sample
    want = 0
    for g in steps:
        x0 = _dumped(dump, "thetao", "start", g, 3)
        x1 = _dumped(dump, "thetao", "end", g, 3)
        want += sum(_iq(x1[p], 0.01) - _iq(x0[p], 0.01) for p in range(3))
    assert _total(ds, "sum_delta_thetao") == want


# ---------------------------------------------------------------------------
# The path without Numba
# ---------------------------------------------------------------------------

def _case_mixed():
    """Node velocities; thetao steps by 0.087 and 0.207 in alternate records
    (beyond a bound of 0.15 every other step) and is NaN east of 6.0."""
    case = synth.case_2d(n_time=8, scalars=True, node_velocity=True)
    ds = case.ds.copy(deep=True)
    k = np.arange(ds.sizes["time"], dtype=np.float64)
    extra = 0.075 * k + 0.03 * (-1.0) ** k
    th = ds["thetao"].values + extra[:, None]
    th[:, np.asarray(case.mesh.nodes_lon) > 6.0] = np.nan
    ds["thetao"].values = th
    return dataclasses.replace(case, ds=ds)


def _section_mixed():
    return {"variables": ["thetao", "so"],
            "quantities": {"thetao": {"quantum": 1e-3, "max": 50.0},
                           "so": {"quantum": 1e-4, "max": 45.0},
                           "delta_thetao": {"max": 0.15}},
            "beyond_max": "count",
            "grids": {"g": GRID},
            "items": [{"name": "d", "type": "sums", "by": ["cell"], "grid": "g",
                       "quantities": ["delta_thetao", "delta_so"],
                       "products": [["delta_thetao", "delta_so"],
                                    ["delta_so", "delta_so"]]}]}


def test_delta_sums_without_numba(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    lon = rng.uniform(4.0, 6.6, 30)
    lat = rng.uniform(4.0, 6.0, 30)
    compiled = _run(_case_mixed(), _state(lon, lat), _num_node(), _section_mixed(),
                    tmp_path, n_steps=6, name="compiled.zarr").items["d"]
    monkeypatch.setattr(sums_mod, "_HAVE_NUMBA", False)
    plain = _run(_case_mixed(), _state(lon, lat), _num_node(), _section_mixed(),
                 tmp_path, n_steps=6, name="numpy.zarr").items["d"]
    assert _total(compiled, "n") > 0
    assert _total(compiled, "beyond") > 0
    assert _total(compiled, "invalid") > 0
    assert _total(compiled, "sum_delta_so") != 0
    names = sorted(v for v in compiled.data_vars if compiled[v].dtype == np.int64)
    assert names == sorted(v for v in plain.data_vars if plain[v].dtype == np.int64)
    assert "sum_delta_thetao__delta_so" in names
    for v in names:
        np.testing.assert_array_equal(plain[v].values, compiled[v].values, err_msg=v)


# ---------------------------------------------------------------------------
# The rounding term of a change
# ---------------------------------------------------------------------------

def test_delta_rounding_term_counts_two_rounded_ends(tmp_path):
    # a change is the difference of two independently rounded ends: rounding
    # variance q**2 / 6; a plain quantity keeps the one-end term q**2 / 12
    section = _section_2d()
    section["items"].append({"name": "p", "type": "sums", "by": ["cell"], "grid": "g",
                             "quantities": ["thetao"]})
    res = _run(_case_2d(), _state(LON3, LAT3), _num_elem(), section, tmp_path, n_steps=2)
    assert res.items["d"].attrs["rounding_term"] == {"delta_thetao": 0.01 ** 2 / 6.0}
    assert res.items["p"].attrs["rounding_term"] == {"thetao": 0.01 ** 2 / 12.0}
