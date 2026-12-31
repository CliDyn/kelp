"""Grains that rest on the bed and are lifted again (``modules.buoyancy.resuspend``).

A grain that was ``SETTLED`` with ``BOTTOM_HIT`` at the start of a step returns ``ALIVE`` with the
probability ``P = 1 - exp(-dt * rate * max(tau / tau_c - 1, 0))``, where ``tau = rho * C_d *
(u**2 + v**2)`` is the stress of the current in the lowest wet layer (the excess stress of
Partheniades 1965), at a height drawn evenly in ``[0, height]`` above the bed.

The runs go through the configured entry on a flat column (``tests/_column_mesh.py``) with one
eastward current per layer, or on a small closed C-grid box, and check exact results: the number at
rest decays exponentially, the threshold divides who moves, the draws replay bit for bit, lift-off
and settling balance.  Only synthetic data in ``tmp_path``.  Each test names a mutant of the source
that turns it red; without the feature every one is red (the key is refused).
"""
from __future__ import annotations

import copy
import math
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.api import KernelSpec, ops
from kelp.core.config import load_config
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason as R
from kelp.engine import registry
from kelp.modules import buoyancy as bu
from tests._info_refusal import refusal
from tests import _column_mesh as cm
from tests import _column_runs as cr

REPO = Path(__file__).resolve().parents[1]
ALIVE, SETTLED, SURFACED, EXPIRED = (int(s) for s in (S.ALIVE, S.SETTLED, S.SURFACED, S.EXPIRED))
BOTTOM_HIT = int(R.BOTTOM_HIT)
#: the density and the default drag coefficient of the stress
RHO, CD = 1025.0, 0.0025
LEVELS = (0.0, 10.0, 25.0, 50.0)
#: sinks 0.6 um in a step of 600 s: a grain seeded on the bed settles in the first step, and one
#: that is lifted does not come back
TINY = 1.0e-9


def _tau(u: float) -> float:
    return RHO * CD * u * u


def _resuspend(critical_stress=0.12, rate=1.0e-3, height=1.0, **more) -> dict:
    return {"critical_stress": critical_stress, "rate": rate, "height": height, **more}


def _section(w_sink=TINY, resuspend=None, **settings) -> dict:
    w = w_sink if isinstance(w_sink, dict) else {"source": "constant", "value": float(w_sink)}
    out = {"w_sink": w, "surface_outcome": "clamp_alive", "bed_outcome": "to_settled", **settings}
    if resuspend is not None:
        out["resuspend"] = resuspend
    return out


def _channel(folder: Path, speeds, *, levels=LEVELS, depth=None, **kw):
    """``(mesh, data)`` of the flat column with the eastward current ``speeds`` (m/s), one per
    layer."""
    mesh, data = cm.column_files(folder, levels, depth=depth, n_time=2, **kw)
    with xr.open_dataset(data, decode_times=False) as ds:
        ds = ds.load()
    ds["unod"] = ds["unod"].dims, np.broadcast_to(
        np.asarray(speeds, float)[None, :, None], ds["unod"].shape).copy()
    ds.to_netcdf(data)
    return mesh, data


def _config(folder: Path, case, seeds, section, *, dt=600.0, steps=10, output="out.nc",
            modules=None, time_=None, numerics=None, **kw) -> Path:
    return cm.column_config(folder, *case, seeds, dt=dt, n_steps=steps,
                            modules={"buoyancy": section, **(modules or {})},
                            time_={"on_exhausted": "cycle", **(time_ or {})},
                            numerics={"output_float32": False, **(numerics or {})},
                            output=output, **kw)


def _run(cfg: Path) -> list:
    """Run ``cfg``; the texts of its warnings."""
    from kelp.tracking import run_tracking
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_tracking(load_config(str(cfg)))
    return [str(w.message) for w in caught]


def _records(path: Path) -> dict:
    """The records ``(particle, record)``: record ``n`` is the state at the end of step ``n``."""
    from kelp.writers import load_trajectories
    t = load_trajectories(str(path))
    return {k: np.asarray(t[k]) for k in ("lon", "lat", "z", "status", "failure_reason", "vel_u",
                                          "vel_w")}


def _lifts(path: Path) -> np.ndarray:
    engine = {"engine": "zarr", "consolidated": False} if str(path).endswith(".zarr") else {}
    with xr.open_dataset(path, decode_times=False, **engine) as ds:
        return np.asarray(ds["buoyancy_n_lifts"])


def _back(status: np.ndarray) -> np.ndarray:
    """The records of a lift-off: ALIVE after SETTLED."""
    out = np.zeros(status.shape, dtype=bool)
    out[:, 1:] = (status[:, :-1] == SETTLED) & (status[:, 1:] == ALIVE)
    return out


# ---------------------------------------------------------------------------
# the rate and the threshold
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dt", [600.0, 150.0])
def test_lift_off_is_exponential(dt, tmp_path):
    """2000 grains rest under a current of 0.3 m/s and none comes back: at the time ``t`` after
    the first step ``N0 exp(-r t)`` still rest, ``r = rate (tau / tau_c - 1)``, within 4 standard
    deviations at every record, whatever the step.
    Mutant: ``P = dt r`` in place of the exponential -> red."""
    n, u, steps = 2000, 0.3, round(4800 / dt) + 1
    cfg = _config(tmp_path / "run", _channel(tmp_path, [u] * 3), cm.seed_rows([50.0] * n),
                  _section(resuspend=_resuspend()), dt=dt, steps=steps)
    _run(cfg)
    st = _records(tmp_path / "run" / "out.nc")["status"]
    assert (st[:, 0] == SETTLED).all()
    p = np.exp(-1.0e-3 * (_tau(u) / 0.12 - 1.0) * dt * np.arange(steps))
    resting = (st == SETTLED).sum(axis=0)
    assert (np.abs(resting - n * p) <= 4.0 * np.sqrt(n * p * (1.0 - p))).all(), (resting, n * p)
    assert resting[-1] < 0.05 * n


def test_below_the_threshold_nothing_changes(tmp_path):
    """With the threshold 0.1 % above the stress and an enormous rate grains drift, settle and
    stay: every record equals the run without the block; no lift is counted.  0.1 % below the
    stress slow grains on the bed are all lifted in the step after they have settled.
    Mutant: ``abs(tau / tau_c - 1)`` in place of the maximum with 0 -> red."""
    case = _channel(tmp_path, [0.2, 0.25, 0.3])
    seeds = cm.seed_rows([20.0, 35.0, 48.0, 50.0])
    got = {}
    for name, block, w, rows in (
            ("off", None, 5.0e-3, seeds),
            ("above", _resuspend(1.001 * _tau(0.3), rate=1.0e3), 5.0e-3, seeds),
            ("below", _resuspend(0.999 * _tau(0.3), rate=1.0e3), TINY, cm.seed_rows([50.0] * 4))):
        _run(_config(tmp_path / name, case, rows, _section(w, block), steps=12))
        got[name] = _records(tmp_path / name / "out.nc")
    assert (got["off"]["status"] == SETTLED).any(axis=1).all()
    for k, want in got["off"].items():
        np.testing.assert_array_equal(got["above"][k], want, err_msg=k)
    assert (_lifts(tmp_path / "above" / "out.nc") == 0).all()
    st = got["below"]["status"]
    assert (st[:, 1:][st[:, :-1] == SETTLED] == ALIVE).all() and _back(st).any()


def test_a_threshold_per_grain(tmp_path):
    """``critical_stress`` from a seed column: of two classes in one place only the one with the
    threshold below the stress is lifted, and each lift is counted in ``buoyancy_n_lifts``.
    Mutant: ``n_lifts + 1`` in every step -> red."""
    column = [0.5 * _tau(0.3), 2.0 * _tau(0.3)] * 10
    cfg = _config(tmp_path / "run", _channel(tmp_path, [0.3] * 3),
                  cm.seed_rows([50.0] * 20, columns=[column]),
                  _section(5.0e-4, _resuspend({"source": "seed_column", "column": 7})), steps=20)
    _run(cfg)
    st = _records(tmp_path / "run" / "out.nc")["status"]
    lifts = _lifts(tmp_path / "run" / "out.nc")
    np.testing.assert_array_equal(lifts, _back(st).sum(axis=1))
    assert lifts.dtype == np.int32 and (lifts[::2] > 0).all() and (lifts[1::2] == 0).all()
    assert (st[1::2] == SETTLED).all()


# ---------------------------------------------------------------------------
# the velocity at the bed
# ---------------------------------------------------------------------------

def _brackets(u: float, n: int = 4) -> list:
    """Thresholds 1 % below and 1 % above the stress of the speed ``u``, in turn."""
    return [0.99 * _tau(u), 1.01 * _tau(u)] * n


def _assert_bracketed(path: Path) -> None:
    st = _records(path)["status"]
    assert (st[:, 0] == SETTLED).all(), st
    assert (st[::2, 1] == ALIVE).all() and (st[1::2] == SETTLED).all(), st


def _partial_bottom(folder: Path, case, **kw) -> None:
    seeds = cm.seed_rows([40.0] * 8, columns=[_brackets(0.3)])
    _run(_config(folder / "run", case, seeds,
                 _section(resuspend=_resuspend({"source": "seed_column", "column": 7}, 1.0e3)),
                 steps=2, **kw))
    _assert_bracketed(folder / "run" / "out.nc")


_PARTIAL = dict(levels=(0.0, 10.0, 25.0, 50.0, 80.0), depth=40.0)


def test_bottom_velocity_on_a_fesom2_mesh(tmp_path):
    """The stress is that of the lowest wet layer: speeds 1, 0.6, 0.3 and, below the bed at 40 m
    in the third layer, 2 m/s; grains with thresholds 1 % below and above the stress of 0.3 m/s
    part.  Mutant: the probe depth 20 m -> red (0.6 m/s)."""
    _partial_bottom(tmp_path, _channel(tmp_path, [1.0, 0.6, 0.3, 2.0], **_PARTIAL))


def test_bottom_velocity_from_the_elements(tmp_path):
    """The same with the velocities at the centres of the elements (least squares).
    Mutant: the probe depth 20 m -> red."""
    mesh, data = _channel(tmp_path, [0.0] * 4, **_PARTIAL)
    with xr.open_dataset(mesh) as m:
        n_elem = max(m.sizes[d] for d in m.sizes if "face" in d or "elem" in d)
    with xr.open_dataset(data, decode_times=False) as ds:
        ds = ds.load()
    n_time, n_layers, _n = ds["unod"].shape
    u = np.broadcast_to(np.array([1.0, 0.6, 0.3, 2.0])[None, :, None],
                        (n_time, n_layers, n_elem)).copy()
    dims = (*ds["unod"].dims[:2], "elem")
    ds["u"], ds["v"] = (dims, u), (dims, np.zeros_like(u))
    ds.to_netcdf(data)
    _partial_bottom(tmp_path, (mesh, data), numerics={"uv_interp": "leastsq"},
                    mode={"var_u": "u", "var_v": "v"})


def _tells(folder: Path, text: str, cfg: Path) -> None:
    """The run stops with ``text`` before any output, and ``kelp info`` says the same."""
    from tests._info_refusal import info_error
    before = sorted(p.name for p in folder.iterdir())
    with pytest.raises(ValueError, match=re.escape(text)):
        _run(cfg)
    assert text in info_error(cfg)
    assert sorted(p.name for p in folder.iterdir()) == before


@pytest.mark.parametrize("law", [False, True], ids=["w_sink", "law"])
def test_a_cut_above_the_bed_is_refused(law, tmp_path):
    """``mode.max_levels`` that leaves out the layer at the bed: speeds of 0.4, 0.4 and, at the bed,
    0.1 m/s with a threshold between their stresses lift no grain in the whole column; a run that
    does not read the last layer would lift them with 0.4 m/s, so it stops before any output, and
    ``kelp info`` with it.  A cut below the last wet layer changes nothing.
    Mutants: the check dropped -> red (status ALIVE); every ``max_levels`` refused -> red."""
    section = _section(resuspend=_resuspend(rate=1.0e3))
    if law:
        d = {"source": "constant", "value": 63.0e-6}
        del section["w_sink"]
        section.update(law="stokes", fixed_water={"temp": 10.0, "salt": 30.0},
                       particle={"a": d, "b": d, "c": d,
                                 "rho_p": {"source": "constant", "value": 2650.0}})
    (tmp_path / "whole").mkdir()
    case = _channel(tmp_path / "whole", [0.4, 0.4, 0.1])
    seeds = cm.seed_rows([50.0] * 4)
    _run(_config(tmp_path / "all", case, seeds, section, steps=3))
    assert (_records(tmp_path / "all" / "out.nc")["status"] == SETTLED).all()
    _tells(tmp_path / "cut", "resuspend: needs the velocity of the lowest layer, which "
           "mode.max_levels cuts off: 25 of 25 wet columns go on below 25 m; valid: "
           "mode.max_levels: null",
           _config(tmp_path / "cut", case, seeds, section, steps=3, mode={"max_levels": 3}))
    (tmp_path / "partial").mkdir()
    deep = _channel(tmp_path / "partial", [1.0, 0.6, 0.1, 2.0], **_PARTIAL)
    _run(_config(tmp_path / "kept", deep, cm.seed_rows([40.0] * 4), section, steps=3,
                 mode={"max_levels": 4}))
    assert (_records(tmp_path / "kept" / "out.nc")["status"] == SETTLED).all()


@pytest.mark.parametrize("cut, bed, refused", [
    (None, 60.0, False),                                  # the whole mesh: a bed below the table
    ("a regional extract (healpix_index)", 60.0, False),  # a thick lowest cell
    ("a regional extract (healpix_index)", 80.0, True)])  # the layers below 50 m are not in the file
def test_an_extract_without_its_lowest_layers_is_refused(cut, bed, refused, tmp_path):
    """An extract with fewer layers than its bed is deep: the layer at the bed is in no file.  A
    lowest cell up to half a layer thicker than its layer is read.
    Mutants: the check of ``mode.max_levels`` alone -> red; a full mesh refused -> red."""
    from types import SimpleNamespace
    m = bu.Buoyancy.parse_config(_section(resuspend=_resuspend()))
    levels = np.asarray(LEVELS)
    context = SimpleNamespace(z_levels=levels, z_levels_full=levels, mesh_cut=cut,
                              depth=np.array([0.0, 20.0, bed]))
    if refused:
        with pytest.raises(ValueError, match="which this mesh does not hold .*: 1 of 2 wet "
                                             "columns go on below 50 m; valid: an extract with all"):
            m._check_bed_read(context)
    else:
        m._check_bed_read(context)


@pytest.mark.parametrize("cells", ["shrunk", "porous"])
def test_bottom_velocity_on_a_c_grid(cells, tmp_path):
    """The same on a C-grid (velocities on the sides of the cells): three wet layers with 0.5,
    0.4 and 0.2 m/s, the third 4 m thick instead of 10; also where the depth in that cell is counted
    on the whole layer (the bed at 30 m, not 24 m).
    Mutant: as above -> red (0.4 m/s)."""
    from tests import test_nemo_cgrid3d as nemo
    shape = (nemo.NY, nemo.NX)
    speed = np.array([0.5, 0.4, 0.2, 0.0, 0.0])[:, None, None]
    u = np.broadcast_to(speed, (nemo.K, *shape)).copy()
    data, mask = nemo._write_case(tmp_path, np.full(shape, 3), np.full(shape, 4.0), u,
                                  np.zeros_like(u))
    bed = {"shrunk": 24.0, "porous": 30.0}[cells]
    rows = [(4.5 * nemo.D, 2.5 * nemo.D, bed, 0.0, 1.0, 0.0, tau) for tau in _brackets(0.2)]
    (tmp_path / "seeds.dat").write_text("".join(" ".join(map(repr, r)) + "\n" for r in rows))
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({
        "mode": {"Fdrift2D": False, "Fdrift3D": True},
        "numerics": {"dt": 60, "integrator": "euler", "temporal_interp": True, "output_freq": 1},
        "mesh": {"type": "nemo", "meshpath": mask, "nemo_grid": "cgrid", "nemo_partial_cells": cells},
        "data": {"ncinput": data, "inicloud": str(tmp_path / "seeds.dat"),
                 "time_averaging": "instant", "output_path": str(tmp_path / "out.nc")},
        "time": {"start_time_idx": 0, "n_steps": 2},
        "modules": {"buoyancy": _section(
            1.0e-6, _resuspend({"source": "seed_column", "column": 7}, 1.0e4))}}))
    _run(path)
    _assert_bracketed(tmp_path / "out.nc")


# ---------------------------------------------------------------------------
# the height, the draws and the record of a lift-off
# ---------------------------------------------------------------------------

def _replay(t: dict, *, bed: float, top: float, height: float, seed: int = 11, offset: int = 0
            ) -> np.ndarray:
    """Every lift-off of a run with ``rate`` 1e3 s-1 and ``w_sink`` :data:`TINY` against the draws
    of ``kelp.api.ops``: the start height and the fall until the end of the step; the depths."""
    back, r = _back(t["status"]), 1.0e3 * (_tau(0.3) / 0.12 - 1.0)
    assert back.any()
    for i, n in np.argwhere(back):
        u1, u2 = ops.rng_uniform_pair(seed, 0, offset + int(i), int(n), ops.comp_code(0, 2, 32))
        fallen = -TINY * math.log(1.0 - u1) / r
        assert t["z"][i, n] == pytest.approx(max(bed - height * u2, top) + fallen, rel=0, abs=1e-12)
    return t["z"][back]


def test_height_and_record_of_a_lift_off(tmp_path):
    """Lifted grains start evenly spread over ``[bed - height, bed]``, at the depth of the second
    uniform of the stream ``resuspend`` (2), less the fall in the rest of the step; the record is ALIVE with reason 0 and no
    velocity (the grain did not move in this step); a grain at rest keeps ``BOTTOM_HIT`` and the
    depth of the bed.
    Mutants: the stream 1 -> red; ``z_bot + height u2`` -> red."""
    cfg = _config(tmp_path / "run", _channel(tmp_path, [0.3] * 3), cm.seed_rows([50.0] * 400),
                  _section(resuspend=_resuspend(rate=1.0e3, height=6.0), seed=11), steps=2)
    _run(cfg)
    t = _records(tmp_path / "run" / "out.nc")
    z = _replay(t, bed=50.0, top=0.0, height=6.0)
    assert z.size == 400
    share = (50.0 - np.sort(z)) / 6.0                  # 1 ... 0, evenly
    even = 1.0 - (np.arange(z.size) + 0.5) / z.size
    assert np.abs(share - even).max() < 1.63 / math.sqrt(z.size)     # Kolmogorov, 1 %
    back = _back(t["status"])
    assert (t["failure_reason"][back] == 0).all()
    assert np.isnan(t["vel_u"][back]).all() and np.isnan(t["vel_w"][back]).all()
    rest = t["status"] == SETTLED
    assert (t["failure_reason"][rest] == BOTTOM_HIT).all() and (t["z"][rest] == np.nextafter(50.0, 0.0)).all()


def test_a_shallow_column_keeps_the_grain_in_the_water(tmp_path):
    """In a column from 2 to 8 m a height of 20 m never lifts above its top.
    Mutant: no maximum with ``z_top`` -> red."""
    case = _channel(tmp_path, [0.3] * 2, levels=(2.0, 5.0, 8.0))
    _run(_config(tmp_path / "run", case, cm.seed_rows([8.0] * 40),
                 _section(resuspend=_resuspend(rate=1.0e3, height=20.0), seed=11), steps=2))
    z = _replay(_records(tmp_path / "run" / "out.nc"), bed=8.0, top=2.0, height=20.0)
    assert (z < 2.000001).any() and ((z > 2.1) & (z < 8.0)).any()


# ---------------------------------------------------------------------------
# settling and lift-off together
# ---------------------------------------------------------------------------

def test_settling_time_in_still_water(tmp_path):
    """Without a current a grain reaches the bed ``H / w_s`` after its release, in the step that
    holds this time, and stays there though ``resuspend`` is set.
    Mutant: a grain lifted at no stress -> red."""
    depths = np.linspace(20.5, 49.5, 30)
    _run(_config(tmp_path / "run", _channel(tmp_path, [0.0] * 3), cm.seed_rows(depths),
                 _section(5.0e-3, _resuspend(rate=1.0e3)), dt=60.0, steps=110))
    st = _records(tmp_path / "run" / "out.nc")["status"]
    took = (st != SETTLED).sum(axis=1) + 1                       # steps, the settling one too
    np.testing.assert_array_equal(took, np.floor((50.0 - depths) / (5.0e-3 * 60.0)) + 1)
    assert (st[:, -1] == SETTLED).all()


def test_balance_of_lift_off_and_settling(tmp_path):
    """In a steady channel without mixing the share of the time a grain rests is ``(1/r) / (1/r +
    h / (2 w_s))``, here one half: a mean rest of 600 s and a mean fall of 600 s from ``height``
    1.2 m at 1 mm/s.  Mutant: the height doubled in the kernel -> red (one third)."""
    dt, steps, u = 60.0, 300, 0.3
    rate = 1.0 / 600.0 / (_tau(u) / 0.12 - 1.0)
    _run(_config(tmp_path / "run", _channel(tmp_path, [u] * 3), cm.seed_rows([50.0] * 400),
                 _section(1.0e-3, _resuspend(rate=rate, height=1.2)), dt=dt, steps=steps))
    st = _records(tmp_path / "run" / "out.nc")["status"][:, 100:]
    assert abs(float((st == SETTLED).mean()) - 0.5) < 0.02


@pytest.mark.parametrize("dt, rest", [(60.0, 600.0), (20.0, 60.0)])
def test_flights_shorter_than_a_step(dt, rest, tmp_path):
    """Sand that falls in 33 s on average, with steps of 60 s and 20 s: the share of the time in the water
    and the way it drifts are those of the hand calculation, ``t_f / (rest + t_f)`` with ``t_f = h
    / (2 w_s)`` and a mean rest of 600 s or 60 s, within 12 %, though a flight fills whole steps.
    Mutants: the fall until the end of the step left out -> red (twice as long); the first lift
    of a step in place of the last -> red (with a rest of 60 s)."""
    steps, u, fall = 300, 0.3, 1.0 / (2.0 * 0.015)
    rate = 1.0 / rest / (_tau(u) / 0.12 - 1.0)
    _run(_config(tmp_path / "run", _channel(tmp_path, [u] * 3), cm.seed_rows([50.0] * 400),
                 _section(0.015, _resuspend(rate=rate)), dt=dt, steps=steps))
    t = _records(tmp_path / "run" / "out.nc")
    share = fall / (rest + fall)
    got = float((t["status"][:, 1:] == ALIVE).mean())
    way = (t["lon"][:, -1] - t["lon"][:, 0]) * 111120.0 * np.cos(np.radians(t["lat"][:, 0]))
    drift = float(way.mean()) / (u * dt * (steps - 1))
    assert (got / share, drift / share) == pytest.approx((1.0, 1.0), abs=0.12), (got, drift, share)


# ---------------------------------------------------------------------------
# cut runs, shards, threads
# ---------------------------------------------------------------------------

def _cycle(folder: Path, case, *, steps=40, seeds=None, resuspend=None, **kw) -> Path:
    """60 grains that rest and are lifted several times in 40 steps."""
    kw.setdefault("section", _section(2.0e-3, resuspend or _resuspend(height=3.0), seed=5))
    return _config(folder, case, cm.seed_rows([49.0] * 60) if seeds is None else seeds,
                   kw.pop("section"), dt=300.0, steps=steps, output="out.zarr", **kw)


def test_a_cut_run_equals_the_whole(tmp_path):
    """A run cut in the middle, with grains at rest at the cut that are lifted after it, equals
    the run in one piece byte for byte, the count of the lifts included; the restart files too.
    Mutant: the ``post_step`` kernels called with the step of the leg -> red."""
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    from tests import _resume_helpers as rh
    case = _channel(tmp_path, [0.3] * 3)
    whole = cr.run(_cycle(tmp_path / "whole", case))
    st = cr.traj_arrays(whole["traj"])["status"]
    lifts = _lifts(whole["traj"])
    np.testing.assert_array_equal(lifts, _back(st).sum(axis=1))
    assert ((st[:, 19] == SETTLED) & _back(st)[:, 20:].any(axis=1)).any()
    assert _back(st)[:, :20].any() and lifts.max() > 1
    cfg = _cycle(tmp_path / "legs", case)
    assert [main(["run", str(cfg), "--resume", "--stop-every", "20"]) for _ in range(2)] == [
        EXIT_BUDGET, 0]
    traj, _stats, restart = rh._discover_outputs(tmp_path / "legs")
    rh.assert_stores_bitwise(traj, whole["traj"], skip_attrs=("kelp_run_record",), label="cut")
    cr.assert_same(cr.restart_arrays(restart), cr.restart_arrays(whole["restart"]), "restart")


def test_a_resumed_run_with_another_rate_is_refused(tmp_path):
    """The block is part of the run record.  Mutant: left out of ``canonical_config`` -> red."""
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    cfg = _cycle(tmp_path / "run", _channel(tmp_path, [0.3] * 3), steps=4)
    assert main(["run", str(cfg), "--resume", "--stop-every", "2"]) == EXIT_BUDGET
    doc = yaml.safe_load(cfg.read_text())
    doc["modules"]["buoyancy"]["resuspend"]["rate"] = 2.0e-3
    cfg.write_text(yaml.safe_dump(doc))
    with refusal(ValueError, match=r"modules\.buoyancy\.config\.resuspend"):
        main(["run", str(cfg), "--resume", "--stop-every", "2"])


@pytest.mark.chain
def test_shards_equal_the_whole(tmp_path):
    """Two shards of the seeds merged equal the whole run byte for byte.
    Mutant: the ``post_step`` kernels called without the particle offset -> red."""
    if str(REPO / "utils") not in sys.path:
        sys.path.insert(0, str(REPO / "utils"))
    import concat_trajectories
    import split_seeds
    from tests import _resume_helpers as rh
    whole = cr.run(_cycle(tmp_path / "whole", _channel(tmp_path, [0.3] * 3)))
    doc = yaml.safe_load((tmp_path / "whole" / "config.yaml").read_text())
    (tmp_path / "shards").mkdir()
    split_seeds.main([str(tmp_path / "whole" / "seeds.dat"), "--shards", "2",
                      "--outdir", str(tmp_path / "shards")])
    parts = []
    for k, seeds in enumerate(sorted((tmp_path / "shards").glob("seeds_shard*.dat"))):
        part = copy.deepcopy(doc)
        folder = tmp_path / f"shard_{k}"
        folder.mkdir()
        part["data"].update(inicloud=str(seeds), output_path=str(folder / "out.zarr"))
        (folder / "config.yaml").write_text(yaml.safe_dump(part))
        parts.append(cr.run(folder / "config.yaml")["traj"])
        assert _lifts(parts[-1]).any()
    merged = tmp_path / "merged.zarr"
    concat_trajectories.main([str(merged), *map(str, parts)])
    rh.assert_stores_bitwise(merged, whole["traj"], skip_attrs=("kelp_run_record", "sharded_from"),
                             label="shards")


def test_threads_give_the_same_bytes(tmp_path):
    """One thread and ``min(4, NUMBA_NUM_THREADS)`` give the same store: an invariance pin, no
    mutant of a configured run makes the draws depend on the threads."""
    import numba
    from tests import _resume_helpers as rh
    case = _channel(tmp_path, [0.3] * 3)
    before, out = numba.get_num_threads(), {}
    try:
        for threads in (1, 4):
            numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
            out[threads] = cr.run(_cycle(tmp_path / f"t{threads}", case))["traj"]
    finally:
        numba.set_num_threads(before)
    assert _lifts(out[1]).any()
    rh.assert_stores_bitwise(out[4], out[1], skip_attrs=("kelp_run_record",), label="threads")


# ---------------------------------------------------------------------------
# statistics and the maximum age
# ---------------------------------------------------------------------------

_STATS = {
    "grids": {"g": {"lonlat": {"lon": [4.0, 6.0, 0.5], "lat": [4.0, 6.0, 0.5]}}},
    "windows": {"q": {"every_days": 0.05, "origin": "2001-01-31T00:00"}},
    "end_record": True,
    "items": [{"name": "lost", "type": "failures", "grid": "g", "by": ["cell"]},
              {"name": "bgt", "type": "budget", "window": "q", "by": ["window"]}]}


def _transitions(store) -> dict:
    """``{transition: count}`` of the ``failures`` item."""
    f = store.items["lost"]
    return {str(t): int(f["count"].isel(transition=k).sum())
            for k, t in enumerate(f["transition"].values)}


def test_statistics_count_the_way_back(tmp_path):
    """``failures`` counts ``settled_to_alive`` once per lift; settled minus lifted is the number
    at rest at the end; the budget holds the records at rest; the end record is cleared by a lift
    (``resuspensions`` is the count of the lifts).  A run without the block keeps its transitions.
    Mutants: ``settled_to_alive`` missing -> red; there in every run that settles -> red."""
    from kelp.statistics.read import open_statistics
    case = _channel(tmp_path, [0.3] * 3)
    _run(_cycle(tmp_path / "run", case, statistics=_STATS))
    st = _records(tmp_path / "run" / "out.zarr")["status"]
    store = open_statistics(str(tmp_path / "run" / "out_stats.zarr"))
    got, resting = _transitions(store), int((st[:, -1] == SETTLED).sum())
    assert got["settled_to_alive"] == _back(st).sum() > 0
    assert got["alive_to_settled"] - got["settled_to_alive"] == resting > 0
    assert "settled_to_expired" not in got
    budget = store.items["bgt"]
    names = [str(s) for s in budget["status"].values]
    assert int(budget["count"].isel(status=names.index("settled")).sum()) == (st == SETTLED).sum()
    ends = store.table("_set")
    np.testing.assert_array_equal(ends["resuspensions"], _lifts(tmp_path / "run" / "out.zarr"))
    np.testing.assert_array_equal(np.asarray(ends["end_n"]) >= 0, st[:, -1] == SETTLED)
    _run(_cycle(tmp_path / "off", case, section=_section(2.0e-3), statistics=_STATS))
    plain = _transitions(open_statistics(str(tmp_path / "off" / "out_stats.zarr")))
    assert list(plain) == ["alive_to_beached", "alive_to_outside", "beached_to_alive",
                           "alive_to_settled"]


def test_vertical_crossings_count_the_lifts(tmp_path):
    """Grains that fall and are lifted through a depth 1.5 m above the bed: ``face_transports`` and
    ``horizon_crossings`` give the ways down and up of the records, and the net number is the
    change of the number of grains below that depth.  Mutant: a step that begins at rest left
    out -> red (hundreds of ways down, no way up of a lift)."""
    from kelp.statistics.read import open_statistics
    n, edge = 100, 48.5
    items = {"grids": {"g": {"lonlat": {"lon": [-180.0, 180.0, 90.0], "lat": [-80.0, 90.0, 85.0]}}},
             "depth_bins": {"layers": [0.0, edge, 60.0]},
             "items": [{"name": "faces", "type": "face_transports", "grid": "g", "by": [],
                        "faces": ["down"], "vertical": {"depth_bins": "layers"}},
                       {"name": "horizon", "type": "horizon_crossings", "depth": edge,
                        "by": ["direction"]}]}
    _run(_config(tmp_path / "run", _channel(tmp_path, [0.3] * 3), cm.seed_rows([49.0] * n),
                 _section(2.0e-3, _resuspend(height=3.0), seed=5), dt=300.0, steps=40,
                 output="out.zarr", statistics=items))
    z = _records(tmp_path / "run" / "out.zarr")["z"]
    below = np.concatenate([np.ones((n, 1), dtype=bool), z > edge], axis=1)
    down = int((~below[:, :-1] & below[:, 1:]).sum())
    up = int((below[:, :-1] & ~below[:, 1:]).sum())
    assert up > 100
    store = open_statistics(str(tmp_path / "run" / "out_stats.zarr"))
    assert store.items["horizon"]["count"].values.tolist() == [down, up]
    net = store.items["faces"]["down"].sum(["lat", "lon"]).values.tolist()
    assert net == [0, down - up, 0] and down - up == int(below[:, -1].sum()) - n


def test_a_resting_grain_expires_at_its_age(tmp_path):
    """With ``time.max_age_days`` a grain at rest expires at its age as one in the water does, its
    reason cleared, and ``failures`` counts it: the ends close over the particles.  Without the
    block a settled grain stays, as before.
    Mutants: ``expire_aged`` without the settled grains -> red; expired in every run -> red."""
    from kelp.statistics.read import open_statistics
    case, age = _channel(tmp_path, [0.3] * 3), {"max_age_days": 20 * 300.0 / 86400.0}
    _run(_cycle(tmp_path / "run", case, steps=24, statistics=_STATS, time_=age))
    t = _records(tmp_path / "run" / "out.zarr")
    st = t["status"]
    assert set(np.unique(st[:, 19])) == {ALIVE, SETTLED}
    assert (st[:, 20:] == EXPIRED).all() and (t["failure_reason"][:, 20:] == 0).all()
    got = _transitions(open_statistics(str(tmp_path / "run" / "out_stats.zarr")))
    assert got["settled_to_expired"] == (st[:, 19] == SETTLED).sum()
    assert got["settled_to_expired"] + got["alive_to_expired"] == 60
    _run(_cycle(tmp_path / "off", case, steps=24, section=_section(2.0e-3), statistics=_STATS,
                time_=age))
    assert (_records(tmp_path / "off" / "out.zarr")["status"][:, 20:] == SETTLED).all()
    assert "settled_to_expired" not in _transitions(
        open_statistics(str(tmp_path / "off" / "out_stats.zarr")))


# ---------------------------------------------------------------------------
# with the other parts of the module and with another module
# ---------------------------------------------------------------------------

def test_together_with_reentrain(tmp_path):
    """Two ``post_step`` kernels in one module: rising particles return from the surface, sinking
    ones from the bed, each by its own draw; ``buoyancy_n_lifts`` counts the bed only.
    Mutant: ``resuspend`` owns any status with a reason -> red (surfaced ones at the bed)."""
    seeds = cm.seed_rows([1.0, 49.0] * 20, columns=[[-5.0e-3, 5.0e-3] * 20])
    section = _section({"source": "seed_column", "column": 7}, _resuspend(rate=5.0e-3),
                       surface_outcome="to_surfaced",
                       reentrain={"tau": 1200.0, "depth": [2.0, 3.2]})
    _run(_config(tmp_path / "run", _channel(tmp_path, [0.3] * 3), seeds, section, steps=30))
    t = _records(tmp_path / "run" / "out.nc")
    st, z = t["status"], t["z"]
    up, down = st[::2], st[1::2]
    assert not (up == SETTLED).any() and not (down == SURFACED).any()
    again = (up[:, :-1] == SURFACED) & (up[:, 1:] == ALIVE)
    assert again.any() and _back(down).any()
    assert ((z[::2, 1:][again] >= 2.0) & (z[::2, 1:][again] <= 3.2)).all()
    assert ((z[1::2][_back(down)] >= 49.0) & (z[1::2][_back(down)] <= 50.0)).all()
    lifts = _lifts(tmp_path / "run" / "out.nc")
    assert (lifts[::2] == 0).all()
    np.testing.assert_array_equal(lifts[1::2], _back(down).sum(axis=1))


def test_together_with_a_settling_law(tmp_path):
    """Sand of 63 um with Stokes' law and ``fixed_water``: at rest and in the water by turns; the
    speed of a lifted grain is that of the law.  Mutant: the kernel missing from the kernels of a
    settling law -> red."""
    d = {"source": "constant", "value": 63.0e-6}
    section = {"law": "stokes", "fixed_water": {"temp": 10.0, "salt": 30.0},
               "particle": {"a": d, "b": d, "c": d, "rho_p": {"source": "constant", "value": 2650.0}},
               "surface_outcome": "clamp_alive", "bed_outcome": "to_settled",
               "resuspend": _resuspend(height=5.0)}
    _run(_config(tmp_path / "run", _channel(tmp_path, [0.3] * 3), cm.seed_rows([49.0] * 20),
                 section, steps=30))
    t = _records(tmp_path / "run" / "out.nc")
    back = _back(t["status"])
    assert back.sum() > 20 and (_lifts(tmp_path / "run" / "out.nc") == back.sum(axis=1)).all()
    on = (t["status"][:, :-1] == ALIVE) & (t["status"][:, 1:] == ALIVE)
    fall = np.diff(t["z"], axis=1)[on]
    assert on.any() and (fall > 0.0).all() and np.ptp(fall) < 1e-3 * fall.mean()


def _sand(water, **settings) -> dict:
    """Stokes' law for grains of 50 um: 0.0011 to 0.0025 m/s between 0 and 30 degC."""
    from tests import test_buoyancy_v3_runs as v3
    return v3._buoyancy("stokes", _GRAIN, water, bed_outcome="to_settled", **settings)["buoyancy"]


_GRAIN = {"a": 5.0e-5, "b": 5.0e-5, "c": 5.0e-5, "rho_p": 2650.0}


def _counts(path: Path) -> dict:
    with xr.open_dataset(path, decode_times=False) as ds:
        return {k: np.asarray(ds[k]) for k in ("w_sink", "buoyancy_invalid_ts_steps",
                                               "buoyancy_layer_cross_steps") if k in ds}


def test_the_law_follows_the_water_over_a_resting_grain(tmp_path):
    """Grains settle in water of 0 degC; while they rest it warms to 30 degC within an hour, and
    their speed is that of the water at the bed at the start of every step.  In the steps after the
    record without a temperature they keep the last speed.  Only the steps begun in the water are
    counted.  Without ``resuspend`` a grain at rest keeps the speed of its last step in the water.
    Mutants: the kernel for ``ALIVE`` alone -> red (0.0011 m/s to the end); the counters of a step
    at rest -> red; a speed of 0 without a value of the water -> red."""
    from tests import test_buoyancy_v3_runs as v3
    steps, dt = 11, 600.0
    mesh, data = cm.column_files(tmp_path, LEVELS, n_time=3, record_dt=3600.0, scalars={
        "temp": ([0.0, 30.0, np.nan], "degC"), "salt": ([35.0] * 3, "psu")})
    got = {}
    for name, block in (("lift", {"resuspend": _resuspend(1.0e3)}), ("off", {})):
        section = _sand(v3.FIELDS, guard={"layer_fraction": 0.01}, **block)
        _run(_config(tmp_path / name, (mesh, data), cm.seed_rows([49.0, 50.0]), section, dt=dt,
                     steps=steps, time_={"on_exhausted": "stop"}))
        got[name] = {**_records(tmp_path / name / "out.nc"), **_counts(tmp_path / name / "out.nc")}
    temp = 5.0 * np.arange(6)
    warm = np.append(v3._speed("stokes", _GRAIN, temp, 35.0, np.full(6, 50.0)), 0.0)
    assert warm[5] > 1.9 * warm[0]
    for name, t in got.items():
        st, w = t["status"], t["w_sink"]
        assert (st[:, 2:] == SETTLED).all() and (st[1] == SETTLED).all()
        last = int(np.argmax(st[0] == SETTLED))           # the step in which it settles
        want = warm[:6] if name == "lift" else warm[:1].repeat(6)
        np.testing.assert_allclose(w[1, :6], want, rtol=1e-9, err_msg=name)
        assert (w[1, 6:] == w[1, 6]).all() and w[1, 6] > 0.0
        np.testing.assert_array_equal(t["buoyancy_layer_cross_steps"], [last + 1, 1])
        np.testing.assert_array_equal(t["buoyancy_invalid_ts_steps"], 0)


def test_the_kernels_of_a_law_with_resuspend():
    """With ``resuspend`` the kernel of a law runs for the grains in the water and at rest.  In the
    water ``settle_<law>_bed`` gives what ``settle_<law>`` gives; at rest the same speed, or the
    speed it had without a usable temperature and salinity, and both counters as they were.
    Without ``resuspend`` the kernels are those of a run without the key.
    Mutants: a counter that moves at rest, or the speed 0 without a sample -> red."""
    from tests.test_physics_ast import _settle_rows
    from tests.test_buoyancy_v3_runs import FIELDS, FIXED
    values = {"rho_p": 2650.0, "powers": 6.0, "l_p": 1e-6, "delta_f": 2.4, "gamma_f": -0.01}
    for law, names in bu.LAW_PARAMETERS.items():
        particle = {n: {"source": "constant", "value": 0 if n == "is_fibre" else values.get(n, 1e-4)}
                    for n in names}
        for water in (FIELDS, FIXED):
            raw = {"law": law, **water, "particle": particle, "surface_outcome": "clamp_alive",
                   "bed_outcome": "to_settled"}
            off, on = (next(k for k in bu.Buoyancy.parse_config({**raw, **more}).kernels()
                            if k.hook == "update_state")
                       for more in ({}, {"resuspend": _resuspend()}))
            name = f"settle_{law}" + ("" if water is FIELDS else "_fixed")
            assert (off.function, tuple(off.statuses)) == (getattr(bu, name), ("ALIVE",))
            assert set(on.statuses) == {"ALIVE", "SETTLED"}
            if water is FIXED:
                assert (on.function, on.inputs) == (off.function, off.inputs)
        plain, bed = getattr(bu, f"settle_{law}"), getattr(bu, f"settle_{law}_bed")
        n_missing = 0
        for row in _settle_rows(law, False)[::5]:
            w, invalid, cross = plain(*row)
            assert bed(1, 0.25, *row) == (w, invalid, cross)
            missing = invalid > row[-2]
            assert bed(7, 0.25, *row) == (0.25 if missing else w, row[-2], row[-1])
            n_missing += missing
        assert n_missing > 0, law


@pytest.mark.parametrize("water", ["fields", "fixed"])
def test_a_lift_takes_the_speed_of_the_water_now(water, tmp_path):
    """400 grains rest while the water warms from 0 to 30 degC: who is lifted, and the depth at the
    end of the step, follow from the two uniforms and the fall with the speed of the law at the bed
    in this step.  With ``fixed_water`` that is the speed at the depth of the bed.
    Mutant: the kernel for ``ALIVE`` alone -> red."""
    from tests import test_buoyancy_v3_runs as v3
    n, dt, rate, height = 400, 600.0, 1.0e-3, 1.0
    mesh, data = cm.column_files(tmp_path, LEVELS, n_time=3, record_dt=600.0, scalars={
        "temp": ([0.0, 30.0, 30.0], "degC"), "salt": ([35.0] * 3, "psu")})
    with xr.open_dataset(data, decode_times=False) as ds:
        ds = ds.load()
    ds["unod"] = ds["unod"].dims, np.full(ds["unod"].shape, 0.3)
    ds.to_netcdf(data)
    fixed = water == "fixed"
    section = _sand(v3.FIXED if fixed else v3.FIELDS, seed=11,
                    resuspend=_resuspend(rate=rate, height=height))
    # with fixed water the last step in the water begins higher up: another pressure
    _run(_config(tmp_path / "run", (mesh, data), cm.seed_rows([49.5 if fixed else 50.0] * n),
                 section, dt=dt, steps=2, time_={"on_exhausted": "stop"}))
    t = _records(tmp_path / "run" / "out.nc")
    assert (t["status"][:, 0] == SETTLED).all()
    w = float(v3._speed("stokes", _GRAIN, *((10.0, 35.0) if fixed else (30.0, 35.0)), 50.0))
    r = rate * (_tau(0.3) / 0.12 - 1.0)
    u = np.array([ops.rng_uniform_pair(11, 0, i, 1, ops.comp_code(0, 2, 32)) for i in range(n)])
    z = 50.0 - height * u[:, 1] - w * np.log(1.0 - u[:, 0]) / r
    lifted = (u[:, 0] < 1.0 - math.exp(-dt * r)) & (z < 50.0)
    assert 20 < lifted.sum() < n
    np.testing.assert_array_equal(t["status"][:, 1] == ALIVE, lifted)
    np.testing.assert_allclose(t["z"][lifted, 1], z[lifted], rtol=0, atol=1e-8)


def test_together_with_dvm(tmp_path):
    """``dvm`` moves only what is in the water: the grains rest and are lifted as before.
    Mutant: the kernel missing from the kernels of ``w_sink`` -> red (no lift)."""
    dvm = {"rule": "fixed_band", "w_down": 1.0e-3, "band": [30.0, 40.0]}
    _run(_config(tmp_path / "run", _channel(tmp_path, [0.3] * 3), cm.seed_rows([49.0] * 20),
                 _section(5.0e-3, _resuspend()), steps=30, modules={"dvm": dvm}))
    st = _records(tmp_path / "run" / "out.nc")["status"]
    assert _back(st).any() and np.isin(st, (ALIVE, SETTLED)).all()


# ---------------------------------------------------------------------------
# the declaration, the refusals, the warnings
# ---------------------------------------------------------------------------

def _load(folder: Path, section, *, mesh="fesom2", mode=None, name="config.yaml"):
    path = Path(folder) / name
    path.write_text(yaml.safe_dump({
        "mode": {"Fdrift2D": False, "Fdrift3D": True, **(mode or {})}, "mesh": {"type": mesh},
        "numerics": {"integrator": "euler"}, "data": {}, "time": {},
        "modules": {"buoyancy": section}}))
    return load_config(str(path))


def test_declaration(tmp_path):
    """What the block adds: the probe of the bed, the count, the stream 2, the proposal, the
    velocity at the bed and one ``post_step`` kernel; ``resuspend: null`` is a run without it.
    Mutant: ``buoyancy_bed_probe`` written to the trajectories -> red."""
    m = registry.resolve_config(_load(tmp_path, _section(resuspend=_resuspend()))).modules[0]
    off = registry.resolve_config(_load(tmp_path, _section())).modules[0]
    null = registry.resolve_config(_load(tmp_path, {**_section(), "resuspend": None})).modules[0]
    assert m.version == off.version and null.config == off.config
    assert m.kernels[:2] == off.kernels == null.kernels
    assert [p.name for p in off.properties] == [p.name for p in null.properties] == ["w_sink"]
    assert [(p.name, p.dtype, p.initial, p.scope, p.to_write, p.restart)
            for p in m.properties] == [             # in the order of their names
        ("buoyancy_bed_probe", "float64", 1.0e5, "record", False, True),
        ("buoyancy_n_lifts", "int32", 0, "trajectory", True, True),
        ("w_sink", "float64", 0.0, "record", True, True)]
    assert m.kernels[2] == KernelSpec(
        "post_step", bu.resuspend,
        ("status0", "reason0", "z_top", "z_bot", "dt", "field.u_bed", "field.v_bed",
         "field_ok.u_bed", "field_ok.v_bed", "const.tau_c", "const.lift_rate",
         "const.lift_height", "const.cd_rho", "w_sink", "buoyancy_n_lifts", "seed", "real_id", "pid", "g",
         "module_id"), ("status", "reason", "z", "buoyancy_n_lifts"))
    assert dict(m.rng_streams) == {"resuspend": 2} and dict(off.rng_streams) == {}
    assert m.optional["proposals"] == ((ALIVE, 0),) and off.optional["proposals"] == ()
    assert m.config["resuspend"] == {"critical_stress": 0.12, "rate": 1.0e-3, "height": 1.0,
                                     "drag_coefficient": 0.0025}
    column = registry.resolve_config(_load(tmp_path, _section(resuspend=_resuspend(
        {"source": "seed_column", "column": 8})))).modules[0]
    assert [(p.name, p.to_write, p.restart) for p in column.properties][1] == (
        "buoyancy_critical_stress", False, True)
    assert column.kernels[2] == KernelSpec("init_particles", bu.init_w_column, ("seed_column_8",),
                                           ("buoyancy_critical_stress",))
    assert column.kernels[3].inputs[9] == "buoyancy_critical_stress"


def _changed(**changes):
    out = _resuspend()
    out.update(changes)
    return {k: v for k, v in out.items() if v is not ...}


_POSITIVE = "valid: a finite number > 0"
_REFUSALS = {
    "outcome": ({"bed_outcome": "clamp_alive"}, _resuspend(),
                "resuspend: needs bed_outcome: to_settled; valid: bed_outcome: to_settled, or "
                "leave resuspend out"),
    "no_stress": ({}, _changed(critical_stress=...), "resuspend.critical_stress is required; valid: "),
    "no_rate": ({}, _changed(rate=...), f"resuspend.rate is required; {_POSITIVE}"),
    "no_height": ({}, _changed(height=...), f"resuspend.height is required; {_POSITIVE}"),
    "stress_0": ({}, _changed(critical_stress=0), "resuspend.critical_stress: 0.0; valid: "),
    "rate_nan": ({}, _changed(rate=float("nan")), f"resuspend.rate: nan; {_POSITIVE}"),
    "rate_true": ({}, _changed(rate=True), f"resuspend.rate: True; {_POSITIVE}"),
    "height_negative": ({}, _changed(height=-1), f"resuspend.height: -1.0; {_POSITIVE}"),
    "drag_text": ({}, _changed(drag_coefficient="x"),
                  f"resuspend.drag_coefficient: 'x'; {_POSITIVE}"),
    "unknown": ({}, _changed(tau=1.0), "resuspend: unknown key tau; valid: critical_stress, rate, "
                "height, drag_coefficient, roughness, waves"),
    "source": ({}, _changed(critical_stress={"source": "uniform", "low": 1, "high": 2}),
               "resuspend.critical_stress.source: 'uniform'; valid: seed_column"),
    "column": ({}, _changed(critical_stress={"source": "seed_column", "column": 6}),
               "resuspend.critical_stress.column: 6; valid: an integer >= 7"),
    "not_a_mapping": ({}, 1, "resuspend: 1; valid: a mapping with critical_stress, rate, height"),
}


def _refused(tmp_path, name):
    change, block, message = _REFUSALS[name]
    with pytest.raises(ValueError) as exc:
        _load(tmp_path, {**_section(resuspend=block), **change})
    assert str(exc.value).startswith(f"modules.buoyancy: {message}"), exc.value
    assert "valid: " in str(exc.value)


def test_refused_without_settling(tmp_path):
    """Mutant: the check of ``bed_outcome`` dropped -> red."""
    _refused(tmp_path, "outcome")


@pytest.mark.parametrize("name", [n for n in _REFUSALS if n != "outcome"])
def test_refused_values(name, tmp_path):
    """Every refusal names its key and what is valid.  Mutants: ``>= 0`` in place of ``> 0`` ->
    red; a boolean taken as a number -> red; the unknown-key check dropped -> red."""
    _refused(tmp_path, name)


@pytest.mark.parametrize("law", [False, True])
def test_no_default_drag_on_sigma(law, tmp_path):
    """FESOM-C in 3-D: the refusal asks for the roughness or the drag; the same section without
    the block runs with a prescribed speed.  Mutant: the default drag taken there -> red."""
    section = _section(resuspend=_resuspend())
    if law:
        d = {"source": "constant", "value": 1.0e-4}
        del section["w_sink"]
        section.update(law="stokes", fixed_water={"temp": 10.0, "salt": 30.0},
                       particle={"a": d, "b": d, "c": d,
                                 "rho_p": {"source": "constant", "value": 2650.0}})
    with pytest.raises(ValueError, match="resuspend: on a sigma mesh.*valid: .*roughness"):
        _load(tmp_path, section, mesh="fesomc")
    _load(tmp_path, _section(), mesh="fesomc")


def test_refused_in_2d(tmp_path):
    """No form of the module runs in 2-D: refused before its settings are read."""
    with pytest.raises(ValueError, match="buoyancy_2d.*needs a 3-D run"):
        _load(tmp_path, _section(resuspend=_resuspend()),
              mode={"Fdrift2D": True, "Fdrift3D": False})


def test_refused_backward(tmp_path):
    """The outcome ``to_settled`` refuses a backward run already."""
    with pytest.raises(ValueError, match="outcome to_settled cannot run backward"):
        _load(tmp_path, _section(resuspend=_resuspend()), mode={"time_dir": -1.0})


def test_refused_seed_column(tmp_path):
    """A threshold per grain that is not positive stops the run before any output, with the count
    and the first particle.  Mutant: only finite values asked for -> red."""
    seeds = cm.seed_rows([50.0] * 4, columns=[[0.1, 0.0, 0.2, -1.0]])
    cfg = _config(tmp_path / "run", _channel(tmp_path, [0.3] * 3), seeds,
                  _section(resuspend=_resuspend({"source": "seed_column", "column": 7})))
    with pytest.raises(ValueError, match=r"resuspend\.critical_stress: the seed column 7 .* 2 of 4 "
                                         r"particles \(the first: particle id 1, 0\.0\); valid: "):
        _run(cfg)
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["config.yaml", "seeds.dat"]


def test_height_against_a_step_of_settling_warns(tmp_path):
    """Grains that fall further in a step than half of ``height``: one warning with their number and
    a step that is short enough, and the run goes on.  Mutant: ``>=`` in place of ``>`` -> red (the
    grain that falls exactly 0.5 m)."""
    seeds = cm.seed_rows([49.0] * 3, columns=[[5.0e-4, 0.5 / 512.0, 5.0e-3]])
    cfg = _config(tmp_path / "run", _channel(tmp_path, [0.3] * 3), seeds,
                  _section({"source": "seed_column", "column": 7}, _resuspend()), dt=512.0,
                  steps=1, time_={"on_exhausted": "stop"})
    texts = [t for t in _run(cfg) if "resuspend.height" in t]
    assert len(texts) == 1 and "1 of 3 particles" in texts[0] and "dt of 60 s" in texts[0], texts


def test_lift_off_without_mixing_warns(tmp_path):
    """``resuspend`` without ``az_enabled``: one warning; with mixing none.
    Mutant: the check of ``az_enabled`` turned round -> red."""
    case = _channel(tmp_path, [0.3] * 3)
    for name, mixing, warned in (("off", None, 1), ("on", {"enabled": True, "scheme": "uniform",
            "kh_zonal": 0.0, "kh_meridional": 0.0, "az_enabled": True, "az_const": 1.0e-3}, 0)):
        cfg = _config(tmp_path / name, case, cm.seed_rows([50.0] * 2), _section(resuspend=_resuspend()),
                      steps=1, numerics={} if mixing is None else {"diffusion": mixing})
        assert sum("without vertical mixing" in t for t in _run(cfg)) == warned, name


@pytest.mark.parametrize("stress, said", [(0.12, "0 of 4 particles never lifted"),
                                          (1.2, "buoyancy: 0 lifts off the bed so far, 4 of 4 ")])
def test_the_log_says_how_many_were_lifted(stress, said, tmp_path, capfd):
    """The end of a run gives the lifts and the grains that never left the bed.
    Mutant: the line only with waves -> red."""
    _run(_config(tmp_path / "run", _channel(tmp_path, [0.3] * 3), cm.seed_rows([50.0] * 4),
                 _section(resuspend=_resuspend(stress, rate=1.0)), steps=3))
    assert said in capfd.readouterr().out


@pytest.mark.parametrize("rest, warned", [(3000.0, False), (11.1, True)])
def test_short_rests_warn_at_the_end(rest, warned, tmp_path, capfd):
    """Grains lifted again after less than a step at rest: the end of the run says which share of
    the lifts came in the first step at rest and by how much the time in the water is too short
    at most, which holds for the hand calculation; with long rests no warning.
    Mutant: the status of the same step in place of the one before -> red (no such lift)."""
    u, fall = 0.3, 1.0 / (2.0 * 0.015)
    rate = 1.0 / rest / (_tau(u) / 0.12 - 1.0)
    texts = [t for t in _run(_config(
        tmp_path / "run", _channel(tmp_path, [u] * 3), cm.seed_rows([50.0] * 300),
        _section(0.015, _resuspend(rate=rate)), dt=60.0, steps=100)) if "first step at rest" in t]
    assert len(texts) == int(warned) and "first step at rest (this job)" in capfd.readouterr().out
    if warned:
        most = float(re.search(r"up to about (\d+)%", texts[0]).group(1)) / 100.0
        status = _records(tmp_path / "run" / "out.nc")["status"][:, 20:]
        short = 1.0 - float((status == ALIVE).mean()) / (fall / (rest + fall))
        assert 0.3 < short < most + 0.03


@pytest.mark.parametrize("hours, warned", [(4, True), (3, False)])
def test_long_record_interval_warns(hours, warned, tmp_path):
    """Records more than 3 h apart hardly hold a peak of the stress: a warning, in ``kelp info``
    too, and the run goes on.  Mutant: no ``warn_interval_s`` -> red."""
    from tests._interval_warning import interval_warnings
    case = _channel(tmp_path, [0.3] * 3, record_dt=hours * 3600.0)
    cfg = _config(tmp_path / "run", case, cm.seed_rows([50.0] * 2),
                  _section(resuspend=_resuspend()), steps=2, time_={"on_exhausted": "stop"})
    texts = interval_warnings(cfg)
    assert len(texts) == warned and all("modules.buoyancy" in t and "10800 s" in t for t in texts)


@pytest.mark.parametrize("stress, speed", [(0.12, "21.6 cm/s"),
                                           ({"source": "seed_column", "column": 7},
                                            "14 to 27.9 cm/s")])
def test_the_threshold_as_a_speed(stress, speed, tmp_path, capfd):
    """``kelp info`` and the start of a run print the threshold as a speed of the bottom current,
    ``sqrt(tau_c / (rho C_d))``; the store names the settings and the density.
    Mutant: the speed without the drag coefficient -> red."""
    from kelp.cli.main import main
    seeds = cm.seed_rows([50.0] * 2, columns=[[0.05, 0.2]])
    cfg = _config(tmp_path / "run", _channel(tmp_path, [0.3] * 3), seeds,
                  _section(resuspend=_resuspend(stress)), steps=1)
    for command in ("info", "run"):
        capfd.readouterr()
        assert main([command, str(cfg)]) == 0
        lines = [x for x in capfd.readouterr().out.splitlines() if "resuspend: " in x]
        assert len(lines) == 1 and speed in lines[0], (command, lines)
    with xr.open_dataset(tmp_path / "run" / "out.nc", decode_times=False) as ds:
        got = {k: v for k, v in ds.attrs.items() if k.startswith("buoyancy_resuspend_")}
    key = ("critical_stress_column", 7) if isinstance(stress, dict) else (
        "critical_stress_n_m2", 0.12)
    assert got == {f"buoyancy_resuspend_{k}": v for k, v in (
        key, ("rate_s1", 1.0e-3), ("height_m", 1.0), ("drag_coefficient", 0.0025),
        ("rho_water_kgm3", 1025.0))}


def test_no_warning_that_nothing_moves(tmp_path):
    """All grains at rest after the first step is no mishap when they can be lifted; without the
    block the run says so.  Mutant: the proposals of the module left out -> red."""
    case = _channel(tmp_path, [0.3] * 3)
    for name, block, said in (("on", _resuspend(), 0), ("off", None, 1)):
        texts = _run(_config(tmp_path / name, case, cm.seed_rows([50.0] * 3),
                             _section(resuspend=block), steps=2))
        assert sum("no particle is left moving" in t for t in texts) == said, (name, texts)


# ---------------------------------------------------------------------------
# the threshold of clean sand and silt
# ---------------------------------------------------------------------------

def test_critical_stress_soulsby_whitehouse1997():
    """16, 63, 200 and 500 um of quartz in sea water: 0.055, 0.120, 0.176 and 0.262 N/m2.
    Mutant: 0.055 and 0.30 exchanged -> red."""
    d = np.array([16.0, 63.0, 200.0, 500.0]) * 1.0e-6
    got = bu.critical_stress_soulsby_whitehouse1997(d, 2650.0, rho_water=1027.0)
    np.testing.assert_allclose(got, [0.055, 0.120, 0.176, 0.262], atol=5.0e-4)
    one = bu.critical_stress_soulsby_whitehouse1997(63.0e-6, 2650.0, rho_water=1027.0)
    assert float(one) == got[1]


def test_critical_stress_needs_a_grain_heavier_than_water():
    with pytest.raises(ValueError, match="density.*valid: "):
        bu.critical_stress_soulsby_whitehouse1997(1.0e-4, [2650.0, 1000.0])
    with pytest.raises(ValueError, match="diameter.*valid: "):
        bu.critical_stress_soulsby_whitehouse1997([1.0e-4, 0.0], 2650.0)
