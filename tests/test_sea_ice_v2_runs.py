"""Configured pure-ice runs with ``modules.sea_ice``: the ice end after
``min_ice_free_steps`` step ends, the all-masked end, the exit step, LANDFAST
entry and release, the year class, maximum age, rotation and pulsed release.

Plane strip cases on the equator (a particle on latitude 0 with ``v = 0``
moves ``U * dt`` metres per step; positions are compared in metres,
``x = lon * 111 120``, to 1e-6 m; steps exactly), float64 FESOM2 node stores
with instantaneous records at 00:00 (``time_averaging: instant``), so every
step ends on a day boundary.  The expected numbers come from two reference
scripts that implement the rules independently of KELP:

- the ice end: 10 km node columns, ``u = 0.05`` m/s, daily RK4, the
  concentration per daily record
  ``0.9 0.9 0.10 0.9 0.10 0.10 0.16 0.10 0.10 0.10 0.9 0.10 0.10 0.10 0.10 0.9``,
  release at 10 km;
- LANDFAST: 25 km node columns, the coast at node column 0 (ice velocity 0
  there), ice ``-0.03`` m/s on days 0-5, ``-0.004`` after, a break-out of
  ``+0.03`` from day 20, concentration 0.95 to day 26 and 0.10 from day 27,
  release at 40 km, daily RK4.  The coastal gate of the reference is the cell
  touching node column 0; on this mesh the triangle owning the coast edge
  covers that cell at latitude 0 because the middle element row ends
  2e-5 degrees north of the equator.

Only synthetic files in ``tmp_path``.
"""
from __future__ import annotations

import io
import math
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from kelp.core.geometry import METERS_PER_DEG_LAT as M
from kelp.core.particles import ParticleStatus, StatusReason
from tests._sea_ice_meshes import _finish, _grid_triangles
from tests._sea_ice_synth import sea_ice_yaml, write_fesom2_mesh

DAY = 86400.0
ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
EXPIRED = int(ParticleStatus.EXPIRED)
RETIRED = int(ParticleStatus.RETIRED)
NONE = int(StatusReason.NONE)
ICE_ABSENT = int(StatusReason.ICE_ABSENT)
LANDFAST = int(StatusReason.LANDFAST)

#: the concentration per daily record of the ice-end case
A_END = (0.9, 0.9, 0.10, 0.9, 0.10, 0.10, 0.16, 0.10, 0.10, 0.10, 0.9, 0.10, 0.10, 0.10, 0.10,
         0.9)
#: ``min_ice_free_steps``: (stop step, position in m) of the ice-end case; None: no stop in 15 steps
STOPS = {1: (2, 18640.0), 2: (5, 31600.0), 3: (9, 48880.0), 4: (14, 70480.0), 5: (None, 74800.0)}
#: LANDFAST case: entry step and position, release step, end step and position
ENTRY_STEP, ENTRY_X = 14, 22899.87335910839
RELEASE_STEP = 20
END_STEP, END_X = 27, 40946.60365357733
#: the same without a gate
ENTRY_STEP_NO_GATE, ENTRY_X_NO_GATE = 12, 23541.84274882081
#: element rows of the LANDFAST strip (degrees)
LANDFAST_ROWS = (-0.03, -0.02, 0.00002, 0.03)

#: ``on_failure`` beaching with every anchor in coastal context
_ON_FAILURE = {"enabled": True, "criteria": ["on_failure"], "zone_depth": 5000.0}


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _strip(x_nodes_m, rows=(-0.02, -0.02 / 3.0, 0.02 / 3.0, 0.02), *, lon0=0.0, lat0=0.0):
    """Node columns at ``lon0 + x / (111 120 cos lat0)`` degrees, node rows at
    ``lat0 + rows`` degrees; two triangles per cell (south-west to north-east
    diagonal)."""
    scale = M * math.cos(math.radians(lat0))
    xs = lon0 + np.asarray(x_nodes_m, dtype=np.float64) / scale
    ys = lat0 + np.asarray(rows, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    return _finish("strip", gx.ravel(), gy.ravel(), _grid_triangles(xs.shape[0], ys.shape[0]))


def _case(tmp, grid, n_records, u, a, seeds, *, epoch="2005-01-01 00:00:00", workdirs=(".",),
          **sections):
    """The mesh diagnostic, one float64 data file of ``n_records`` daily
    instantaneous records (``u(k)`` and ``a(k)`` give the record ``k``: a
    number or one value per node), the seed file (``(lon, lat)`` rows, or
    ``(lon, lat, z, release_time)``) and one configuration per work folder.
    Returns the configuration paths."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    nn = grid.n_nodes
    ui = np.empty((n_records, nn))
    ai = np.empty((n_records, nn))
    for k in range(n_records):
        ui[k] = np.broadcast_to(np.asarray(u(k), dtype=np.float64), (nn,))
        ai[k] = np.broadcast_to(np.asarray(a(k), dtype=np.float64), (nn,))
    tattrs = {"units": f"seconds since {epoch}", "calendar": "standard"}
    ds = xr.Dataset({"uice": (("time", "nod2"), ui), "vice": (("time", "nod2"), np.zeros_like(ui)),
                     "a_ice": (("time", "nod2"), ai)},
                    coords={"time": ("time", np.arange(n_records) * DAY, tattrs)})
    ds.to_netcdf(tmp / "data.nc")
    mesh_path = write_fesom2_mesh(tmp / "mesh", grid)
    seed_path = tmp / "seeds.dat"
    seed_path.write_text("".join(" ".join(repr(float(v)) for v in row) + "\n" for row in seeds))
    paths = []
    for wd in workdirs:
        folder = tmp / wd
        folder.mkdir(parents=True, exist_ok=True)
        sec = {"mesh": {"type": "fesom2", "meshpath": str(mesh_path)},
               "data": {"ncinput": str(tmp / "data.nc"), "inicloud": str(seed_path),
                        "time_averaging": "instant"},
               "numerics": {"integrator": "rk4"}}
        for key, value in sections.items():
            if key in sec and isinstance(value, dict):
                merged = dict(sec[key])
                merged.update(value)
                sec[key] = merged
            else:
                sec[key] = value
        paths.append(sea_ice_yaml(folder, **sec))
    return paths[0] if len(paths) == 1 else paths


def _run(cfg):
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*the ice moves more than half.*")
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            run_tracking(load_config(str(cfg)))
    with xr.open_dataset(Path(cfg).parent / "out.nc") as ds:
        return ds.load()


def _x(out, lon0=0.0, lat0=0.0):
    """Positions in metres along the strip, ``(trajectory, record)``."""
    return (out["lon"].values - lon0) * M * math.cos(math.radians(lat0))


def _first(arr, value):
    """The 1-based step of the first record equal to ``value`` (None if none)."""
    hit = np.flatnonzero(np.asarray(arr) == value)
    return int(hit[0]) + 1 if hit.size else None


def _end_case(tmp, n_free, *, a=A_END, module=None, **sections):
    mesh = _strip(np.arange(0.0, 210001.0, 10000.0))
    mod = {"conc_var": "a_ice", "min_ice_free_steps": n_free}
    mod.update(module or {})
    sections.setdefault("time", {"start_time_idx": 0, "n_steps": 15})
    return _case(tmp, mesh, len(a), lambda k: 0.05, lambda k: a[k], [(10000.0 / M, 0.0)],
                 modules={"sea_ice": mod}, **sections)


def _landfast_u(break_out):
    def u(k):
        return -0.03 if k <= 5 else (-0.004 if (k <= 19 or not break_out) else 0.03)
    return u


def _landfast_case(tmp, *, break_out=True, gate="coastal_element", lon0=0.0, lat0=0.0,
                   n_records=40, module=None, seeds=None, u=None, a=None, **sections):
    """The LANDFAST case: the coast at node column 0 (ice velocity 0)."""
    x_nodes = np.arange(0.0, 200001.0, 25000.0)
    mesh = _strip(x_nodes, LANDFAST_ROWS, lon0=lon0, lat0=lat0)
    col = np.arange(mesh.n_nodes) % x_nodes.shape[0]
    base_u = u or _landfast_u(break_out)
    base_a = a or (lambda k: 0.95 if k <= 26 else 0.10)
    scale = M * math.cos(math.radians(lat0))
    mod = {"conc_var": "a_ice", "landfast": True, "landfast_gate": gate}
    mod.update(module or {})
    sections.setdefault("time", {"start_time_idx": 0, "n_steps": 35})
    return _case(tmp, mesh, n_records, lambda k: np.where(col == 0, 0.0, base_u(k)), base_a,
                 seeds or [(lon0 + 40000.0 / scale, lat0)], modules={"sea_ice": mod}, **sections)


# ---------------------------------------------------------------------------
# 7-9. the ice end
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("temporal_interp", [True, False], ids=["interp", "discrete"])
@pytest.mark.parametrize("n_free", [1, 2, 3, 4, 5])
def test_min_ice_free_steps_stop_steps(tmp_path, n_free, temporal_interp):
    """``min_ice_free_steps`` N = 1 ... 5: the particle ends ``RETIRED`` /
    ``ICE_ABSENT`` at the N-th consecutive ice-free step end (0.16 resets
    the streak, 0.10 counts) - steps 2, 5, 9, 14 and none in 15 steps - at
    the reference positions, in interpolation and in discrete mode;
    ``ice_end_n`` the step, kind 1 (threshold), ``ice_end_conc`` 0.10.

    Red on the old source: ``modules.sea_ice: unknown module``.  Mutant: the
    streak not reset by ice -> red (N = 2 stops at step 6)."""
    cfg = _end_case(tmp_path, n_free, numerics={"temporal_interp": temporal_interp})
    out = _run(cfg)
    stop, x_end = STOPS[n_free]
    status = out["status"].values[0]
    reason = out["failure_reason"].values[0]
    x = _x(out)[0]
    assert _first(status, RETIRED) == stop
    np.testing.assert_allclose(x[-1], x_end, rtol=0, atol=1e-6)
    if stop is None:
        assert (status == ALIVE).all()
        assert (int(out["ice_end_n"].values[0]), int(out["ice_end_kind"].values[0])) == (-1, 0)
        assert np.isnan(out["ice_end_conc"].values[0])
    else:
        assert (status[:stop - 1] == ALIVE).all() and (status[stop - 1:] == RETIRED).all()
        assert (reason[stop - 1:] == ICE_ABSENT).all()
        np.testing.assert_allclose(x[stop - 1], x_end, rtol=0, atol=1e-6)
        assert int(out["ice_end_n"].values[0]) == stop
        assert int(out["ice_end_kind"].values[0]) == 1
        assert out["ice_end_conc"].values[0] == 0.10
    assert "ice_free_streak" not in out.variables
    assert out.attrs["sea_ice_min_ice_free_steps"] == n_free


def test_streak_survives_resume(tmp_path):
    """``N = 3`` cut by ``kelp run --resume --stop-every 7`` (the first leg
    stops at global step 8, so its checkpoint holds 8 records and the streak 2)
    and finished by ``--resume``: the stop at
    step 9 at 48 880 m, the store equal to the uncut run byte for byte.

    Mutant: the streak not restored from the checkpoint -> red (stop at step
    13)."""
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    from tests import _resume_helpers as rh
    mesh = _strip(np.arange(0.0, 210001.0, 10000.0))
    whole, legs = _case(tmp_path, mesh, len(A_END), lambda k: 0.05, lambda k: A_END[k],
                        [(10000.0 / M, 0.0)], workdirs=("whole", "legs"),
                        time={"start_time_idx": 0, "n_steps": 15},
                        modules={"sea_ice": {"conc_var": "a_ice", "min_ice_free_steps": 3}})
    _run(whole)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*the ice moves more than half.*")
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            assert main(["run", str(legs), "--resume", "--stop-every", "7"]) == EXIT_BUDGET
            traj = rh._discover_outputs(legs.parent)[0]
            with xr.open_dataset(traj) as ds:
                assert ds["status"].values.shape == (1, 8)
                assert (ds["status"].values == ALIVE).all()
            assert main(["run", str(legs), "--resume"]) == 0
    with xr.open_dataset(traj) as ds:
        got = ds.load()
    assert _first(got["status"].values[0], RETIRED) == 9
    np.testing.assert_allclose(_x(got)[0, -1], 48880.0, rtol=0, atol=1e-6)
    rh.assert_stores_bitwise(traj, whole.parent / "out.nc", skip_attrs=("kelp_run_record",),
                             label="resumed")


def test_exit_step_does_not_end_ice(tmp_path):
    """Euler, ``on_failure`` beaching, ``N = 1``, ice at 0.10 everywhere
    (above the floor, below ``conc_min``) and 0.3 m/s east, a particle 10 km
    from the eastern edge (its arrival leaves the mesh): after step 1
    ``BEACHED`` / ``NONE`` at the start position, ``ice_end_n`` -1 (the exit
    step neither counts nor ends); after step 2 ``RETIRED`` / ``ICE_ABSENT``
    at the anchor, ``ice_end_n = 2``, kind 1.

    Mutant: the stop counted on an exit step -> red (``RETIRED`` after
    step 1)."""
    mesh = _strip(np.arange(0.0, 100001.0, 10000.0))
    x0 = 90000.0
    for n_steps in (1, 2):
        cfg = _case(tmp_path / f"n{n_steps}", mesh, 4, lambda k: 0.3, lambda k: 0.10,
                    [(x0 / M, 0.0)], numerics={"integrator": "euler", "beaching": _ON_FAILURE},
                    time={"start_time_idx": 0, "n_steps": n_steps},
                    modules={"sea_ice": {"conc_var": "a_ice"}})
        out = _run(cfg)
        st, rs, x = out["status"].values[0], out["failure_reason"].values[0], _x(out)[0]
        assert (st[0], rs[0]) == (BEACHED, NONE)
        np.testing.assert_allclose(x[0], x0, rtol=0, atol=1e-6)
        if n_steps == 1:
            assert int(out["ice_end_n"].values[0]) == -1
            assert int(out["ice_end_kind"].values[0]) == 0
        else:
            assert (st[1], rs[1]) == (RETIRED, ICE_ABSENT)
            np.testing.assert_allclose(x[1], x0, rtol=0, atol=1e-6)
            assert (int(out["ice_end_n"].values[0]), int(out["ice_end_kind"].values[0])) == (2, 1)
            assert out["ice_end_conc"].values[0] == 0.10


def test_all_masked_end_in_first_step(tmp_path):
    """``N = 3``, concentration 0.9 with record 1 at 0.005 (below the floor:
    the end stage of step 1 is all-masked), RK4 with temporal interpolation:
    ``RETIRED`` / ``ICE_ABSENT`` in step 1 at the release point,
    ``ice_end_n = 0`` (the step start), ``ice_end_conc = 0.9`` (the
    concentration at the step start), ``ice_end_kind = 2``; with 0.10
    instead of 0.005 the particle stays ``ALIVE`` (one ice-free step end,
    then ice).

    Mutants: the all-masked end stamped at the step end -> red
    (``ice_end_n = 1``); flagged as a threshold end -> red (kind 1)."""
    mesh = _strip(np.arange(0.0, 210001.0, 10000.0))
    for dip, ended in ((0.005, True), (0.10, False)):
        a = (0.9, dip, 0.9, 0.9, 0.9)
        cfg = _case(tmp_path / str(dip), mesh, len(a), lambda k: 0.05, lambda k: a[k],
                    [(10000.0 / M, 0.0)], time={"start_time_idx": 0, "n_steps": 3},
                    modules={"sea_ice": {"conc_var": "a_ice", "min_ice_free_steps": 3}})
        out = _run(cfg)
        st, rs, x = out["status"].values[0], out["failure_reason"].values[0], _x(out)[0]
        if ended:
            assert (st == RETIRED).all() and (rs == ICE_ABSENT).all()
            np.testing.assert_allclose(x[0], 10000.0, rtol=0, atol=1e-6)
            assert (int(out["ice_end_n"].values[0]), int(out["ice_end_kind"].values[0])) == (0, 2)
            assert out["ice_end_conc"].values[0] == 0.9
        else:
            assert (st == ALIVE).all()
            assert int(out["ice_end_n"].values[0]) == -1


@pytest.mark.parametrize("time_dir", [1, -1], ids=["forward", "backward"])
def test_euler_step_across_a_record_ends_on_the_endpoint_records(tmp_path, time_dir):
    """Euler with ``dt`` = 1.5 days on daily instantaneous records: the one
    step crosses a record.  Forward from record 0 (concentration 0.9 on
    record 0, 0.10 on the others) and backward from record 3 (0.9 on records
    3 and 4, 0.10 before) the step ends at 1.5 days, between records 1 and
    2 (both 0.10): the post-step evaluation reads the bracket of the step
    END, so ``RETIRED`` / ``ICE_ABSENT`` after step 1, ``ice_end_n = 1``,
    ``ice_end_conc = 0.10`` (the concentration of that step end; the
    step-start bracket holds 0.9).

    Red on the old source: ``ALIVE``, ``ice_end_n = -1`` (the post-step
    evaluation read the step-start bracket, 0.9)."""
    a0 = (lambda k: 0.9 if k == 0 else 0.10) if time_dir > 0 else \
        (lambda k: 0.9 if k >= 3 else 0.10)
    cfg = _case(tmp_path, _strip(np.array([-3000.0, -1000.0, 1000.0, 3000.0])), 5,
                lambda k: 0.0, a0, [(0.0, 0.0)],
                numerics={"integrator": "euler", "dt": 1.5 * DAY},
                mode={"time_dir": float(time_dir)},
                time={"start_time_idx": 0 if time_dir > 0 else 3, "n_steps": 1},
                modules={"sea_ice": {"conc_var": "a_ice"}})
    out = _run(cfg)
    assert out["time"].values.size == 1
    assert (int(out["status"].values[0, 0]), int(out["failure_reason"].values[0, 0])) == \
        (RETIRED, ICE_ABSENT)
    assert (int(out["ice_end_n"].values[0]), int(out["ice_end_kind"].values[0])) == (1, 1)
    assert out["ice_end_conc"].values[0] == 0.10


@pytest.mark.parametrize("integrator", ["rk2", "rk4"])
def test_rk_step_evaluates_on_the_record_it_lands_on(tmp_path, integrator):
    """RK2 and RK4 with temporal interpolation land on every record they
    reach (the step-grid rule): with ``dt`` one day, 0.9 on record 0 and
    0.10 after, the post-step evaluation of step 1 reads record 1 exactly:
    ``RETIRED`` / ``ICE_ABSENT``, ``ice_end_n = 1``, ``ice_end_conc = 0.10``;
    with ``dt`` half a day the end of step 1 lies halfway (0.5): ``ALIVE``,
    and step 2 ends on record 1 (``ice_end_n = 2``)."""
    mesh = _strip(np.array([-3000.0, -1000.0, 1000.0, 3000.0]))
    for dt, n_end in ((DAY, 1), (0.5 * DAY, 2)):
        cfg = _case(tmp_path / f"{int(dt)}", mesh, 4, lambda k: 0.0,
                    lambda k: 0.9 if k == 0 else 0.10, [(0.0, 0.0)],
                    numerics={"integrator": integrator, "dt": dt},
                    time={"start_time_idx": 0, "n_steps": 2},
                    modules={"sea_ice": {"conc_var": "a_ice"}})
        out = _run(cfg)
        st = out["status"].values[0]
        assert _first(st, RETIRED) == n_end
        assert (int(out["ice_end_n"].values[0]), int(out["ice_end_kind"].values[0])) == \
            (n_end, 1)
        assert out["ice_end_conc"].values[0] == 0.10


def test_no_calendar_epoch_refused(tmp_path):
    """A sea-ice run (``year_class: false``) on a numeric time axis without an
    epoch (``units: seconds``) is refused before any output: the kernel reads
    the calendar inputs in every configuration.

    Red on the old source: ``modules.sea_ice: unknown module``."""
    from kelp.core.config import load_config
    from kelp.engine.preflight import NO_CALENDAR_EPOCH_TEXT
    from kelp.tracking import run_tracking
    cfg = _end_case(tmp_path, 1)
    with xr.open_dataset(tmp_path / "data.nc", decode_times=False) as ds:
        data = ds.load()
    data["time"].attrs = {"units": "seconds"}
    data.to_netcdf(tmp_path / "data_noepoch.nc")
    text = Path(cfg).read_text().replace(str(tmp_path / "data.nc"),
                                         str(tmp_path / "data_noepoch.nc"))
    Path(cfg).write_text(text)
    with pytest.raises(ValueError) as exc:
        run_tracking(load_config(str(cfg)))
    assert NO_CALENDAR_EPOCH_TEXT in str(exc.value)
    assert not (tmp_path / "out.nc").exists()


# ---------------------------------------------------------------------------
# 10-13. LANDFAST
# ---------------------------------------------------------------------------

def _events(out, lon0=0.0, lat0=0.0):
    st, rs = out["status"].values[0], out["failure_reason"].values[0]
    x = _x(out, lon0, lat0)[0]
    entry = _first(rs, LANDFAST)
    released = None
    if entry is not None:
        after = np.flatnonzero(st[entry:] == ALIVE)
        released = entry + int(after[0]) + 1 if after.size else None
    return SimpleEvents(st, rs, x, entry, released, _first(st, RETIRED))


class SimpleEvents:
    def __init__(self, st, rs, x, entry, released, end):
        self.st, self.rs, self.x = st, rs, x
        self.entry, self.released, self.end = entry, released, end


def test_landfast_break_out(tmp_path):
    """The break-out case: ``BEACHED`` / ``LANDFAST`` at step 14 at
    22 899.873 m, ``ALIVE`` again at step 20 (the ice at the anchor moves at
    0.03 m/s from day 20), ``RETIRED`` / ``ICE_ABSENT`` at step 27 at
    40 946.604 m; ``landfast_entries = 1``, ``landfast_first_n = 14``,
    ``landfast_first_lon/lat`` the entry position.

    Mutant: the release ignoring the anchor speed -> red (released at step
    15)."""
    out = _run(_landfast_case(tmp_path))
    ev = _events(out)
    assert (ev.entry, ev.released, ev.end) == (ENTRY_STEP, RELEASE_STEP, END_STEP)
    assert (ev.st[ENTRY_STEP - 1:RELEASE_STEP - 1] == BEACHED).all()
    assert (ev.rs[ENTRY_STEP - 1:RELEASE_STEP - 1] == LANDFAST).all()
    assert (ev.st[:ENTRY_STEP - 1] == ALIVE).all()
    assert (ev.st[RELEASE_STEP - 1:END_STEP - 1] == ALIVE).all()
    assert (ev.rs[RELEASE_STEP - 1:END_STEP - 1] == NONE).all()
    assert (ev.rs[END_STEP - 1:] == ICE_ABSENT).all()
    np.testing.assert_allclose(ev.x[ENTRY_STEP - 1:RELEASE_STEP - 1], ENTRY_X, rtol=0, atol=1e-6)
    np.testing.assert_allclose(ev.x[END_STEP - 1], END_X, rtol=0, atol=1e-6)
    assert int(out["landfast_entries"].values[0]) == 1
    assert int(out["landfast_first_n"].values[0]) == ENTRY_STEP
    assert out["landfast_first_lon"].values[0] == out["lon"].values[0, ENTRY_STEP - 1]
    assert out["landfast_first_lat"].values[0] == out["lat"].values[0, ENTRY_STEP - 1]
    assert (int(out["ice_end_n"].values[0]), int(out["ice_end_kind"].values[0])) == (END_STEP, 1)
    assert out.attrs["sea_ice_n_fast"] == 7
    assert out.attrs["sea_ice_landfast_gate"] == "coastal_element"
    assert "landfast_streak" not in out.variables and "release_streak" not in out.variables


def test_landfast_no_break_out_and_no_gate(tmp_path):
    """Without the break-out the particle stays at the anchor and ends at
    step 27 at 22 899.873 m (``RETIRED`` from ``LANDFAST``); with
    ``landfast_gate: none`` the entry comes at step 12 at 23 541.843 m.

    Mutant: no gate -> red on the gated run (entry at step 12)."""
    out = _run(_landfast_case(tmp_path / "anchor", break_out=False))
    ev = _events(out)
    assert (ev.entry, ev.released, ev.end) == (ENTRY_STEP, None, END_STEP)
    assert (ev.st[ENTRY_STEP - 1:END_STEP - 1] == BEACHED).all()
    np.testing.assert_allclose(ev.x[ENTRY_STEP - 1:], ENTRY_X, rtol=0, atol=1e-6)
    assert int(out["ice_end_n"].values[0]) == END_STEP
    out = _run(_landfast_case(tmp_path / "nogate", break_out=False, gate="none"))
    ev = _events(out)
    assert (ev.entry, ev.released, ev.end) == (ENTRY_STEP_NO_GATE, None, END_STEP)
    np.testing.assert_allclose(ev.x[ENTRY_STEP_NO_GATE - 1:], ENTRY_X_NO_GATE, rtol=0, atol=1e-6)
    assert int(out["landfast_first_n"].values[0]) == ENTRY_STEP_NO_GATE
    assert out.attrs["sea_ice_landfast_gate"] == "none"


def test_landfast_backward_time_reversed(tmp_path):
    """The break-out case run backward: record ``k`` is forward record
    ``39 - k`` with the velocity negated, release at day 39, ``time_dir =
    -1``: the forward events at the forward steps and positions.  The year
    class stays 0 (forward only), though the run crosses no date here."""
    fwd_u = _landfast_u(True)

    def u(k):
        return -fwd_u(39 - k)

    def a(k):
        return 0.95 if 39 - k <= 26 else 0.10
    out = _run(_landfast_case(tmp_path, u=u, a=a, mode={"time_dir": -1.0},
                              time={"start_time_idx": 39, "n_steps": 35}))
    ev = _events(out)
    assert (ev.entry, ev.released, ev.end) == (ENTRY_STEP, RELEASE_STEP, END_STEP)
    np.testing.assert_allclose(ev.x[ENTRY_STEP - 1:RELEASE_STEP - 1], ENTRY_X, rtol=0, atol=1e-6)
    np.testing.assert_allclose(ev.x[END_STEP - 1], END_X, rtol=0, atol=1e-6)
    assert int(out["landfast_entries"].values[0]) == 1


def test_same_step_stranding_enters_landfast(tmp_path):
    """``n_fast: 1`` (the first slow, packed step end in the coastal element
    enters): with ``beaching: {criteria: [coastal_element]}`` the same step
    also strands the particle (``BEACHED`` / ``NONE`` after the beaching
    hook); the entry still happens there: ``BEACHED`` / ``LANDFAST``, one
    entry, the first-entry fields set, as without beaching.  An
    ``on_failure`` remap in the entry step (the arrival left the mesh) does
    not enter: ``BEACHED`` / ``NONE``, no entry.

    Mutant: the entry test on the post-hook status only -> red (the stranded
    particle stays ``BEACHED`` / ``NONE``)."""
    plain = _run(_landfast_case(tmp_path / "plain", break_out=False, module={"n_fast": 1},
                                time={"start_time_idx": 0, "n_steps": 20}))
    stranded = _run(_landfast_case(
        tmp_path / "stranded", break_out=False, module={"n_fast": 1},
        time={"start_time_idx": 0, "n_steps": 20},
        numerics={"beaching": {"enabled": True, "criteria": ["coastal_element"]}}))
    ep, es = _events(plain), _events(stranded)
    assert ep.entry is not None and es.entry == ep.entry
    assert _first(es.st, BEACHED) == es.entry
    assert (es.rs[es.entry - 1:] == LANDFAST).all()
    np.testing.assert_allclose(es.x[es.entry - 1], ep.x[ep.entry - 1], rtol=0, atol=1e-6)
    for out in (plain, stranded):
        assert int(out["landfast_entries"].values[0]) == 1
        assert int(out["landfast_first_n"].values[0]) == ep.entry
    # the remap of an arrival outside: slow ice (0.005 m/s east) 300 m from the eastern edge
    mesh = _strip(np.arange(0.0, 100001.0, 10000.0))
    cfg = _case(tmp_path / "exit", mesh, 4, lambda k: 0.005, lambda k: 0.95,
                [((100000.0 - 300.0) / M, 0.0)],
                numerics={"integrator": "euler", "beaching": _ON_FAILURE},
                time={"start_time_idx": 0, "n_steps": 1},
                modules={"sea_ice": {"conc_var": "a_ice", "landfast": True, "n_fast": 1,
                                     "landfast_gate": "none"}})
    out = _run(cfg)
    assert (out["status"].values[0, 0], out["failure_reason"].values[0, 0]) == (BEACHED, NONE)
    assert int(out["landfast_entries"].values[0]) == 0
    assert int(out["landfast_first_n"].values[0]) == -1


# ---------------------------------------------------------------------------
# 14-17. the year class, maximum age, rotation, pulsed release
# ---------------------------------------------------------------------------

def _still_case(tmp, *, epoch, lat0=0.0, lon0=0.0, **sections):
    """A particle in still ice (0.9) on a strip at ``(lon0, lat0)``, with the
    year class."""
    mesh = _strip(np.arange(0.0, 100001.0, 10000.0), lon0=lon0, lat0=lat0)
    scale = M * math.cos(math.radians(lat0))
    return _case(tmp, mesh, 40, lambda k: 0.0, lambda k: 0.9, [(lon0 + 50000.0 / scale, lat0)],
                 epoch=epoch,
                 modules={"sea_ice": {"conc_var": "a_ice", "year_class": True}}, **sections)


def _year_class(tmp, epoch, n_steps, *, start=0, backward=False, **kw):
    sections = {"time": {"start_time_idx": start, "n_steps": n_steps}}
    if backward:
        sections["mode"] = {"time_dir": -1.0}
    out = _run(_still_case(tmp, epoch=epoch, **sections, **kw))
    assert out.attrs["sea_ice_year_class"] == 1
    return int(out["year_class"].values[0])


def test_year_class_runs(tmp_path):
    """Daily records from 2005-09-01 00:00: north, forward, the class 0
    after 13 steps and 1 after 14 (step 14 ends at 15 September 00:00);
    south (latitude -0.5) 0 after 14 steps, 1 after 14 steps from
    2005-03-01; north, backward from 21 September across 15 September: 0.

    Mutant: 15 September in both hemispheres -> red (the southern rows)."""
    sep, mar = "2005-09-01 00:00:00", "2005-03-01 00:00:00"
    assert _year_class(tmp_path / "n13", sep, 13) == 0
    assert _year_class(tmp_path / "n14", sep, 14) == 1
    assert _year_class(tmp_path / "s14", sep, 14, lat0=-0.5) == 0
    assert _year_class(tmp_path / "s14m", mar, 14, lat0=-0.5) == 1
    assert _year_class(tmp_path / "nm", mar, 14) == 0
    assert _year_class(tmp_path / "back", sep, 14, start=20, backward=True) == 0


def test_landfast_reaches_max_age(tmp_path):
    """``time.max_age_days: 20`` reached while ``BEACHED`` / ``LANDFAST`` (no
    break-out, no beaching section): ``EXPIRED`` / ``NONE`` at the start of
    step 21, its last position the anchor, then NaN."""
    out = _run(_landfast_case(tmp_path, break_out=False, time={"start_time_idx": 0,
                                                                "n_steps": 25,
                                                                "max_age_days": 20}))
    ev = _events(out)
    assert ev.entry == ENTRY_STEP
    k = _first(ev.st, EXPIRED)
    assert k == 21
    assert (ev.st[k - 1:] == EXPIRED).all() and (ev.rs[k - 1:] == NONE).all()
    assert (ev.st[ENTRY_STEP - 1:k - 1] == BEACHED).all()
    np.testing.assert_allclose(ev.x[k - 1], ENTRY_X, rtol=0, atol=1e-6)
    assert np.isnan(ev.x[k:]).all()


def test_first_entry_position_geographic_under_rotation(tmp_path):
    """The LANDFAST case (no gate) on a strip at 60 N, 10 E with
    ``mesh.rotation: fesom2``: ``landfast_first_lon/lat`` equal the written
    (geographic) position of the entry step to 1e-9 degrees.  The year
    class reads the geographic latitude: a strip at 5 N, 120 E (south of the
    rotated equator) crosses 15 September (+1) and a strip at 5 S, 60 W
    (north of it) 15 March (+1).

    Mutant: the kernel fed the rotated-frame position -> red."""
    out = _run(_landfast_case(tmp_path / "lf", gate="none", break_out=False, lon0=10.0,
                              lat0=60.0, mesh={"rotation": "fesom2"}))
    ev = _events(out, 10.0, 60.0)
    assert ev.entry is not None
    lon_e, lat_e = out["lon"].values[0, ev.entry - 1], out["lat"].values[0, ev.entry - 1]
    assert abs(lat_e - 60.0) < 0.01
    assert int(out["landfast_first_n"].values[0]) == ev.entry
    assert abs(out["landfast_first_lon"].values[0] - lon_e) <= 1e-9
    assert abs(out["landfast_first_lat"].values[0] - lat_e) <= 1e-9
    rot = {"mesh": {"rotation": "fesom2"}}
    assert _year_class(tmp_path / "n", "2005-09-01 00:00:00", 14, lon0=120.0, lat0=5.0,
                       **rot) == 1
    assert _year_class(tmp_path / "s", "2005-03-01 00:00:00", 14, lon0=-60.0, lat0=-5.0,
                       **rot) == 1


@pytest.mark.filterwarnings("ignore:delayed release")
def test_pulsed_release_streaks_and_summaries(tmp_path):
    """The ice-end case with ``N = 2`` and two pulses 4 days apart: the first
    pulse stops at step 5; the second, released at step 4, starts with a
    zero streak and stops at step 8 (its ice-free step ends 5, then 7 and 8;
    6 is ice).  A run of 3 steps ends before the second pulse: its summaries
    stay -1, NaN, 0 (also the LANDFAST and year-class ones).

    Mutant: particles not yet released counted (the post-step mask and the
    kernel's active test both taking them) -> red (the second pulse stops at
    step 5)."""
    out = _run(_end_case(tmp_path / "full", 2, time={"start_time_idx": 0, "n_steps": 15,
                                                      "n_pulses": 2,
                                                      "pulse_interval": 4 * DAY}))
    st = out["status"].values
    assert _first(st[0], RETIRED) == 5
    assert _first(st[1], RETIRED) == 8
    assert out["ice_end_n"].values.tolist() == [5, 8]
    np.testing.assert_allclose(_x(out)[1, 7], 10000.0 + 4 * 4320.0, rtol=0, atol=1e-6)
    short = _run(_end_case(
        tmp_path / "short", 2, time={"start_time_idx": 0, "n_steps": 3, "n_pulses": 2,
                                     "pulse_interval": 4 * DAY},
        module={"landfast": True, "year_class": True}))
    assert short["status"].values[1].tolist() == [int(ParticleStatus.NOT_RELEASED)] * 3
    assert int(short["ice_end_n"].values[1]) == -1
    assert np.isnan(short["ice_end_conc"].values[1])
    assert int(short["ice_end_kind"].values[1]) == 0
    assert int(short["landfast_entries"].values[1]) == 0
    assert int(short["landfast_first_n"].values[1]) == -1
    assert np.isnan(short["landfast_first_lon"].values[1])
    assert np.isnan(short["landfast_first_lat"].values[1])
    assert int(short["year_class"].values[1]) == 0
