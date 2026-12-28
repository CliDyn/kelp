"""The stress of waves in the lift off the bed (``modules.buoyancy.resuspend.waves``).

The expected stress is :func:`_tau`, plain Python written from the formulas of the articles
(Soulsby 2006: the speed of the water at the bed; Soulsby 1997: the friction; Soulsby 1995: waves
and current together).  The runs go through the configured entry on the flat column of
``tests/test_buoyancy_resuspend.py`` with the waves on a latitude-longitude grid.  Most of them
measure the stress of the kernel with grains whose critical stress is 1 % below and 1 % above the
expected one: the first are lifted in the second step, the others stay.  Only synthetic data in
``tmp_path``.  Each test names a mutant of the source that turns it red; without the feature every
one is red (the key is refused).
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.core.config import load_config
from kelp.engine import registry
from kelp.modules import buoyancy as bu
from tests import _column_mesh as cm
from tests import _surface_drift_synth as sd
from tests import test_buoyancy_resuspend as base

ALIVE, SETTLED = base.ALIVE, base.SETTLED
GRID = {"lon": np.arange(3.0, 7.1, 0.5), "lat": np.arange(3.0, 7.1, 0.5)}
SAND = 2.0e-4


def _tau(depth, hs=1.0, tz=4.0, d=SAND, u=0.0):
    """The stress on the bed (N m-2) of waves along the current ``u`` (m/s) of the lowest layer."""
    height = min(hs, 0.6 * depth)
    rms = height / 4.0 * math.sqrt(9.81 / depth) * math.exp(
        -((3.65 / tz) * math.sqrt(depth / 9.81)) ** 2.1)
    speed = math.sqrt(2.0) * rms
    reach = speed * 1.28 * tz / (2.0 * math.pi)
    rough = 1.39 * (reach / (d / 12.0)) ** -0.52
    reynolds = speed * reach / 1.36e-6
    smooth = max(2.0 * reynolds ** -0.5, 0.0521 * reynolds ** -0.187)      # laminar, turbulent
    waves = 0.5 * 1025.0 * min(max(rough, smooth), 0.3) * speed ** 2
    current = 1025.0 * 0.0025 * u * u
    return current * (1.0 + 1.2 * (waves / (current + waves)) ** 3.2) + waves


def _block(critical_stress=0.12, rate=1.0e3, d=SAND, **waves) -> dict:
    return base._resuspend(critical_stress, rate, waves={
        "stream": "waves", "grain_diameter": d, **waves})


def _files(folder, depth=50.0, u=0.0, hours=3.0):
    """The flat column with two records ``hours`` apart, on the clock of the wave files."""
    return base._channel(folder, [u], levels=(0.0, float(depth)), t0="2005-01-01 00:00:00",
                         record_dt=hours * 3600.0)


def _waves(folder, hs=1.0, tz=4.0, *, role="tm02", hours=3.0, masks=None, start=0.0, grid=GRID):
    """``data.aux_streams`` with one wave file of the height ``hs`` and the period ``tz``."""
    path = sd._latlon_file(folder / "waves.nc", start + 3600.0 * hours * np.arange(2),
                           {"hs": hs, role: tz}, {"hs": "m", role: "s"}, masks=masks, **grid)
    return {"waves": sd.stream(path, {"hs": "hs", role: role})}


def _config(folder, case, seeds, resuspend, streams, *, steps=2, w_sink=base.TINY, **kw):
    folder.mkdir(parents=True, exist_ok=True)
    cfg = base._config(folder, case, seeds, base._section(w_sink, resuspend, seed=5), steps=steps,
                       time_={"on_exhausted": "stop"}, **kw)
    doc = yaml.safe_load(cfg.read_text())
    if streams is not None:
        doc["data"]["aux_streams"] = streams
    cfg.write_text(yaml.safe_dump(doc))
    return cfg


def _n_without(path) -> np.ndarray:
    with xr.open_dataset(path, decode_times=False) as ds:
        return np.asarray(ds["buoyancy_n_no_waves"])


def _assert_stress(folder, want, *, depth, hs=1.0, tz=4.0, d=SAND, u=0.0):
    """The stress of a run on a bed at ``depth`` is ``want``, to 1 %."""
    seeds = cm.seed_rows([depth] * 4, columns=[[0.99 * want, 1.01 * want] * 2])
    folder.mkdir()
    cfg = _config(folder / "run", _files(folder, depth, u), seeds,
                  _block({"source": "seed_column", "column": 7}, 1.0e4, d),
                  _waves(folder, hs, tz))
    base._run(cfg)
    base._assert_bracketed(folder / "run" / "out.nc")


# ---------------------------------------------------------------------------
# the stress
# ---------------------------------------------------------------------------

def test_stress_of_waves_at_three_depths(tmp_path):
    """Waves of 1 m and 4 s over sand of 0.2 mm: about 0.50, 0.20 and 0.06 N/m2 at 5, 10, 20 m.
    Mutant: ``sqrt(2)`` left out -> red."""
    for depth, about in ((5.0, 0.50), (10.0, 0.20), (20.0, 0.06)):
        want = _tau(depth)
        assert abs(want - about) < 0.006, (depth, want)
        _assert_stress(tmp_path / f"h{depth:g}", want, depth=depth)


def test_stress_of_waves_and_current(tmp_path):
    """The waves raise the mean stress of the current: 0.34 N/m2 at 10 m with 0.25 m/s, not the
    sum 0.32.  Mutant: ``tau_c + tau_w`` -> red."""
    want = _tau(10.0, u=0.25)
    assert want > 1.05 * (_tau(10.0) + base._tau(0.25))
    _assert_stress(tmp_path / "a", want, depth=10.0, u=0.25)


def test_smooth_bed(tmp_path):
    """Over silt of 16 um under waves of 2 m and 6 s the friction is that of a smooth bed under
    turbulent flow.  Mutants: the rough friction alone, the laminar one alone -> red."""
    want = _tau(5.0, hs=2.0, tz=6.0, d=1.6e-5)
    assert want == _tau(5.0, hs=2.0, tz=6.0, d=1.0e-6)
    _assert_stress(tmp_path / "a", want, depth=5.0, hs=2.0, tz=6.0, d=1.6e-5)


def test_laminar_flow_at_the_bed(tmp_path):
    """Waves of 0.5 m over silt in 10 m of water: the flow at the bed is laminar, and its friction
    is 3 times that of a smooth bed under turbulent flow.
    Mutant: the turbulent friction alone -> red."""
    want = _tau(10.0, hs=0.5, d=1.6e-5)
    speed = 0.5 / 4.0 * math.sqrt(2.0 * 9.81 / 10.0) * math.exp(
        -(3.65 / 4.0 * math.sqrt(10.0 / 9.81)) ** 2.1)
    reynolds = speed ** 2 * 1.28 * 4.0 / (2.0 * math.pi) / 1.36e-6
    assert reynolds < 1.5e5
    assert want == pytest.approx(1025.0 * reynolds ** -0.5 * speed ** 2, rel=1e-12)
    _assert_stress(tmp_path / "a", want, depth=10.0, hs=0.5, d=1.6e-5)


def test_largest_friction(tmp_path):
    """Over gravel of 2 cm under waves of 0.5 m the friction factor stays at 0.3.
    Mutant: no upper limit -> red."""
    want = _tau(20.0, hs=0.5, d=0.02)
    assert want == _tau(20.0, hs=0.5, d=0.04)
    _assert_stress(tmp_path / "a", want, depth=20.0, hs=0.5, d=0.02)


def test_breaking_waves(tmp_path):
    """In 2 m of water no wave is higher than 1.2 m, whatever the file says.
    Mutant: ``hs`` without the limit -> red."""
    want = _tau(2.0, hs=5.0)
    assert want == _tau(2.0, hs=1.2)
    _assert_stress(tmp_path / "a", want, depth=2.0, hs=5.0)


def test_depth_and_waves_on_a_c_grid(tmp_path):
    """On a C-grid the depth is that of the bed in the cell of the grain: 24 m, where a cell of
    full thickness would end at 30 m.  A mesh that counts the depth in this cell on the whole
    layer (``porous``) gives no depth of the water: the run and ``kelp info`` stop before any output.
    Mutants: 1.25 times the depth -> red; the check of the cells dropped -> red (the waves of a
    depth of 30 m)."""
    from tests import test_nemo_cgrid3d as nemo
    shape = (nemo.NY, nemo.NX)
    u = np.zeros((nemo.K, *shape))
    data, mask = nemo._write_case(tmp_path, np.full(shape, 3), np.full(shape, 4.0), u, u.copy())
    want = _tau(24.0, hs=2.0, tz=7.0)
    start = float((np.datetime64("2020-01-01") - np.datetime64("2005-01-01")) / np.timedelta64(1, "s"))
    x, y = 4.5 * nemo.D, 2.5 * nemo.D
    streams = _waves(tmp_path, 2.0, 7.0, start=start, grid={"lon": np.array([x - 1.0, x + 1.0]),
                                                            "lat": np.array([y - 1.0, y + 1.0])})
    rows = [(x, y, 24.0, 0.0, 1.0, 0.0, tau) for tau in (0.99 * want, 1.01 * want)]
    (tmp_path / "seeds.dat").write_text("".join(" ".join(map(repr, map(float, r))) + "\n"
                                                for r in rows))
    path = tmp_path / "config.yaml"
    doc = {
        "mode": {"Fdrift2D": False, "Fdrift3D": True},
        "numerics": {"dt": 60, "integrator": "euler", "temporal_interp": True, "output_freq": 1},
        "mesh": {"type": "nemo", "meshpath": mask, "nemo_grid": "cgrid"},
        "data": {"ncinput": data, "inicloud": str(tmp_path / "seeds.dat"), "aux_streams": streams,
                 "time_averaging": "instant", "output_path": str(tmp_path / "out.nc")},
        "time": {"start_time_idx": 0, "n_steps": 2},
        "modules": {"buoyancy": base._section(1.0e-6, _block(
            {"source": "seed_column", "column": 7}, 1.0e4))}}
    path.write_text(yaml.safe_dump(doc))
    base._run(path)
    base._assert_bracketed(tmp_path / "out.nc")
    (tmp_path / "porous").mkdir()
    path = tmp_path / "porous" / "config.yaml"
    doc["mesh"]["nemo_partial_cells"] = "porous"
    doc["data"]["output_path"] = str(path.parent / "out.nc")
    path.write_text(yaml.safe_dump(doc))
    base._tells(path.parent, "resuspend.waves: needs the depth of the water, but this mesh counts the "
                "depth in a partial bottom cell on the full thickness of its layer", path)


# ---------------------------------------------------------------------------
# who is lifted
# ---------------------------------------------------------------------------

def test_waves_alone_lift_in_shallow_water(tmp_path):
    """Without a current waves of 1 m and 4 s lift sand from a bed at 5 m, none at 30 m.
    Mutant: the exponential decay with the depth left out -> red."""
    lifts = {}
    for depth in (5.0, 30.0):
        folder = tmp_path / f"h{depth:g}"
        folder.mkdir()
        base._run(_config(folder / "run", _files(folder, depth), cm.seed_rows([depth] * 5),
                          _block(0.176), _waves(folder), steps=4))
        lifts[depth] = base._lifts(folder / "run" / "out.nc")
    assert (lifts[5.0] == 1).all() and (lifts[30.0] == 0).all()


def test_a_calm_sea_is_a_run_without_waves(tmp_path):
    """``hs`` 0: every record equals that of the run without the block bit for bit, and no step
    counts as one without waves.  Mutant: another stream of the draws -> red."""
    case, seeds = _files(tmp_path, 20.0, 0.3), cm.seed_rows([19.5] * 30)
    streams, got = _waves(tmp_path, hs=0.0), {}
    for name, block, more in (("off", base._resuspend(), None), ("calm", _block(rate=1.0e-3), streams)):
        base._run(_config(tmp_path / name, case, seeds, block, more, steps=18, w_sink=2.0e-3))
        got[name] = base._records(tmp_path / name / "out.nc")
    assert base._back(got["off"]["status"]).any()
    for k, want in got["off"].items():
        np.testing.assert_array_equal(got["calm"][k], want, err_msg=k)
    assert (_n_without(tmp_path / "calm" / "out.nc") == 0).all()


def test_the_peak_period(tmp_path):
    """``period_kind: tp`` with 1.28 times the zero-crossing period gives the same run.
    Mutant: the peak period not divided -> red."""
    want = _tau(10.0)
    case = _files(tmp_path, 10.0)
    seeds = cm.seed_rows([10.0] * 4, columns=[[0.99 * want, 1.01 * want] * 2])
    for role, period in (("tm02", 4.0), ("tp", 1.28 * 4.0)):
        (tmp_path / role).mkdir()
        base._run(_config(tmp_path / role / "run", case, seeds,
                          _block({"source": "seed_column", "column": 7}, 1.0e4, period_kind=role),
                          _waves(tmp_path / role, tz=period, role=role)))
        base._assert_bracketed(tmp_path / role / "run" / "out.nc")


def test_missing_waves_leave_the_current(tmp_path):
    """Four places: waves, no height, no period, a period of 0.  In the last three the grains go
    as in the run without waves, and each step that begins at rest is counted.
    Mutants: a missing height taken as 0 without the count -> red; the count in the steps in the
    water too -> red."""
    u = 0.3
    case = _files(tmp_path, 10.0, u)
    seeds = [(lon, 4.95, 9.5) for lon in (4.25, 4.75, 5.25, 5.75) for _ in range(8)]
    streams = _waves(
        tmp_path, 1.0, lambda t, lon, lat: np.where(lon > 5.6, 0.0, 4.0),
        grid={"lon": np.array([4.2, 4.3, 4.7, 4.8, 5.2, 5.3, 5.7, 5.8]), "lat": GRID["lat"]},
        masks={"hs": (4.65, 4.85, 0.0, 9.0), "tm02": (5.15, 5.35, 0.0, 9.0)})
    got = {}
    for name, block, more in (("off", base._resuspend(), None),
                              ("on", _block(rate=1.0e-3), streams)):
        base._run(_config(tmp_path / name, case, seeds, block, more, steps=16, w_sink=1.0e-3))
        got[name] = base._records(tmp_path / name / "out.nc")
    st = got["on"]["status"]
    for k, want in got["off"].items():
        np.testing.assert_array_equal(got["on"][k][8:], want[8:], err_msg=k)
    assert (st[:8] != got["off"]["status"][:8]).any() and base._back(st[8:]).any()
    count = _n_without(tmp_path / "on" / "out.nc")
    at_rest = (st[:, :-1] == SETTLED).sum(axis=1)
    assert count.dtype == np.int32 and (count[:8] == 0).all() and at_rest[:8].any()
    np.testing.assert_array_equal(count[8:], at_rest[8:])


def test_a_diameter_per_grain(tmp_path):
    """``grain_diameter`` from a seed column: in one place and with one critical stress the coarse
    grains feel the rougher bed and leave, the fine ones stay.
    Mutant: one diameter for all in the kernel -> red."""
    fine, coarse = _tau(5.0, d=1.0e-4), _tau(5.0, d=5.0e-4)
    assert coarse > 1.3 * fine
    base._run(_config(tmp_path / "run", _files(tmp_path, 5.0),
                      cm.seed_rows([5.0] * 6, columns=[[5.0e-4, 1.0e-4] * 3]),
                      _block(0.5 * (fine + coarse), d={"source": "seed_column", "column": 7}),
                      _waves(tmp_path)))
    base._assert_bracketed(tmp_path / "run" / "out.nc")


@pytest.mark.chain
def test_a_cut_run_with_a_settling_law_equals_the_whole(tmp_path):
    """Sand of 63 um with Stokes' law under waves with a gap: the run cut in the middle equals the
    whole, both counts included.  Mutant: no lift-off kernels for a settling law -> red."""
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    from tests import _column_runs as cr
    from tests import _resume_helpers as rh
    d = {"source": "constant", "value": 63.0e-6}
    case, streams = _files(tmp_path, 5.0), _waves(
        tmp_path, 0.6, masks={"hs": lambda t, lon, lat: (t > 0.0) & (lon > 0.0)})
    cfg = {}
    for name in ("whole", "legs"):
        cfg[name] = _config(tmp_path / name, case, cm.seed_rows([4.9] * 20),
                            _block(0.12, 1.0e-3, 63.0e-6), streams, steps=18, output="out.zarr")
        doc = yaml.safe_load(cfg[name].read_text())
        section = doc["modules"]["buoyancy"]
        del section["w_sink"]
        section.update(law="stokes", fixed_water={"temp": 10.0, "salt": 30.0}, particle={
            "a": d, "b": d, "c": d, "rho_p": {"source": "constant", "value": 2650.0}})
        cfg[name].write_text(yaml.safe_dump(doc))
    whole = cr.run(cfg["whole"])
    st = cr.traj_arrays(whole["traj"])["status"]
    assert (st == SETTLED).any() and (_open(whole["traj"], "buoyancy_n_no_waves") > 0).any()
    assert [main(["run", str(cfg["legs"]), "--resume", "--stop-every", "9"]) for _ in range(2)] == [
        EXIT_BUDGET, 0]
    traj, _stats, _restart = rh._discover_outputs(tmp_path / "legs")
    rh.assert_stores_bitwise(traj, whole["traj"], skip_attrs=("kelp_run_record",), label="cut")


def _open(path, name) -> np.ndarray:
    with xr.open_dataset(path, engine="zarr", consolidated=False, decode_times=False) as ds:
        return np.asarray(ds[name])


# ---------------------------------------------------------------------------
# the declaration, the texts, the refusals
# ---------------------------------------------------------------------------

def _load(folder, resuspend, streams=None):
    """The configuration alone: ``streams`` ``{name: roles}``, no file is opened."""
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump({
        "mode": {"Fdrift2D": False, "Fdrift3D": True}, "mesh": {"type": "fesom2"},
        "numerics": {"integrator": "euler"}, "time": {},
        "data": {"aux_streams": {n: sd.stream("none.nc", {r: r for r in roles})
                                 for n, roles in (streams or {}).items()}},
        "modules": {"buoyancy": base._section(resuspend=resuspend)}}))
    return load_config(str(path))


def test_declaration(tmp_path):
    """What ``waves`` adds: one more count, two fields, its own kernel, its block in the record of
    the run; ``waves: null`` is a run without it, which declares what it did before.
    Mutant: ``buoyancy_n_no_waves`` in every run with ``resuspend`` -> red."""
    streams = {"waves": ("hs", "tm02")}
    on = registry.resolve_config(_load(tmp_path, _block(), streams)).modules[0]
    off = registry.resolve_config(_load(tmp_path, base._resuspend())).modules[0]
    null = registry.resolve_config(_load(tmp_path, base._resuspend(waves=None))).modules[0]
    assert null.config == off.config and null.kernels == off.kernels
    assert off.kernels[2].function is bu.resuspend and "waves" not in off.config["resuspend"]
    assert on.kernels[2].function is bu.resuspend_waves and on.kernels[:2] == off.kernels[:2]
    extra = [p for p in on.properties if p not in off.properties]
    assert [(p.name, p.dtype, p.scope, p.to_write, p.restart) for p in extra] == [
        ("buoyancy_n_no_waves", "int32", "trajectory", True, True)]
    assert [p for p in on.properties if p not in extra] == list(off.properties)
    assert on.config["resuspend"]["waves"] == {"stream": "waves", "period_kind": "tm02",
                                               "grain_diameter": 2.0e-4}
    assert dict(on.rng_streams) == dict(off.rng_streams) == {"resuspend": 2}


def test_refused_values(tmp_path):
    """Every refusal names its key and what is valid.  Mutants: the unknown-key check dropped,
    ``>= 0`` for the diameter, ``tm01`` among the periods -> red."""
    def block(**changes):
        waves = {"stream": "waves", "grain_diameter": SAND, **changes}
        return base._resuspend(waves={k: v for k, v in waves.items() if v is not ...})
    for resuspend, message in (
            (block(stream=...), "stream is required; valid: the name of a data.aux_streams entry"),
            (block(stream=3), "stream: 3; valid: the name of a data.aux_streams entry"),
            (block(grain_diameter=...), "grain_diameter is required; valid: a finite number > 0 (m)"),
            (block(grain_diameter=0), "grain_diameter: 0.0; valid: a finite number > 0 (m)"),
            (block(grain_diameter={"source": "constant", "value": 1}),
             "grain_diameter.source: 'constant'; valid: seed_column"),
            (block(period_kind="tm01"), "period_kind: 'tm01'; valid: tm02, tp"),
            (block(angle=0), "unknown key angle; valid: stream, period_kind, grain_diameter")):
        with pytest.raises(ValueError) as exc:
            _load(tmp_path, resuspend)
        text = str(exc.value)
        assert text.startswith("modules.buoyancy: resuspend.waves") and message in text, text


def test_refused_without_the_stream(tmp_path):
    """Mutant: no field declared -> red."""
    with pytest.raises(ValueError, match="no data.aux_streams.waves.*valid: "):
        _load(tmp_path, _block())


def test_refused_without_the_period(tmp_path):
    """The peak period does not stand in for ``tm02``.  Mutant: the role ``tp`` always -> red."""
    with pytest.raises(ValueError, match="no variable for the role 'tm02'.*valid: "):
        _load(tmp_path, _block(), {"waves": ("hs", "tp")})


def test_refused_diameter_column(tmp_path):
    """A diameter per grain that is not positive stops the run before any output.
    Mutant: the column not checked -> red."""
    seeds = cm.seed_rows([5.0] * 4, columns=[[SAND, 0.0, SAND, -1.0]])
    cfg = _config(tmp_path / "run", _files(tmp_path, 5.0), seeds,
                  _block(d={"source": "seed_column", "column": 7}), _waves(tmp_path))
    with pytest.raises(ValueError, match=r"resuspend\.waves\.grain_diameter: the seed column 7 .* 2 "
                                         r"of 4 particles \(the first: particle id 1, 0\.0\); valid: "):
        base._run(cfg)
    assert not (tmp_path / "run" / "out.nc").exists()


@pytest.mark.parametrize("hours, warned", [(4.0, True), (3.0, False)])
def test_long_wave_record_interval_warns(hours, warned, tmp_path):
    """Wave records more than 3 h apart: a warning, in ``kelp info`` too.
    Mutant: no ``warn_interval_s`` on the fields of the waves -> red."""
    from tests._interval_warning import interval_warnings
    cfg = _config(tmp_path / "run", _files(tmp_path, 5.0), cm.seed_rows([5.0] * 2), _block(),
                  _waves(tmp_path, hours=hours))
    texts = interval_warnings(cfg)
    assert bool(texts) == warned and all("waves" in t and "10800 s" in t for t in texts), texts


@pytest.mark.parametrize("columns", [False, True])
def test_the_depth_in_the_log(columns, tmp_path, capfd):
    """``kelp info`` and the start of a run name the stream, the period and the depth below which a
    wave of 1 m and 5 s lifts nothing (the range over the grains); the store names the settings.
    Mutants: the height of 1 m doubled -> red; the peak period not divided -> red."""
    from kelp.cli.main import main

    kind, t_z = ("tp", 5.0 / 1.28) if columns else ("tm02", 5.0)

    def reach(stress, d):
        depth = np.arange(2.0, 60.0, 0.01)
        return depth[np.array([_tau(h, 1.0, t_z, d) for h in depth]) >= stress].max()
    grains = [(0.10, 1.0e-4), (0.30, 3.0e-4)]
    if columns:
        block = _block({"source": "seed_column", "column": 7}, period_kind=kind,
                       d={"source": "seed_column", "column": 8})
        far = sorted(reach(*g) for g in grains)
        want = f"{far[0]:.0f} to {far[1]:.0f} m"
    else:
        block, want = _block(0.176), f"{reach(0.176, SAND):.0f} m"
    cfg = _config(tmp_path / "run", _files(tmp_path, 5.0),
                  cm.seed_rows([5.0] * 2, columns=list(zip(*grains))), block,
                  _waves(tmp_path, role=kind))
    for command in ("info", "run"):
        capfd.readouterr()
        assert main([command, str(cfg)]) == 0
        lines = [x for x in capfd.readouterr().out.splitlines() if "resuspend.waves: " in x]
        assert len(lines) == 1 and f"period {kind};" in lines[0] and f"below {want}" in lines[0], (want, lines)
    with xr.open_dataset(tmp_path / "run" / "out.nc", decode_times=False) as ds:
        got = {k: v for k, v in ds.attrs.items() if k.startswith("buoyancy_resuspend_waves_")}
    d = {"grain_diameter_column": 8} if columns else {"grain_diameter_m": SAND}
    assert got == {f"buoyancy_resuspend_waves_{k}": v for k, v in {
        "stream": "waves", "period_kind": kind, **d}.items()}


def test_the_depth_in_the_log_is_that_of_every_grain():
    """The grain that waves lift from the deepest bed, and the one that needs the shallowest, may have
    neither the smallest nor the largest critical stress or diameter.  Mutant: only the grains at the
    ends of the two ranges -> red."""
    grain = np.array([2.0e-5, 2.0e-3, 1.9e-3, 2.5e-5])
    reach = np.array([10.0, 11.0, 15.0, 6.0])
    stress = np.array([_tau(h, 1.0, 5.0, d) for h, d in zip(reach, grain)])
    # the third and the fourth grain lie inside both ranges
    assert all(set(np.argsort(v)[[0, -1]]) == {0, 1} for v in (stress, grain)), (stress, grain)
    columns = {7: stress, 8: grain}
    module = bu.Buoyancy.parse_config(base._section(1.0e-3, _block(
        {"source": "seed_column", "column": 7}, d={"source": "seed_column", "column": 8})))
    context = SimpleNamespace(n_particles=4, particle_offset=0, seed_column=columns.__getitem__)
    assert module._wave_note(context, stress).endswith("lifts no grain below 6 to 15 m")


def test_the_steps_without_waves_in_the_log():
    """The run log gives their sum after the lifts, also beside the counters of a settling law.
    Mutant: the line of the settling law in place of both -> red."""
    text = "5 particle-steps at rest on the bed without a valid wave so far (the current alone)"
    module = bu.Buoyancy.parse_config(base._section(1.0e-3, _block()))
    lifts = {"buoyancy_n_lifts": np.array([0, 4], np.int32)}
    said = "buoyancy: 4 lifts off the bed so far, 1 of 2 particles never lifted"
    assert module.leg_summary({"buoyancy_n_no_waves": np.array([2, 3], np.int32), **lifts}) == (
        f"{said}; {text}")
    assert bu.Buoyancy.parse_config(base._section(1.0e-3, base._resuspend())).leg_summary(lifts) == said
    assert bu.Buoyancy.parse_config(base._section(1.0e-3)).leg_summary({}) is None
    section = base._section(resuspend=_block())
    del section["w_sink"]
    section.update(law="stokes", temp_var="temp", salt_var="salt",
                   particle={key: {"source": "constant", "value": value} for key, value in
                             (("a", 6.3e-5), ("b", 6.3e-5), ("c", 6.3e-5), ("rho_p", 2650.0))})
    counts = {"buoyancy_invalid_ts_steps": [1], "buoyancy_layer_cross_steps": [7]}
    line = bu.Buoyancy.parse_config(section).leg_summary({"buoyancy_n_no_waves": [5], **lifts, **counts})
    assert line.startswith(f"{said}; {text}; 1 particle-steps with an invalid temperature")
