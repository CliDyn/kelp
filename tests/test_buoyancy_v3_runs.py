"""Configured runs with a settling law (``modules.buoyancy.law``) on synthetic one-column cases.

Every run goes through ``run_tracking`` or ``kelp run`` on the flat FESOM2 z-level column without
flow of ``tests/_column_mesh.py``, with temperature and salinity given as profiles on the layer
mids.  A particle then moves only by its own ``w_sink``, computed at the start of every step from
the water at its depth.

* A sphere of 1028 kg/m3 finds the depth where the water has its density, with every law; near it
  the distance decays at the rate of linear theory; forward and back leaves the known remainder.
* Water without a usable temperature or salinity stops the particle and is counted;
  ``fixed_water`` reads no field.
* A fibre without ``powers``, a particle released later, temperature in kelvin and in degrees
  Celsius, a backward run and its layer counter.
* The global attributes, the text of ``kelp info`` and of the run log.
* The convention of temperature and salinity in the records of resumed runs and merged shards;
  two shards and a run cut by ``--stop-every`` equal the uncut run, the parameters from the restart.
* A statistics run with sigma2 gives the same store before and after such a run.

The neutral depth, the decay rate, the remainder of the round trip and the depth where the water
ends come from independent NumPy column models; single velocities from
``tests/_seawater_reference.py``.  Each test names in its docstring the mutant of the source that
turns it red.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

from kelp.core.config import load_config
from kelp.core.particles import ParticleStatus
from tests._info_refusal import refusal
from tests import _column_mesh as cm
from tests import _column_runs as cr
from tests import _resume_helpers as rh
from tests import _seawater_reference as ref

REPO = Path(__file__).resolve().parents[1]
ALIVE = int(ParticleStatus.ALIVE)
FIELDS = {"temp_var": "temp", "salt_var": "salt"}
FIXED = {"fixed_water": {"temp": 10.0, "salt": 35.0}}
CLAMP = {"surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}
LEVELS = np.arange(0.0, 2001.0, 10.0)
MIDS = 0.5 * (LEVELS[:-1] + LEVELS[1:])
HOUR, DAY = 3600.0, 86400.0
SUMMARY = ("buoyancy: {} particle-steps with an invalid temperature or salinity sample so far "
           "(w_sink 0), {} particle-steps with |w_sink|*dt above 0.5 of the layer so far")
COUNTERS = ("buoyancy_invalid_ts_steps", "buoyancy_layer_cross_steps")


def _theta(z):
    return 2.0 + 16.0 * np.exp(-z / 150.0)


def _salt(z):
    return 34.6 + 0.4 * (1.0 - np.exp(-z / 400.0))


def _theta_to_300_m(z):
    """No temperature on the layer mids from 305 m down: no value from 295 m down."""
    return np.where(z >= 305.0, np.nan, _theta(z))


#: the scalars of each data file: name -> (profile over the layer mids, units)
WATERS = {
    "celsius": {"temp": (_theta, "degC"), "salt": (_salt, "psu")},
    "kelvin": {"temp": (lambda z: _theta(z) + 273.15, "K"), "salt": (_salt, "psu")},
    "to_300_m": {"temp": (_theta_to_300_m, "degC"), "salt": (_salt, "psu")},
    "to_300_m_kelvin": {"temp": (lambda z: _theta_to_300_m(z) + 273.15, "K"),
                        "salt": (_salt, "psu")},
    "negative_salt": {"temp": (_theta, "degC"), "salt": (lambda z: np.full(z.shape, -1.0), "psu")},
    "no_scalars": {},
}


@pytest.fixture(scope="module")
def generated_root(tmp_path_factory):
    return tmp_path_factory.mktemp("generated")


@pytest.fixture(autouse=True)
def generated(generated_root, monkeypatch):
    """The drivers of every run of this file go into one folder of the test session."""
    monkeypatch.setenv("KELP_GENERATED_DIR", str(generated_root))


@pytest.fixture(scope="module")
def column(tmp_path_factory):
    """``column(name)``: the mesh and data paths of the 2000 m column with the water ``name``,
    two records 130 days apart, constant in time (written once)."""
    done = {}

    def files(name):
        if name not in done:
            done[name] = cm.column_files(tmp_path_factory.mktemp(name), LEVELS, n_time=2,
                                         record_dt=130 * DAY, scalars=WATERS[name])
        return done[name]
    return files


def _buoyancy(law, particle, water=FIELDS, **settings) -> dict:
    """The ``modules`` section; a number is a constant, ``("column", k)`` a seed column."""
    sources = {p: ({"source": "seed_column", "column": v[1]} if isinstance(v, tuple)
                   else {"source": "constant", "value": v}) for p, v in particle.items()}
    return {"buoyancy": {"law": law, **water, "particle": sources, **CLAMP, **settings}}


def _sphere(d, rho_p, **more) -> dict:
    return {"a": d, "b": d, "c": d, "rho_p": rho_p, **more}


def _config(workdir, files, seeds, modules, *, n_steps, dt=HOUR, convention=None, backward=False,
            **kw) -> Path:
    if backward:
        kw.update(mode={"time_dir": -1.0}, time_={"start_time_idx": 1})
    cfg = cm.column_config(workdir, *files, seeds, dt=dt, n_steps=n_steps, modules=modules, **kw)
    if convention is not None:
        _edit(cfg, lambda doc: doc["data"].update(ts_convention=convention))
    return cfg


def _edit(cfg: Path, change) -> None:
    doc = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    change(doc)
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")


def _quietly(call) -> str:
    """The text ``call`` prints, its warnings silenced."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        call()
    return out.getvalue()


def _run(cfg: Path) -> dict:
    """Run ``cfg`` through ``run_tracking``: the arrays of its store (record ``g`` is the state
    after step ``g``), its attributes and the run log."""
    import xarray as xr
    from kelp.tracking import run_tracking
    log = _quietly(lambda: run_tracking(load_config(str(cfg))))
    with xr.open_dataset(str(cfg.parent / "out.nc"), decode_times=False) as ds:
        return {**{k: np.asarray(v.values) for k, v in ds.variables.items()},
                "attrs": dict(ds.attrs), "log": log}


def _cli(cfg: Path, *args) -> tuple:
    """``(exit code, printed text)`` of ``kelp run <cfg> <args>``."""
    from kelp.cli.main import main
    codes = []
    text = _quietly(lambda: codes.append(main(["run", str(cfg), *args])))
    return codes[0], text


def _path(t: dict) -> np.ndarray:
    """The depths ``(particle, 1 + step)`` with the release depth first."""
    return np.column_stack([t["release_z"], t["z"]])


def _speed(law, p, temp, salt, z, convention="eos80"):
    """``w_sink`` of the NumPy reference for water of ``temp`` (degC) and ``salt`` at ``z``."""
    z = np.asarray(z, dtype=np.float64)
    q = {k: np.full(z.shape, float(v)) for k, v in p.items()}
    q["Lp"] = q.get("l_p")
    _, _, rho_w, _, nu = ref.seawater_state(np.broadcast_to(temp, z.shape),
                                            np.broadcast_to(salt, z.shape), z, convention)
    return ref.w_sink(law, q, ref.excess_density(q["rho_p"], rho_w), nu)


def _speed_in_column(law, p, z):
    """:func:`_speed` in the water of the column: linear between the layer mids."""
    return _speed(law, p, np.interp(z, MIDS, _theta(MIDS)), np.interp(z, MIDS, _salt(MIDS)), z)


# ---------------------------------------------------------------------------
# 1. a near-neutral particle
# ---------------------------------------------------------------------------

#: where the water of the column (linear between the layer mids) has 1028 kg/m3, m
Z_NEUTRAL = 173.18350285185602
#: the rate at which a 1 mm sphere returns there with Stokes' velocity, s-1
RATE = 3.5777034955206844e-6
RELEASE_DEPTHS = (5.0, 60.0, 400.0, 1200.0, 1990.0)
LAW_EXTRAS = {
    "stokes": {},
    "maggi2013": {"l_p": 1e-3, "delta_f": 3.0, "gamma_f": 0.0},
    "waldschlager2019_symmetric": {"is_fibre": 0, "powers": 6},
    "cheng1997": {}, "cheng2009": {}, "zhiyao2008": {}, "francalanci2021": {},
    "dietrich1982": {"powers": 6},
    "waldschlager2019_original": {"is_fibre": 0, "powers": 6},
}
DEFAULT_LAWS = ("stokes", "maggi2013", "waldschlager2019_symmetric")


@pytest.mark.parametrize("law", [law if law in DEFAULT_LAWS
                                 else pytest.param(law, marks=pytest.mark.slow)
                                 for law in LAW_EXTRAS])
def test_layer_mid_neutral_depth(law, column, tmp_path):
    """A 1 mm sphere of 1028 kg/m3 released at five depths of the column, 960 steps of 3 h: the
    first step goes towards the neutral depth, the first velocities are those of the reference at
    the depth each step starts from, every record is the last one moved by its own ``w_sink``, and
    every particle ends within 1 cm of the neutral depth.  Near it the distance decays at the rate
    of linear theory (Stokes).

    Mutants: the pressure left out of the density -> red; ``w_sink`` computed in the first step only
    -> red; the sign of the excess density reversed -> red."""
    dt = 10800.0
    p = _sphere(1e-3, 1028.0, **LAW_EXTRAS[law])
    t = _run(_config(tmp_path / "run", column("celsius"), cm.seed_rows(RELEASE_DEPTHS),
                     _buoyancy(law, p), dt=dt, n_steps=960))
    z, w = _path(t), t["w_sink"]
    assert z.shape == (5, 961) and z.dtype == w.dtype == np.float64
    assert (t["status"] == ALIVE).all()
    np.testing.assert_array_equal(np.sign(w[:, 0]), np.sign(Z_NEUTRAL - z[:, 0]))
    np.testing.assert_allclose(w[:, :10], _speed_in_column(law, p, z[:, :10]), rtol=1e-10, atol=0)
    np.testing.assert_allclose(z[:, 1:], z[:, :-1] + w * dt, rtol=1e-12, atol=0)
    np.testing.assert_allclose(z[:, -1], Z_NEUTRAL, rtol=0, atol=0.01)
    if law == "stokes":
        r = z - Z_NEUTRAL
        near = (np.abs(r[:, :-1]) < 0.1) & (np.abs(r[:, :-1]) > 1e-6)
        assert near.sum() > 1000
        rate = (1.0 - np.median(r[:, 1:][near] / r[:, :-1][near])) / dt
        assert rate == pytest.approx(RATE, rel=0.01)


def test_layer_mid_round_trip(column, tmp_path):
    """A 3 mm sphere released 0.5 m above its neutral depth, 50 hourly steps forward, then 50
    backward from the end of the forward run: about half of the distance is left, since each step
    uses the water of its own start.  Backward with ``bed_outcome: to_settled`` is refused before
    anything is written.

    Mutants: the term without ``time_dir`` -> red; the pressure left out of the density -> red."""
    files, modules = column("celsius"), _buoyancy("stokes", _sphere(3e-3, 1028.0))
    forward = _run(_config(tmp_path / "forward", files, cm.seed_rows([172.68350285185602]),
                           modules, n_steps=50))
    z_end = float(forward["z"][0, -1])
    assert z_end - Z_NEUTRAL == pytest.approx(-0.0010549190665756214, abs=1e-9)
    back = _run(_config(tmp_path / "back", files, cm.seed_rows([z_end]), modules, n_steps=50,
                        backward=True))
    assert back["release_z"][0] == z_end
    assert (back["z"][0, -1] - Z_NEUTRAL) / -0.5 == pytest.approx(0.5081727660441402, rel=1e-8)

    absorbing = copy.deepcopy(modules)
    absorbing["buoyancy"]["bed_outcome"] = "to_settled"
    cfg = _config(tmp_path / "refused", files, cm.seed_rows([z_end]), absorbing, n_steps=50,
                  backward=True)
    with pytest.raises(ValueError, match="the bottom outcome to_settled cannot run backward"):
        _run(cfg)
    assert sorted(f.name for f in cfg.parent.iterdir()) == ["config.yaml", "seeds.dat"]


# ---------------------------------------------------------------------------
# 2. the water: unusable samples, one water for all, units
# ---------------------------------------------------------------------------

def test_invalid_samples_stop_the_particle(column, tmp_path):
    """No temperature from 295 m down: a sphere that sinks into that water stays where its last
    step brought it, bit for bit, and the 27 steps there are counted and named in the run log.  A
    salinity below 0 everywhere holds it at its release depth, 30 steps counted.

    Mutant: the velocity kept for an unusable sample -> red."""
    modules = _buoyancy("stokes", _sphere(2e-4, 1100.0))
    t = _run(_config(tmp_path / "nan", column("to_300_m"), cm.seed_rows([285.0]), modules,
                     n_steps=30))
    z = _path(t)[0]
    np.testing.assert_allclose(z[:3], [285.0, 288.381, 291.756], rtol=0, atol=1e-3)
    assert z[3] == pytest.approx(295.1238678373255, rel=1e-12) and 295.0 < z[3] <= 300.0
    assert (z[3:] == z[3]).all()
    assert (t["w_sink"][0, :3] > 0.0).all() and (t["w_sink"][0, 3:] == 0.0).all()
    assert (t["status"] == ALIVE).all()
    assert [int(t[name][0]) for name in COUNTERS] == [27, 0]
    assert t["log"].splitlines().count(SUMMARY.format(27, 0)) == 1

    t = _run(_config(tmp_path / "salt", column("negative_salt"), cm.seed_rows([285.0]), modules,
                     n_steps=30))
    assert (t["z"] == 285.0).all() and (t["w_sink"] == 0.0).all()
    assert [int(t[name][0]) for name in COUNTERS] == [30, 0]


def test_fixed_water_run(column, tmp_path):
    """``fixed_water`` on a file without temperature and salinity: every ``w_sink`` is that of the
    reference in water of 10 degC and 35 at the depth the step starts from (the pressure is still
    the particle's); there is no counter in the store and no line of them in the run log.

    Mutant: the pressure left out of the density -> red."""
    p = _sphere(1e-4, 1050.0)
    t = _run(_config(tmp_path / "run", column("no_scalars"), cm.seed_rows([100.0, 1500.0]),
                     _buoyancy("stokes", p, FIXED), dt=10 * DAY, n_steps=12))
    z = _path(t)
    assert z[0, 0] == 100.0 and z[0, -1] > 900.0
    np.testing.assert_allclose(t["w_sink"], _speed("stokes", p, 10.0, 35.0, z[:, :-1]),
                               rtol=1e-12, atol=0)
    assert t["w_sink"][0, 0] == pytest.approx(8.813558978882364e-5, rel=1e-12)
    assert len(np.unique(t["w_sink"][0])) == 12
    assert not set(COUNTERS) & set(t) and "particle-steps with" not in t["log"]


def test_kelvin_and_celsius_runs_agree(column, tmp_path):
    """The same water written in kelvin and in degrees Celsius gives the same tracks, the part
    without temperature included; the offset is an attribute.

    Mutant: the offset fixed at 0 -> red."""
    got = {}
    for water in ("to_300_m", "to_300_m_kelvin"):
        t = _run(_config(tmp_path / water, column(water), cm.seed_rows([5.0, 150.0, 285.0]),
                         _buoyancy("stokes", _sphere(2e-4, 1100.0)), n_steps=20))
        got[water] = t
    celsius, kelvin = got.values()
    np.testing.assert_allclose(kelvin["z"], celsius["z"], rtol=0, atol=1e-9)
    assert (celsius["z"][:, -1] - celsius["release_z"] > 10.0).all()
    np.testing.assert_array_equal(kelvin[COUNTERS[0]], [0, 0, 17])
    np.testing.assert_array_equal(celsius[COUNTERS[0]], [0, 0, 17])
    assert [t["attrs"]["buoyancy_temp_offset"] for t in (celsius, kelvin)] == [0.0, 273.15]


# ---------------------------------------------------------------------------
# 3. particles
# ---------------------------------------------------------------------------

def test_fibre_run_without_powers(column, tmp_path):
    """Fibres with their thickness in seed column 7 run without ``powers``, bit for bit as with
    ``powers: 6``.

    Mutant: ``powers`` required for a constant fibre -> red."""
    fibre = {"a": 2e-3, "b": 1e-4, "c": ("column", 7), "rho_p": 1380, "is_fibre": 1}
    seeds = cm.seed_rows([5.0, 100.0, 700.0], columns=[[1e-4, 5e-5, 8e-5]])
    runs = [_run(_config(tmp_path / name, column("celsius"), seeds,
                         _buoyancy("waldschlager2019_symmetric", {**fibre, **more}), n_steps=20))
            for name, more in (("without", {}), ("with", {"powers": 6}))]
    for name in ("z", "w_sink", *COUNTERS):
        assert runs[0][name].tobytes() == runs[1][name].tobytes(), name
    assert (np.diff(_path(runs[0]), axis=1) > 0.0).all()
    assert len(np.unique(runs[0]["w_sink"][:, 0])) == 3


def test_delayed_release_first_step(column, tmp_path):
    """A particle released at the start of the third step moves in that step with the velocity
    of the water at its release depth.

    Mutant: the water not sampled in the step a particle is released in -> red."""
    p = _sphere(2e-4, 1100.0)
    lon, lat = cm.SEED_LON, cm.SEED_LAT
    t = _run(_config(tmp_path / "run", column("celsius"),
                     [(lon, lat, 60.0, 0.0), (lon, lat, 100.0, 2 * HOUR)],
                     _buoyancy("stokes", p), n_steps=5))
    assert (t["status"][1] == ALIVE).tolist() == [False, False, True, True, True]
    want = _speed_in_column("stokes", p, 100.0)
    assert t["w_sink"][1, 2] == pytest.approx(want, rel=1e-11)
    assert t["z"][1, 2] == pytest.approx(100.0 + want * HOUR, rel=1e-12)
    assert t[COUNTERS[0]].tolist() == [0, 0]


#: release depth, diameter and density of the particles of the backward runs: quartz of 5 mm, and
#: a sphere just below its neutral depth that speeds up as it moves away from it
BACKWARD_SEEDS = ([500.0, 174.0], [[5e-3, 5e-3], [2650.0, 1028.0]])


def test_backward_counts_layer_crossings(column, tmp_path):
    """In a backward run the counter is the number of records with ``|w_sink|*dt`` above half of
    the layer (5 m), and the run log names the sum; the second leg of a run cut by
    ``--stop-every`` names the total of the run.

    Mutant: the signed velocity or the signed ``dt`` compared -> red; the counters started again
    in a resumed leg -> red."""
    depths, columns = BACKWARD_SEEDS
    axes = {p: ("column", 7) for p in "abc"}
    modules = _buoyancy("cheng1997", {**axes, "rho_p": ("column", 8)})

    def config(name):
        return _config(tmp_path / name, column("celsius"), cm.seed_rows(depths, columns=columns),
                       modules, n_steps=60, backward=True)
    t = _run(config("whole"))
    crossed = np.abs(t["w_sink"]) * HOUR > 5.0
    assert crossed[0].all() and 5 < crossed[1].sum() < 55, crossed.sum(axis=1)
    np.testing.assert_array_equal(t[COUNTERS[1]], crossed.sum(axis=1))
    np.testing.assert_array_equal(t[COUNTERS[0]], [0, 0])
    assert t["z"][0, -1] == 0.0 and t["w_sink"][0, -1] > 0.0 > t["w_sink"][1, -1]
    assert t["z"][1, -1] > 200.0
    assert SUMMARY.format(0, crossed.sum()) in t["log"].splitlines()

    cfg = config("legs")
    for code, steps in ((75, 41), (0, 60)):      # the first leg ends after the global step 40
        got, log = _cli(cfg, "--resume", "--stop-every", "40")
        assert got == code
        assert SUMMARY.format(0, crossed[:, :steps].sum()) in log.splitlines()


# ---------------------------------------------------------------------------
# 4. attributes, kelp info and the run log
# ---------------------------------------------------------------------------

_FIBRE = {"a": 2e-3, "b": 1e-3, "c": ("column", 7), "rho_p": 1380, "is_fibre": 1}
_RUN_ATTRS = {"buoyancy_n_sub": 1, "buoyancy_dt_sub_s": 3600.0,
              "buoyancy_guard_layer_fraction": 0.5, "buoyancy_dz_min_m": 10.0}
_OUTCOMES = {"buoyancy_surface_outcome": "clamp_alive", "buoyancy_bed_outcome": "clamp_alive"}
_COUNTERS_DECLARED = ("buoyancy_invalid_ts_steps int32 initial 0, "
                      "buoyancy_layer_cross_steps int32 initial 0, ")
#: per case: law, particle, water, convention; the attributes in their order; the note; the
#: properties of ``kelp info``
DESCRIBED = {
    "fields": (
        ("waldschlager2019_symmetric", _FIBRE, FIELDS, None),
        {**_OUTCOMES, "buoyancy_law": "waldschlager2019_symmetric",
         "buoyancy_variant": "symmetric",
         "buoyancy_particle_sources": "a=constant 0.002, b=constant 0.001, c=seed column 7, "
                                      "rho_p=constant 1380.0, is_fibre=constant 1.0",
         "buoyancy_temp_offset": 0.0, "buoyancy_pressure": "p[dbar] = z[m]", **_RUN_ATTRS},
        "law: waldschlager2019_symmetric (6 Newton steps); water from temp [degC], salt (eos80); "
        "particle: a constant 0.002 m, b constant 0.001 m, c seed column 7 m, rho_p constant "
        "1380.0 kg m-3, is_fibre constant 1.0",
        "buoyancy_c float64 initial 0.0, " + _COUNTERS_DECLARED + "w_sink float64 initial 0.0"),
    "fixed_water": (
        ("stokes", _sphere(1e-4, 1050.0), FIXED, None),
        {**_OUTCOMES, "buoyancy_law": "stokes",
         "buoyancy_particle_sources": "a=constant 0.0001, b=constant 0.0001, c=constant 0.0001, "
                                      "rho_p=constant 1050.0",
         "buoyancy_temp_offset": 0.0, "buoyancy_pressure": "p[dbar] = z[m]",
         "buoyancy_fixed_water": [10.0, 35.0], **_RUN_ATTRS},
        "law: stokes; water fixed at temp 10 C, salt 35 (eos80); particle: a constant 0.0001 m, "
        "b constant 0.0001 m, c constant 0.0001 m, rho_p constant 1050.0 kg m-3",
        "w_sink float64 initial 0.0"),
    "teos10": (
        ("stokes", _sphere(1e-4, 1050.0), FIELDS, "teos10"),
        {**_OUTCOMES, "buoyancy_law": "stokes",
         "buoyancy_particle_sources": "a=constant 0.0001, b=constant 0.0001, c=constant 0.0001, "
                                      "rho_p=constant 1050.0",
         "buoyancy_temp_offset": 273.15, "buoyancy_pressure": "p[dbar] = z[m]",
         "buoyancy_ts_convention": "teos10", **_RUN_ATTRS},
        "law: stokes; water from temp [K], salt (teos10); particle: a constant 0.0001 m, b "
        "constant 0.0001 m, c constant 0.0001 m, rho_p constant 1050.0 kg m-3",
        _COUNTERS_DECLARED + "w_sink float64 initial 0.0"),
}


@pytest.mark.parametrize("case", sorted(DESCRIBED))
def test_attributes_and_info(case, column, tmp_path):
    """The ``buoyancy_*`` attributes of the store, in their order; the block of ``kelp info``
    (the properties, what is written per record and per trajectory, no line of stream fields) and
    its line on the law, the water and the particle, which the run log prints once too.

    Mutants: the convention written for ``eos80`` too -> red; the counters declared with
    ``fixed_water`` -> red."""
    from kelp.cli.main import main
    (law, particle, water, convention), attrs, note, properties = DESCRIBED[case]
    data = {"fields": "celsius", "fixed_water": "no_scalars", "teos10": "kelvin"}[case]
    seeds = cm.seed_rows([50.0], columns=[[1e-4]])
    cfg = _config(tmp_path / "run", column(data), seeds, _buoyancy(law, particle, water),
                  n_steps=2, convention=convention)
    codes = []
    info = _quietly(lambda: codes.append(main(["info", str(cfg)]))).splitlines()
    assert codes == [0]
    t = _run(cfg)
    got = {k: (v.tolist() if isinstance(v, (np.ndarray, np.generic)) else v)
           for k, v in t["attrs"].items() if k.startswith("buoyancy_")}
    assert got == attrs and list(got) == list(attrs)

    at = info.index("    buoyancy 1 (id 32)")
    block = [line for line in info[at + 1:] if line.startswith("      ")]
    counted = water is FIELDS
    assert block[:2 + counted] == [
        "      properties:    " + properties, "      output:        w_sink",
        "      per trajectory: buoyancy_invalid_ts_steps, buoyancy_layer_cross_steps"][:2 + counted]
    assert "      capability:    allowed (row default)" in block
    labels = [line.split(":")[0].strip() for line in block]
    assert "fields" not in labels and ("per trajectory" in labels) == counted
    line = "  modules.buoyancy:  " + note
    assert info.count(line) == 1 and info.index(line) > at
    assert t["log"].splitlines().count(line) == 1


# ---------------------------------------------------------------------------
# 5. resumed runs and shards
# ---------------------------------------------------------------------------

def _shards(cfg: Path, folder: Path, n: int, change=None) -> list:
    """The configurations of ``n`` particle shards of ``cfg`` (``utils/split_seeds.py``);
    ``change(k, doc)`` edits the document of shard ``k``."""
    _utils()
    import split_seeds
    folder.mkdir()
    _quietly(lambda: split_seeds.main([str(cfg.parent / "seeds.dat"), "--shards", str(n),
                                       "--outdir", str(folder)]))
    files = sorted(folder.glob("seeds_shard*.dat"))
    assert len(files) == n
    out = []
    for k, seeds in enumerate(files):
        doc = yaml.safe_load(cfg.read_text(encoding="utf-8"))
        (folder / f"shard_{k}").mkdir()
        doc["data"].update(inicloud=str(seeds), output_path=str(folder / f"shard_{k}" / "out.zarr"))
        if change is not None:
            change(k, doc)
        path = folder / f"shard_{k}" / "config.yaml"
        path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        out.append(path)
    return out


def _utils() -> None:
    if str(REPO / "utils") not in sys.path:
        sys.path.insert(0, str(REPO / "utils"))


COUNTS = {"grids": {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}},
          "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
MODULES_OF = {"law": _buoyancy("stokes", _sphere(2e-4, 1100.0)),
              "w_sink": {"buoyancy": {"w_sink": {"source": "constant", "value": 1e-3}, **CLAMP}}}


@pytest.mark.parametrize("kind", sorted(MODULES_OF))
def test_convention_flip_refused(kind, column, tmp_path):
    """``data.ts_convention`` changed between two legs of a run, or between two shards: with a
    settling law the resumed leg and both merges (statistics and trajectories) are refused, each
    naming it; with ``w_sink``, which reads no water, all three are accepted and no record differs.

    Mutants: the convention not recorded for a module that reads it -> red (the resumed leg runs);
    recorded for every module -> red; no attribute of it -> red (the tracks are merged)."""
    import zarr
    _utils()
    import concat_statistics
    import concat_trajectories
    reads = kind == "law"

    def flipped(doc):
        doc["data"]["ts_convention"] = "teos10"

    def config(name):
        return _config(tmp_path / name, column("celsius"),
                       cm.seed_rows([50.0, 100.0, 200.0, 250.0]), MODULES_OF[kind],
                       n_steps=10, convention="eos80", statistics=COUNTS,
                       output="out.zarr")

    legs = config("legs")
    assert _cli(legs, "--resume", "--stop-every", "5")[0] == 75

    def record():
        return zarr.open_group(str(legs.parent / "out.zarr"), mode="r").attrs["kelp_run_record"]
    before = record()
    _edit(legs, flipped)
    if reads:
        with refusal(ValueError, match=r"data\.ts_convention"):
            _cli(legs, "--resume")
    else:
        assert _cli(legs, "--resume")[0] == 0
    assert record() == before and "ts_convention" not in before

    shards = _shards(config("whole"), tmp_path / "shards", 2,
                     lambda k, doc: flipped(doc) if k else None)
    for cfg in shards:
        assert _cli(cfg)[0] == 0
    stats = [str(cfg.parent / "out_stats.zarr") for cfg in shards]
    tracks = [str(cfg.parent / "out.zarr") for cfg in shards]
    merges = ((lambda: concat_statistics.main(["--kind", "shards", str(tmp_path / "m_stats.zarr"),
                                               *stats]), r"data\.ts_convention"),
              (lambda: concat_trajectories.main([str(tmp_path / "m.zarr"), *tracks]),
               "buoyancy_ts_convention"))
    for merge, name in merges:
        if reads:
            with pytest.raises(ValueError, match=name):
                _quietly(merge)
        else:
            _quietly(merge)
    if not reads:
        from kelp.statistics.store import complete_generations, read_generation
        compat = [json.dumps(read_generation(s, complete_generations(s)[-1])["root_attrs"]
                             ["compat"], sort_keys=True) for s in stats]
        assert compat[0] == compat[1]


#: thickness and density by particle: sinkers that end in water without temperature, a fast one,
#: a riser, and slow ones; the axes a and b are 1 mm
THICKNESS = [1e-5, 1e-3, 5e-4, 2e-5, 1e-5, 2e-4, 8e-4, 3e-5]
DENSITY = [1100.0, 1031.0, 900.0, 1050.0, 1200.0, 1027.0, 1035.0, 1028.0]
DEPTHS = [285.0, 100.0, 250.0, 20.0, 290.0, 200.0, 150.0, 60.0]
FLAT = {"a": 1e-3, "b": 1e-3, "c": ("column", 7), "rho_p": ("column", 8)}


def _column_run(workdir, files, release=None) -> Path:
    rows = cm.seed_rows(DEPTHS, columns=[THICKNESS, DENSITY])
    if release is not None:
        rows = [(*row[:3], float(s), *row[4:]) for row, s in zip(rows, release)]
    return _config(workdir, files, rows, _buoyancy("stokes", FLAT), n_steps=12, output="out.zarr")


def _legs(cfg: Path) -> None:
    """Run ``cfg`` to its end from where it stands, stopping every 4 steps."""
    codes = []
    while not codes or codes[-1] == 75:
        codes.append(_cli(cfg, "--resume", "--stop-every", "4")[0])
        assert len(codes) < 5, codes
    assert codes[-1] == 0


def _assert_same_run(got: Path, whole: dict, label: str) -> None:
    rh.assert_stores_bitwise(got / "out.zarr", whole["traj"], skip_attrs=("kelp_run_record",),
                             label=label)
    cr.assert_same(cr.restart_arrays(got / "out_restart.nc"), cr.restart_arrays(whole["restart"]),
                   label)


def test_shards_and_stop_every(column, tmp_path, monkeypatch):
    """Thickness and density from the seed columns 7 and 8: two merged shards equal the whole run,
    and so does the run cut every 4 steps, the counters and the final restart included.  The
    restart of a leg holds both parameters and both counters, and a resumed leg takes the
    parameters from it: with other values in the columns the run is the same bit for bit.

    Mutant: the initial kernels run again at the start of a resumed leg -> red."""
    import kelp.tracking
    import netCDF4
    _utils()
    import concat_trajectories
    files = column("to_300_m")
    cfg = _column_run(tmp_path / "whole", files)
    whole = {}
    _quietly(lambda: whole.update(cr.run(cfg)))
    end = cr.restart_arrays(whole["restart"])
    invalid, crossed = (end[f"extra_{name}"] for name in COUNTERS)
    assert 0 < np.count_nonzero(invalid) < 8 and 0 < np.count_nonzero(crossed) < 8

    shards = _shards(cfg, tmp_path / "shards", 2)
    tracks = []
    for shard in shards:
        _quietly(lambda: tracks.append(cr.run(shard)["traj"]))
    _quietly(lambda: concat_trajectories.main([str(tmp_path / "m.zarr"), *map(str, tracks)]))
    rh.assert_stores_bitwise(tmp_path / "m.zarr", whole["traj"],
                             skip_attrs=("kelp_run_record", "sharded_from"), label="shards")

    legs = _column_run(tmp_path / "legs", files)
    assert _cli(legs, "--resume", "--stop-every", "4")[0] == 75
    with netCDF4.Dataset(str(legs.parent / "out_restart.nc")) as ds:
        np.testing.assert_array_equal(ds["restart_extra_buoyancy_c"][:], THICKNESS)
        np.testing.assert_array_equal(ds["restart_extra_buoyancy_rho_p"][:], DENSITY)
        assert {f"restart_extra_{name}" for name in COUNTERS} <= set(ds.variables)
    original, seen = kelp.tracking._preflight_run_modules, []

    def other_columns(*args, **kw):
        plans, columns, streams = original(*args, **kw)
        assert sorted(columns) == [7, 8]
        seen.append(1)
        return plans, {7: columns[7] * 0.5, 8: columns[8] + 10.0}, streams
    monkeypatch.setattr(kelp.tracking, "_preflight_run_modules", other_columns)
    _legs(legs)
    assert len(seen) == 2
    _assert_same_run(legs.parent, whole, "stop-every")


def test_release_in_a_resumed_leg(column, tmp_path):
    """Particles released at step 6 take thickness and density from the seed columns in the second
    leg of a run cut every 4 steps: bit for bit the uncut run.

    Mutant: no initial kernels in a resumed leg -> red."""
    files = column("to_300_m")
    release = [0.0, 6 * HOUR] * 4
    whole = {}
    _quietly(lambda: whole.update(cr.run(_column_run(tmp_path / "whole", files, release))))
    status = np.asarray(cr.traj_arrays(whole["traj"])["status"])
    assert (status[1::2, 5] != ALIVE).all() and (status[:, 6] == ALIVE).all()
    end = cr.restart_arrays(whole["restart"])
    np.testing.assert_array_equal(end["extra_buoyancy_c"], THICKNESS)
    np.testing.assert_array_equal(end["extra_buoyancy_rho_p"], DENSITY)
    legs = _column_run(tmp_path / "legs", files, release)
    _legs(legs)
    _assert_same_run(legs.parent, whole, "release in the second leg")


# ---------------------------------------------------------------------------
# 6. beside the statistics
# ---------------------------------------------------------------------------

def test_sigma2_store_unchanged_after_a_v3_run(column, tmp_path):
    """A statistics run with the derived sigma2 gives the same store before and after a run with a
    settling law in the same process: both use the same functions of the equation of state.

    Mutant: the density function of the statistics replaced when a settling law is configured ->
    red."""
    from tests.test_statistics_format2_chain import assert_content_equal
    section = {"variables": ["temp", "salt"],
               "derived": {"sigma2": {"formula": "sigma2_teos10", "theta": "temp",
                                      "salinity": "salt"}},
               "quantities": {"sigma2": {"quantum": 1e-9, "max": 60.0}},
               "items": [{"name": "s", "type": "sums", "by": [], "quantities": ["sigma2"]}]}
    stores = []
    for name in ("before", "after"):
        cfg = _config(tmp_path / name, column("celsius"), cm.seed_rows([50.0, 150.0, 1200.0]),
                      MODULES_OF["w_sink"], n_steps=10, statistics=section, output="out.zarr")
        assert _cli(cfg)[0] == 0
        stores.append(cfg.parent / "out_stats.zarr")
        if name == "before":
            _run(_config(tmp_path / "law", column("celsius"), cm.seed_rows([50.0]),
                         MODULES_OF["law"], n_steps=5))
    assert_content_equal(stores[1], stores[0], label="sigma2")
