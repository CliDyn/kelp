"""Configured runs of the oil module: whole spills through ``kelp run`` and ``run_tracking``.

The cases are synthetic (``tests/_oil_case.py``): a 3-D box under a wind of 8 m/s and waves of
1.2 m, whose oil is an invented record (``tests/_oil_records.py``).  The expected values come from
``tests/_oil_reference.py`` (written from the published equations, apart from the package) and
from the comparison of two runs, bit for bit.

Each test names the changes of the source that turn it red.
"""
from __future__ import annotations

import hashlib
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests import _oil_case as oc
from tests import _oil_records as rec
from tests import _oil_reference as ref
from tests import _resume_helpers as rh
from tests import _surface_drift_synth as sd
from tests._bitwise import assert_bitwise
from tests._info_refusal import info_error, refusal
from tests._interval_warning import interval_warnings, long_interval
from tests._oil_case import (ALIVE, BEACHED, CURRENT, DT, H, HS, NOT_RELEASED, OUTSIDE, SALT,
                             SURFACED, TP, UST, WIND)

#: the seed of every draw, the wind speed
SEED, SPEED = 7, float(np.hypot(*WIND))
N, STEPS, CUT = 60, 288, 100
#: release steps of the 48-hour spill in turn; the last group starts after the first cut
RELEASES = (0, 0, 6, 150)
MASSES = 0.5 + 1.5 * ((np.arange(N) * 37) % N) / N
MASS_MAX = 2.0
QUANTUM = MASS_MAX * 2.0 ** -24
#: an oil given by its three numbers
PLAIN = {"rho_kgm3": 890.0, "mu_pas": 0.08, "sigma_ow": 0.025, "pct_d": 18.0}
COMMON = {"temp_var": "temp", "salt_var": "salt", "f_max": 0.6, "seed": SEED}
ATMOS = {"atmos_stream": "atmos"}
FORCED = {**ATMOS, "waves_stream": "waves"}
WEATHERING = ("oil_mass", "oil_mass_evap", "oil_f_evap", "oil_y", "oil_rho", "oil_mu")
COUNTERS = ("oil_n_entrained", "oil_n_surfaced", "oil_n_beached", "oil_n_ts_invalid",
            "oil_n_wind_invalid", "oil_n_sea_state_invalid", "oil_n_ice_invalid",
            "oil_n_not_lighter", "oil_n_below_pour_point")
KICKS = {"enabled": True, "scheme": "uniform", "kh_zonal": 5.0, "kh_meridional": 5.0,
         "seed": SEED}
WEIGHTS = {"property": "oil_mass", "quantum": QUANTUM, "max": MASS_MAX, "units": "kg"}


@pytest.fixture(scope="module", autouse=True)
def _drivers(tmp_path_factory):
    """One folder of generated drivers for the module: every run after the first of a kind loads
    its drivers instead of compiling them."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        yield


def _plain(**kw):
    return {**COMMON, **PLAIN, **kw}


def _refused(cfg, where="") -> str:
    """The refusal of a run, the same as that of ``kelp info``, before any output."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    with pytest.raises(ValueError) as exc, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(load_config(str(cfg)))
    text = str(exc.value)
    assert info_error(cfg) == where + text
    assert not list(cfg.parent.glob("out*"))
    return text


def _attrs(store) -> dict:
    """The global attributes of a Zarr trajectory store."""
    import zarr
    return dict(zarr.open_group(str(store), mode="r").attrs)


def _outputs(folder) -> SimpleNamespace:
    traj, stats, restart = rh._discover_outputs(Path(folder))
    return SimpleNamespace(folder=Path(folder), store=traj, stats=stats, restart=restart,
                           t=oc.arrays(traj))


# ---------------------------------------------------------------------------
# the 48-hour spill
# ---------------------------------------------------------------------------

def _spill_config(folder, files, record, seeds=None, **kw):
    """Sixty parcels of a record's oil over 48 hours in 3-D, with diffusion, stranding at the
    coast and statistics weighted by the mass of the oil; ``seeds`` a seed file written before."""
    def add(doc):
        doc["numerics"].update(
            diffusion={**KICKS, "az_enabled": True, "az_const": 5e-3},
            beaching={"enabled": True, "criteria": ["coastal_element"], "resuspension": "never"})
        doc["statistics"] = {
            "windows": {"w": {"every_days": DT / 86400.0}}, "weights": dict(WEIGHTS),
            "grids": {"g": {"lonlat": {"lon": [4, 6, 0.25], "lat": [4, 6, 0.25]}}},
            "end_record": True,
            "items": [{"name": "b", "type": "budget", "window": "w", "by": ["window"],
                       "weighted": True},
                      {"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
    if seeds is None:
        seeds = oc.spill_seeds(N, near_edge=8, releases=RELEASES, masses=MASSES)
    oil = {**COMMON, **FORCED, "record": str(record), "mass_max_kg": MASS_MAX}
    return oc.spill_config(folder, files, seeds, oil, n_steps=STEPS, output="out.zarr", change=add,
                           aux=oc.streams(files, "atmos", "waves"), **kw)


@pytest.fixture(scope="module")
def spill_files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("spill_files")
    return SimpleNamespace(box=oc.box(folder, hours=48), record=rec.write(folder))


@pytest.fixture(scope="module")
def spill(spill_files, tmp_path_factory):
    """The uncut run of the 48-hour spill."""
    cfg = _spill_config(tmp_path_factory.mktemp("spill"), spill_files.box, spill_files.record)
    code, log = oc.kelp("run", cfg, "--resume")
    assert code == 0
    out = _outputs(cfg.parent)
    out.cfg, out.log = cfg, log
    return out


def test_full_run_consistency(spill):
    """Every record of the slick follows from the reference: evaporation, density, viscosity and
    water content from the state one record earlier, the mass in whole quanta, who is entrained
    at which depth, and the diameter of the droplet.  The counters are the changes of status in
    the records; every droplet has a diameter between 1 um and the largest stable one, every other
    particle none; the run log holds the totals.

    Changes of the source that turn it red: the viscosity without the evaporated fraction; the
    depth from half the wave height; the entrained particles counted at every step in the water;
    stranded droplets not counted; droplets that evaporate; the leg's line left out."""
    t, a = spill.t, _attrs(spill.store)
    status, steps, pid = t["status"], np.arange(STEPS), np.arange(N)
    release = np.asarray(RELEASES)[pid % len(RELEASES)]
    started = steps[None, :] >= release[:, None]
    assert (status[~started] == NOT_RELEASED).all() and (status[started] != NOT_RELEASED).all()
    q0, mass0 = ref.release_quanta(MASSES, QUANTUM)
    f, y, d = np.zeros(N), np.zeros(N), np.zeros(N)
    mass, gone = mass0, np.zeros(N)
    entrained, largest = np.zeros(N, int), np.zeros(N)
    for g in steps:
        on = g >= release
        before = np.where(g > release, status[:, g - 1], np.where(on, SURFACED, NOT_RELEASED))
        slick, temp = before == SURFACED, float(oc.surface_temp(g * DT))
        _ok, _t, rho_w, _nu = ref.water_state(np.array(temp), np.array(SALT), np.array(0.0),
                                              "eos80", 0.0)
        rho, mu = ref.oil_state(temp, f, y, rho_w, *a["oil_density_fit"], *a["oil_viscosity_fit"])
        np.testing.assert_allclose(t["oil_rho"][slick, g], rho[slick], rtol=1e-12)
        np.testing.assert_allclose(t["oil_mu"][slick, g], mu[slick], rtol=1e-11)

        rate, d_o, d50 = ref.entrainment_rate(before, True, rho_w, rho, mu, a["oil_sigma_ow"], HS,
                                              TP, SPEED)
        goes, depth = ref.entrain_draw(SEED, 0, pid, g, ref.entrain_probability(rate, DT), HS, 0.0,
                                       200.0)
        size = ref.droplet_draw(SEED, 0, pid, g, d50, 0.4 * np.log(10.0), d_o)
        goes &= slick & (g > release) & (status[:, g] != BEACHED)
        np.testing.assert_array_equal(goes, slick & (status[:, g] == ALIVE), err_msg=f"step {g}")
        entrained += goes
        largest = np.where(goes, d_o, largest)
        d = np.where(status[:, g] == ALIVE, np.where(goes, size, d), 0.0)
        np.testing.assert_allclose(t["oil_d"][on, g], d[on], rtol=1e-10)
        np.testing.assert_allclose(t["z"][goes, g], depth[goes], rtol=1e-12)
        water = status[:, g] == ALIVE
        assert (d[water] >= 1e-6).all() and (t["oil_d"][water, g] <= largest[water]).all()

        y_new = ref.emulsion_water(y, f, a["oil_f_bull"], a["oil_y_max"], SPEED, DT, slick)
        f = ref.fingas_step(f, ref.fingas_coeff(a["oil_pct_d"], temp), DT, 0.6, slick)
        y = y_new
        mass, gone = ref.mass_update(q0, f, QUANTUM, mass, gone, slick)
        np.testing.assert_allclose(t["oil_f_evap"][on, g], f[on], rtol=1e-11)
        np.testing.assert_allclose(t["oil_y"][on, g], y[on], rtol=1e-11, atol=1e-15)
        assert_bitwise(t["oil_mass"][on, g], mass[on], f"mass at step {g}")
        assert_bitwise(t["oil_mass_evap"][on, g], gone[on], f"evaporated mass at step {g}")
        assert not t["z"][on & (status[:, g] == SURFACED), g].any()

    assert np.array_equal(t["oil_n_entrained"], entrained)
    assert np.array_equal(entrained, oc.transitions(status, SURFACED, ALIVE))
    assert np.array_equal(t["oil_n_surfaced"], oc.transitions(status, ALIVE, SURFACED))
    stranded = sum(oc.transitions(status, s, BEACHED) for s in (ALIVE, SURFACED))
    assert np.array_equal(t["oil_n_beached"], stranded)
    total = [int(t[name].sum()) for name in COUNTERS]
    assert total[0] > 500 and total[1] > 500 and total[2] >= 3 and not any(total[3:])
    # the emulsion formed: the case holds the whole chain of a record's oil
    assert t["oil_y"][:, -1].max() > 0.1 and t["oil_mu"][:, -1].max() > 0.3
    line = ("oil: entrained {}, surfaced {}, beached {}; invalid samples (particle-steps so far): "
            "temperature or salinity 0, wind 0, sea state 0, ice 0; oil not lighter than the "
            "water 0; below the pour point 0").format(*total[:3])
    assert spill.log.splitlines().count(line) == 1


def _legs(cfg, every) -> list:
    codes = []
    while not codes or codes[-1] == 75:
        codes.append(oc.kelp("run", cfg, "--resume", "--stop-every", every)[0])
        assert len(codes) < 9, codes
    return codes


def _restart(path) -> dict:
    return {name: value[1] for name, value in rh.read_store(path)[1].items()}


def test_resume_bit_for_bit(spill, spill_files, tmp_path):
    """The spill as three jobs (``--stop-every 100``): the trajectory store, the statistics store
    and the final restart are those of the uncut run bit for bit.  At the first cut droplets are at
    depth and a quarter of the parcels are not released; the restart holds the released quanta as
    whole numbers (``int64``), the store does not.

    Changes of the source that turn it red: ``oil_f_evap`` not restored; the initial kernels run
    again in a resumed leg; ``oil_q0`` written to the store."""
    cfg = _spill_config(tmp_path / "legs", spill_files.box, spill_files.record,
                        seeds=spill.folder / "seeds.dat")
    assert oc.kelp("run", cfg, "--resume", "--stop-every", CUT)[0] == 75
    first = _restart(cfg.parent / "out_stats_restart.nc")
    q0, _mass = ref.release_quanta(MASSES, QUANTUM)
    released = first["restart_status"] != NOT_RELEASED
    assert first["restart_extra_oil_q0"].dtype == np.int64
    assert np.array_equal(first["restart_extra_oil_q0"][released], q0[released])
    assert np.count_nonzero(~released) == N // 4
    assert np.count_nonzero(first["restart_z"] > 1.0) > 5
    assert not any("oil_q0" in name for name in spill.t)
    assert _legs(cfg, CUT) == [75, 0]
    rh.assert_runs_equal(cfg.parent, spill.folder, label="three jobs")


@pytest.mark.chain
def test_shards_concat(spill, tmp_path):
    """The spill in three shards (``utils/split_seeds.py``), merged: the trajectories
    (``utils/concat_trajectories.py``) and the statistics (``utils/concat_statistics.py``) are
    those of the whole run bit for bit.

    Changes of the source that turn it red: the draws of entrainment, or those of the droplet size,
    keyed by the particle's place in its shard."""
    from tests._gen_golden_stores import _shards_record_diffs
    from tests.test_modules_statuses_run import _stats_diff
    parts = oc.split(spill.cfg, tmp_path / "shards", 3)
    for cfg in parts:
        assert oc.kelp("run", cfg)[0] == 0
    tracks = [str(cfg.parent / "out.zarr") for cfg in parts]
    stats = [str(cfg.parent / "out_stats.zarr") for cfg in parts]
    oc.quietly(lambda: oc.utils("concat_trajectories").main([str(tmp_path / "out.zarr"), *tracks]))
    rh.assert_stores_bitwise(tmp_path / "out.zarr", spill.store, label="shards",
                             skip_attrs=("kelp_run_record", "sharded_from"))
    oc.quietly(lambda: oc.utils("concat_statistics").main(
        ["--kind", "shards", str(tmp_path / "out_stats.zarr"), *stats[::-1]]))
    diff = {}
    _stats_diff(spill.stats, tmp_path / "out_stats.zarr", diff)
    assert _shards_record_diffs(diff) == {}


def test_weights_with_oil(spill, spill_files, tmp_path):
    """``statistics.weights`` on ``oil_mass`` with the default quantum: at every step end the budget
    by status holds the oil in the slick, in the water, on the coast and not yet released, to the
    quantum, and with the evaporated mass it is the released mass.  A quantum 10 % larger is
    refused by ``kelp info`` and before any output of the run.

    Changes of the source that turn it red: the weights taken from the state before the step; the
    comparison of the two quanta dropped."""
    from kelp.statistics.read import open_statistics
    weight = open_statistics(str(spill.stats)).items["b"]["weight"].transpose("window", "status")
    names = [str(s) for s in weight["status"].values]
    got = weight.values / QUANTUM
    assert got.shape[0] == STEPS
    t = spill.t
    q0, _mass = ref.release_quanta(MASSES, QUANTUM)
    waiting = t["status"] == NOT_RELEASED
    left = np.where(waiting, q0[:, None], np.nan_to_num(t["oil_mass"]) / QUANTUM)
    for name, code in (("surfaced", SURFACED), ("alive", ALIVE), ("beached", BEACHED),
                       ("not_released", NOT_RELEASED)):
        want = np.where(t["status"] == code, left, 0.0).sum(axis=0)
        np.testing.assert_array_equal(got[:, names.index(name)], want, err_msg=name)
        assert want.any()
    gone = np.nan_to_num(t["oil_mass_evap"]).sum(axis=0) / QUANTUM
    np.testing.assert_array_equal(got.sum(axis=1) + gone, q0.sum())
    assert (np.diff(gone) >= 0.0).all() and gone[-1] > 0.1 * q0.sum()

    cfg = _spill_config(tmp_path / "off", spill_files.box, spill_files.record)
    oc.edit(cfg, lambda doc: doc["statistics"]["weights"].update(quantum=1.1 * QUANTUM))
    assert _refused(cfg) == (
        f"modules.oil: statistics.weights.quantum {1.1 * QUANTUM!r} differs from the oil mass "
        f"quantum {QUANTUM!r}; valid: the same value (kelp info prints it)")


# ---------------------------------------------------------------------------
# short spills: a resume after an entrainment, two realizations, units, forcing records
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def storm(tmp_path_factory):
    """Six hours under a wind of 10 m/s and waves of 2 m: four fifths of the slick is entrained in
    a step."""
    return oc.box(tmp_path_factory.mktemp("storm"), hours=6, wind=(8.0, 6.0), hs=2.0, tp=6.0)


def _storm_config(folder, files, *, n=24, n_steps=36, output="out.nc", change=None, seeds=None,
                  **oil):
    def add(doc):
        doc["numerics"]["diffusion"] = dict(KICKS)
        if change is not None:
            change(doc)
    return oc.spill_config(folder, files, seeds or oc.spill_seeds(n), _plain(**FORCED, **oil),
                           n_steps=n_steps, aux=oc.streams(files, "atmos", "waves"), change=add,
                           output=output)


def test_resume_after_entrainment(storm, tmp_path):
    """A run cut while its oil is at depth goes on: the release depth of the oil is that of the
    seed file, not the present depth of the droplets, so the resumed job is accepted and the run is
    the uncut one bit for bit.

    Change of the source that turns it red: the release depth taken from the restart's depths."""
    whole = _storm_config(tmp_path / "whole", storm)
    assert oc.kelp("run", whole, "--resume")[0] == 0
    legs = _storm_config(tmp_path / "legs", storm, seeds=whole.parent / "seeds.dat")
    assert oc.kelp("run", legs, "--resume", "--stop-every", 10)[0] == 75
    first = _restart(legs.parent / "out_restart.nc")
    assert np.count_nonzero((first["restart_status"] == ALIVE) & (first["restart_z"] > 1.0)) > 5
    assert _legs(legs, 10) == [75, 75, 0]
    rh.assert_runs_equal(legs.parent, whole.parent, label="resumed after an entrainment")


def test_multi_realization_oil(storm, tmp_path, monkeypatch):
    """Two realizations: both stores with the same attributes and the same seeds, and other
    entrainments and droplets, because the draws are keyed by the realization; each is bit for bit
    a run of one realization with that number, and the decisions and diameters of both are the
    reference's.

    Changes of the source that turn it red: the entrainment, or the droplet size, drawn without the
    realization."""
    import kelp.tracking as tracking
    both = _storm_config(tmp_path / "both", storm,
                         change=lambda doc: doc["time"].update(num_runs=2))
    oc.tracked(both)
    runs = [oc.arrays(tmp_path / "both" / f"out_r{r}.nc") for r in (0, 1)]
    attrs = [rh.read_store(tmp_path / "both" / f"out_r{r}.nc")[0] for r in (0, 1)]
    own = {k for k in set(attrs[0]) | set(attrs[1]) if attrs[0].get(k) != attrs[1].get(k)}
    assert own <= {"diffusion_realization_id", "modules_realization_id"}
    for name in ("oil_n_entrained", "oil_d"):
        assert not np.array_equal(runs[0][name], runs[1][name], equal_nan=True), name

    original = tracking.run_single_realization
    for r, t in enumerate(runs):
        def alone(*args, _r=r, **kw):
            return original(*args, **{**kw, "realization_id": _r})
        monkeypatch.setattr(tracking, "run_single_realization", alone)
        single = _storm_config(tmp_path / f"single{r}", storm)
        oc.tracked(single)
        want = oc.arrays(single.parent / "out.nc")
        assert sorted(want) == sorted(t)
        for name in want:
            assert_bitwise(t[name], want[name], f"realization {r}: {name}")

    pid = np.arange(24)
    for r, t in enumerate(runs):
        for g in range(1, 36):
            slick = t["status"][:, g - 1] == SURFACED
            _ok, _t, rho_w, _nu = ref.water_state(
                np.array(float(oc.surface_temp(g * DT))), np.array(SALT), np.array(0.0), "eos80",
                0.0)
            rate, d_o, d50 = ref.entrainment_rate(
                np.array(SURFACED), True, rho_w, PLAIN["rho_kgm3"], PLAIN["mu_pas"],
                PLAIN["sigma_ow"], np.array(2.0), np.array(6.0), np.array(10.0))
            goes, _depth = ref.entrain_draw(SEED, r, pid, g, ref.entrain_probability(rate, DT),
                                            2.0, 0.0, 200.0)
            assert np.array_equal((t["status"][:, g] == ALIVE)[slick], goes[slick]), (r, g)
            size = ref.droplet_draw(SEED, r, pid, g, d50, 0.4 * np.log(10.0), d_o)
            new = slick & goes
            np.testing.assert_allclose(t["oil_d"][new, g], size[new], rtol=1e-10,
                                       err_msg=f"realization {r}, step {g}")
        assert t["oil_n_entrained"].sum() > 24


def test_kelvin_and_celsius_oil(spill_files, spill, tmp_path):
    """The water of the 48-hour spill written in kelvin: the same tracks, statuses, evaporation
    and masses as in degrees Celsius to 1e-12, and the attribute of the offset says which.

    Change of the source that turns it red: the offset of the temperature unit ignored."""
    files = oc.box(tmp_path / "files", hours=48, units="K")
    cfg = _spill_config(tmp_path / "kelvin", files, spill_files.record)
    assert oc.kelp("run", cfg)[0] == 0
    out = _outputs(cfg.parent)
    assert np.array_equal(out.t["status"], spill.t["status"])
    for name in ("lon", "lat", "z", "oil_f_evap", "oil_mass", "oil_mass_evap", "oil_y", "oil_mu",
                 "oil_d"):
        np.testing.assert_allclose(out.t[name], spill.t[name], rtol=1e-12, atol=1e-12,
                                   err_msg=name)
    assert [_attrs(o.store)["oil_temp_offset"] for o in (out, spill)] == [273.15, 0.0]


def test_daily_forcing_warns(tmp_path):
    """Daily records of the wind, or of the waves, give a warning that names the key; with
    ``max_forcing_interval_h: 24`` there is none and the store records the value.

    Changes of the source that turn it red: the limit not passed on with the wind, or with the
    waves; the attribute from the default."""
    for name, every in (("wind", {"wind_every": 24.0}), ("waves", {"waves_every": 24.0})):
        files = oc.box(tmp_path / name / "files", hours=48, **every)
        texts = interval_warnings(_storm_config(tmp_path / name / "warned", files, n=2, n_steps=2))
        assert texts and all(t.endswith(long_interval("oil", "max_forcing_interval_h", 21600))
                             for t in texts), texts
        cfg = _storm_config(tmp_path / name / "run", files, n=2, n_steps=2,
                            max_forcing_interval_h=24)
        oc.tracked(cfg)
        assert sd.attrs(cfg.parent / "out.nc")["oil_max_forcing_interval_s"] == 86400.0


def test_convention_flip_oil(storm, tmp_path):
    """``data.ts_convention`` changed from ``eos80`` to ``teos10`` between two jobs of a run, or
    between two shards: the resumed job, the merge of the statistics and the merge of the
    trajectories are refused, each naming it.

    Changes of the source that turn it red: the module does not say that it reads the convention;
    the attribute left out."""
    counts = {"grids": {"g": {"lonlat": {"lon": [4, 6, 0.5], "lat": [4, 6, 0.5]}}},
              "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}

    def flip(doc):
        doc["data"]["ts_convention"] = "teos10"

    def config(name):
        return _storm_config(tmp_path / name, storm, n=4, n_steps=8, output="out.zarr",
                             change=lambda doc: doc.update(statistics=counts))
    legs = config("legs")
    assert oc.kelp("run", legs, "--resume", "--stop-every", 4)[0] == 75
    oc.edit(legs, flip)
    with refusal(ValueError, match=r"data\.ts_convention"):
        oc.kelp("run", legs, "--resume")

    parts = oc.split(config("whole"), tmp_path / "shards", 2, lambda k, doc: k and flip(doc))
    for cfg in parts:
        assert oc.kelp("run", cfg)[0] == 0
    with pytest.raises(ValueError, match=r"data\.ts_convention"):
        oc.quietly(lambda: oc.utils("concat_statistics").main(
            ["--kind", "shards", str(tmp_path / "m_stats.zarr"),
             *(str(cfg.parent / "out_stats.zarr") for cfg in parts)]))
    with pytest.raises(ValueError, match="oil_ts_convention"):
        oc.quietly(lambda: oc.utils("concat_trajectories").main(
            [str(tmp_path / "m.zarr"), *(str(cfg.parent / "out.zarr") for cfg in parts)]))


# ---------------------------------------------------------------------------
# kelp info
# ---------------------------------------------------------------------------

def test_kelp_info_v2(spill_files, tmp_path):
    """The block of the module, the lines on the oil, the mass, the processes and the sub-steps, and
    the attributes, for the oil of a record in 3-D with ice; a beached parcel that would return to
    the water is refused.

    Changes of the source that turn it red: the source of the percentage distilled left out of the
    line; the released quanta written to the store; resuspension accepted."""
    ice = oc.add_ice(tmp_path, spill_files.box, 0.2, ICE_U, ICE_V, hours=2)
    oil = {**COMMON, **FORCED, "record": str(spill_files.record), "mass_max_kg": MASS_MAX,
           "ice_ramp": True, "ice_stream": "ice"}
    cfg = oc.spill_config(tmp_path / "run", spill_files.box,
                          oc.spill_seeds(4, masses=(0.5, 1.0, 1.5, 2.0)), oil, n_steps=6,
                          aux={**oc.streams(spill_files.box, "atmos", "waves"), "ice": ice})
    code, text = oc.kelp("info", cfg)
    assert code == 0
    lines = text.splitlines()
    at = lines.index("    oil 1 (id 37)")
    block = {}
    for line in lines[at + 1:]:
        if not line.startswith("      "):
            break
        name, _sep, value = line.strip().partition(":")
        block[name] = value.strip()
    assert list(block) == ["properties", "output", "per trajectory", "fields", "writes", "reads",
                           "backward", "capability", "outcomes", "proposals"]
    declared = dict(item.split(" ", 1) for item in block.pop("properties").split(", "))
    column = ("oil_d", "oil_d50", "oil_d_o", "oil_hs", "oil_q_ent", "oil_w")
    assert declared == {
        **dict.fromkeys(column + WEATHERING, "float64 initial 0.0"),
        "oil_mass": "float64 initial 1.0", "oil_q0": "int64 initial 0",
        "oil_sea_ok": "int8 initial 1", **dict.fromkeys(COUNTERS, "int32 initial 0")}
    assert block == {
        "output": ", ".join(sorted(("oil_d",) + WEATHERING)),
        "per trajectory": ", ".join(sorted(COUNTERS)),
        "fields": "atmos u10/v10 active_stage [m s-1], atmos u10/v10 passive_step [m s-1], waves "
                  "hs passive_step [m], waves tp passive_step [s], ice u/v active_stage "
                  "(masked_uv), ice conc active_stage (masked_uv)",
        "writes": ", ".join(["boundary.surface"] + [f"extras.{name}" for name in sorted(declared)]
                            + ["status.initial", "status.proposal", "velocity.add",
                               "velocity.lock", "velocity.vertical"]),
        "reads": "none", "backward": "refuse", "capability": "allowed (row oil_fesom2_z)",
        "outcomes": "surface to_surfaced, bottom clamp_alive", "proposals": "alive/none"}
    assert [line for line in lines if line.startswith("  modules.oil:")] == [
        "  modules.oil:       " + note for note in (
            "record: medium.json (Crude Oil NOS, API 27.4): rho15 885.315 kg m-3, mu15 0.04585 "
            "Pa s, sigma_ow 0.0235 N m-1, Y_max 0.9, F_bull 0.1848, pour point -11.5 degC, %D 18 "
            "(record)",
            "mass: quantum 1.1920928955078125e-07 kg, max 2 kg (16777216 quanta); 4 seed masses "
            "0.5-2 kg",
            "processes: evaporation fingas_log, entrainment on (waves 'waves', hs and tp), rise "
            "tkalich, wind drag 0.03, ice ramp on (alpha = clip((A - 0.3)/0.5, 0, 1) on surfaced "
            "oil, per stage; Kh unchanged)",
            "sub-steps: 10 (dt 600 s / dt_vert_s 60 s)")]
    (attributes,) = [line for line in lines if line.startswith("  Attributes: ")]
    sha = hashlib.sha256(Path(spill_files.record).read_bytes()).hexdigest()
    for part in ("oil_form = 'record', oil_evaporation = 'fingas_log', oil_f_max = 0.6, oil_pct_d "
                 "= 18, oil_pct_d_source = 'record', oil_vertical = 'on', oil_entrainment = 'on'",
                 "oil_ice_ramp = 'on', oil_ice_ramp_limits = (0.3, 0.8), oil_kh_scale = 1",
                 f"oil_record = 'medium.json', oil_record_sha256 = '{sha}'",
                 "oil_y_max = 0.9, oil_y_max_source = 'correlation', oil_f_bull = 0.184754"):
        assert part in attributes, part

    oc.edit(cfg, lambda doc: doc["numerics"].update(
        beaching={"enabled": True, "resuspension": "auto"}))
    assert info_error(cfg) == (
        "modules.oil: numerics.beaching.resuspension: auto is refused with this module: a beached "
        "oil particle would return to the water as a neutral particle without a droplet diameter; "
        "valid: never")


# ---------------------------------------------------------------------------
# the drift of the slick: identities, ice, backward
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def surface_files(tmp_path_factory):
    """A 2-D box of 25 hours whose current varies in space and time."""
    def u(t, lon, lat):
        return 0.1 + 0.2 * (lat - 4.0) - 0.1 * (lon - 4.0) + 0.05 * t / (24 * H)

    def v(t, lon, lat):
        return -0.05 + 0.1 * (lon - 4.0) * (lat - 4.0)
    return oc.box(tmp_path_factory.mktemp("surface_files"), hours=25, three_d=False,
                  current=(u, v))


SEEDS_2D = [(4.3 + 0.08 * i, 4.35 + 0.05 * i) for i in range(12)]


def _with_kicks(doc):
    doc["numerics"]["diffusion"] = dict(KICKS)


@pytest.mark.parametrize("td", [1.0, -1.0], ids=["forward", "backward"])
def test_surface_identity(surface_files, tmp_path, td):
    """A 2-D slick without wind drag, evaporation and ice drifts as a particle without the module:
    positions and velocities bit for bit, forward and backward, with diffusion.

    Change of the source that turns it red: a slick lies still (the statuses that move)."""
    oil = _plain(windage=0, evaporation="none")
    del oil["pct_d"], oil["f_max"]
    runs = []
    for name, section in (("oil", oil), ("none", None)):
        cfg = oc.spill_config(tmp_path / name, surface_files, SEEDS_2D, section, n_steps=24,
                              integrator="rk4", start=0 if td > 0 else 24, time_dir=td,
                              change=_with_kicks)
        oc.tracked(cfg)
        runs.append(oc.arrays(cfg.parent / "out.nc"))
    slick, plain = runs
    assert (slick["status"] == SURFACED).all() and (plain["status"] == ALIVE).all()
    for name in ("lon", "lat", "vel_u", "vel_v", "release_lon", "release_lat"):
        assert_bitwise(slick[name], plain[name], name)


@pytest.mark.parametrize("three_d", [False, True], ids=["2-D", "3-D"])
def test_open_water_lock_identity(surface_files, tmp_path, three_d):
    """``ice_ramp`` where the ice covers less than 30 % everywhere, drifting at 1 m/s: positions,
    evaporation and masses are those of ``ice_ramp: false`` bit for bit.

    Change of the source that turns it red: the ramp starting at 0.2."""
    files = (oc.box(tmp_path / "files", hours=6) if three_d else surface_files)
    aux = oc.streams(files, "atmos")
    ice = oc.add_ice(tmp_path, files, lambda t, lon, lat: 0.29 - 0.15 * (lon - 4.0) / 1.5,
                     1.0, -0.5, hours=6)
    runs = []
    for name, more, extra in (("ice", {"ice_ramp": True, "ice_stream": "ice"}, {"ice": ice}),
                              ("none", {}, {})):
        oil = _plain(**ATMOS, **more, **({"entrainment": False} if three_d else {}))
        cfg = oc.spill_config(tmp_path / name, files, SEEDS_2D, oil, n_steps=24, change=_with_kicks,
                              integrator="rk4", aux={**aux, **extra})
        oc.tracked(cfg)
        runs.append(oc.arrays(cfg.parent / "out.nc"))
    for name in ("lon", "lat", "vel_u", "vel_v", "z", "status", "oil_mass", "oil_f_evap"):
        assert_bitwise(runs[0][name], runs[1][name], name)
    assert not runs[0]["oil_n_ice_invalid"].any()


def _ice_conc(t, lon, lat):
    """From 5 % in the west of the box to 85 % in the east, 10 % more a day later."""
    return 0.05 + 0.8 * (np.asarray(lon) - 4.0) / 1.5 + 0.1 * t / (24 * H)


ICE_U, ICE_V = 0.2, -0.1


def _slick_drift(conc=_ice_conc, factor=0.03, stokes=(0.0, 0.0)):
    """``velocity(t, lon, lat)`` of a slick in :data:`CURRENT`, :data:`WIND` and the ice: the
    reference's mix with the concentration at the place and time of a stage."""
    def velocity(t, lon, lat):
        share = ref.ice_share(conc(t, lon, lat), ICE_U, SURFACED)
        return tuple(ref.slick_velocity(CURRENT[k] + stokes[k], WIND[k], factor,
                                        (ICE_U, ICE_V)[k], share) for k in (0, 1))
    return velocity


@pytest.fixture(scope="module")
def flat_files(tmp_path_factory):
    """A 2-D box of 25 hours in a uniform current."""
    return oc.box(tmp_path_factory.mktemp("flat_files"), hours=25, three_d=False)


def test_backward_in_ice(flat_files, spill_files, tmp_path):
    """24 steps backward in 2-D from hour 24, slicks from open water to dense ice: each follows the
    RK4 track of ``-((1 - alpha)·(current + 0.03·U10) + alpha·U_ice)`` with the ``alpha`` of a
    forward run at the place and time of each stage, in dense ice exactly the reversed ice.  Its
    weathering stands still: every property is bit for bit the initial one, every counter 0, and
    the store names the module.

    Changes of the source that turn it red: the weathering run backward; the wind drag without the
    direction of time; the ice velocity not reversed."""
    ice = oc.add_ice(tmp_path, flat_files, _ice_conc, ICE_U, ICE_V, hours=25)
    lon0 = np.array([4.2, 4.45, 4.6, 4.8, 5.0, 5.2, 5.4])
    lat0 = np.linspace(4.3, 5.1, lon0.size)
    masses = np.linspace(0.3, 1.9, lon0.size)
    seeds = [(a, b, 0.0, 0.0, m) for a, b, m in zip(lon0, lat0, masses)]
    oil = {**COMMON, **ATMOS, "record": str(spill_files.record), "mass_max_kg": MASS_MAX,
           "ice_ramp": True, "ice_stream": "ice"}
    cfg = oc.spill_config(tmp_path / "run", flat_files, seeds, oil, n_steps=24, integrator="rk4",
                          time_dir=-1.0, start=24, aux={**oc.streams(flat_files, "atmos"),
                                                        "ice": ice})
    oc.tracked(cfg)
    t, a = oc.arrays(cfg.parent / "out.nc"), sd.attrs(cfg.parent / "out.nc")
    assert (t["status"] == SURFACED).all()
    lon, lat, drift = lon0, lat0, _slick_drift()
    for g in range(24):
        lon, lat = sd.rk4_geo(lon, lat, drift, DT, 1, t0=24 * H - g * DT, time_dir=-1.0)
        np.testing.assert_allclose(t["lon"][:, g], lon, rtol=0, atol=1e-11, err_msg=f"step {g}")
        np.testing.assert_allclose(t["lat"][:, g], lat, rtol=0, atol=1e-11, err_msg=f"step {g}")
    conc = _ice_conc(24 * H, lon0, lat0)
    assert conc[0] < 0.3 and conc[-1] > 0.8 and ((conc > 0.3) & (conc < 0.8)).sum() >= 3
    np.testing.assert_allclose(lat[-1] - lat0[-1], -ICE_V * 24 * DT / sd.M, rtol=1e-9)

    _q0, mass = ref.release_quanta(masses, QUANTUM)
    start = {"oil_mass": mass, "oil_mass_evap": 0.0, "oil_f_evap": 0.0, "oil_y": 0.0,
             "oil_rho": a["oil_rho15"], "oil_mu": a["oil_mu15"]}
    assert set(start) == set(WEATHERING)
    for name, value in start.items():
        want = np.broadcast_to(np.asarray(value, dtype=np.float64).reshape(-1, 1), t[name].shape)
        assert_bitwise(t[name], want, name)
    assert not any(t[name].any() for name in COUNTERS)
    assert a["backward_frozen_modules"] == "oil"


def test_3d_rk4_in_ice(tmp_path):
    """One step of an hour's RK4 in 3-D with every process switched on: the slicks move by the
    combination of the four stage velocities, each mixed with the ice concentration at its own
    place and time (1e-12 degrees), and stay at the surface in their release step.

    Changes of the source that turn it red: the concentration of the step start at every stage;
    the drift in the water left out of the mix."""
    files = oc.box(tmp_path / "files", hours=6)

    def conc(t, lon, lat):
        return 0.1 + 0.6 * (np.asarray(lon) - 4.0) + 0.05 * (t / H)
    ice = oc.add_ice(tmp_path, files, conc, ICE_U, ICE_V, hours=6)
    lon0, lat0 = np.array([4.1, 4.4, 4.7, 5.0, 5.3]), np.array([4.3, 4.4, 4.5, 4.6, 4.7])
    oil = _plain(**FORCED, ice_ramp=True, ice_stream="ice")
    cfg = oc.spill_config(tmp_path / "run", files, list(zip(lon0, lat0)), oil, n_steps=1,
                          integrator="rk4", aux={**oc.streams(files, "atmos", "waves"),
                                                 "ice": ice},
                          change=lambda doc: doc["numerics"].update(dt=H))
    log = oc.tracked(cfg)
    assert "  velocity terms: steps per family: unfused 1" in log
    t = oc.arrays(cfg.parent / "out.nc")
    lon, lat = sd.rk4_geo(lon0, lat0, _slick_drift(conc), H, 1)
    still, _ = sd.rk4_geo(lon0, lat0, _slick_drift(lambda t, x, y: conc(0.0, lon0, y)), H, 1)
    assert np.abs(lon - still).max() > 1e-6
    np.testing.assert_allclose(t["lon"][:, 0], lon, rtol=0, atol=1e-12)
    np.testing.assert_allclose(t["lat"][:, 0], lat, rtol=0, atol=1e-12)
    assert (t["status"] == SURFACED).all() and not t["z"].any()
    assert not t["oil_n_entrained"].any()


def test_stokes_and_ice_run(flat_files, tmp_path):
    """Oil beside the ``stokes`` module with ``windage`` left out and ``stokes_attribution`` set, at
    55 % ice: the slick moves at half of ``current + 0.02·U10 + Stokes drift`` plus half of the ice
    velocity; the store holds the wind drag in effect and the attribution.

    Changes of the source that turn it red: the default of 0.03 beside ``stokes``; the attribution
    replaced by the default one."""
    ice = oc.add_ice(tmp_path, flat_files, 0.55, ICE_U, ICE_V, hours=25)
    waves = oc.streams(flat_files, "waves")["waves"]
    waves["variables"].update(ust0="ust0", vst0="vst0")
    oil = _plain(**ATMOS, ice_ramp=True, ice_stream="ice",
                 stokes_attribution="fitted_without_stokes")
    lon0, lat0 = np.array([4.3, 4.7]), np.array([4.4, 4.6])
    cfg = oc.spill_config(
        tmp_path / "run", flat_files, list(zip(lon0, lat0)), oil, n_steps=12, integrator="rk4",
        others={"stokes": {"source": "waves", "stream": "waves", "period_kind": "tp"}},
        aux={**oc.streams(flat_files, "atmos"), "waves": waves, "ice": ice})
    oc.tracked(cfg)
    t, a = oc.arrays(cfg.parent / "out.nc"), sd.attrs(cfg.parent / "out.nc")
    drift = _slick_drift(lambda t, lon, lat: np.full(np.shape(lon), 0.55), 0.02, UST)
    u, v = drift(0.0, lon0, lat0)
    np.testing.assert_allclose(u, 0.5 * (0.04 + 0.02 * 6.4 + 0.08) + 0.5 * 0.2, rtol=1e-14)
    lon, lat = sd.rk4_geo(lon0, lat0, drift, DT, 12)
    np.testing.assert_allclose(t["lon"][:, -1], lon, rtol=0, atol=1e-11)
    np.testing.assert_allclose(t["lat"][:, -1], lat, rtol=0, atol=1e-11)
    assert (t["status"] == SURFACED).all()
    assert (a["oil_windage"], a["oil_windage_stokes_attribution"]) == (
        0.02, "fitted_without_stokes")


@pytest.mark.parametrize("three_d", [False, True], ids=["2-D", "3-D"])
def test_missing_ice_velocity(tmp_path, three_d):
    """Ice of 20 % and of 60 % whose velocity is missing in the whole west of the box: the slick
    drifts as in open water, with the current and the wind drag, and none is lost.  At 20 %, where
    an ice model may mask its velocity, nothing is counted; at 60 % every step that starts with the
    particle in the slick counts one unusable ice sample.  (The seeds are away from the coast: at
    its nodes a speed missing on the native mesh is 0, tests/test_fesom2_missing_ice.py.)

    Changes of the source that turn it red: a sample below the ramp counted; a sample on the ramp
    not counted; the missing velocity taken as ice at rest."""
    files = oc.box(tmp_path / "files", hours=3, three_d=three_d)

    def missing(value):
        return lambda t, lon, lat: np.where(lon < 5.15, np.nan, value)
    lon0, lat0 = np.repeat([4.35, 4.4, 4.5], 4), np.tile([4.3, 4.4, 4.5, 4.6], 3)
    seeds = list(zip(lon0, lat0))
    steps = 12
    for conc in (0.2, 0.6):
        here = tmp_path / f"ice{int(100 * conc)}"
        ice = oc.add_ice(here, files, conc, missing(ICE_U), missing(ICE_V), hours=3)
        names = ("atmos", "waves") if three_d else ("atmos",)
        oil = _plain(**(FORCED if three_d else ATMOS), ice_ramp=True, ice_stream="ice")
        cfg = oc.spill_config(here / "run", files, seeds, oil, n_steps=steps, integrator="rk4",
                              aux={**oc.streams(files, *names), "ice": ice})
        oc.tracked(cfg)
        t = oc.arrays(cfg.parent / "out.nc")
        before = np.concatenate([np.full((lon0.size, 1), SURFACED), t["status"][:, :-1]], axis=1)
        slick = before == SURFACED
        assert not (t["status"] == OUTSIDE).any()
        lon, lat = lon0, lat0
        for g in range(steps):
            on = slick[:, g]

            def drift(_t, x, _y):
                return tuple(np.where(on, CURRENT[k] + 0.03 * WIND[k], CURRENT[k])
                             for k in (0, 1))
            lon, lat = sd.rk4_geo(lon, lat, drift, DT, 1)
        np.testing.assert_allclose(t["lon"][:, -1], lon, rtol=0, atol=1e-11)
        np.testing.assert_allclose(t["lat"][:, -1], lat, rtol=0, atol=1e-11)
        want = slick.sum(axis=1) if conc > 0.3 else np.zeros(lon0.size, int)
        np.testing.assert_array_equal(t["oil_n_ice_invalid"], want)
        if three_d:
            assert 0 < np.count_nonzero(~slick) and t["oil_n_entrained"].any()
        else:
            assert slick.all()
