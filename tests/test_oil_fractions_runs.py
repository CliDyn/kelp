"""Runs of an oil that evaporates by boiling fractions: the numbers of every step, a cut run,
shards, realizations, single precision, backward, statistics weights and ``kelp info``.

The box, the streams and the readers of a store are those of ``tests/_oil_case.py``; the expected
numbers come from the NumPy reference (``tests/_oil_reference.py``) or from the comparison of two
runs, bit for bit.

Each test names the changes of the source that turn it red.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests._info_refusal import refusal
from tests import _oil_case as oc
from tests import _oil_records as rec
from tests import _oil_reference as ref
from tests import _resume_helpers as rh
from tests import _surface_drift_synth as sd
from tests._bitwise import assert_bitwise
from tests._oil_case import ALIVE, DT, NOT_RELEASED, SURFACED
from tests.test_oil_runs import _attrs, _legs, _restart

N, STEPS, SPEED = 32, 36, 10.0
CUTS = tuple(f"oil_c{i}" for i in range(1, 8))
MASSES = 0.5 + 1.5 * ((np.arange(N) * 37) % N) / N
RELEASES = (0, 0, 6, 15)
QUANTUM = 2.0 * 2.0 ** -24
OIL = {"temp_var": "temp", "salt_var": "salt", "evaporation": "fractions", "film_m": 5e-4,
       "seed": 7, "atmos_stream": "atmos", "waves_stream": "waves", "mass_max_kg": 2.0,
       "write_fractions": True}


@pytest.fixture(scope="module", autouse=True)
def _drivers(tmp_path_factory):
    """One folder of generated drivers for the module."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        yield


@pytest.fixture(scope="module")
def storm(tmp_path_factory):
    """Six hours under a wind of 10 m/s and waves of 2 m."""
    return oc.box(tmp_path_factory.mktemp("storm"), hours=6, wind=(8.0, 6.0), hs=2.0, tp=6.0)


@pytest.fixture(scope="module")
def record_file(tmp_path_factory):
    return rec.write(tmp_path_factory.mktemp("record"))


def config(folder, files, record, *, change=None, seeds=None, output="out.zarr", **oil):
    """The spill, with diffusion and statistics weighted by the mass of the oil."""
    def add(doc):
        doc["numerics"]["diffusion"] = {"enabled": True, "scheme": "uniform", "kh_zonal": 5.0,
                                        "kh_meridional": 5.0, "seed": 7}
        doc["statistics"] = {
            "windows": {"w": {"every_days": DT / 86400.0}},
            "weights": {"property": "oil_mass", "quantum": QUANTUM, "max": 2.0, "units": "kg"},
            "items": [{"name": "b", "type": "budget", "window": "w", "by": ["window"],
                       "weighted": True}]}
        if change is not None:
            change(doc)
    if seeds is None:
        seeds = oc.spill_seeds(N, releases=RELEASES, masses=MASSES)
    return oc.spill_config(folder, files, seeds, {**OIL, "record": str(record), **oil},
                           n_steps=STEPS, aux=oc.streams(files, "atmos", "waves"), change=add,
                           output=output)


@pytest.fixture(scope="module")
def spill(storm, record_file, tmp_path_factory):
    """The uncut run."""
    cfg = config(tmp_path_factory.mktemp("spill"), storm, record_file)
    code, log = oc.kelp("run", cfg, "--resume")
    assert code == 0, log
    return cfg


def _fractions(t):
    return np.stack([t[name] for name in CUTS], axis=-1)


def test_every_step_of_a_spill(spill):
    """A spill with entrainment: at every step the fractions of a slick, its evaporated fraction,
    density and masses follow from the reference and the state one record earlier, with the
    attributes of the store alone; a droplet keeps its own bit for bit and takes them back to the
    surface.  In whole quanta the oil in the slick, in the water, not yet released and evaporated is
    the released one, by the records and by the budget of the statistics.

    Changes of the source that turn it red: a droplet that evaporates; the density from the new
    fractions; the thickness of the attribute not that of the run; the fractions of a particle not
    yet released advanced."""
    t, a = oc.arrays(spill.parent / "out.zarr"), _attrs(spill.parent / "out.zarr")
    tb, fresh = np.array(a["oil_fractions_tb_k"]), np.array(a["oil_fractions_w"])
    res = a["oil_residue"]
    assert a["oil_evaporation"] == "fractions" and "oil_f_max" not in a
    assert (a["oil_film_m"], a["oil_slick_diam_m"]) == (5e-4, 100.0)
    status, c_all = t["status"], _fractions(t)
    release = np.asarray(RELEASES)[np.arange(N) % len(RELEASES)]
    q0, mass = ref.release_quanta(MASSES, QUANTUM)
    c, f, gone = np.tile(fresh, (N, 1)), np.zeros(N), np.zeros(N)
    for g in range(STEPS):
        on = g >= release
        before = np.where(g > release, status[:, g - 1], np.where(on, SURFACED, NOT_RELEASED))
        slick, t_k = before == SURFACED, float(oc.surface_temp(g * DT)) + 273.15
        line = a["oil_density_fit"][0] + a["oil_density_fit"][1] * t_k
        dry = slick & (t["oil_y"][:, g - 1] == 0.0 if g else slick)
        np.testing.assert_allclose(t["oil_rho"][dry, g],
                                   ref.cut_mixture_density(c, res, tb, fresh, line)[dry],
                                   rtol=1e-12)
        rates = ref.cut_rates(tb, t_k, SPEED, 5e-4, 100.0)
        new = ref.cut_step(c, rates, lambda x: ref.cut_molar_volume(x, res, tb, fresh, line), DT)
        c = np.where(slick[:, None], new, c)
        f = np.where(slick, 1.0 - res - c.sum(axis=1), f)
        mass, gone = ref.mass_update(q0, f, QUANTUM, mass, gone, slick)
        np.testing.assert_allclose(c_all[on, g], c[on], rtol=1e-10, atol=1e-300)
        np.testing.assert_allclose(t["oil_f_evap"][on, g], f[on], rtol=1e-10)
        assert_bitwise(t["oil_mass"][on, g], mass[on], f"mass at step {g}")
        assert_bitwise(t["oil_mass_evap"][on, g], gone[on], f"evaporated mass at step {g}")
        water = on & (g > release) & (before == ALIVE)
        if water.any():
            assert_bitwise(c_all[water, g], c_all[water, g - 1], f"droplets at step {g}")
        assert np.isnan(c_all[~on, g]).all()
    assert t["oil_n_entrained"].sum() > 100 and t["oil_n_surfaced"].sum() > 100
    assert f.min() > 0.1 and not any(t[k].any() for k in ("oil_n_ts_invalid", "oil_n_wind_invalid"))
    # the same oil in the slick for longer has lost more
    assert len(np.unique(f)) > N // 2

    from kelp.statistics.read import open_statistics
    weight = open_statistics(str(spill.parent / "out_stats.zarr")).items["b"]["weight"]
    held = weight.transpose("window", "status").values.sum(axis=1) / QUANTUM
    evaporated = np.nan_to_num(t["oil_mass_evap"]).sum(axis=0) / QUANTUM
    np.testing.assert_array_equal(held + evaporated, q0.sum())


def test_resume_bit_for_bit(spill, storm, record_file, tmp_path):
    """The spill as three jobs is the uncut one bit for bit: trajectories, statistics and restart.
    At the cut the fractions of the restart differ between the particles.  A job with another
    thickness of the slick is refused.

    Changes of the source that turn it red: a fraction not restored; ``film_m`` left out of the
    record of the run."""
    cfg = config(tmp_path / "legs", storm, record_file, seeds=spill.parent / "seeds.dat")
    assert oc.kelp("run", cfg, "--resume", "--stop-every", 13)[0] == 75
    first = _restart(cfg.parent / "out_stats_restart.nc")
    for name in CUTS[:4]:
        assert len(np.unique(first[f"restart_extra_{name}"])) > 4, name
    assert np.count_nonzero(first["restart_status"] == ALIVE) > 3
    other = cfg.with_name("other.yaml")
    other.write_text(cfg.read_text())
    oc.edit(other, lambda doc: doc["modules"]["oil"].update(film_m=1e-3))
    with refusal(ValueError, match="film_m"):
        oc.kelp("run", other, "--resume")
    assert _legs(cfg, 13) == [75, 0]
    rh.assert_runs_equal(cfg.parent, spill.parent, label="three jobs")


def test_two_shards(spill, tmp_path):
    """Two shards, merged, are the whole run bit for bit."""
    parts = oc.split(spill, tmp_path / "shards", 2)
    for cfg in parts:
        assert oc.kelp("run", cfg)[0] == 0
    tracks = [str(cfg.parent / "out.zarr") for cfg in parts]
    oc.quietly(lambda: oc.utils("concat_trajectories").main([str(tmp_path / "out.zarr"), *tracks]))
    rh.assert_stores_bitwise(tmp_path / "out.zarr", spill.parent / "out.zarr", label="shards",
                             skip_attrs=("kelp_run_record", "sharded_from"))


def test_realizations_single_precision_and_hidden_fractions(spill, storm, record_file, tmp_path):
    """Two realizations start from the fractions of the record, the first is the single run; with
    ``output_float32`` the fractions are the rounded ones; without ``write_fractions`` the store
    holds none and is otherwise the same bit for bit.

    Changes of the source that turn it red: the fractions of the first realization carried into the
    second; ``write_fractions`` without effect."""
    def two(doc):
        del doc["statistics"]
        doc["time"]["num_runs"] = 2
        doc["numerics"]["output_float32"] = True
    want = oc.arrays(spill.parent / "out.zarr")
    seeds = spill.parent / "seeds.dat"
    cfg = config(tmp_path / "two", storm, record_file, change=two, seeds=seeds, output="out.nc")
    oc.tracked(cfg)
    runs = [oc.arrays(cfg.parent / f"out_r{r}.nc") for r in (0, 1)]
    for name in CUTS:
        assert_bitwise(runs[0][name], want[name].astype(np.float32), name)
        assert_bitwise(runs[1][name][:, 0], runs[0][name][:, 0], name)
    assert not np.array_equal(runs[0]["oil_c1"], runs[1]["oil_c1"], equal_nan=True)

    bare = config(tmp_path / "bare", storm, record_file, seeds=seeds, write_fractions=False)
    oc.tracked(bare)
    got = oc.arrays(bare.parent / "out.zarr")
    assert set(want) - set(got) == set(CUTS)
    for name in got:
        assert_bitwise(got[name], want[name], name)


def test_surface_run_forward_and_backward(record_file, tmp_path):
    """In 2-D the slick evaporates as the reference says; backward it keeps its fractions bit for
    bit.

    Change of the source that turns it red: the weathering run backward."""
    files = oc.box(tmp_path, hours=4, three_d=False)
    oil = {k: v for k, v in OIL.items() if k != "waves_stream"}
    for time_dir, start in ((1.0, 0), (-1.0, 3)):
        cfg = oc.spill_config(tmp_path / f"run{start}", files, oc.spill_seeds(3),
                              {**oil, "record": str(record_file)}, n_steps=12, time_dir=time_dir,
                              start=start, aux=oc.streams(files, "atmos"))
        oc.tracked(cfg)
        t, a = oc.arrays(cfg.parent / "out.nc"), sd.attrs(cfg.parent / "out.nc")
        fresh = np.asarray(a["oil_fractions_w"])
        c = _fractions(t)
        assert (t["status"] == SURFACED).all()
        if time_dir < 0:
            assert_bitwise(c, np.broadcast_to(fresh, c.shape).copy(), "backward")
            assert not t["oil_f_evap"].any()
        else:
            tb, res, want = np.asarray(a["oil_fractions_tb_k"]), a["oil_residue"], fresh
            for g in range(12):
                t_k = float(oc.surface_temp(g * DT)) + 273.15
                line = a["oil_density_fit"][0] + a["oil_density_fit"][1] * t_k
                want = ref.cut_step(
                    want, ref.cut_rates(tb, t_k, 8.0, 5e-4, 100.0),
                    lambda x: ref.cut_molar_volume(x, res, tb, fresh, line), DT)
                np.testing.assert_allclose(c[:, g], np.tile(want, (3, 1)), rtol=1e-10)


def test_kelp_info(spill):
    """``kelp info`` names the law, the range of the fractions and the residue, and lists the seven
    properties."""
    code, text = oc.kelp("info", spill)
    assert code == 0
    notes = [line.split(":", 1)[1].strip() for line in text.splitlines()
             if line.startswith("  modules.oil:")]
    a = _attrs(spill.parent / "out.zarr")
    assert f"fractions: 7 to 376.9 degC, residue {100.0 * a['oil_residue']:.3g} %" in notes
    assert any(n.startswith("processes: evaporation fractions, ") for n in notes)
    (output,) = [line for line in text.splitlines() if line.startswith("      output: ")]
    assert set(CUTS) <= set(output.split(":", 1)[1].replace(",", " ").split())
