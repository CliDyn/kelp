"""``utils/iceberg_seeds.py``: the seeds of the fragments and of the meltwater of an iceberg run.

Most stores are written here, a few bergs and records in the layout of output format 2; three
tests use a synthetic run.  Each test names the changes of the source that turn it red.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from tests import _iceberg_case as ic
from tests import _oil_case as oc
from tests import _resume_helpers as rh
from tests._iceberg_case import NOT_RELEASED, SURFACED

tool = oc.utils("iceberg_seeds")
DAY, HOUR = 86400.0, 3600.0
FILL = -9223372036854775806
E = 1e8
DEFAULTS = {"lon": -50.0, "lat": -65.0, "berg_thickness": 250.0, "berg_draft": 200.0,
            "berg_water_depth": 400.0, "berg_calved": 0, "berg_melt_basal": 0,
            "berg_melt_side": 0, "berg_melt_erosion": 0, "berg_mass": 8e9}


def store(path, *, days=None, epoch="2018-01-01 00:00:00", calendar="standard", release=0.0,
          q=1000.0, single=False, drop=(), attrs=None, units=None, released=10**7, **fields):
    """A store with the records at ``days`` after the epoch.  Fields are ``(bergs, records)``, or
    one row for one berg; a missing record is None (written as the fill value)."""
    rows = {k: np.atleast_2d(np.array(v, dtype=object)) for k, v in fields.items()}
    shape = next(iter(rows.values())).shape if rows else (1, 2)
    days = np.arange(1.0, shape[1] + 1) if days is None else np.asarray(days, float)
    data, encoding = {}, {}
    for name, default in DEFAULTS.items():
        if name in drop:
            continue
        a = rows.get(name, np.full(shape, default, dtype=object))
        gone = np.equal(a, None)
        if isinstance(default, int):
            values, encoding[name] = np.where(gone, FILL, a).astype(np.int64), {"_FillValue": FILL}
        else:
            values = np.where(gone, np.nan, a).astype(np.float32 if single else np.float64)
        data[name] = (("trajectory", "time"), values)
    data["berg_q0"] = ("trajectory", np.broadcast_to(released, shape[:1]).copy())
    data["release_time"] = ("trajectory", np.broadcast_to(np.asarray(release, float) * DAY,
                                                          shape[:1]).copy())
    ds = xr.Dataset(data, coords={"time": ("time", days * DAY, {
        "units": units or f"seconds since {epoch}", "calendar": calendar})})
    ds.attrs = {"kelp_output_format": 2, "iceberg_mass_quantum_kg": q, "iceberg_rho_berg": 850.0,
                "iceberg_rho_water": 1025.0, "iceberg_breakup_youngs_modulus": E,
                "iceberg_decay": "on", **(attrs or {})}
    for key in [k for k, v in ds.attrs.items() if v is None]:
        del ds.attrs[key]
    if str(path).endswith(".zarr"):
        ds.to_zarr(path, consolidated=False, encoding=encoding)
    else:
        ds.to_netcdf(path, encoding=encoding)
    return path


def rows(path):
    return np.loadtxt(path, comments="#", ndmin=2)


def fragments(stores, out, *, start="2018-01-01", dt=6 * HOUR, **kw):
    """``(result, rows of the file)``."""
    stores = stores if isinstance(stores, list) else [stores]
    return tool.fragments(stores, out, start=start, dt=dt, **kw), rows(out)


def meltwater(stores, out, *, start="2018-01-01", dt=6 * HOUR, mass=5000.0, **kw):
    stores = stores if isinstance(stores, list) else [stores]
    return tool.meltwater(stores, out, start=start, dt=dt, mass=mass, **kw), rows(out)


def fleet_store(path, *, seed=1, bergs=30, records=12, single=False):
    """Bergs with random losses, some released late, some expired, some melted out."""
    rng = np.random.default_rng(seed)
    shape = (bergs, records)
    f = {name: np.cumsum(rng.integers(0, 9, shape) * (rng.random(shape) < 0.5), axis=1)
         for name in DEFAULTS if name.startswith(("berg_calved", "berg_melt"))}
    f["berg_thickness"] = rng.uniform(0.5, 300.0, shape)
    f["berg_draft"] = 0.8 * f["berg_thickness"]
    f["lon"], f["lat"] = rng.uniform(-60, -40, shape), rng.uniform(-70, -60, shape)
    f["berg_water_depth"] = rng.uniform(50.0, 400.0, shape)
    first = np.where(rng.random(bergs) < 0.3, rng.integers(1, 6, bergs), 0)
    end = np.where(rng.random(bergs) < 0.3, rng.integers(7, records, bergs), records)
    f = {k: v.astype(object) for k, v in f.items()}
    for i in range(bergs):
        if end[i] < records and i % 2:                          # melted out
            f["berg_thickness"][i, end[i]:] = f["berg_draft"][i, end[i]:] = 0.0
            for name in f:
                if not name.endswith(("thickness", "draft")):
                    f[name][i, end[i]:] = f[name][i, end[i]]
        elif end[i] < records:                                  # expired
            for name in f:
                f[name][i, end[i]:] = None
        for name in f:
            f[name][i, :first[i]] = None
    return store(path, release=first, single=single, **f)


# ---------------------------------------------------------------------------
# The arithmetic
# ---------------------------------------------------------------------------

def test_portions_by_hand():
    """Each portion, and the rest, at the record that passes its middle: 2.5, 7.5 and 11 quanta.

    Mutants: a portion at the record that completes it; the rest at the last loss -> red."""
    total = np.array([[0, 3, 3, 10, 12, 12]])
    n, rest, at = tool.portions(total, 5)
    assert (n.tolist(), rest.tolist(), at.tolist()) == ([[0, 1, 0, 1, 0, 0]], [2], [4])
    n, rest, _at = tool.portions(total, 1)                  # one quantum: each loss at its record
    assert (n.tolist(), rest.tolist()) == ([[0, 3, 0, 7, 2, 0]], [0])
    n, rest, at = tool.portions(np.array([[0, 0, 0], [1, 2, 4]]), 5)
    assert (n.tolist(), rest.tolist(), at[1]) == ([[0, 0, 0], [0, 0, 0]], [0, 4], 1)


def test_portions_add_up():
    rng = np.random.default_rng(3)
    total = np.cumsum(rng.integers(0, 50, (1000, 20)) * (rng.random((1000, 20)) < 0.4), axis=1)
    for m in (1, 7, 1000):
        n, rest, at = tool.portions(total, m)
        np.testing.assert_array_equal(n.sum(axis=1) * m + rest, total[:, -1])
        np.testing.assert_array_equal(n.sum(axis=1) + (rest > 0), -(-total[:, -1] // m))
        # neither early nor late: the mean record of the seeds is that of the losses
        record, loss = np.arange(20), np.diff(total, axis=1, prepend=0)
        seeds = ((n * m) @ record + rest * at).sum() / total[:, -1].sum()
        assert abs(seeds - (loss @ record).sum() / total[:, -1].sum()) < 0.5


def test_cumulative_and_last_size():
    raw = np.array([[FILL, FILL, 4, 9, FILL], [0, 2, 2, FILL, FILL]])
    assert tool.cumulative(raw, FILL).tolist() == [[0, 0, 4, 9, 9], [0, 2, 2, 2, 2]]
    size = np.array([[np.nan, 5.0, 4.0, 0.0, 0.0], [0.0, 0.0, np.nan, 3.0, np.nan]])
    assert tool.last_size(size).tolist() == [[0, 5, 4, 4, 4], [0, 0, 0, 3, 3]]


# ---------------------------------------------------------------------------
# Fragments
# ---------------------------------------------------------------------------

def test_one_fragment_row(tmp_path):
    """The numbers of a calculation by hand; the run that reads the file finds the same quanta.

    Mutant: six digits in the file -> red for 123 456 789 quanta."""
    a = store(tmp_path / "a.nc", berg_calved=[[0, 10], [0, 123456789]])
    result, r = fragments(a, tmp_path / "f.dat")
    assert r.shape == (2, 10)
    np.testing.assert_allclose(r[0], [-50, -65, 0, 2 * DAY, 10000, 0, 1150.8726321781,
                                      383.6242107260, 250, 1.0658787e-7], rtol=1e-7)
    np.testing.assert_allclose(r[0, 6:8], [1150.8726321781, 383.6242107260], rtol=1e-12)
    quanta = np.rint(r[:, 9] * 850.0 * (r[:, 6] * r[:, 7] * r[:, 8]) / 1000.0)
    assert quanta.tolist() == [10, 123456789] and r[1, 4] == 123456789000.0
    assert result["n_steps"] == 9 and result["last_step"] == 8
    head = [line for line in (tmp_path / "f.dat").read_text().splitlines() if line[0] == "#"]
    assert head == [
        "# fragments of an iceberg run (iceberg_seeds)",
        "# stores: a.nc",
        "# the next run starts at 2018-01-01, with numerics.dt: 21600.0",
        "# modules.iceberg of the next run: length_m column 7, width_m 8, thickness_m 9, scale 10, "
        "breakup: none",
        "# and, for the masses of the store, rho_berg: 850.0, mass_quantum_kg: 1000.0, "
        "rho_water: 1025.0",
        "# portion: 1000.0 kg",
        "# columns: lon lat depth release_sec weight_kg cluster length_m width_m thickness_m "
        "scale"]


def test_rows_and_the_rest(tmp_path):
    """Portions of 5 quanta: one row per berg and record that passes the middle of one or more; the
    rest joins such a row, or makes one of its own.

    Mutant: the rest as a row beside that of the last record -> red."""
    a = store(tmp_path / "a.nc", berg_calved=[[0, 3, 3, 10, 12], [2, 12, 12, 12, 12],
                                              [0, 0, 0, 0, 0], [3, 3, 3, 3, 3]])
    result, r = fragments(a, tmp_path / "f.dat", mass=5000.0)
    assert (r[:, 3] / DAY).tolist() == [2, 4, 5, 2, 1]
    assert r[:, 4].tolist() == [5000, 5000, 2000, 12000, 3000]
    info = result["stores"][0]
    assert (info["calved"], info["in_seeds"], info["not_placed"], info["count"]) == (27, 27, 0, 5)
    r = fragments(a, tmp_path / "s.dat", mass=5000.0, sort=True)[1]
    assert (r[:, 3] / DAY).tolist() == [1, 2, 2, 4, 5]


def test_clock(tmp_path):
    """A record is the end of a step, in the calendar of the store.

    Mutants: the time of the START of the step; ``start`` in the standard calendar -> red."""
    a = store(tmp_path / "a.nc", berg_calved=[1, 1])
    assert fragments(a, tmp_path / "1.dat")[1][0, 3] == 86400
    assert fragments(a, tmp_path / "2.dat", start="2017-12-31T12:00")[1][0, 3] == 129600
    with pytest.raises(ValueError, match=r"--start: 2018-01-03 is after 2018-01-02T00:00:00, a "
                                         r"record of .*a\.nc with losses; valid: "):
        fragments(a, tmp_path / "3.dat", start="2018-01-03")
    with pytest.raises(ValueError, match=r"--dt: the record 2018-01-02T00:00:00 of .*a\.nc is 2\.4 "
                                         r"steps of 36000 s after --start 2018-01-01; valid: "):
        fragments(a, tmp_path / "3.dat", dt=36000.0)
    # records without a loss do not matter
    late = store(tmp_path / "late.nc", berg_calved=[0, 0, 0, 1])
    assert fragments(late, tmp_path / "3.dat", start="2018-01-03")[1][0, 3] == 2 * DAY

    # from 28 February to 1 March 2020: two days, one without a leap day
    leap = store(tmp_path / "leap.nc", epoch="2020-01-01", days=[60], berg_calved=[[1]],
                 release=59.5)
    none = store(tmp_path / "none.nc", epoch="2020-01-01", days=[59], berg_calved=[[1]],
                 release=58.5, calendar="noleap")
    assert fragments(leap, tmp_path / "4.dat", start="2020-02-28")[1][0, 3] == 2 * DAY
    assert fragments(none, tmp_path / "5.dat", start="2020-02-28")[1][0, 3] == DAY
    assert fragments(none, tmp_path / "7.dat", start="2020-03-01")[1][0, 3] == 0

    # the same instants in a store with another epoch
    b = store(tmp_path / "b.nc", epoch="2017-12-30", days=[3, 4], release=2, berg_calved=[1, 5])
    c = store(tmp_path / "c.nc", berg_calved=[1, 5])
    r = fragments([b, c], tmp_path / "6.dat")[1]
    assert (r[:, 3] / DAY).tolist() == [1, 2, 1, 2]


def test_dormant_and_expired_rows(tmp_path):
    """No seed where a berg is not yet or no longer in the store, and nothing counted twice.

    Mutant: the fill value read as a number -> red."""
    a = store(tmp_path / "a.nc", release=[2, 0],
              berg_calved=[[None, None, 4, 9], [2, 5, None, None]])
    result, r = fragments(a, tmp_path / "f.dat")
    assert (r[:, 3] / DAY).tolist() == [3, 4, 1, 2]
    assert (r[:, 4] / 1000).tolist() == [4, 5, 2, 3]
    assert result["stores"][0]["calved"] == 14


def test_melted_parent(tmp_path, capsys):
    """A berg that melted out has no size in its last record: that of the record before is taken; a
    berg without one is counted, not placed.

    Mutant: the thickness of the record itself -> red."""
    a = store(tmp_path / "a.nc", berg_calved=[[2, 7], [6, 6]], berg_thickness=[[100, 0], [0, 0]])
    result, r = fragments(a, tmp_path / "f.dat")
    assert r[:, 8].tolist() == [100, 100] and (r[:, 4] / 1000).tolist() == [2, 5]
    info = result["stores"][0]
    assert (info["calved"], info["in_seeds"], info["not_placed"]) == (13, 7, 6)
    assert ("  calved: 13 quanta in the store = 7 in 2 seeds + 6 not placed (bergs that no record "
            "shows with a size)\n") in capsys.readouterr().out


def test_thin_parent(tmp_path, capsys):
    """Mutant: the sizes from the thickness of 0.4 m -> red (the module refuses the file)."""
    a = store(tmp_path / "a.nc", berg_calved=[[0, 7]], berg_thickness=0.4 * np.ones((1, 2)))
    result, r = fragments(a, tmp_path / "f.dat")
    width = float(tool.fragment_length(1.0, E, 1025.0))
    np.testing.assert_allclose(r[0, 6:9], [3 * width, width, 1.0], rtol=1e-15)
    assert np.rint(r[0, 9] * 850.0 * r[0, 6] * r[0, 7] * r[0, 8] / 1000.0) == 7
    assert result["stores"][0]["thin"] == 1
    assert ("  1 seeds from bergs thinner than 1 m are 1 m thick; their mass is that of the "
            "store\n") in capsys.readouterr().out


def test_blocks(tmp_path, monkeypatch):
    """Mutant: the release times of the first block for every block -> red."""
    a = fleet_store(tmp_path / "a.zarr")
    for command, kw in ((fragments, {}), (meltwater, {"mass": 7000.0})):
        monkeypatch.setattr(tool, "BLOCK_VALUES", 20_000_000)
        command(a, tmp_path / "one.dat", force=True, **kw)
        monkeypatch.setattr(tool, "BLOCK_VALUES", 50)
        assert len(list(tool.Store(a, ()).blocks(["lon"]))) == 8
        command(a, tmp_path / "many.dat", force=True, **kw)
        assert (tmp_path / "one.dat").read_bytes() == (tmp_path / "many.dat").read_bytes()
    # the second block has the release of its own berg, just before the first record
    b = store(tmp_path / "b.nc", days=[5, 6], release=[0, 4.5], berg_calved=[[0, 1], [3, 5]])
    monkeypatch.setattr(tool, "BLOCK_VALUES", 2)
    assert fragments(b, tmp_path / "b.dat")[1][:, 4].tolist() == [1000, 3000, 2000]


def test_formats(tmp_path):
    """NetCDF and Zarr give the same file; single precision the same masses and times."""
    paths = [fleet_store(tmp_path / "a.nc"), fleet_store(tmp_path / "a.zarr"),
             fleet_store(tmp_path / "single.nc", single=True)]
    for command in (fragments, meltwater):
        nc, zarr, single = (command(p, tmp_path / f"{command.__name__}{k}.dat")
                            for k, p in enumerate(paths))
        np.testing.assert_array_equal(nc[1], zarr[1])
        assert nc[1].shape[0] > 100
        np.testing.assert_array_equal(single[1][:, 3:5], nc[1][:, 3:5])
        np.testing.assert_allclose(single[1], nc[1], rtol=1e-6)


def refused(tmp_path, command, stores, text, **kw):
    out = kw.pop("out", tmp_path / "x.dat")
    with pytest.raises(ValueError) as caught:
        command(stores, out, **kw)
    assert str(caught.value) == text
    assert not list(tmp_path.glob("x.dat")) and not list(tmp_path.glob(".seeds_*"))


def test_refusals(tmp_path):
    """Every refusal with its text; nothing is written."""
    def no(stores, text, command=fragments, **kw):
        refused(tmp_path, command, stores, text, **kw)

    a = store(tmp_path / "a.nc", berg_calved=[1, 5])
    no(tmp_path / "none.nc", f"{tmp_path}/none.nc: no such store; valid: the trajectory output of "
       "an iceberg run")
    s = store(tmp_path / "s1.nc", attrs={"iceberg_mass_quantum_kg": None})
    no(s, f"{s}: not the store of an iceberg run (no attribute iceberg_mass_quantum_kg); valid: "
       "the trajectory output of a run with modules.iceberg")
    s = store(tmp_path / "s2.nc", drop=["berg_calved"])
    no(s, f"{s}: no variable berg_calved: the bergs of this run do not break up; valid: a run with "
       "modules.iceberg.breakup")
    s = store(tmp_path / "s3.nc", berg_calved=[1, 5], units="seconds")
    no(s, f"{s}: its time has no calendar epoch (units 'seconds'); valid: a run on forcing with "
       "dates")
    s = store(tmp_path / "s4.nc", berg_calved=[1, 5], days=[2, 1])
    no(s, f"{s}: its time does not increase; valid: the store of a forward run, its segments "
       "joined in order")
    s = store(tmp_path / "s5.nc", berg_calved=[1, 5], calendar="noleap")
    no([a, s], f"{s}: its calendar is noleap, that of {a} is standard; valid: stores of runs on "
       "forcing with one calendar")
    s = store(tmp_path / "s6.nc", berg_calved=[1, 5], attrs={"iceberg_rho_berg": 880.0})
    no([a, s], f"{s}: rho_berg is 880, that of {a} is 850; valid: stores with one value: the next "
       "run has one")
    no([a, tmp_path / "." / "a.nc"], f"{a}: given twice; valid: each store once")
    s = store(tmp_path / "s7.nc", days=[5, 6], berg_calved=[[0, 1], [3, 5]])
    no(s, f"{s}: the later part of a run: berg 1 was released on 2018-01-01T00:00:00, and its "
       "first record, 2018-01-06T00:00:00, already holds losses (berg_calved) of the records "
       "before; valid: the whole run in one store (join the segments along time)")
    s = store(tmp_path / "s8.nc")
    no(s, "no seed: the stores hold no loss that can be placed; valid: a run whose bergs lose mass")
    no(a, f"--mass: 1500 kg is not a whole number of the mass quanta of {a}; valid: a multiple of "
       "1000 kg", mass=1500.0)
    no(a, "--dt: 0.0; valid: the numerics.dt of the next run, a number above 0 (s)", dt=0.0)
    no(a, "--start '1 May' is not an ISO date (YYYY-MM-DD[THH[:MM[:SS[.ffffff]]]]).", start="1 May")
    s = store(tmp_path / "s9.nc", berg_calved=[1, 5], attrs={"iceberg_rho_water": 1000.0})
    no([a, s], f"{s}: rho_water is 1000, that of {a} is 1025; valid: stores with one value: the "
       "next run has one")
    s = store(tmp_path / "s10.nc", berg_calved=[1, 5], q=500.0)
    no([a, s], f"{s}: mass_quantum_kg is 500, that of {a} is 1000; valid: stores with one value: "
       "the next run has one")
    s = store(tmp_path / "s11.nc", berg_calved=[1, 5], calendar="noleap")
    with pytest.raises(ValueError, match=r"^--start: 2020-02-29 is not a date of the calendar "
                                         r"noleap of .*s11\.nc \(.*\); valid: the instant at "
                                         r"which the next run starts$"):
        fragments(s, tmp_path / "x.dat", start="2020-02-29")
    no(a, f"--output: the folder {tmp_path}/nowhere does not exist; valid: an existing folder",
       out=tmp_path / "nowhere" / "f.dat")
    (tmp_path / "old.dat").write_text("1 2\n")
    no(a, f"--output: {tmp_path}/old.dat exists; valid: a new path, or --force to replace a seed "
       "file", out=tmp_path / "old.dat")
    no(a, f"--output: {a} is a store; valid: a new path, or --force to replace a seed file", out=a,
       force=True)
    assert (tmp_path / "old.dat").read_text() == "1 2\n"
    fragments(a, tmp_path / "old.dat", force=True)
    assert rows(tmp_path / "old.dat").shape == (2, 10)


def test_command_line(tmp_path, capsys):
    a = store(tmp_path / "a.nc", berg_calved=[1, 5])
    line = ["fragments", str(a), "--output", str(tmp_path / "f.dat"), "--start", "2018-01-01",
            "--dt", "21600"]
    assert tool.main(line) == 0
    assert capsys.readouterr().out == (
        f"{a}: mass quantum 1000 kg\n"
        "  calved: 5 quanta in the store = 5 in 2 seeds + 0 not placed\n"
        "2 seeds\n"
        f"wrote {tmp_path}/f.dat\n"
        "last release step 8: the next run needs time.n_steps of at least 9; with "
        "numerics.output_freq: f take a multiple of f, else the last fragments are not in its "
        "store and their melt is missing in the run with the meltwater\n")
    assert tool.main(line) == 1
    assert capsys.readouterr().err.startswith("error: --output: ")
    (tmp_path / "f.dat").write_text("old\n")
    assert tool.main(line + ["--force", "--max-particles", "1"]) == 1
    assert capsys.readouterr().err.startswith("error: --max-particles: 2 seeds, more than 1; ")
    assert (tmp_path / "f.dat").read_text() == "old\n"
    assert tool.main(line + ["--force", "--max-particles", "2"]) == 0
    assert rows(tmp_path / "f.dat").shape == (2, 10)


# ---------------------------------------------------------------------------
# Meltwater
# ---------------------------------------------------------------------------

def test_meltwater_by_hand(tmp_path, capsys):
    """Each source has portions of its own, starts at its own depth and ends with its own rest.

    Mutant: one count for all sources -> red."""
    a = store(tmp_path / "a.nc", berg_draft=[200, 190], berg_melt_basal=[4, 11],
              berg_melt_side=[0, 3], berg_melt_erosion=[7, 7])
    result, r = meltwater(a, tmp_path / "w.dat")
    assert r.shape == (6, 5)
    assert r[:, 2].tolist() == [200, 190, 190, 95, 0, 0]
    assert (r[:, 3] / DAY).tolist() == [1, 2, 2, 2, 1, 1]
    assert r[:, 4].tolist() == [5000, 5000, 1000, 3000, 5000, 2000]
    assert result["stores"][0]["sources"] == {
        "base": {"melted": 11, "in_seeds": 11, "count": 3, "rests": 1},
        "side": {"melted": 3, "in_seeds": 3, "count": 1, "rests": 3},
        "waves": {"melted": 7, "in_seeds": 7, "count": 2, "rests": 2}}
    out = capsys.readouterr().out
    assert ("  base: 11 quanta in the store = 11 in 3 seeds + 0 not placed; 9.09 % of it in "
            "seeds lighter than --mass\n") in out
    assert "  still ice at the last record: 9999979 of 10000000 quanta released\n" in out
    assert "\n6 seeds\n" in out and "sources: base, side, waves" in (tmp_path / "w.dat").read_text()
    assert (meltwater(a, tmp_path / "s.dat", sort=True)[1][:, 4].tolist()
            == [5000, 5000, 2000, 5000, 1000, 3000])


def test_depth_at_most_the_water(tmp_path):
    """Half of what is under water for the sides.

    Mutant: the factor taken before the depth of the water -> red (130 m)."""
    a = store(tmp_path / "a.nc", berg_draft=[[260, 260]] * 2, berg_water_depth=[[250, 250], [0, 0]],
              berg_melt_basal=[[0, 1]] * 2, berg_melt_side=[[0, 1]] * 2)
    assert meltwater(a, tmp_path / "w.dat")[1][:, 2].tolist() == [250, 125, 260, 130]


def test_melted_berg(tmp_path, capsys):
    """The draft of the record before; without one the water starts at the surface.  The water of
    the waves starts there in any case and is not counted.

    Mutant: the seeds of the waves counted too -> red."""
    a = store(tmp_path / "a.nc", berg_draft=[[80, 0], [0, 0]], berg_melt_basal=[[1, 6], [4, 4]],
              berg_melt_erosion=[[0, 0], [5, 5]])
    result, r = meltwater(a, tmp_path / "w.dat")
    assert r[:, 2].tolist() == [80, 80, 0, 0] and r[:, 4].tolist() == [5000, 1000, 4000, 5000]
    assert result["stores"][0]["no_draft"] == 1
    assert "  1 seeds start at the surface: no record shows the draft of their berg\n" in (
        capsys.readouterr().out)


def test_mass_of_the_fragments(tmp_path, capsys):
    """The mass that broke off against the mass that the runs of the fragments released, in kg over
    all stores (the shards of a run count together).  A berg that reached its maximum age has no
    value in the last record, and what it lost before counts.  A fragment released at the last
    record or later is in no record.

    Mutants: no comparison; the bergs that a run never released (fill value) counted; one mass
    quantum for all runs; the losses of the last record alone; the fragments of the steps after the
    last record counted -> red."""
    a = [store(tmp_path / "a0.nc", berg_calved=[[2, 4], [3, None]], berg_melt_basal=[[1, 2]] * 2),
         store(tmp_path / "a1.nc", berg_calved=[2, 13], berg_melt_basal=[1, 2])]

    def said(name, *released, q=(1000.0, 1000.0), release=0.0):
        b = [store(tmp_path / f"{name}{k}.nc", drop=["berg_calved"], berg_melt_basal=[1, 2],
                   released=n, q=q[k], release=release if k else 0.0)
             for k, n in enumerate(released)]
        meltwater(a + b, tmp_path / f"{name}.dat")
        return [x for x in capsys.readouterr().out.splitlines() if "broke" in x]

    assert said("same", 12, 8) == ["broken off and released again as fragments: 20000 kg"]
    assert said("half", 12, 16, q=(1000.0, 500.0)) == [
        "broken off and released again as fragments: 20000 kg"]
    text = ("warning: 20000 kg broke off the bergs, but the runs of the fragments released 15000 "
            "kg (-25 %) in their records: check their rho_berg, mass_quantum_kg, scale (column 10) "
            "and time.n_steps (a multiple of numerics.output_freq); every store without breakup "
            "counts as such a run")
    assert said("less", 12, 3) == [text]
    assert said("late", 15, FILL) == [text]
    assert said("last", 15, 5, release=2.0) == [text]
    assert said("none") == ["warning: 20000 kg broke off the bergs, and no store of a run of the "
                            "fragments is given: their meltwater is missing"]


@pytest.mark.parametrize("single", [False, True])
def test_ice_that_is_left(tmp_path, capsys, single):
    """Exact also with masses in float32, and with a berg that reached its maximum age.

    Mutant: the ice from ``berg_mass`` of the last record -> red."""
    a = store(tmp_path / "a.nc", single=single, released=123456789, berg_calved=[[0, 7], [2, None]],
              berg_melt_basal=[[1, 2], [3, None]], berg_melt_side=[[0, 1], [0, None]],
              berg_mass=[[1.23456788e11, 1.23456779e11], [1.23456784e11, None]])
    meltwater(a, tmp_path / "w.dat")
    assert (f"  still ice at the last record: {2 * 123456789 - 15} of {2 * 123456789} quanta "
            "released\n") in capsys.readouterr().out


def test_note_on_the_start(tmp_path, capsys):
    """The next run normally starts with the run of the store, one interval before its first record.

    Mutants: the first record taken as the start; the first store alone looked at -> red."""
    a = store(tmp_path / "a.nc", berg_calved=[0, 0, 5])
    fragments(a, tmp_path / "1.dat")
    assert "note: " not in capsys.readouterr().out
    for k, (start, days) in enumerate((("2017-01-01", "365 days before"),
                                       ("2018-01-02T12:00", "1.5 days after"))):
        fragments(a, tmp_path / f"n{k}.dat", start=start)
        assert (f"note: --start {start} is {days} the start of the run in {a}, "
                "2018-01-01T00:00:00; all seeds are misplaced in time unless the next run really "
                "starts there\n") in capsys.readouterr().out
    one = store(tmp_path / "one.nc", berg_calved=[[5]])         # one record: no start to compare
    fragments([one, a], tmp_path / "o.dat", start="2017-01-01")
    assert f"note: --start 2017-01-01 is 365 days before the start of the run in {a}, " in (
        capsys.readouterr().out)


def test_sources(tmp_path, capsys):
    a = store(tmp_path / "a.nc", berg_melt_basal=[4, 11], berg_melt_side=[0, 3],
              berg_melt_erosion=[7, 7])
    line = ["meltwater", str(a), "--output", str(tmp_path / "w.dat"), "--start", "2018-01-01",
            "--dt", "21600", "--mass", "5e3", "--sources"]
    assert tool.main(line + ["side,base"]) == 0
    assert rows(tmp_path / "w.dat")[:, 4].tolist() == [5000, 5000, 1000, 3000]
    assert "left out by --sources: waves\n" in capsys.readouterr().out
    for bad in ("base,plume", "base,base"):
        refused(tmp_path, meltwater, a, f"--sources: {bad}; valid: one or more of base,side,waves, "
                "each once", sources=bad.split(","))


def test_two_stores(tmp_path):
    """Stores with quanta of 1000 and 500 kg: the same mass per particle, exact in each."""
    a = store(tmp_path / "a.nc", berg_melt_basal=[4, 11])
    b = store(tmp_path / "b.nc", berg_melt_basal=[4, 13], q=500.0)
    result, r = meltwater([a, b], tmp_path / "w.dat")
    assert r[:, 4].tolist() == [5000, 5000, 1000, 5000, 1500]
    assert [s["sources"]["base"]["in_seeds"] for s in result["stores"]] == [11, 13]
    refused(tmp_path, meltwater, [b, a], "--mass: 1500 kg is not a whole number of the mass "
            f"quanta of {a}; valid: a multiple of 1000 kg", mass=1500.0)


@pytest.mark.parametrize("command", [fragments, meltwater])
def test_count_before_writing(tmp_path, capsys, command):
    """The printed number is that of the rows; above the limit nothing is written, and the proposed
    ``--mass`` fits."""
    a = fleet_store(tmp_path / "a.nc")
    result, r = command(a, tmp_path / "w.dat", mass=1000.0)
    n = len(r)
    assert result["count"] == n and f"\n{n} seeds\n" in capsys.readouterr().out
    assert len(command(a, tmp_path / "v.dat", mass=1000.0, max_particles=n)[1]) == n
    limit = 100 if command is meltwater else 40
    with pytest.raises(ValueError) as caught:
        command(a, tmp_path / "x.dat", mass=1000.0, max_particles=limit)
    text = str(caught.value)
    assert text.startswith(f"--max-particles: {n} seeds, more than {limit}; valid: --max-particles "
                           f"{n} or more, or --mass ")
    assert not (tmp_path / "x.dat").exists()
    mass = float(text.split("--mass ")[1].split()[0])
    assert 0 < len(command(a, tmp_path / "x.dat", mass=mass, max_particles=limit)[1]) <= limit
    with pytest.raises(ValueError, match=rf"valid: --max-particles {n} or more$"):
        command(a, tmp_path / "y.dat", mass=1000.0, max_particles=5)


def test_far_too_many(tmp_path):
    """A mass much too small is refused by the count, without building the rows.

    Mutant: the rows built first -> red (out of memory)."""
    a = store(tmp_path / "a.nc", berg_melt_basal=[0, 10 ** 13])
    refused(tmp_path, meltwater, a, "--max-particles: 10000000000000 seeds, more than 2000000; "
            "valid: --max-particles 10000000000000 or more, or --mass 5000003000 (kg), with which "
            "they fit", mass=1000.0)


def test_no_melt_refused(tmp_path):
    a = store(tmp_path / "a.nc", attrs={"iceberg_decay": "off"})
    refused(tmp_path, meltwater, a, f"{a}: its bergs do not melt (decay: false); valid: a run with "
            "decay: true")


# ---------------------------------------------------------------------------
# Stores of a run
# ---------------------------------------------------------------------------

#: large bergs in open water, one of them released after two days, and one that melts out
BERGS = [ic.row(-50.6, -65.0, 6000, 3000, 250), ic.row(-49.9, -64.5, 3000, 2000, 200),
         ic.row(-50.4, -64.4, 14, 11, 10, scale=500),
         ic.row(-51.2, -64.2, 5000, 4000, 230, release=2 * DAY)]
EPOCH = "2005-01-01"


@pytest.fixture(scope="module")
def run_a(tmp_path_factory):
    """Eight days of breakup and melt with a record per day, in one job."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.getbasetemp() / "iceberg_drivers"))
        folder = tmp_path_factory.mktemp("a")
        kw = dict(seeds=BERGS, output="out.zarr", numerics={"output_freq": 4},
                  berg={"breakup": "england2020", "seed": 7})
        cfg, sea, streams = ic.fleet(folder, **kw)
        oc.quietly(lambda: rh.uncut(cfg))
        yield SimpleNamespace(folder=folder, cfg=cfg, sea=sea, streams=streams, kw=kw,
                              store=folder / "out.zarr", t=ic.read(folder / "out.zarr"))


def test_a_run(run_a, tmp_path):
    """The rows against the variables of the store, one by one."""
    t = run_a.t
    result, r = fragments(run_a.store, tmp_path / "f.dat", start=EPOCH)
    expect = []
    for i in range(len(BERGS)):
        before = 0
        for j in range(t["time"].size):
            now = t["berg_calved"][i, j]
            if now != FILL and now > before:
                expect.append((t["lon"][i, j], t["lat"][i, j], 0.0, DAY * (j + 1),
                               1000.0 * (now - before), t["berg_thickness"][i, j]))
                before = now
    assert len(expect) > 10
    np.testing.assert_array_equal(r[:, [0, 1, 2, 3, 4, 8]], expect)
    l = tool.fragment_length(r[:, 8], E, 1025.0)
    np.testing.assert_array_equal(r[:, 6:8], np.column_stack([3 * l, l]))
    assert result["stores"][0]["calved"] == t["berg_calved"][:, -1].sum()
    result, r = meltwater(run_a.store, tmp_path / "w.dat", start=EPOCH, mass=1e9)
    melted = sum(int(t[name][:, -1].sum()) for name in ic.MELTS)
    assert r[:, 4].sum() == 1000.0 * melted and (t["status"][2] == ic.RETIRED).any()


def test_run_b(run_a, tmp_path):
    """The next run takes the file: each fragment waits, then drifts with the mass that the store of
    the first run counted.  The water of both runs is their melt."""
    result, r = fragments(run_a.store, tmp_path / "f.dat", start=EPOCH, mass=2e10)
    steps = result["n_steps"]
    cfg = ic.berg_config(tmp_path, run_a.sea, tmp_path / "f.dat", run_a.streams, dt=ic.FLEET_DT,
                         n_steps=steps + 2)
    t = ic.run(cfg)
    np.testing.assert_array_equal(t["berg_q0"] * 1000.0, r[:, 4])
    assert t["berg_q0"].sum() == run_a.t["berg_calved"][:, -1].sum()
    step = np.rint(r[:, 3] / ic.FLEET_DT).astype(int)
    assert step.max() == steps - 1
    record = np.arange(steps + 2)
    np.testing.assert_array_equal(t["status"] == NOT_RELEASED, record < step[:, None])
    assert (t["status"][np.arange(len(r)), step] == SURFACED).all()
    result, w = meltwater([run_a.store, tmp_path / "out.nc"], tmp_path / "w.dat", start=EPOCH,
                          mass=1e9)
    melted = [sum(int(x[name][:, -1].sum()) for name in ic.MELTS) for x in (run_a.t, t)]
    assert [sum(s["in_seeds"] for s in info["sources"].values())
            for info in result["stores"]] == melted
    assert math.fsum(w[:, 4]) == 1000.0 * sum(melted)


def test_discrete_mode_on_daily_means(tmp_path, tmp_path_factory, monkeypatch):
    """``temporal_interp: false`` on daily means: the ``start_date`` is the stamp of the first
    mean (2005-01-02 00:00), and both runs start in the middle of its window, 12:00 of 1 January,
    which ``--start`` takes; a fragment of record ``g`` of run A is released at step ``g + 1`` of
    run B, whose instant is that of the record.  From the ``start_date`` itself the records are not
    on the step grid.

    Mutant: a release time off the step grid accepted -> red."""
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.getbasetemp() / "iceberg_drivers"))
    recs = np.arange(0.0, 8.1, 0.25)
    sea = ic.ocean(tmp_path, days=np.arange(1.0, 8.0), u=0.1)
    streams = {"atmos": ic.wind(tmp_path, recs, 8.0, 0.0),
               "ice": ic.ice(tmp_path, sea, recs, 0.1, 0.0, 0.0, 0.1)}
    kw = dict(dt=DAY, n_steps=4, numerics={"temporal_interp": False},
              data={"time_averaging": "mean"}, time={"start_date": "2005-01-02"})
    a = ic.run(ic.berg_config(tmp_path / "a", sea, ic.BIG, streams,
                              berg={"breakup": "england2020", "seed": 7}, **kw))
    store_a = tmp_path / "a" / "out.nc"
    result, r = fragments(store_a, tmp_path / "f.dat", start=f"{EPOCH}T12:00", dt=DAY, mass=2e10)
    step = np.rint(r[:, 3] / DAY).astype(int)
    lost = np.diff(a["berg_calved"], axis=1, prepend=0) > 0
    assert len(r) and set(step) <= set(np.nonzero(lost)[1] + 1)
    np.testing.assert_array_equal(r[:, 3], step * DAY)
    kw["n_steps"] = result["n_steps"] + 1
    b = ic.run(ic.berg_config(tmp_path / "b", sea, tmp_path / "f.dat", streams, **kw))
    np.testing.assert_array_equal(b["status"] == NOT_RELEASED,
                                  np.arange(kw["n_steps"]) < step[:, None])
    np.testing.assert_array_equal(b["time"][step] - DAY, a["time"][step - 1])
    with pytest.raises(ValueError, match=r"--dt: the record .* is \d+\.5 steps of 86400 s after "
                                         r"--start 2005-01-02; valid: "):
        fragments(store_a, tmp_path / "no.dat", start="2005-01-02", dt=DAY)


def same_rows(run_a, stores, folder):
    for command in (fragments, meltwater):
        want = command(run_a.store, folder / "x.dat", start=EPOCH, mass=1e9, force=True)[1]
        got = command(stores, folder / "x.dat", start=EPOCH, mass=1e9, force=True)[1]
        np.testing.assert_array_equal(got, want)


def test_resumed(run_a, tmp_path):
    """The store of a run in two jobs gives the rows of the run in one job."""
    cfg = ic.fleet(tmp_path, run_a.sea, run_a.streams, **run_a.kw)[0]
    codes = []
    oc.quietly(lambda: codes.extend(rh.jobs(cfg, (13,))))
    assert codes == [75, 0]
    same_rows(run_a, tmp_path / "out.zarr", tmp_path)


def test_sharded(run_a, tmp_path):
    """So do the merged store of the shards, and the shards one after the other."""
    parts = [p.parent / "out.zarr" for p in oc.split(run_a.cfg, tmp_path / "shards", 2)]
    for part in parts:
        code, text = oc.kelp("run", part.parent / "config.yaml")
        assert code == 0, text
    merged = tmp_path / "merged.zarr"
    oc.quietly(lambda: oc.utils("concat_trajectories").main([str(merged), *map(str, parts)]))
    same_rows(run_a, merged, tmp_path)
    same_rows(run_a, parts, tmp_path)
