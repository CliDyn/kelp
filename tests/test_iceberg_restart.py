"""An iceberg run gives the same bytes however it is made: in one job or cut into several, whole or
in shards, on one thread or more, one realization or two, in NetCDF or in Zarr, in double or in
single precision.

The run is the case with every event of ``tests/_iceberg_case.fleet`` (melt, a berg melted out,
capsize, grounding and refloating, the slide along a coast, the ice lock, a delayed release) with
a map of the melt.  Some tests are made twice, without and with a breakup (with two large bergs
more).  Each test names the changes of the source that turn it red.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tests._info_refusal import refusal
from tests import _iceberg_case as ic
from tests import _oil_case as oc
from tests import _resume_helpers as rh
from tests._bitwise import assert_bitwise
from tests._iceberg_case import RETIRED, SETTLED, SURFACED

MAP = {"weights": {"property": "berg_dmelt", "quantum": 1000.0, "max": 1e10, "units": "kg"},
       "grids": {"g": {"lonlat": {"lon": [-55, -45, 1.0], "lat": [-70, -60, 1.0]}}},
       "items": [{"name": "melt", "type": "counts", "by": ["cell"], "grid": "g", "weighted": True,
                  "status": ["surfaced", "settled", "retired"]}]}


@pytest.fixture(scope="module", autouse=True)
def _drivers(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.getbasetemp() / "iceberg_drivers"))
        yield


@pytest.fixture(scope="module")
def whole(request, tmp_path_factory):
    """The run in one job, and what it is made of; with the parameter of ``ic.BREAKS``, without a
    breakup where none is given."""
    berg = getattr(request, "param", None)
    folder = tmp_path_factory.mktemp("whole")
    cfg, sea, streams = ic.fleet(folder, statistics=MAP, output="out.zarr", berg=berg,
                                 seeds=ic.FLEET + ic.BIG if berg else ic.FLEET)
    oc.quietly(lambda: rh.uncut(cfg))
    store, stats, restart = rh._discover_outputs(folder)
    t = ic.read(store)
    ic.check_every_record(t)
    # the case holds what the tests are about
    status = t["status"]
    assert (status[4] == RETIRED).any() and (status[4] == SURFACED).any()
    assert t["berg_n_grounded"][2] >= 2 and t["berg_n_refloated"][2] >= 2
    assert (status[3] == SETTLED).all() and t["berg_n_capsized"][5] and t["berg_n_slid"][6]
    assert (status[7] == ic.NOT_RELEASED).sum() == 8
    assert ("berg_calved" in t) == (berg is not None)
    if berg:
        # the berg in dense ice breaks by its foot only, which the waves cut there slowly
        assert (t["berg_calved"][-2:, -1] > 0).tolist() == [True, berg["breakup"] == "huth2022"]
    return SimpleNamespace(folder=folder, cfg=cfg, sea=sea, streams=streams, store=store,
                           stats=stats, restart=restart, t=t, berg=berg)


def _again(whole, folder, **kw):
    """The configuration of the same run in another folder, on the same files."""
    return ic.fleet(folder, whole.sea, whole.streams, **{
        "statistics": MAP, "output": "out.zarr", "seeds": whole.folder / "seeds.dat",
        "berg": whole.berg, **kw})[0]


def _same(got, want, label):
    names = set(want) - {"log", "warnings"}
    assert names == set(got) - {"log", "warnings"}
    for name in sorted(names):
        assert_bitwise(got[name], want[name], f"{label}: {name}")


@pytest.mark.chain
@pytest.mark.parametrize("whole", ic.BREAKS, indirect=True)
def test_resumed(whole, tmp_path):
    """Four jobs with cuts before the release of the last berg, while one is aground and after one
    has melted out: the trajectories, the melt map and the last restart are those of the run in one
    job, file by file.

    Mutants: ``berg_v0`` changed by a restart -> red; the count of the steps along the coast not
    taken from it -> red; with a breakup, ``berg_calved`` not taken from it -> red."""
    cfg, cuts = _again(whole, tmp_path), (3, 13, 22)
    codes = []
    oc.quietly(lambda: codes.extend(rh.jobs(cfg, cuts)))
    assert codes == [75] * len(cuts) + [0]
    rh.assert_runs_equal(tmp_path, whole.folder, label=f"cut at {cuts}")


def test_stopped_on_the_grid(whole, tmp_path):
    """``kelp run --resume --stop-every 12``: three jobs, the same files."""
    cfg = _again(whole, tmp_path)
    codes = [oc.kelp("run", cfg, "--resume", "--stop-every", 12)[0] for _ in range(3)]
    assert codes == [75, 75, 0]
    rh.assert_runs_equal(tmp_path, whole.folder, label="stop-every")


def test_another_law_of_the_basal_melt(whole, tmp_path):
    """A job with the three equations stopped after 12 of 32 steps goes on with the same settings
    only: another law, background speed, factor or transfer of heat is refused with the name of a
    key, and what the first job wrote stays.  Its two jobs, and its two shards, give the bytes of
    the run in one job, whose base melts at another rate than with the law of Weeks and Campbell.

    Mutant: ``slip_background`` left out of the canonical configuration -> red."""
    law = {"basal_law": "three_equation", "slip_background": 0.03, "side_factor": 1.5}
    kw = dict(statistics=None, berg=law)
    one = _again(whole, tmp_path / "one", **kw)
    oc.quietly(lambda: rh.uncut(one))
    want = ic.read(tmp_path / "one" / "out.zarr")
    ic.check_every_record(want)
    assert (want["berg_melt_basal"][:, -1] != whole.t["berg_melt_basal"][:, -1]).all()

    two = tmp_path / "two"
    cfg = _again(whole, two, **kw)
    assert oc.kelp("run", cfg, "--resume", "--stop-every", 12)[0] == 75
    # the record names the first key that differs, in alphabetical order: with another law the gate
    for key, value, named in (("basal_law", "weeks_campbell1973", "basal_gate"),
                              ("slip_background", 0.05, "slip_background"),
                              ("side_factor", 1.0, "side_factor"),
                              ("heat_transfer", 2e-3, "heat_transfer")):
        _again(whole, two, **{**kw, "berg": {**law, key: value}})
        with refusal(ValueError, match=rf" at modules\.iceberg\.config\.{named}: "):
            oc.kelp("run", cfg, "--resume")
    _again(whole, two, **kw)
    assert oc.kelp("run", cfg, "--resume")[0] == 0
    rh.assert_runs_equal(two, tmp_path / "one", label="three equations, stopped at 12")

    parts = oc.split(one, tmp_path / "shards", 2)
    for part in parts:
        code, text = oc.kelp("run", part)
        assert code == 0, text
    oc.quietly(lambda: oc.utils("concat_trajectories").main(
        [str(tmp_path / "out.zarr"), *(str(p.parent / "out.zarr") for p in parts)]))
    _same(ic.read(tmp_path / "out.zarr"), want, "shards")


@pytest.mark.parametrize("whole", ic.BREAKS[1:], indirect=True)
def test_another_breakup(whole, tmp_path):
    """A job with a breakup stopped after 5 of 32 steps is not resumed with another value of a key
    of the breakup: the refusal names the key.

    Mutant: a key of the breakup left out of the canonical configuration -> red."""
    kw = dict(statistics=None)
    cfg = _again(whole, tmp_path, **kw)
    assert oc.kelp("run", cfg, "--resume", "--stop-every", 5)[0] == 75
    if whole.berg == ic.BREAK:
        other = [("breakup", {"breakup": "huth2022"}),
                 ("breakup_youngs_modulus", {**ic.BREAK, "breakup_youngs_modulus": 2e8}),
                 ("breakup_rate_per_day", {**ic.BREAK, "breakup_rate_per_day": 3.0}),
                 ("seed", {**ic.BREAK, "seed": 8})]
    else:
        other = [("breakup_yield_stress", {**whole.berg, "breakup_yield_stress": 2e5})]
    for key, berg in other:
        _again(whole, tmp_path, **kw, berg=berg)
        with refusal(ValueError, match=rf" at modules\.iceberg\.config\.{key}: "):
            oc.kelp("run", cfg, "--resume")


def test_another_limit_of_the_ice_lock(whole, tmp_path):
    """The second berg of the fleet, 900 m long, lies in dense ice; with a limit of 899.7 m the ice
    takes it along only after nine steps, when it is short enough.  A job stopped after 5 of 32
    steps goes on with the same limit only: another one, and none, are refused and what the first
    job wrote stays.  Its two jobs give the bytes of the run in one job.

    Mutant: the limit left out of the canonical configuration -> red."""
    kw = dict(statistics=None, berg={"lock_max_length_m": 899.7})
    one, two = tmp_path / "one", tmp_path / "two"
    first = _again(whole, one, **kw)
    oc.quietly(lambda: rh.uncut(first))
    t = ic.read(one / "out.zarr")
    ic.check_every_record(t)
    assert t["berg_length"][1, 7] > 899.7 > t["berg_length"][1, 8]
    assert 0 < t["berg_n_locked"][1] < whole.t["berg_n_locked"][1]

    cfg = _again(whole, two, **kw)
    assert oc.kelp("run", cfg, "--resume", "--stop-every", 5)[0] == 75
    for berg in ({"lock_max_length_m": 899.6}, {}):
        _again(whole, two, **{**kw, "berg": berg})
        with refusal(ValueError, match=r" at modules\.iceberg\.config\.lock_max_length_m: "):
            oc.kelp("run", cfg, "--resume")
    _again(whole, two, **kw)
    assert oc.kelp("run", cfg, "--resume")[0] == 0
    rh.assert_runs_equal(two, one, label="a limit of the ice lock, stopped at 5")


@pytest.mark.chain
@pytest.mark.parametrize("whole", ic.BREAKS, indirect=True)
def test_shards(whole, tmp_path):
    """Shards of two bergs (four, five with a breakup), merged: the trajectories and the melt map
    of the whole run.

    Mutant: the place of the berg in its shard taken for its number in the draw -> red."""
    from tests._gen_golden_stores import _shards_record_diffs
    from tests.test_modules_statuses_run import _stats_diff
    parts = oc.split(whole.cfg, tmp_path / "shards", len(whole.t["status"]) // 2)
    for cfg in parts:
        code, text = oc.kelp("run", cfg)
        assert code == 0, text
    folders = [cfg.parent for cfg in parts]
    oc.quietly(lambda: oc.utils("concat_trajectories").main(
        [str(tmp_path / "out.zarr"), *(str(f / "out.zarr") for f in folders)]))
    rh.assert_stores_bitwise(tmp_path / "out.zarr", whole.store, label="shards",
                             skip_attrs=("kelp_run_record", "sharded_from"))
    oc.quietly(lambda: oc.utils("concat_statistics").main(
        ["--kind", "shards", str(tmp_path / "out_stats.zarr"),
         *(str(f / "out_stats.zarr") for f in folders[::-1])]))
    diff = {}
    _stats_diff(whole.stats, tmp_path / "out_stats.zarr", diff)
    assert _shards_record_diffs(diff) == {}


@pytest.mark.parametrize("whole", ic.BREAKS, indirect=True)
def test_threads_and_formats(whole, tmp_path):
    """The run on one thread, written to NetCDF, holds the values of the run on all threads in
    Zarr."""
    import numba
    before = numba.get_num_threads()
    assert before > 1
    numba.set_num_threads(1)
    try:
        t = ic.run(_again(whole, tmp_path, output="out.nc"))
    finally:
        numba.set_num_threads(before)
    _same(t, whole.t, "one thread, NetCDF")


@pytest.mark.parametrize("whole", ic.BREAKS, indirect=True)
def test_two_realizations(whole, tmp_path):
    """Each of two realizations, the second starting a day later, is the single run from its
    start.  Where the pieces are drawn, the draws of the second are its own: its ``berg_calved`` is
    not that of the single run from its start.

    Mutant: the realization left out of the draw -> red."""
    kw = dict(statistics=None, output="out.nc", change=lambda doc: doc["time"].update(n_steps=16))
    ic.launch(_again(whole, tmp_path / "two", time={"num_runs": 2, "run_interval": 4}, **kw))
    singles = [ic.run(_again(whole, tmp_path / f"one{k}", time={"start_time_idx": 4 * k}, **kw))
               for k in range(2)]
    for k, single in enumerate(singles):
        got = ic.read(tmp_path / "two" / f"out_r{k}.nc")
        ic.check_every_record(got)
        if k and whole.berg == ic.BREAK:
            assert not np.array_equal(got["berg_calved"], single["berg_calved"])
        else:
            _same(got, single, f"realization {k}")
    assert not np.array_equal(singles[0]["lon"], singles[1]["lon"])


@pytest.mark.parametrize("whole", ic.BREAKS, indirect=True)
def test_single_precision(whole, tmp_path):
    """``numerics.output_float32`` rounds the positions, the velocities and the sizes; the whole
    numbers stay exact, so the melted and the released quanta still add up."""
    path, _log, _said = ic.launch(_again(whole, tmp_path, output="out.nc",
                                         numerics={"output_float32": True}))
    t = ic.read(path)
    assert t["lon"].dtype == np.float32
    gone = (*ic.MELTS, "berg_calved") if whole.berg else ic.MELTS
    for name in ("status", "failure_reason", "berg_q0", *gone, *ic.COUNTERS):
        assert_bitwise(t[name], whole.t[name], name)
    for name in ("lon", "lat", "vel_u", "vel_v"):
        assert_bitwise(t[name], whole.t[name].astype(np.float32), name)
    on = np.isin(t["status"], (SURFACED, SETTLED, RETIRED))
    left = t["berg_q0"][:, None] - sum(t[m] for m in gone)
    np.testing.assert_allclose(t["berg_mass"][on], 1000.0 * left[on], rtol=1e-7)


@pytest.mark.parametrize("whole", [ic.BREAKS[1]], indirect=True)
def test_shards_with_other_seeds_refused(whole, tmp_path):
    """Two shards whose numbers of pieces are drawn with the seeds 7 and 8 are not merged.

    Mutant: no random stream declared, so that ``modules_seeds`` is not written -> red."""
    def steps(doc):
        doc["time"]["n_steps"] = 4

    def seeded(k, doc):
        doc["modules"]["iceberg"]["seed"] = 7 + k
    one = _again(whole, tmp_path / "one", statistics=None, change=steps)
    parts = oc.split(one, tmp_path / "shards", 2, seeded)
    for part in parts:
        code, text = oc.kelp("run", part)
        assert code == 0, text
    with pytest.raises(ValueError, match="modules_seeds") as said:
        oc.quietly(lambda: oc.utils("concat_trajectories").main(
            [str(tmp_path / "out.zarr"), *(str(p.parent / "out.zarr") for p in parts)]))
    assert "iceberg:7" in str(said.value) and "iceberg:8" in str(said.value)
