"""An iceberg run gives the same bytes however it is made: in one job or cut into several, whole or
in shards, on one thread or more, one realization or two, in NetCDF or in Zarr, in double or in
single precision.

The run is the case with every event of ``tests/_iceberg_case.fleet`` (melt, a berg melted out,
capsize, grounding and refloating, the slide along a coast, the ice lock, a delayed release) with
a map of the melt.  Each test names the changes of the source that turn it red.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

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
def whole(tmp_path_factory):
    """The run in one job, and what it is made of."""
    folder = tmp_path_factory.mktemp("whole")
    cfg, sea, streams = ic.fleet(folder, statistics=MAP, output="out.zarr")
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
    return SimpleNamespace(folder=folder, cfg=cfg, sea=sea, streams=streams, store=store,
                           stats=stats, restart=restart, t=t)


def _again(whole, folder, **kw):
    """The configuration of the same run in another folder, on the same files."""
    return ic.fleet(folder, whole.sea, whole.streams, **{
        "statistics": MAP, "output": "out.zarr", "seeds": whole.folder / "seeds.dat", **kw})[0]


def _same(got, want, label):
    names = set(want) - {"log", "warnings"}
    assert names == set(got) - {"log", "warnings"}
    for name in sorted(names):
        assert_bitwise(got[name], want[name], f"{label}: {name}")


def test_resumed(whole, tmp_path):
    """Four jobs with cuts before the release of the last berg, while one is aground and after one
    has melted out: the trajectories, the melt map and the last restart are those of the run in one
    job, file by file.

    Mutants: ``berg_v0`` changed by a restart -> red; the count of the steps along the coast not
    taken from it -> red."""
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


def test_shards(whole, tmp_path):
    """Four shards of two bergs, merged: the trajectories and the melt map of the whole run."""
    from tests._gen_golden_stores import _shards_record_diffs
    from tests.test_modules_statuses_run import _stats_diff
    parts = oc.split(whole.cfg, tmp_path / "shards", 4)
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


def test_two_realizations(whole, tmp_path):
    """Each of two realizations, the second starting a day later, is the single run from its
    start."""
    kw = dict(statistics=None, output="out.nc", change=lambda doc: doc["time"].update(n_steps=16))
    ic.launch(_again(whole, tmp_path / "two", time={"num_runs": 2, "run_interval": 4}, **kw))
    singles = [ic.run(_again(whole, tmp_path / f"one{k}", time={"start_time_idx": 4 * k}, **kw))
               for k in range(2)]
    for k, single in enumerate(singles):
        got = ic.read(tmp_path / "two" / f"out_r{k}.nc")
        ic.check_every_record(got)
        _same(got, single, f"realization {k}")
    assert not np.array_equal(singles[0]["lon"], singles[1]["lon"])


def test_single_precision(whole, tmp_path):
    """``numerics.output_float32`` rounds the positions, the velocities and the sizes; the whole
    numbers stay exact, so the melted and the released quanta still add up."""
    path, _log, _said = ic.launch(_again(whole, tmp_path, output="out.nc",
                                         numerics={"output_float32": True}))
    t = ic.read(path)
    assert t["lon"].dtype == np.float32
    for name in ("status", "failure_reason", "berg_q0", *ic.MELTS, *ic.COUNTERS):
        assert_bitwise(t[name], whole.t[name], name)
    for name in ("lon", "lat", "vel_u", "vel_v"):
        assert_bitwise(t[name], whole.t[name].astype(np.float32), name)
    on = np.isin(t["status"], (SURFACED, SETTLED, RETIRED))
    left = t["berg_q0"][:, None] - sum(t[m] for m in ic.MELTS)
    np.testing.assert_allclose(t["berg_mass"][on], 1000.0 * left[on], rtol=1e-7)
