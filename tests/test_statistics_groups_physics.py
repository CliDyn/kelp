"""The two-pass groups workflow against what a run's physics adds to the release.

The second pass of ``statistics.groups`` checks the groups file against itself
through ``trajectory_key`` and, per job, ``t_g0_hex`` and
``release_fingerprint``.  Two inputs decide the trajectories beyond these:

* the seed columns a module's ``init_particles`` kernels read (a buoyancy
  ``w_sink: {source: seed_column, column: 7}``): their values enter the
  release fingerprint, in particle order and with their column numbers;
  runs reading none keep the fingerprint of the release alone;
* the realization: every groups file records the realization of its first
  pass (``realization``, from the store's root attribute of that name, format
  1 and 2 alike); when the second pass draws random numbers (diffusion,
  stochastic beaching, a module's random streams) the draws are keyed by the
  realization id, so it refuses another realization before any output.  A
  deterministic second pass does not check it.  The statistics stores carry
  no attribute of their own for this: they stay as they were.

Every run is a configured run through ``kelp run`` on the synthetic z-level
case of ``tests/_column_runs`` (a 3-D FESOM2 mesh of 5 x 5 nodes, 90 m deep).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import warnings
from pathlib import Path

import numpy as np
import pytest

from tests._info_refusal import refusal
from tests import _column_runs as cr

GRID = {"g": {"lonlat": {"lon": [4.0, 6.0, 0.5], "lat": [4.0, 6.0, 0.5]}}}
PASS1 = {"grids": GRID, "end_record": True,
         "items": [{"name": "c", "type": "counts", "grid": "g", "by": ["cell"]}]}


def _pass2(groups: Path) -> dict:
    return {"grids": GRID, "end_record": True,
            "groups": {"file": str(groups), "var": "group"},
            "items": [{"name": "c", "type": "counts", "grid": "g", "by": ["group", "cell"]}]}


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    wd = tmp_path_factory.mktemp("groups_physics")
    mesh, data = cr.zlevel_case(wd / "fixture")
    return wd, mesh, data


def _run(wd: Path, tag: str, mesh, data, *, seeds=cr.SEEDS, modules=None, diffusion=None,
         statistics=None, time_=None) -> Path:
    from kelp.cli.main import main
    cfg = cr.config(wd / tag, mesh, data, seeds=seeds, modules=modules, diffusion=diffusion,
                    output="out.zarr", statistics=statistics, n_steps=3,
                    numerics={"dt": 600.0}, integrator="euler", time_=time_)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rc = main(["run", str(cfg)])
    assert rc in (0, None), rc
    return cfg.parent


def _refused(wd: Path, tag: str, mesh, data, **kw) -> str:
    with refusal(ValueError) as info:
        _run(wd, tag, mesh, data, **kw)
    folder = wd / tag
    made = sorted(p.name for p in folder.iterdir() if p.name.startswith("out"))
    assert made == [], f"{tag}: refused run left {made}"
    return str(info.value)


def _store(folder: Path, name: str = "out_stats.zarr"):
    from kelp.statistics.read import open_statistics
    return open_statistics(str(folder / name))


def _groups_from(res, path: Path) -> np.ndarray:
    from kelp.statistics.analysis import write_groups
    end = res.table("_set")["end_status"].values
    write_groups(str(path), res, end)
    return end


def _file_attrs(path: Path) -> dict:
    import xarray as xr
    with xr.open_dataset(path) as ds:
        return dict(ds.attrs)


# --- the seed columns of the modules -------------------------------------------

SEED7 = {"buoyancy": {"w_sink": {"source": "seed_column", "column": 7},
                      "surface_outcome": "clamp_alive", "bed_outcome": "to_settled"}}


def _seeds7(sign: float):
    # columns 4-6: release step 0, weight 1, cluster 1; column 7: w_sink (m/s)
    return [(*s, 0, 1, 1, sign * 0.06 * (-1) ** i) for i, s in enumerate(cr.SEEDS)]


def test_seed_column_change_refused(case):
    """Pass 2 with column 7 sign-flipped (every particle's fate reversed) is
    refused before any output, and the message names the seed column; the
    pass 2 with the same column 7 is accepted and counts each group.

    Mutant: the release fingerprint without the seed columns (the base
    source): pass 2 is accepted with the reversed fates — red."""
    wd, mesh, data = case
    one = _run(wd, "seed7_one", mesh, data, seeds=_seeds7(1.0), modules=SEED7, statistics=PASS1)
    groups = wd / "seed7_groups.nc"
    end = _groups_from(_store(one), groups)
    assert len(set(end.tolist())) == 2                       # two fates: settled and alive
    msg = _refused(wd, "seed7_flipped", mesh, data, seeds=_seeds7(-1.0), modules=SEED7,
                   statistics=_pass2(groups))
    assert "release fingerprint" in msg and "seed column 7" in msg, msg
    ok = _run(wd, "seed7_same", mesh, data, seeds=_seeds7(1.0), modules=SEED7,
              statistics=_pass2(groups))
    two = _store(ok)
    assert two.table("_set")["end_status"].values.tolist() == end.tolist()
    c = two.items["c"]["count"]
    per_group = c.sum(dim=[d for d in c.dims if d != "group"]).values.tolist()
    assert sum(per_group) > 0 and len(per_group) == 2


def test_fingerprint_unchanged_without_seed_columns(case):
    """A module run that reads no seed column keeps the release fingerprint of
    the release alone: it equals the fingerprint of the run without modules on
    the same seeds; the run reading column 7 has another one.  The plain
    fingerprint is the SHA-256 of the four float64 arrays, as before."""
    from kelp.statistics.groups import release_fingerprint
    wd, mesh, data = case
    const = {"buoyancy": {"w_sink": {"source": "constant", "value": 0.001},
                          "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}}
    plain = _store(_run(wd, "fp_plain", mesh, data, seeds=_seeds7(1.0), statistics=PASS1))
    mod = _store(_run(wd, "fp_const", mesh, data, seeds=_seeds7(1.0), modules=const,
                      statistics=PASS1))
    col = _store(_run(wd, "fp_col7", mesh, data, seeds=_seeds7(1.0), modules=SEED7,
                      statistics=PASS1))
    assert plain.attrs["release_fingerprint"] == mod.attrs["release_fingerprint"]
    assert col.attrs["release_fingerprint"] != plain.attrs["release_fingerprint"]
    for res in (plain, mod, col):
        assert "random_draws" not in res.attrs
    rng = np.random.default_rng(3)
    a = [rng.normal(size=5) for _ in range(4)]
    want = hashlib.sha256(b"".join(np.ascontiguousarray(x, "<f8").tobytes() for x in a))
    assert release_fingerprint(*a) == want.hexdigest()
    assert release_fingerprint(*a, seed_columns={}) == want.hexdigest()
    one = release_fingerprint(*a, seed_columns={7: a[0]})
    assert one != want.hexdigest()
    assert one != release_fingerprint(*a, seed_columns={8: a[0]})   # the column number counts


# --- the realization of a random-drawing first pass ----------------------------

def _draw(**extra):
    return {"buoyancy": {"w_sink": {"source": "uniform", "low": -0.01, "high": 0.01},
                         "seed": 11, "surface_outcome": "to_surfaced",
                         "bed_outcome": "to_settled", **extra}}


DEEP = [(x, y, 88.0) for x, y, _z in cr.SEEDS]
TWO = {"num_runs": 2, "run_interval": 0}


def test_module_draws_other_realization_refused(case):
    """The first pass of a module with random draws in two realizations
    (``run_interval: 0``, one clock origin): the realizations end differently;
    the groups of realization 0 carry ``realization = 0``; a second pass of
    the same two realizations is refused before any output, naming
    realization 1; groups of realization 1 are refused for realization 0.

    Mutant: no realization in the groups file (the base source): the second
    pass is accepted with the fates of realization 0 for realization 1 — red."""
    wd, mesh, data = case
    first = _run(wd, "draw1", mesh, data, seeds=DEEP, modules=_draw(), statistics=PASS1,
                 time_=TWO)
    r0, r1 = _store(first, "out_r0_stats.zarr"), _store(first, "out_r1_stats.zarr")
    e0 = r0.table("_set")["end_status"].values
    assert (e0 != r1.table("_set")["end_status"].values).any()     # the premise
    g0 = wd / "draw_groups_r0.nc"
    _groups_from(r0, g0)
    msg = _refused(wd, "draw2", mesh, data, seeds=DEEP, modules=_draw(),
                   statistics=_pass2(g0), time_=TWO)
    assert "realization 1" in msg and "realization 0 of the first pass" in msg, msg
    assert "time.num_runs: 1" in msg, msg
    assert "random_draws" not in r0.attrs and "random_draws" not in r1.attrs
    assert int(r1.attrs["realization"]) == 1
    assert int(_file_attrs(g0)["realization"]) == 0
    g1 = wd / "draw_groups_r1.nc"
    _groups_from(r1, g1)
    msg = _refused(wd, "draw2_r1", mesh, data, seeds=DEEP, modules=_draw(),
                   statistics=_pass2(g1), time_=TWO)
    assert "realization 0" in msg and "realization 1 of the first pass" in msg, msg


def test_module_draws_same_realization_accepted(case):
    """One realization in both passes: the groups of realization 0 are
    accepted, and pass 2 reproduces the fates of pass 1.  A groups file
    without the ``realization`` record (as an older KELP wrote it) is
    accepted with one warning that the realization is not checked."""
    import xarray as xr
    wd, mesh, data = case
    first = _run(wd, "same1", mesh, data, seeds=DEEP, modules=_draw(), statistics=PASS1)
    g = wd / "same_groups.nc"
    end = _groups_from(_store(first), g)
    second = _run(wd, "same2", mesh, data, seeds=DEEP, modules=_draw(), statistics=_pass2(g))
    assert _store(second).table("_set")["end_status"].values.tolist() == end.tolist()
    old = wd / "same_groups_unrecorded.nc"
    with xr.open_dataset(g) as ds:
        ds = ds.load()
    del ds.attrs["realization"]
    ds.to_netcdf(old)
    with pytest.warns(RuntimeWarning, match="realization is not checked"):
        _run(wd, "same2_unrecorded", mesh, data, seeds=DEEP, modules=_draw(),
             statistics=_pass2(old))


def test_diffusion_other_realization_refused(case):
    """Uniform horizontal diffusion without modules draws per realization too:
    realization 1 of the first pass ends elsewhere than realization 0, and
    groups of realization 0 are refused for realization 1; one realization in
    both passes is accepted.

    Mutant: the base source accepts the second pass — red."""
    wd, mesh, data = case
    diff = {"enabled": True, "scheme": "uniform", "kh_zonal": 200.0, "kh_meridional": 200.0,
            "seed": 7}
    first = _run(wd, "diff1", mesh, data, diffusion=diff, statistics=PASS1, time_=TWO)
    r0, r1 = _store(first, "out_r0_stats.zarr"), _store(first, "out_r1_stats.zarr")
    assert (r0.table("_set")["end_lon"].values != r1.table("_set")["end_lon"].values).all()
    g0 = wd / "diff_groups_r0.nc"
    _groups_from(r0, g0)
    msg = _refused(wd, "diff2", mesh, data, diffusion=diff, statistics=_pass2(g0), time_=TWO)
    assert "realization 1" in msg, msg
    one = _run(wd, "diff1_one", mesh, data, diffusion=diff, statistics=PASS1)
    g = wd / "diff_groups_one.nc"
    _groups_from(_store(one), g)
    _run(wd, "diff2_one", mesh, data, diffusion=diff, statistics=_pass2(g))


def test_deterministic_realizations_unchanged(case):
    """A deterministic module run (a fixed swimming band) in two realizations:
    no ``random_draws`` in the stores, the groups file records realization 0
    like every groups file, and the groups of realization 0 are accepted for
    both realizations of the second pass, as before."""
    wd, mesh, data = case
    band = {"dvm": {"rule": "fixed_band", "w_down": 0.006, "w_up": 0.006, "band": [0.0, 1.0]}}
    first = _run(wd, "det1", mesh, data, modules=band, statistics=PASS1, time_=TWO)
    r0 = _store(first, "out_r0_stats.zarr")
    assert "random_draws" not in r0.attrs
    g = wd / "det_groups.nc"
    end = _groups_from(r0, g)
    assert int(_file_attrs(g)["realization"]) == 0
    second = _run(wd, "det2", mesh, data, modules=band, statistics=_pass2(g), time_=TWO)
    for i in (0, 1):
        got = _store(second, f"out_r{i}_stats.zarr").table("_set")["end_status"].values
        assert got.tolist() == end.tolist()


# --- format-1 first passes ------------------------------------------------------

FMT1 = {"grids": GRID, "items": [{"name": "c", "type": "counts", "grid": "g", "by": ["cell"]}]}
FMT1_CROSS = {"items": [{"name": "x", "type": "crossings",
                         "lines": {"inline": [{"name": "m", "coords": [[5.0, 3.0], [5.0, 7.0]]}]},
                         "per_particle": True, "by": ["line", "direction"]}]}


def _final_status(folder: Path, name: str) -> np.ndarray:
    import zarr
    return np.asarray(zarr.open_group(str(folder / name), mode="r")["status"])[:, -1]


def test_format1_module_draws_other_realization_refused(case):
    """A format-1 first pass (``counts`` alone) of a module with random draws
    in two realizations: the store carries no ``random_draws``, the groups
    file of realization 0 still records ``realization = 0``, and a second pass
    of the same two realizations is refused before any output.

    Mutant: the realization recorded only from format-2 stores of
    random-drawing runs: the groups file has none and the second pass is
    accepted with one warning — red."""
    from kelp.statistics.analysis import write_groups
    wd, mesh, data = case
    first = _run(wd, "f1draw1", mesh, data, seeds=DEEP, modules=_draw(), statistics=FMT1,
                 time_=TWO)
    r0 = _store(first, "out_r0_stats.zarr")
    assert int(r0.attrs["kelp_statistics_format"]) == 1
    assert "random_draws" not in r0.attrs
    s0, s1 = _final_status(first, "out_r0.zarr"), _final_status(first, "out_r1.zarr")
    assert (s0 != s1).any()                                         # the premise
    g0 = wd / "f1draw_groups_r0.nc"
    write_groups(str(g0), r0, s0.astype(np.int32))
    msg = _refused(wd, "f1draw2", mesh, data, seeds=DEEP, modules=_draw(),
                   statistics=_pass2(g0), time_=TWO)
    assert "realization 1" in msg and "realization 0 of the first pass" in msg, msg
    assert int(_file_attrs(g0)["realization"]) == 0


def test_format1_diffusion_other_realization_refused(case):
    """A format-1 first pass (``crossings`` with ``per_particle``) of uniform
    diffusion without modules in two realizations: the store carries no
    ``random_draws``, the groups file records ``realization = 0``, and the
    second pass of two realizations is refused before any output; one
    realization in both passes is accepted.

    Mutant: the realization recorded only from format-2 stores of
    random-drawing runs — the second pass is accepted with a warning — red."""
    from kelp.statistics.analysis import write_groups
    wd, mesh, data = case
    diff = {"enabled": True, "scheme": "uniform", "kh_zonal": 200.0, "kh_meridional": 200.0,
            "seed": 7}
    first = _run(wd, "f1diff1", mesh, data, diffusion=diff, statistics=FMT1_CROSS, time_=TWO)
    r0, r1 = _store(first, "out_r0_stats.zarr"), _store(first, "out_r1_stats.zarr")
    assert int(r0.attrs["kelp_statistics_format"]) == 1
    assert "random_draws" not in r0.attrs and "random_draws" not in r1.attrs
    c0 = r0.table("x")["count"].values[:, 0]
    g0 = wd / "f1diff_groups_r0.nc"
    write_groups(str(g0), r0, (c0 > 0).astype(np.int32))
    msg = _refused(wd, "f1diff2", mesh, data, diffusion=diff, statistics=_pass2(g0), time_=TWO)
    assert "realization 1" in msg and "realization 0 of the first pass" in msg, msg
    assert int(_file_attrs(g0)["realization"]) == 0
    one = _run(wd, "f1diff1_one", mesh, data, diffusion=diff, statistics=FMT1_CROSS)
    g = wd / "f1diff_groups_one.nc"
    write_groups(str(g), _store(one), np.zeros(len(cr.SEEDS), dtype=np.int32))
    _run(wd, "f1diff2_one", mesh, data, diffusion=diff, statistics=_pass2(g))
