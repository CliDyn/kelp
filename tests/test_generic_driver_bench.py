"""The timing script of the generic RK driver (``benchmarks/generic_driver.py``).

A smoke run of each row at zoom 4 with a few thousand particles, two seed
orders and two thread counts, through the script's own entry point:

- every cell (seed order x threads) has every variant timed ``--repeats``
  times, with a median inside its interquartile range;
- the step takes the row's family (the fused reference or the unfused
  function), so the row measures what it names;
- before timing, the generic driver with the zero conformance term returns
  the bytes of today's step, and with the conformance term and its active
  latitude-longitude stream it moves the particles (the term is not lost);
- the first call of every variant is recorded once (compilation or cache
  load) and the add drivers' build time with it;
- the stop-rule flags of the fused rows are written (generic slower than the
  unfused function), and the unfused row writes its random/sorted ratio;
- the sorted seed order follows the NEST key of ``utils/sort_seeds.py``.

The FESOM2 row reads the mesh file of ``KELP_TEST_NATIVE_DATA`` and skips
without it; its code path runs here on a synthetic 2-D mesh.

Mutants (each turns a test here red): the term coefficient set to zero (no
movement), a non-zero "zero" term (bytes differ), the generic variants
called without ``terms`` (no family reached the generic driver), the sort key
dropped (order not sorted), the median taken as the mean, the random/sorted
ratios or a generic stop-rule flag left out of the result.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("healpy")
pytest.importorskip("zarr")

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("today", "unfused", "generic_zero", "generic_term")


@pytest.fixture(scope="module")
def bench():
    path = ROOT / "benchmarks" / "generic_driver.py"
    spec = importlib.util.spec_from_file_location("generic_driver_bench", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("generic_driver_bench")


def _argv(row, workdir, out, *, particles=3000):
    return ["--row", row, "--zoom", "4", "--particles", str(particles),
            "--seeds", "sorted", "random", "--threads", "1", "2", "--repeats", "3",
            "--workdir", str(workdir), "--out", str(out)]


def _check_result(res, row, family, repeats=3):
    assert res["row"] == row
    assert res["family"] == family
    assert res["checks"]["generic_zero_equals_today"] is True, res["checks"]
    assert res["checks"]["generic_term_moves"] is True, res["checks"]
    assert res["checks"]["generic_families"] == [family]
    assert set(res["first_call_s"]) == set(VARIANTS)
    assert res["add_drivers_build_s"] >= 0.0
    cells = {(c["seeds"], c["threads"]) for c in res["cells"]}
    assert cells == {("sorted", 1), ("sorted", 2), ("random", 1), ("random", 2)}
    for cell in res["cells"]:
        assert set(cell["step_s"]) == set(VARIANTS)
        for name, s in cell["step_s"].items():
            assert s["n"] == repeats, (name, s)
            assert 0.0 < s["q1"] <= s["median"] <= s["q3"], (name, s)
        assert cell["alive_after"]["today"] > 0
    return res


@pytest.mark.parametrize("row, family", [("3d_rk2_fused", "rk2_3d_bary_tinterp"),
                                         ("3d_rk4_unfused", "unfused")])
def test_row_end_to_end(bench, workdir, tmp_path, row, family):
    out = tmp_path / f"{row}.json"
    assert bench.main(_argv(row, workdir, out)) == 0
    res = _check_result(json.loads(out.read_text()), row, family)
    assert res["mesh"]["n_nodes"] > 0 and res["particles"] > 0
    if row == "3d_rk4_unfused":
        assert set(res["random_over_sorted"]) == {"1", "2"}
        for ratios in res["random_over_sorted"].values():
            assert set(ratios) == set(VARIANTS)
    else:
        for cell in res["cells"]:
            assert set(cell["slower_than_unfused"]) == {"generic_zero", "generic_term"}


def test_fesom2_path_on_a_synthetic_mesh(bench, tmp_path):
    """The FESOM2 row's fields, seeds and variants on a 2-D HEALPix dual mesh in the
    element layout (the leastsq family of the row)."""
    import healpy
    from kelp.core.mesh import apply_grid_hash_cell_rule, set_exact_nearest
    from kelp.readers.healpix import build_healpix_dual_mesh
    nside = 16
    lon, lat = healpy.pix2ang(nside, np.arange(12 * nside * nside), nest=True, lonlat=True)
    mesh = build_healpix_dual_mesh(nside, wet_mask=np.abs(lat) < 60.0)
    set_exact_nearest(mesh, True)
    apply_grid_hash_cell_rule(mesh, "occupancy")
    out = tmp_path / "fesom2.json"
    args = bench.parse_args(_argv("fesom2_rk4_fused", tmp_path, out, particles=2000))
    assert bench.run(args, mesh) == 0
    _check_result(json.loads(out.read_text()), "fesom2_rk4_fused", "rk4_2d_ls_tinterp")


_NATIVE = os.environ.get("KELP_TEST_NATIVE_DATA", "")


@pytest.mark.skipif(not (_NATIVE and Path(_NATIVE, "fesom.mesh.diag.nc").exists()),
                    reason="KELP_TEST_NATIVE_DATA (the FESOM2 CORE2 mesh file) not set")
def test_fesom2_row_on_the_core2_mesh(bench, tmp_path):
    out = tmp_path / "fesom2_core2.json"
    assert bench.main(_argv("fesom2_rk4_fused", tmp_path, out, particles=2000)) == 0
    res = _check_result(json.loads(out.read_text()), "fesom2_rk4_fused", "rk4_2d_ls_tinterp")
    assert res["mesh"]["n_nodes"] > 100_000


def test_sorted_order_follows_the_nest_key(bench):
    import healpy
    rng = np.random.default_rng(4)
    lon = rng.uniform(-180, 180, 5000)
    lat = rng.uniform(-70, 70, 5000)
    z = rng.uniform(10, 900, 5000)
    perm = bench.seed_order(lon, lat, z, "sorted")
    assert np.array_equal(np.sort(perm), np.arange(5000))
    pix = healpy.ang2pix(64, lon[perm], lat[perm], nest=True, lonlat=True)
    assert np.all(np.diff(pix) >= 0)
    same = np.diff(pix) == 0
    assert np.all(np.diff(z[perm])[same] >= 0)          # depth the secondary key
    assert np.array_equal(bench.seed_order(lon, lat, z, "random"), np.arange(5000))


def test_stats_median_and_iqr(bench):
    s = bench.stats([1.0, 2.0, 3.0, 4.0, 100.0])
    assert s["median"] == 3.0 and s["q1"] == 2.0 and s["q3"] == 4.0
    assert s["min"] == 1.0 and s["max"] == 100.0 and s["n"] == 5
