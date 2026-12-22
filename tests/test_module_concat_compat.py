"""The particle-shard merge of trajectory stores written by runs with physics modules.

``utils/concat_trajectories.py`` merges the shards of one run only: shards whose
module settings differ (``modules_record``), whose modules keyed their random
draws by another seed (``modules_seeds``) or by another realization
(``modules_realization_id``) are refused before the merged store exists. Every
run goes through ``kelp run`` on the synthetic z-level case of
``tests/_column_runs``; the seeds are split by ``utils/split_seeds.py``.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import zarr

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "utils") not in sys.path:
    sys.path.insert(0, str(REPO / "utils"))

import concat_trajectories  # noqa: E402
import split_seeds  # noqa: E402

from tests import _column_runs as cr  # noqa: E402
from tests import _resume_helpers as rh  # noqa: E402

#: attributes of the merged store that differ from the uncut run by design
SKIP_ATTRS = ("kelp_run_record", "sharded_from")


def _quiet(fn, args):
    with contextlib.redirect_stdout(io.StringIO()):
        rc = fn([str(a) for a in args])
    assert rc in (0, None), rc


def _run(where: Path, case, seeds, modules, **kw) -> Path:
    from kelp.cli.main import main
    mesh, data = case
    cfg = cr.config(where, mesh, data, seeds=seeds, modules=modules, output="out.zarr",
                    n_steps=3, numerics={"dt": 600.0}, integrator="euler", **kw)
    _quiet(main, ["run", cfg])
    return cfg.parent


def _uniform(seed):
    """Buoyancy with a speed drawn per particle (uniform), keyed by ``seed``."""
    return {"buoyancy": {"w_sink": {"source": "uniform", "low": -0.01, "high": 0.01},
                         "seed": seed, "surface_outcome": "clamp_alive",
                         "bed_outcome": "clamp_alive"}}


def _band(top):
    """DVM toward the fixed band ``[top, top + 1]`` m (no random draw)."""
    return {"dvm": {"rule": "fixed_band", "w_down": 0.006, "w_up": 0.006,
                    "band": [top, top + 1.0]}}


@pytest.fixture
def case(tmp_path):
    return cr.zlevel_case(tmp_path / "fixture")


@pytest.fixture
def shard_seeds(tmp_path):
    """The two seed files of ``cr.SEEDS`` split by ``utils/split_seeds.py``."""
    src = tmp_path / "all_seeds.dat"
    src.write_text("".join(f"{lon} {lat} {z}\n" for lon, lat, z in cr.SEEDS))
    out = tmp_path / "split"
    _quiet(split_seeds.main, [src, "--shards", 2, "--outdir", out])
    files = sorted(out.glob("seeds_shard*.dat"))
    assert len(files) == 2, files
    return files


def _attrs(store: Path) -> dict:
    return dict(zarr.open_group(str(store), mode="r").attrs)


def _refused(tmp_path, parts, attr):
    merged = tmp_path / "merged.zarr"
    with pytest.raises(ValueError, match=rf"attr '{attr}' = .* differs from the first "
                                         r"shard's .* identical configurations") as err:
        concat_trajectories.main([str(merged), *map(str, parts)])
    assert not merged.exists(), "the merged store was created before the refusal"
    return str(err.value)


def test_matching_shards_equal_the_uncut_run(tmp_path, case, shard_seeds):
    """Control: shards of one stochastic buoyancy run (same seed, realization 0)
    merge to the uncut run bit for bit, the module attributes included."""
    whole = _run(tmp_path / "whole", case, cr.SEEDS, _uniform(11)) / "out.zarr"
    attrs = _attrs(whole)
    record = json.loads(attrs["modules_record"])
    assert "seed" not in record["buoyancy"]["config"]
    assert attrs["modules_seeds"] == "buoyancy:11"
    assert attrs["modules_realization_id"] == 0
    parts = [_run(tmp_path / f"p{k}", case, f, _uniform(11)) / "out.zarr"
             for k, f in enumerate(shard_seeds)]
    merged = tmp_path / "merged.zarr"
    concat_trajectories.main([str(merged), *map(str, parts)])
    rh.assert_stores_bitwise(merged, whole, skip_attrs=SKIP_ATTRS, label="shards")


def test_shards_of_another_module_seed_are_refused(tmp_path, case, shard_seeds):
    """``modules.buoyancy.seed`` 11 and 12: the shards' speeds are drawn from two
    streams. Mutant: ``modules_seeds`` not written (or not compared) -> red (the
    seed is not part of the compared record: merged)."""
    parts = [_run(tmp_path / f"p{k}", case, f, _uniform(11 + k)) / "out.zarr"
             for k, f in enumerate(shard_seeds)]
    msg = _refused(tmp_path, parts, "modules_seeds")
    assert "'buoyancy:12'" in msg and "'buoyancy:11'" in msg, msg


def test_shards_of_the_default_module_seed_are_refused(tmp_path, case, shard_seeds):
    """Buoyancy without its own seed draws with ``numerics.diffusion.seed`` (diffusion
    off): 3 and 4 are refused by the effective seed."""
    mods = {"buoyancy": {k: v for k, v in _uniform(0)["buoyancy"].items() if k != "seed"}}
    parts = [_run(tmp_path / f"p{k}", case, f, mods,
                  diffusion={"enabled": False, "seed": 3 + k}) / "out.zarr"
             for k, f in enumerate(shard_seeds)]
    msg = _refused(tmp_path, parts, "modules_seeds")
    assert "'buoyancy:4'" in msg and "'buoyancy:3'" in msg, msg


def test_shards_of_another_dvm_band_are_refused(tmp_path, case, shard_seeds):
    """DVM ``fixed_band`` toward [0, 1] m and [85, 86] m (same sub-steps, no random
    draw). Mutant: ``modules_record`` not written (or not compared) -> red."""
    parts = [_run(tmp_path / f"p{k}", case, f, _band(85.0 * k)) / "out.zarr"
             for k, f in enumerate(shard_seeds)]
    msg = _refused(tmp_path, parts, "modules_record")
    assert '"band":[85.0,86.0]' in msg and '"band":[0.0,1.0]' in msg, msg
    attrs = _attrs(parts[0])
    assert "modules_seeds" not in attrs and "modules_realization_id" not in attrs


def test_shards_of_two_realizations_are_refused(tmp_path, case, shard_seeds):
    """``time.num_runs: 2``, ``run_interval: 0``: realization 0 of one shard and
    realization 1 of the other draw different speeds. The same realization of
    both merges to the uncut run's. Mutant: ``modules_realization_id`` not
    written (or not compared) -> red."""
    mods = _uniform(11)
    mods["buoyancy"].update(bed_outcome="to_settled", surface_outcome="to_surfaced")
    runs = {"time_": {"num_runs": 2, "run_interval": 0}}
    whole = _run(tmp_path / "whole", case, cr.SEEDS, mods, **runs)
    parts = [_run(tmp_path / f"p{k}", case, f, mods, **runs) for k, f in enumerate(shard_seeds)]
    assert _attrs(whole / "out_r1.zarr")["modules_realization_id"] == 1
    msg = _refused(tmp_path, [p / f"out_r{k}.zarr" for k, p in enumerate(parts)],
                   "modules_realization_id")
    assert "= 1 differs" in msg and "shard's 0" in msg, msg
    for r in (0, 1):
        merged = tmp_path / f"merged_r{r}.zarr"
        concat_trajectories.main([str(merged), *(str(p / f"out_r{r}.zarr") for p in parts)])
        rh.assert_stores_bitwise(merged, whole / f"out_r{r}.zarr", skip_attrs=SKIP_ATTRS,
                                 label=f"realization {r}")


def test_independent_shards_may_differ_in_module_seed_only(tmp_path, case, shard_seeds):
    """``--independent-shards`` accepts other module seeds (as other diffusion seeds)
    and refuses one module seed over overlapping particle indices."""
    parts = [_run(tmp_path / f"p{k}", case, f, _uniform(11 + k)) / "out.zarr"
             for k, f in enumerate(shard_seeds)]
    merged = tmp_path / "merged.zarr"
    concat_trajectories.main([str(merged), "--independent-shards", *map(str, parts)])
    assert merged.exists()
    # one seed file run twice: the same particle indices, the same stream
    same = [_run(tmp_path / f"q{k}", case, shard_seeds[0], _uniform(11)) / "out.zarr"
            for k in range(2)]
    with pytest.raises(ValueError, match=r"use the same modules_seeds buoyancy:11 for "
                                         r"overlapping particle indices"):
        concat_trajectories.main([str(tmp_path / "same.zarr"), "--unordered",
                                  "--independent-shards", *map(str, same)])


def test_runs_without_modules_carry_no_module_attribute(tmp_path, case):
    """A run without a ``modules:`` section writes none of the new attributes, and
    a module run that draws no random number writes ``modules_record`` alone."""
    plain = _attrs(_run(tmp_path / "plain", case, cr.SEEDS, None) / "out.zarr")
    assert not [k for k in plain if k.startswith("modules")], sorted(plain)
    band = _attrs(_run(tmp_path / "band", case, cr.SEEDS, _band(10.0)) / "out.zarr")
    assert sorted(k for k in band if k.startswith("modules")) == ["modules", "modules_record"]
    record = json.loads(band["modules_record"])
    assert sorted(record) == ["dvm"] and record["dvm"]["config"]["band"] == [10.0, 11.0]
    assert np.isfinite(zarr.open_group(str(tmp_path / "band" / "out.zarr"), mode="r")["z"][:]).any()


def test_statistics_shards_of_another_module_setting_are_refused(tmp_path, case, shard_seeds):
    """``utils/concat_statistics.py`` refuses the same three mismatches through the
    compatibility record (``modules`` and ``run`` sections) and the stores'
    ``realization``; one realization of both shards merges."""
    import concat_statistics
    stats = {"grids": {"g": {"lonlat": {"lon": [4.0, 6.0, 0.5], "lat": [4.0, 6.0, 0.5]}}},
             "items": [{"name": "c", "type": "counts", "grid": "g", "by": ["cell"]}]}

    def merge(label, stores):
        out = tmp_path / f"{label}.zarr"
        _quiet(concat_statistics.main, ["--kind", "shards", out, *stores])
        return out

    def stores(tag, modules_of):
        return [_run(tmp_path / f"{tag}{k}", case, f, modules_of(k), statistics=stats)
                / "out_stats.zarr" for k, f in enumerate(shard_seeds)]

    with pytest.raises(ValueError, match=r"differ in modules\.buoyancy\.config\.seed \(12 and 11\)"):
        merge("seeds", stores("s", lambda k: _uniform(11 + k)))
    with pytest.raises(ValueError, match=r"differ in modules\.dvm\.config\.band\[0\] \(85\.0 and 0\.0\)"):
        merge("bands", stores("b", lambda k: _band(85.0 * k)))
    runs = {"time_": {"num_runs": 2, "run_interval": 0}}
    parts = [_run(tmp_path / f"r{k}", case, f, _uniform(11), statistics=stats, **runs)
             for k, f in enumerate(shard_seeds)]
    with pytest.raises(ValueError, match=r"differ in realization \(1 and 0\)"):
        merge("realizations", [parts[0] / "out_r0_stats.zarr", parts[1] / "out_r1_stats.zarr"])
    assert merge("same", [p / "out_r1_stats.zarr" for p in parts]).exists()
