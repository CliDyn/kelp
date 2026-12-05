"""Helpers for end-to-end resume and wall-budget tests.

- :func:`jobs`: run the CLI ``kelp run <cfg> --resume --max-wall 600m`` until
  exit code 0, cutting at the named global steps;
- :func:`uncut`: run the CLI to completion without cuts;
- :func:`assert_runs_equal`: compare two run directories bit for bit
  (trajectory store, statistics store and final restart);
- :func:`move_outputs`: move a run's generated stores and restart to another
  directory so a second run can execute from the same inputs.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from tests._bitwise import assert_bitwise
from tests.test_statistics_format2_chain import assert_content_equal


def jobs(cfg_yaml, cuts: Iterable[int], *, extra: Sequence[str] = ()) -> List[int]:
    """Run ``kelp run <cfg> --resume --max-wall 600m`` until exit code 0.

    ``kelp.resume.WallBudget.should_stop`` is patched for the duration of the
    sequence to stop after every global step in ``cuts``.  Returns the list of
    CLI exit codes (75 for each cut job, 0 for the final job).
    """
    import kelp.resume
    from kelp.cli.main import main

    cut_set = {int(c) for c in cuts}
    orig = kelp.resume.WallBudget.should_stop
    kelp.resume.WallBudget.should_stop = lambda self, g: int(g) in cut_set
    rcs: List[int] = []
    limit = len(cut_set) + 4
    try:
        for _ in range(limit):
            rc = main(["run", str(cfg_yaml), "--resume", "--max-wall", "600m",
                       *[str(x) for x in extra]])
            rcs.append(int(rc))
            if rc == 0:
                return rcs
            if rc != kelp.resume.EXIT_BUDGET:
                raise AssertionError(f"unexpected exit code {rc} (rcs={rcs})")
        raise AssertionError(f"run did not finish in {limit} jobs (rcs={rcs})")
    finally:
        kelp.resume.WallBudget.should_stop = orig


def uncut(cfg_yaml, *, extra: Sequence[str] = ()) -> None:
    """Run ``kelp run <cfg> --resume --max-wall 600m`` without cuts (rc 0)."""
    rcs = jobs(cfg_yaml, (), extra=extra)
    assert rcs == [0], f"expected [0], got {rcs}"


def _norm(val):
    """Canonical representation of an attribute value for exact comparison."""
    if isinstance(val, np.ndarray):
        return ("arr", str(val.dtype), val.tobytes().hex())
    if isinstance(val, np.generic):
        return ("scalar", str(val.dtype), val.tobytes().hex())
    if isinstance(val, (list, tuple)):
        return [_norm(x) for x in val]
    if isinstance(val, float) and np.isnan(val):
        return "nan"
    return val


def read_store(path, skip_attrs: Sequence[str] = ()) -> Tuple[dict, dict]:
    """Read ``(global_attrs, {var_name: (var_attrs, raw_array, dims)})`` from a
    NetCDF or Zarr trajectory store or restart file."""
    path_str = str(path)
    skip = set(skip_attrs)
    out = {}
    if path_str.endswith(".zarr"):
        import zarr
        grp = zarr.open_group(path_str, mode="r")
        gattrs = {k: _norm(v) for k, v in dict(grp.attrs).items() if k not in skip}
        for name in grp.array_keys():
            arr = grp[name]
            raw_dims = getattr(arr.metadata, "dimension_names", None)
            dims = tuple(str(d) for d in raw_dims) if raw_dims is not None else ()
            out[name] = ({k: _norm(v) for k, v in dict(arr.attrs).items()},
                         np.asarray(arr[...]),
                         dims)
        return gattrs, out
    import netCDF4
    with netCDF4.Dataset(path_str, "r") as ds:
        gattrs = {k: _norm(ds.getncattr(k)) for k in ds.ncattrs() if k not in skip}
        for name, var in ds.variables.items():
            var.set_auto_maskandscale(False)
            out[name] = ({k: _norm(var.getncattr(k)) for k in var.ncattrs()},
                         np.array(var[...]),
                         tuple(str(d) for d in var.dimensions))
    return gattrs, out


def assert_stores_bitwise(got, want, *, skip_attrs: Sequence[str] = (),
                          label: str = "") -> None:
    """Assert two trajectory stores or restart files match bit for bit."""
    ga, va = read_store(got, skip_attrs)
    gb, vb = read_store(want, skip_attrs)
    assert ga == gb, f"{label}: global attrs differ"
    assert sorted(va) == sorted(vb), f"{label}: variables differ"
    for name in vb:
        assert va[name][0] == vb[name][0], f"{label}: attrs of {name} differ"
        assert va[name][2] == vb[name][2], (
            f"{label}: dims of {name} differ ({va[name][2]} != {vb[name][2]})"
        )
        assert_bitwise(va[name][1], vb[name][1], f"{label}.{name}" if label else name)


def _discover_outputs(directory: Path) -> Tuple[Optional[Path], Optional[Path], Optional[Path]]:
    """Locate ``(trajectory, statistics, restart)`` outputs in ``directory``."""
    traj: Optional[Path] = None
    stats: Optional[Path] = None
    restart: Optional[Path] = None
    for entry in sorted(directory.iterdir()):
        name = entry.name
        if name.endswith("_restart.nc"):
            restart = entry
        elif name.endswith("_stats.zarr"):
            stats = entry
        elif name.endswith(".zarr") or (name.endswith(".nc") and name.startswith("out")):
            traj = entry
    return traj, stats, restart


def move_outputs(src_dir: Path, dst_dir: Path,
                 paths: Optional[Sequence[Path]] = None) -> List[Path]:
    """Move output files and store directories from ``src_dir`` to ``dst_dir``."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    if paths is None:
        found = [p for p in _discover_outputs(src_dir) if p is not None]
    else:
        found = [Path(p) for p in paths if Path(p).exists()]
    moved: List[Path] = []
    for p in found:
        target = dst_dir / p.name
        shutil.move(str(p), str(target))
        moved.append(target)
    return moved


def _assert_nested_arrays_bitwise(got, want, prefix: str) -> None:
    """Recursively compare dicts of NumPy arrays bit for bit."""
    if isinstance(want, dict):
        assert isinstance(got, dict), f"{prefix}: expected dict, got {type(got)}"
        assert sorted(got) == sorted(want), f"{prefix}: keys differ"
        for k in want:
            _assert_nested_arrays_bitwise(got[k], want[k], f"{prefix}.{k}")
    else:
        assert_bitwise(np.asarray(got), np.asarray(want), prefix)


def _assert_restart_statistics_equal(got_restart: Path, want_restart: Path,
                                     label: str = "") -> None:
    """Compare decoded ``restart_statistics`` payloads (arrays bitwise; meta
    equal except ``generation`` and ``store_uuid``)."""
    from kelp.writers import load_restart

    ra = load_restart(str(got_restart))["statistics"]
    rb = load_restart(str(want_restart))["statistics"]
    if ra is None and rb is None:
        return
    assert ra is not None and rb is not None, f"{label}: statistics presence differs"
    meta_a = {k: v for k, v in ra["meta"].items() if k not in ("generation", "store_uuid")}
    meta_b = {k: v for k, v in rb["meta"].items() if k not in ("generation", "store_uuid")}
    assert meta_a == meta_b, f"{label}: restart_statistics meta differs"
    _assert_nested_arrays_bitwise(ra["arrays"], rb["arrays"],
                                  f"{label}.restart_statistics")


_VOLATILE_STATS_ROOT_ATTRS = frozenset({"store_uuid"})


def _assert_stats_group_attrs_equal(ga: dict, gb: dict, label: str = "") -> None:
    """Compare stable statistics root attributes and per-item dense group attributes."""
    ra = {k: _norm(v) for k, v in ga["root_attrs"].items()
          if k not in _VOLATILE_STATS_ROOT_ATTRS}
    rb = {k: _norm(v) for k, v in gb["root_attrs"].items()
          if k not in _VOLATILE_STATS_ROOT_ATTRS}
    assert ra == rb, f"{label}: statistics root_attrs differ"
    ia_map = ga["item_attrs"]
    ib_map = gb["item_attrs"]
    assert sorted(ia_map) == sorted(ib_map), f"{label}: statistics item_attrs keys differ"
    for item in sorted(ib_map):
        ia = {k: _norm(v) for k, v in ia_map[item].items()}
        ib = {k: _norm(v) for k, v in ib_map[item].items()}
        assert ia == ib, f"{label}: statistics item_attrs of {item!r} differ"


def assert_runs_equal(a_dir: Path, b_dir: Path, *,
                      traj_name: Optional[str] = None,
                      stats_name: Optional[str] = None,
                      restart_name: Optional[str] = None,
                      label: str = "") -> None:
    """Assert two run output directories match bit for bit.

    Checks:
    - trajectory store: all variables bitwise, dimension names, global and
      variable attributes equal;
    - statistics store: content equal (:func:`assert_content_equal`), record
      coverage equal, stable root and item group attributes equal, and only
      one complete generation left on disk;
    - final restart: all variables bitwise, dimension names, attributes equal
      except ``restart_statistics`` (its arrays bitwise; meta equal except
      ``generation`` and ``store_uuid``).
    """
    from kelp.statistics.store import complete_generations, read_generation

    a_dir, b_dir = Path(a_dir), Path(b_dir)
    ta, sa, ra = _discover_outputs(a_dir)
    tb, sb, rb = _discover_outputs(b_dir)
    if traj_name is not None:
        ta, tb = a_dir / traj_name, b_dir / traj_name
    if stats_name is not None:
        sa, sb = a_dir / stats_name, b_dir / stats_name
    if restart_name is not None:
        ra, rb = a_dir / restart_name, b_dir / restart_name

    assert (ta is not None) == (tb is not None), f"{label}: trajectory presence differs"
    if ta is not None and tb is not None:
        assert_stores_bitwise(ta, tb, label=f"{label}:traj" if label else "traj")

    assert (sa is not None) == (sb is not None), f"{label}: statistics presence differs"
    if sa is not None and sb is not None:
        gens_a = complete_generations(str(sa))
        assert len(gens_a) == 1, f"{label}: expected 1 complete generation, got {gens_a}"
        assert_content_equal(sa, sb, label=label or "stats")
        ga = read_generation(str(sa), gens_a[-1])
        gb = read_generation(str(sb), complete_generations(str(sb))[-1])
        assert ga["record"]["covered_steps"] == gb["record"]["covered_steps"], (
            f"{label}: covered_steps differ"
        )
        assert ga["record"]["coverage"] == gb["record"]["coverage"], (
            f"{label}: coverage differs"
        )
        _assert_stats_group_attrs_equal(ga, gb, label=label or "stats")

    assert (ra is not None) == (rb is not None), f"{label}: restart presence differs"
    if ra is not None and rb is not None:
        assert_stores_bitwise(ra, rb, skip_attrs=("restart_statistics",),
                              label=f"{label}:restart" if label else "restart")
        _assert_restart_statistics_equal(ra, rb, label=label or "restart")
