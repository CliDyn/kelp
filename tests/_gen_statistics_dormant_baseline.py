"""The dormant baseline of the in-run statistics.

Four ``run_tracking`` runs of ``tests/_stats_synth.case_2d_config`` WITHOUT a
``statistics:`` section, captured on the source before the statistics hook
existed: NetCDF and Zarr output, each with one realization and with two
(``num_runs=2, run_interval=2``), all with ``verbose=True`` and
``checkpoint_freq=2``.  For every output file the JSON holds the sorted
variable names with dims, dtype, shape and the SHA-256 of the decoded values
(the restart variables included), the global and per-variable attributes
without ``kelp_version``, and per run the printed lines with the temporary
directory replaced by ``<TMP>`` and every number of the timing parts (``…ms``,
the phase label, the ``(…s)`` durations of the mesh loading, the ``Timing:``
and ``Phases`` lines) replaced by ``#``.  It
also stores the environment fingerprint (``tests/_bitwise.env_fingerprint``)
and the engine version of the source that wrote it.

``tests/test_statistics_hook.py::test_dormant_matches_the_base_baseline``
re-runs the four runs on the current source and compares (the hashes only in
the environment of the fingerprint).

Regenerate only from a checkout of the source before the hook, as a plain
script from the repository root (not under pytest: the environment's
installed kelp of that checkout is imported, never this tree's ``src``)::

    python tests/_gen_statistics_dormant_baseline.py --kelp-src <that checkout>/src \\
        --write tests/data/statistics_dormant_baseline.json
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

if __name__ == "__main__":
    # CLI only: find the ``tests.*`` helpers (the repository root, not its
    # ``src``: kelp comes from the environment) and cap numba's threads like
    # tests/conftest.py, before numba loads.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    os.environ.setdefault("NUMBA_NUM_THREADS", str(min(8, os.cpu_count() or 8)))

import numpy as np  # noqa: E402

#: name -> (trajectory suffix, num_runs); two realizations use run_interval=2
CASES: Dict[str, Tuple[str, int]] = {
    "nc_1": (".nc", 1),
    "zarr_1": (".zarr", 1),
    "nc_2": (".nc", 2),
    "zarr_2": (".zarr", 2),
}
CHECKPOINT_FREQ = 2
_NUM = re.compile(r"\d+(?:\.\d+)?")
_MS = re.compile(r"\d+(?:\.\d+)?ms")
_PHASE = re.compile(r"\(io=[^)]*\)")
_SECONDS = re.compile(r"\(\d+(?:\.\d+)?s\)")


def _jsonable(v: Any) -> Any:
    """An attribute value as plain JSON (numpy scalars and arrays as Python values)."""
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray):
        return [_jsonable(x) for x in v.tolist()]
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return v


def read_file(path: str) -> Dict[str, Any]:
    """Every variable (dims, dtype, values) and attribute of a trajectory file.

    NetCDF through netCDF4 without masking or scaling (a masked value reads
    as the variable's fill value); Zarr through ``zarr.open_group`` (an
    unwritten value reads as the array's fill value).

    Returns
    -------
    dict
        ``{"vars": {name: {"dims": [...], "data": ndarray}}, "attrs": {...},
        "var_attrs": {name: {...}}}``.
    """
    out: Dict[str, Any] = {"vars": {}, "attrs": {}, "var_attrs": {}}
    if str(path).endswith(".zarr"):
        import zarr

        def walk(group, prefix):
            for k, v in group.attrs.items():
                out["attrs"][prefix + k] = _jsonable(v)
            for name, arr in group.arrays():
                key = prefix + name
                dims = list(arr.metadata.dimension_names or ())
                out["vars"][key] = {"dims": dims, "data": np.asarray(arr[...])}
                out["var_attrs"][key] = {k: _jsonable(v) for k, v in arr.attrs.items()}
            for name, sub in group.groups():
                walk(sub, prefix + name + "/")

        walk(zarr.open_group(str(path), mode="r"), "")
        return out
    import netCDF4

    def walk_nc(group, prefix):
        for k in group.ncattrs():
            out["attrs"][prefix + k] = _jsonable(group.getncattr(k))
        for name, var in group.variables.items():
            var.set_auto_maskandscale(False)
            key = prefix + name
            out["vars"][key] = {"dims": list(var.dimensions), "data": np.asarray(var[...])}
            out["var_attrs"][key] = {k: _jsonable(var.getncattr(k)) for k in var.ncattrs()}
        for name, sub in group.groups.items():
            walk_nc(sub, prefix + name + "/")

    with netCDF4.Dataset(str(path)) as nc:
        walk_nc(nc, "")
    return out


def _hash(a: np.ndarray) -> str:
    if a.dtype.kind in "OUS":
        blob = json.dumps(_jsonable(a), sort_keys=True).encode("utf-8")
    else:
        blob = np.ascontiguousarray(a).tobytes()
    return hashlib.sha256(blob).hexdigest()


def describe_file(path: str) -> Dict[str, Any]:
    """The baseline entry of one output file (see the module docstring)."""
    f = read_file(path)
    variables = {}
    for name in sorted(f["vars"]):
        v = f["vars"][name]
        a = v["data"]
        variables[name] = {"dims": v["dims"], "dtype": str(a.dtype),
                           "shape": list(a.shape), "sha256": _hash(a)}
    attrs = {k: v for k, v in sorted(f["attrs"].items()) if k != "kelp_version"}
    var_attrs = {n: dict(sorted(f["var_attrs"][n].items())) for n in sorted(f["var_attrs"])}
    return {"vars": variables, "attrs": attrs, "var_attrs": var_attrs}


def mask_stdout(text: str, tmp: str) -> str:
    """The printed lines without the temporary directory and the timing numbers."""
    for p in sorted({str(tmp), os.path.realpath(str(tmp))}, key=len, reverse=True):
        text = text.replace(p, "<TMP>")
    lines: List[str] = []
    for line in text.splitlines():
        if "Timing:" in line or "Phases" in line:
            line = _NUM.sub("#", line)
        else:
            line = _MS.sub("#ms", line)
            line = _SECONDS.sub("(#s)", line)
            line = _PHASE.sub(lambda m: _NUM.sub("#", m.group(0)), line)
        lines.append(line)
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def output_files(tmp: str, ext: str, num_runs: int) -> List[str]:
    """The trajectory files a case writes, in realization order."""
    if num_runs == 1:
        return [os.path.join(tmp, "out" + ext)]
    return [os.path.join(tmp, f"out_r{i}{ext}") for i in range(num_runs)]


def run_case(name: str, tmp: str) -> Dict[str, Any]:
    """Run one case in ``tmp`` (an empty directory); its baseline entry."""
    from kelp.tracking import run_tracking
    from tests._stats_synth import case_2d_config

    ext, num_runs = CASES[name]
    kw = {"num_runs": 2, "run_interval": 2} if num_runs == 2 else {}
    cfg = case_2d_config(tmp, ext=ext, **kw)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_tracking(cfg, verbose=True, checkpoint_freq=CHECKPOINT_FREQ)
    files = {os.path.basename(p): describe_file(p) for p in output_files(tmp, ext, num_runs)}
    return {"files": files, "stdout": mask_stdout(buf.getvalue(), tmp)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", required=True, metavar="JSON", help="the baseline file")
    ap.add_argument("--kelp-src", required=True, metavar="DIR",
                    help="the source tree the imported kelp must come from")
    ap.add_argument("--workdir", metavar="DIR", default=None,
                    help="parent of the temporary run directories (default: $TMPDIR)")
    args = ap.parse_args(argv)
    import kelp
    from kelp.tracking import _kelp_version
    from tests._bitwise import env_fingerprint

    src = os.path.realpath(args.kelp_src)
    here = os.path.realpath(kelp.__file__)
    if not here.startswith(src.rstrip(os.sep) + os.sep):
        print(f"refused: kelp is imported from {here}, not from {src}", file=sys.stderr)
        return 2
    cases = {}
    for name in CASES:
        with tempfile.TemporaryDirectory(prefix="kelp_dormant_", dir=args.workdir) as tmp:
            cases[name] = run_case(name, tmp)
    doc = {"kelp_version": _kelp_version(), "env": env_fingerprint(),
           "checkpoint_freq": CHECKPOINT_FREQ, "cases": cases}
    Path(args.write).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(f"wrote {args.write}: {len(cases)} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
