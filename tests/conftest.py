"""Ensure the kelp package is importable from tests.

Normally ``pip install -e .`` (editable install) handles this,
but the fallback below also lets the tests run on a clean checkout
without installation.
"""
import os
import sys
from pathlib import Path

# Cap numba's thread pool for the test suite. Must happen BEFORE numba is
# first imported (conftest runs before any test module). Numba's default is
# all logical CPUs — 256 on an HPC login node — and the per-call OpenMP
# fork/barrier+spin-wait on the tiny test arrays then dominates the runtime
# by an order of magnitude. setdefault → an explicit NUMBA_NUM_THREADS in
# the environment still wins.
os.environ.setdefault("NUMBA_NUM_THREADS", str(min(8, os.cpu_count() or 8)))

# Parallel runs (pytest-xdist, ``-n N``): every worker compiles into its own
# Numba cache directory. Two processes writing the same on-disk cache corrupt
# its index ("NRT_adapt_ndarray_to_python: 'descr' is NULL", stale callees).
# The worker id is in the environment before this file is imported.
_worker = os.environ.get("PYTEST_XDIST_WORKER")
if _worker:
    _base = os.environ.get("NUMBA_CACHE_DIR") or str(
        Path(__file__).resolve().parents[1] / ".tmp" / "numba")
    os.environ["NUMBA_CACHE_DIR"] = str(Path(_base) / _worker)

# tests/conftest.py is at repo/tests/, package source is at repo/src/kelp/.
_src = str(Path(__file__).resolve().parents[1] / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)


def pytest_collection_modifyitems(config, items):
    """Keep a part of the collected tests when the environment asks for one.

    ``KELP_TEST_CASES=k`` keeps the first ``k`` cases of each parametrized test
    function: every function runs, not every combination of its parameters.
    ``KELP_TEST_SHARD=i/n`` then keeps one of ``n`` parts: a test belongs to
    part ``crc32(file) % n``, so every job (and every xdist worker of a job)
    selects the same tests without a shared list, and a file stays whole: its
    tests share their compiled kernels.  Unset: every test runs.
    """
    cases, shard = os.environ.get("KELP_TEST_CASES"), os.environ.get("KELP_TEST_SHARD")
    kept = list(items)
    if cases:
        if not cases.isdigit() or int(cases) < 1:
            raise ValueError(f"KELP_TEST_CASES={cases!r}: expected a whole number >= 1")
        seen, first = {}, []
        for item in kept:
            function = item.nodeid.split("[", 1)[0]
            seen[function] = seen.get(function, 0) + 1
            if seen[function] <= int(cases):
                first.append(item)
        kept = first
    if shard:
        import zlib
        try:
            index, count = (int(x) for x in shard.split("/"))
        except ValueError:
            raise ValueError(f"KELP_TEST_SHARD={shard!r}: expected 'i/n', e.g. '0/3'") from None
        if count < 1 or not 0 <= index < count:
            raise ValueError(f"KELP_TEST_SHARD={shard!r}: need 0 <= i < n")
        kept = [item for item in kept if zlib.crc32(item.nodeid.split("::", 1)[0].encode()) % count == index]
    if len(kept) < len(items):
        chosen = {id(item) for item in kept}
        config.hook.pytest_deselected(items=[item for item in items if id(item) not in chosen])
        items[:] = kept
