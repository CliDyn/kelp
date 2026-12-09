#!/usr/bin/env python3
"""Merge in-run statistics stores: the shards of one run, the legs of one
particle set, or independent jobs of one experiment.

    python utils/concat_statistics.py --kind shards|legs|jobs OUT IN [IN ...]
        [--expected-particles N] [--manifest shards_meta.npz] [--force]
        [--chunk-rows N]

The merged store has the format of its inputs and equals the store of the
one run it stands for: dense arrays added on the union of their coordinate
values, event rows in canonical order, the end-of-store tables by each
item's rule.  Every check runs before anything is written; a refusal names
the input and the field.

- ``--kind shards``: the stores of the particle shards of one run, in any
  order.  They must agree in configuration, job, realization, clock and
  covered steps; their particle ranges must be disjoint and together equal
  the full range (the stores' own ``expected_particles``,
  ``--expected-particles N`` counted from the first particle of the inputs,
  or ``--manifest`` = the ``shards_meta.npz`` of ``split_seeds.py``; every
  source given must agree).  A killed store and the store resumed from it
  are legs: merge them with ``--kind legs`` first.
- ``--kind legs``: the consecutive legs of one particle set, in any order
  (sorted by their first step).  Every input but the last is read through
  its complete generation that ends at the step before the next input
  starts; an input given twice or a superseded leg (two inputs that start
  at the same step) is refused with the path to drop.
- ``--kind jobs``: independent runs of one experiment (equal configuration
  except the time window and ``statistics.job``, distinct job keys, a
  calendar time axis, whole-second ``t_g0`` and ``dt``) on the step grid of
  the first job in run order.  Rows and tables get a ``job`` column, tables
  also each row's ``last_covered_step``.

The kinds compose: ``legs`` per shard and job, then ``shards`` per job,
then ``jobs``.  The merged result must fit the headroom scope of every input
(``statistics.headroom``: merged particles, covered step span).

Event rows are merged in particle ranges of at most about ``--chunk-rows``
rows (default 4 000 000), in memory of the order of three times the bytes of that
many rows, whatever the total.  The output does not depend on it; the read cost
does: a row part is one chunk, read whole by every range with rows in it,
so the parts of a run's store are read about ``2 * rows / chunk-rows`` times
and those of a merged store (parts of 1 000 000 rows) about
``1 + 2 000 000 / chunk-rows`` times, about 1.5 at the default.  Raise it for
a store of many rows when memory allows.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from kelp.statistics.merge import KINDS, concat_statistics  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kind", required=True, choices=KINDS)
    ap.add_argument("output")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--expected-particles", type=int, default=None,
                    help="shards: the particles of the full run, from the first particle "
                         "of the inputs")
    ap.add_argument("--manifest", default=None,
                    help="shards: the shards_meta.npz written by split_seeds.py")
    ap.add_argument("--force", action="store_true", help="replace an existing output")
    ap.add_argument("--chunk-rows", type=int, default=None,
                    help="event rows read and sorted at a time (default 4 x the rows of a "
                         "part, 4000000); the output does not depend on it")
    args = ap.parse_args(argv)
    out = concat_statistics(args.inputs, args.output, kind=args.kind,
                            expected_particles=args.expected_particles,
                            manifest=args.manifest, force=args.force,
                            chunk_rows=args.chunk_rows)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
