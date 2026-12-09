#!/usr/bin/env python3
"""Spatially sort a kelp seed file for memory locality.

The tracking loop's per-particle reads are scattered gathers from
gigabyte velocity arrays; when particles adjacent in the state arrays
are also adjacent on the sphere, consecutive loop iterations reuse the
same cache lines and the effective memory bandwidth multiplies
(measured: +17 % on the fused 3-D step from horizontal sorting alone at
1M particles).  This tool reorders the SEED FILE once, before the run —
it changes the (arbitrary) particle numbering, nothing else.  It
composes with ``utils/split_seeds.py``: sort FIRST, then shard — every
shard is then spatially compact too.

Sort key: HEALPix NEST cell index of (lon, lat) at ``--nside`` (NEST
neighbours are spatially close), with the depth column as the secondary
key when present (3-D runs read layer rows — grouping by depth extends
the locality to the vertical).  The sort is STABLE and deterministic;
data rows are permuted verbatim (comment/blank lines dropped, like the
splitter).

With ``--keep-pairs``, rows sharing a positive integer cluster id in the
sixth column are sorted as one unit keyed by their first row in the file
and emitted consecutively in their original file order (gathering scattered
clusters so the output satisfies ``split_seeds.py --keep-pairs``); unpaired
rows (id 0) are units of one.  Without the flag, output is unchanged.

Note: initial sortedness decays as particles disperse over months —
an in-run periodic re-sort is a staged engine feature; this tool is the
cheap first-order win.

Usage:
    python3 sort_seeds.py seeds.dat [--nside 64] [-o sorted.dat] [--keep-pairs]
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np


def _read_particle_offset(path):
    """The seed file's ``# kelp particle_offset N`` header (or None) —
    ``kelp.core.release.read_particle_offset`` when the package is
    importable, else the same rule inline (the utilities run standalone)."""
    try:
        from kelp.core.release import read_particle_offset
    except ImportError:          # pragma: no cover - standalone fallback
        read_particle_offset = None
    if read_particle_offset is not None:
        return read_particle_offset(path)
    found = None
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if not s.startswith("#"):
                break
            text = s.lstrip("#").split("#", 1)[0]
            if not (re.search(r"particle[_-]offset", text, re.IGNORECASE)
                    or re.match(r"\s*kelp\s+particle\s+offset", text, re.IGNORECASE)):
                continue
            body = text.split()
            if (len(body) != 3 or body[0].lower() != "kelp"
                    or body[1] != "particle_offset"
                    or not (body[2].isascii() and body[2].isdigit())
                    or int(body[2]) > 2 ** 63 - 1 or found is not None):
                raise ValueError(f"{path}: malformed or repeated header {s!r}")
            found = int(body[2])
    return found


#: upper exclusive limit for exact integer representation in float64 (2**53)
_PAIR_ID_LIMIT = float(1 << 53)


def _parse_cluster_ids(lines, seed_path) -> np.ndarray:
    """Parse sixth-column cluster ids from already-filtered data lines.

    Standalone rule matching ``kelp.core.release.read_seed_pairs``: at least
    six fields, fifth field numeric, sixth field a finite whole number in
    ``[0, 2**53)``.  Refusals name the 1-based data row.
    """
    out = []
    for idx, ln in enumerate(lines, start=1):
        fields = ln.split("#", 1)[0].split()
        if len(fields) < 6:
            raise ValueError(
                f"{seed_path}: data row {idx} has no sixth column (the cluster id); "
                "--keep-pairs needs 'lon lat depth release_sec weight cluster' on every row")
        try:
            float(fields[4])
        except ValueError:
            raise ValueError(
                f"{seed_path}: data row {idx}: the fifth column {fields[4]!r} is not a "
                "number; valid: a number in the fifth column") from None
        try:
            v = float(fields[5])
        except ValueError:
            raise ValueError(
                f"{seed_path}: data row {idx}: the sixth column (cluster id) {fields[5]!r} "
                "is not a number; valid: a whole number >= 0 and < 2**53") from None
        if not (math.isfinite(v) and v.is_integer() and 0.0 <= v < _PAIR_ID_LIMIT):
            raise ValueError(
                f"{seed_path}: data row {idx}: the sixth column (cluster id) {fields[5]!r} "
                "is invalid; valid: a whole number >= 0 and < 2**53")
        out.append(int(v))
    return np.asarray(out, dtype=np.int64)


def sort_seeds(seed_path, nside: int = 64, out_path=None,
               keep_pairs: bool = False):
    """Sort ``seed_path`` rows by (NEST cell, depth); returns the output
    path (``<stem>_sorted<suffix>`` next to the input by default).

    When ``keep_pairs`` is True, rows sharing a positive sixth-column cluster id
    sort as a unit keyed by the first row of the cluster and remain consecutive
    in their input file order.
    """
    import healpy as hp
    seed_path = Path(seed_path)
    if _read_particle_offset(seed_path) is not None:
        raise ValueError(
            f"{seed_path} is a shard (it carries a '# kelp particle_offset' "
            "header): sorting it would change which particle each random "
            "draw belongs to — sort the full seed file, then split it")
    lines = [ln.rstrip("\r") for ln in seed_path.read_text(encoding="utf-8-sig").splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"{seed_path}: no data rows")

    # Validate sixth-column cluster ids before converting columns to float64,
    # so malformed sixth-column entries report the data row rather than a NumPy
    # conversion error.
    ids = _parse_cluster_ids(lines, seed_path) if keep_pairs else None

    # keys parsed from the numeric part only: a trailing inline comment
    # ("lon lat depth  # note") is valid for np.loadtxt and must not
    # break the sort; the ORIGINAL line is re-emitted.
    def _fields(ln):
        return ln.split("#", 1)[0].split()
    if keep_pairs:
        cols = np.array([_fields(ln)[:3] for ln in lines], dtype=np.float64)
    else:
        width = min(len(_fields(ln)) for ln in lines)
        cols = np.array([_fields(ln)[:width] for ln in lines],
                        dtype=np.float64)
    lon, lat = cols[:, 0], cols[:, 1]
    pix = hp.ang2pix(int(nside), lon, lat, nest=True, lonlat=True)
    if keep_pairs:
        row = np.arange(len(lines), dtype=np.int64)
        first_of: dict[int, int] = {}
        lead = np.empty(len(lines), dtype=np.int64)
        for i, raw_cid in enumerate(ids):
            cid = int(raw_cid)
            if cid > 0:
                lead[i] = first_of.setdefault(cid, i)
            else:
                lead[i] = i
        if cols.shape[1] >= 3:
            order = np.lexsort((row, lead, cols[:, 2][lead], pix[lead]))
        else:
            order = np.lexsort((row, lead, pix[lead]))
    elif cols.shape[1] >= 3:
        order = np.lexsort((cols[:, 2], pix))    # depth secondary key
    else:
        order = np.argsort(pix, kind="stable")
    if out_path is None:
        out_path = seed_path.with_name(
            seed_path.stem + "_sorted" + seed_path.suffix)
    out_path = Path(out_path)
    if out_path.resolve() == seed_path.resolve():
        raise ValueError(
            f"{out_path}: output would overwrite the input seed file — "
            "write to a new path")
    out_path.write_text("\n".join(lines[i] for i in order) + "\n")
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("seed_file")
    ap.add_argument("--nside", type=int, default=64,
                    help="HEALPix NEST resolution of the sort key "
                         "(≈ the mesh scale; default 64 ≈ 1°)")
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("--keep-pairs", action="store_true",
                    help="sort positive sixth-column clusters as units keyed by their first row")
    args = ap.parse_args(argv)
    print(sort_seeds(args.seed_file, nside=args.nside,
                     out_path=args.output, keep_pairs=args.keep_pairs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
