"""Spatial seed sorting (utils/sort_seeds.py): reorder a seed file so
particles adjacent in the array are adjacent on the sphere — consecutive
particles then share cache lines of the velocity fields (measured +17%
on the fused 3-D step from horizontal sorting alone; more with the depth
key). A one-time preprocessing step; composes with split_seeds (sort
THEN shard -> each shard is also spatially compact).

Contracts: rows are permuted only (values verbatim); sort key = healpix
NEST cell at the requested zoom, ties broken by depth column when
present (stable); comments dropped like split_seeds; deterministic.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

healpy = pytest.importorskip("healpy")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "utils"))

from sort_seeds import sort_seeds  # noqa: E402


class TestSortSeeds:
    def test_rows_permuted_verbatim_and_spatially_ordered(self, tmp_path):
        rng = np.random.default_rng(3)
        n = 500
        lon = rng.uniform(-180, 180, n)
        lat = np.degrees(np.arcsin(rng.uniform(-0.99, 0.99, n)))
        dep = rng.uniform(0, 2000, n)
        p = tmp_path / "seeds.dat"
        np.savetxt(p, np.column_stack([lon, lat, dep]), fmt="%.7f")
        out = sort_seeds(p, nside=32)
        orig = sorted(p.read_text().split())
        got = sorted(Path(out).read_text().split())
        assert got == orig                      # permutation, verbatim
        arr = np.loadtxt(out)
        pix = healpy.ang2pix(32, arr[:, 0], arr[:, 1], nest=True,
                             lonlat=True)
        assert (np.diff(pix) >= 0).all()        # NEST-sorted

    def test_depth_secondary_key(self, tmp_path):
        p = tmp_path / "s.dat"
        # two seeds in the SAME pixel, depths out of order
        p.write_text("10.0 5.0 500.0\n10.0 5.0 100.0\n")
        out = sort_seeds(p, nside=8)
        arr = np.loadtxt(out)
        assert arr[0, 2] == 100.0 and arr[1, 2] == 500.0

    def test_two_column_file(self, tmp_path):
        p = tmp_path / "s.dat"
        p.write_text("100.0 5.0\n-100.0 5.0\n0.0 5.0\n# c\n")
        out = sort_seeds(p, nside=8)
        arr = np.loadtxt(out, ndmin=2)
        assert arr.shape == (3, 2)

    def test_inline_comment_rows(self, tmp_path):
        p = tmp_path / "s.dat"
        p.write_text("100.0 5.0 10.0  # note\n-100.0 5.0 20.0\n")
        out = sort_seeds(p, nside=8)
        txt = Path(out).read_text()
        assert "# note" in txt                  # original line preserved
        assert np.loadtxt(out, comments="#", ndmin=2).shape == (2, 3)

    def test_rows_keep_their_weight(self, tmp_path):
        """A five-column seed file (``lon lat depth release_sec weight``):
        the rows are reordered and each keeps its weight."""
        from kelp.core.release import read_seed_weights
        rng = np.random.default_rng(5)
        n = 40
        rows = np.column_stack([rng.uniform(-180, 180, n),
                                np.degrees(np.arcsin(rng.uniform(-0.9, 0.9, n))),
                                rng.uniform(0, 500, n), rng.uniform(0, 7200, n),
                                0.5 * np.arange(n) + 0.25])
        p = tmp_path / "s.dat"
        np.savetxt(p, rows, fmt="%.7f")
        out = sort_seeds(p, nside=16)
        a_in, a_out = np.loadtxt(p, ndmin=2), np.loadtxt(out, ndmin=2)
        assert a_out.shape == a_in.shape == (n, 5)
        assert not np.array_equal(a_out, a_in)          # the order changed
        weight_of = {tuple(r[:4]): r[4] for r in a_in}
        assert all(weight_of[tuple(r[:4])] == r[4] for r in a_out)
        assert sorted(read_seed_weights(str(out))) == sorted(read_seed_weights(str(p)))

    def test_output_overwriting_input_rejected(self, tmp_path):
        p = tmp_path / "s.dat"
        p.write_text("1.0 2.0\n3.0 4.0\n")
        with pytest.raises(ValueError, match="overwrite"):
            sort_seeds(p, nside=8, out_path=p)

    def test_deterministic(self, tmp_path):
        rng = np.random.default_rng(1)
        p = tmp_path / "s.dat"
        np.savetxt(p, rng.uniform(-60, 60, (50, 2)), fmt="%.6f")
        a = Path(sort_seeds(p, nside=16)).read_text()
        b = Path(sort_seeds(p, nside=16)).read_text()
        assert a == b

    def test_keep_pairs_sorts_clusters_as_units(self, tmp_path):
        import warnings
        from split_seeds import split_seeds

        rng = np.random.default_rng(17)
        n = 200
        # mix of unpaired rows, consecutive clusters of 2..4, and scattered clusters of 2..4
        ids = np.zeros(n, dtype=np.int64)
        pos = 0
        cid = 1
        # consecutive clusters up to row 90
        while pos + 4 <= 90:
            size = int(rng.integers(2, 5))
            ids[pos:pos + size] = cid
            cid += 1
            pos += size + int(rng.integers(0, 3))
        # scattered clusters across the remaining rows
        rem = rng.permutation(np.arange(90, n))
        k = 0
        while k + 4 <= len(rem):
            size = int(rng.integers(2, 5))
            ids[rem[k:k + size]] = cid
            cid += 1
            k += size + int(rng.integers(0, 2))

        lon = rng.uniform(-180, 180, n)
        lat = np.degrees(np.arcsin(rng.uniform(-0.9, 0.9, n)))
        dep = rng.uniform(0, 1000, n)
        rel = np.zeros(n)
        wt = rng.uniform(0.1, 2.0, n)
        p = tmp_path / "paired.dat"
        raw_lines = [
            f"{lon[i]:.7f} {lat[i]:.7f} {dep[i]:.3f} {rel[i]:.1f} {wt[i]:.4f} {ids[i]}"
            for i in range(n)
        ]
        p.write_text("\n".join(raw_lines) + "\n")

        out = sort_seeds(p, nside=16, keep_pairs=True)
        out_lines = Path(out).read_text().splitlines()
        assert sorted(out_lines) == sorted(raw_lines)

        # original file order per cluster
        in_by_cluster = {}
        for ln in raw_lines:
            c = int(ln.split()[5])
            if c > 0:
                in_by_cluster.setdefault(c, []).append(ln)

        # in output: every cluster is one contiguous run in its original file order,
        # and the units are NEST-sorted (depth secondary) by their first row
        seen_clusters = set()
        unit_keys = []
        i = 0
        while i < len(out_lines):
            f = out_lines[i].split()
            c = int(f[5])
            pix_lead = int(healpy.ang2pix(16, float(f[0]), float(f[1]), nest=True, lonlat=True))
            dep_lead = float(f[2])
            unit_keys.append((pix_lead, dep_lead))
            if c > 0:
                assert c not in seen_clusters, f"cluster {c} split across runs"
                seen_clusters.add(c)
                j = i
                while j < len(out_lines) and int(out_lines[j].split()[5]) == c:
                    j += 1
                assert out_lines[i:j] == in_by_cluster[c]
                i = j
            else:
                i += 1
        assert seen_clusters == set(in_by_cluster)
        assert unit_keys == sorted(unit_keys)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            shards = split_seeds(out, 4, tmp_path / "sh", keep_pairs=True)
        assert len(shards) == 4

    def test_sort_without_the_flag_is_unchanged(self, tmp_path):
        rng = np.random.default_rng(19)
        n = 40
        lon = rng.uniform(-180, 180, n)
        lat = np.degrees(np.arcsin(rng.uniform(-0.9, 0.9, n)))
        dep = rng.uniform(0, 500, n)
        rel = np.zeros(n)
        wt = np.ones(n)
        # place pair members far apart on the sphere so unit sorting would change the order
        ids = np.repeat(np.arange(1, n // 2 + 1), 2)
        p6 = tmp_path / "s6.dat"
        p5 = tmp_path / "s5.dat"
        rows6 = [
            f"{lon[i]:.7f} {lat[i]:.7f} {dep[i]:.3f} {rel[i]:.1f} {wt[i]:.3f} {ids[i]}"
            for i in range(n)
        ]
        rows5 = [" ".join(r.split()[:5]) for r in rows6]
        p6.write_text("\n".join(rows6) + "\n")
        p5.write_text("\n".join(rows5) + "\n")

        out6 = sort_seeds(p6, nside=16)
        out5 = sort_seeds(p5, nside=16)
        out6_explicit = sort_seeds(p6, nside=16, out_path=tmp_path / "s6_explicit.dat",
                                   keep_pairs=False)
        assert Path(out6).read_bytes() == Path(out6_explicit).read_bytes()
        # row order without the flag must equal the 5-column row order (6th column ignored)
        got6_prefix = [" ".join(ln.split()[:5]) for ln in Path(out6).read_text().splitlines()]
        assert got6_prefix == Path(out5).read_text().splitlines()

    def test_sort_keep_pairs_refuses_a_bad_sixth_column(self, tmp_path):
        cases = [
            ("10 5 0 0 1\n20 6 0 0 1 1\n", r"data row 1.*sixth column"),
            ("10 5 0 0 1 1\n20 6 0 0 1 x\n", r"data row 2.*(sixth column|whole number >= 0)"),
            ("10 5 0 0 1 1\n20 6 0 0 1 2.5\n", r"data row 2.*whole number >= 0"),
            ("10 5 0 0 1 1\n20 6 0 0 1 -1\n", r"data row 2.*whole number >= 0"),
            ("10 5 0 0 1 1\n20 6 0 0 1 nan\n", r"data row 2.*whole number >= 0"),
        ]
        for k, (text, pattern) in enumerate(cases):
            p = tmp_path / f"bad_{k}.dat"
            out = tmp_path / f"out_{k}.dat"
            p.write_text(text)
            with pytest.raises(ValueError, match=pattern) as exc:
                sort_seeds(p, nside=8, out_path=out, keep_pairs=True)
            assert "could not convert string to float" not in str(exc.value)
            assert not out.exists()

    def test_sort_cli_keep_pairs(self, tmp_path):
        from sort_seeds import main

        p = tmp_path / "cli.dat"
        # cluster 1 is scattered across rows 0 and 2, with very different longitudes
        p.write_text(
            "10.0 5.0 100.0 0 1.0 1\n"
            "-150.0 -30.0 50.0 0 1.0 0\n"
            "170.0 40.0 200.0 0 1.0 1\n"
        )
        out = tmp_path / "cli_sorted.dat"
        rc = main([str(p), "--keep-pairs", "--nside", "8", "-o", str(out)])
        assert rc == 0
        expected = Path(sort_seeds(p, nside=8, out_path=tmp_path / "ref.dat", keep_pairs=True)).read_text()
        assert out.read_text() == expected
        cids = [int(ln.split()[5]) for ln in out.read_text().splitlines()]
        # cluster 1's two rows are consecutive
        idx1 = [i for i, c in enumerate(cids) if c == 1]
        assert idx1[1] - idx1[0] == 1
