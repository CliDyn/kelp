"""Memory estimate, run summary lines and ``kelp info`` for particle pairs
(``statistics.pairs`` with a ``pair_separation`` item).

Verifies:
- A format-1 configuration keeps its exact memory estimate list and summary
  lines (``pair_bytes=0`` adds no entry).
- The pair index (16 B per pair: the arrays ``a`` and ``b``) is an entry of
  its own only when there is a pair; the item's state (28 B per pair) joins
  ``particle state`` and ``checkpoint copies``, its scratch (17 B per pair)
  joins ``scratch``.
- ``statistics.max_memory_gb`` refuses a run whose pairs do not fit before any
  output is written, naming the pair index and the item.
- The item line of ``kelp info`` and of the run summary lists the ages, the
  separation bins, the moments, the scales, the exit-time bins, the bins and
  bytes, the state per pair with its total (or ``needs the pair count``
  without the seed file), the rows and the quantum of the separation; the
  parts of keys that are not set are left out.
- ``kelp info`` checks the ages against ``numerics.dt`` as the run does.
- ``kelp info`` imports neither the tracking loop, the sampler nor the
  analysis helpers.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pytest

import kelp.statistics.items  # noqa: F401  (registers the item types)
from tests import _stats_synth as synth

DT = 3600.0

FULL_ITEM = {
    "name": "ps", "type": "pair_separation",
    "ages_days": [1.0 / 24.0, 2.0 / 24.0],
    "separation_bins_km": [0.0, 1.0, 5.0, 10.0],
    "moments": True,
    "scales_km": [1.0, 2.0, 4.0],
    "tau_bins_days": [0.0, 1.0, 2.0],
    "log": True,
}
SCALES_ITEM = {"name": "pss", "type": "pair_separation", "scales_km": [1.0, 2.0, 4.0]}

# 2 ages x 3 separation bins = 6 bins (the histogram); arrays: hist 6, hist_outside 2,
# n, beyond and five moment sums 7 x 2, invalid 2, closed 2 x 2 = 28 values; reached,
# completed, sum_tau 3 x 3, hist_tau 3 x 2, tau_outside 3 = 18 values; (28 + 18) x 8 B.
FULL_BODY = ("2 ages x 3 separation bins, moments, 3 scales x 2 exit-time bins, "
             "6 bins (368 B), state 28 B per pair ({total}), rows 39 B; "
             "quantum separation 100.0 m")
# reached, completed, sum_tau: 3 x 3 values x 8 B.
SCALES_BODY = "3 scales, 3 bins (72 B), state 28 B per pair ({total})"


def _positions(n: int):
    lon = 3.5 + 3.0 * ((np.arange(n) * 0.6180339887498949) % 1.0)
    lat = 3.5 + 3.0 * ((np.arange(n) * 0.7548776662466927 + 0.5) % 1.0)
    return lon, lat


def _preflight_pairs(tmp_path: Path, section: dict, ids: Sequence[int], *,
                     n_steps: int = 4):
    """A statistics set with ``particle_pairs``, preflighted on the 2-D case."""
    from kelp.core.config import NumericsConfig
    from kelp.core.particles import make_state

    case = synth.case_2d(n_time=n_steps + 2)
    lon, lat = _positions(len(ids))
    init = make_state(lon, lat)
    numerics = NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)
    stats = synth.stats_for(section, case, tmp_path, n_particles=init.n_particles,
                            planned_steps=n_steps, numerics=numerics,
                            particle_pairs=np.asarray(ids, dtype=np.int64))
    stats.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=numerics,
                    ds=case.ds, sim_time_start=None, start_time_idx=0,
                    file_times=case.file_times, n_time_total=len(case.file_times),
                    on_exhausted="stop", temporal_interp=True, dt=DT, direction=1,
                    start_step_i=0, n_steps=n_steps, particle_offset=0,
                    realization_id=0)
    return stats


def _write_pair_seeds(path: Path, ids: Sequence[int]) -> None:
    lon, lat = _positions(len(ids))
    path.write_text("".join(f"{x:.6f} {y:.6f} 0.0 0 1.0 {int(c)}\n"
                            for x, y, c in zip(lon, lat, ids)), encoding="utf-8")


def _info_config(tmp_path: Path, section: dict, ids: Optional[Sequence[int]], *,
                 n_particles: int = 1000, dt: Optional[float] = DT):
    """An ``AppConfig`` of the 2-D case with the sixth column ``ids`` in its
    seed file (``None``: no seed file on disk)."""
    import dataclasses

    cfg = synth.case_2d_config(tmp_path, statistics=section, n_particles=n_particles,
                               n_steps=4)
    seeds = Path(cfg.data.inicloud)
    if ids is None:
        os.remove(seeds)
    else:
        _write_pair_seeds(seeds, ids)
    if dt != cfg.numerics.dt:
        cfg = dataclasses.replace(cfg, numerics=dataclasses.replace(cfg.numerics, dt=dt))
    return cfg


def _ids_500(n: int = 1000):
    return [i // 2 + 1 for i in range(n)]


# ---------------------------------------------------------------------------
# Format-1 estimate and summary are unchanged
# ---------------------------------------------------------------------------

def test_format1_estimate_and_summary_unchanged(tmp_path):
    """The literal ``memory_estimate`` list and ``summary_lines`` of the golden
    format-1 section; ``pair_bytes=0`` adds no entry."""
    from kelp.statistics.config import memory_estimate, parse_statistics
    from tests import _gen_statistics_golden as gen

    case, init, numerics = gen._case()
    parsed = parse_statistics(gen.SECTION, tmp_path)
    store = tmp_path / "golden_stats.zarr"
    stats = synth.stats_for(parsed, case, tmp_path, n_particles=init.n_particles,
                            planned_steps=gen.N_STEPS, numerics=numerics,
                            output_path=str(store), particle_weights=gen.WEIGHTS)
    stats.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=numerics,
                    ds=case.ds, sim_time_start=None, start_time_idx=0,
                    file_times=case.file_times, n_time_total=gen.N_TIME,
                    on_exhausted="stop", temporal_interp=True, dt=numerics.dt,
                    direction=1, start_step_i=0, n_steps=gen.N_STEPS,
                    particle_offset=0, realization_id=0)

    expected = [
        ("inputs", 3004),
        ("presence.count", 128000),
        ("presence.outside", 8),
        ("presence.weight", 128000),
        ("presence.outside_weight", 8),
        ("strips.count", 64),
        ("strips.outside", 8),
        ("lost.count", 1920),
        ("lost.outside", 8),
        ("sections.count", 32),
        ("sections.outside", 8),
        ("h40.count", 160),
        ("h40.outside", 8),
        ("at_age.count", 256),
        ("at_age.outside", 16),
        ("at_age.ended", 32),
        ("scratch", 1330),
        ("prev_state", 320),
        ("event buffers", 65000000),
        ("particle state", 1360),
        ("checkpoint copies", 259808),
        ("total", 65524350),
        ("write volume", 258528),
    ]
    assert stats.memory == expected

    direct = memory_estimate(
        parsed, n_particles=init.n_particles, shapes=stats.plan.shapes,
        n_generations=1, inputs_bytes=int(stats.inputs.nbytes),
        state_bytes={n: int(it.state_bytes_for(init.n_particles, three_d=True))
                     for n, it in stats._items.items()},
        row_bytes={"sections": 65}, rotated=False,
        scratch_bytes={n: 0 for n in stats._items},
        sampler_bytes=0, variable_bytes=0,
        set_state_bytes=0, class_bytes=0, pair_bytes=0,
    )
    assert direct == expected

    got_summary = "\n".join(stats.summary_lines()).replace(str(store), "<store>") + "\n"
    assert got_summary == (gen.DATA / "summary.txt").read_text()


# ---------------------------------------------------------------------------
# The parts of the estimate
# ---------------------------------------------------------------------------

def test_pair_memory_parts(tmp_path):
    """P = 1000 with 500 pairs against the same section with a column of zeros
    (no pair): the pair index is 16 B per pair and listed only when there is a
    pair; the state adds 28 B per pair to ``particle state`` and to
    ``checkpoint copies``; the scratch adds 17 B per pair (the per-item term
    ``P * (8 + 4 * len(by))`` is in both)."""
    section = {"pairs": {"max_cluster": 2}, "items": [dict(FULL_ITEM)]}
    st500 = _preflight_pairs(tmp_path / "p500", section, _ids_500())
    st0 = _preflight_pairs(tmp_path / "p0", section, [0] * 1000)
    assert st500.pairs.n == 500 and st0.pairs.n == 0
    mem500 = dict(st500.memory)
    mem0 = dict(st0.memory)

    assert mem500["pair index"] == 16 * 500
    assert "pair index" not in mem0
    assert mem500["particle state"] - mem0["particle state"] == 28 * 500
    assert mem500["checkpoint copies"] - mem0["checkpoint copies"] == 28 * 500
    assert mem500["scratch"] - mem0["scratch"] == 17 * 500
    assert mem500["total"] - mem0["total"] == (16 + 28 + 28 + 17) * 500
    keys500 = [k for k, _ in st500.memory]
    assert keys500[-2:] == ["total", "write volume"]
    assert keys500.index("pair index") > keys500.index("checkpoint copies")

    # The summary's shared line lists the pair index only when there is a pair
    s500 = "\n".join(st500.summary_lines())
    s0 = "\n".join(st0.summary_lines())
    assert "pair index 7.8 KiB" in s500, s500
    assert "pair index" not in s0, s0


def test_cap_refusal_names_the_pairs(tmp_path):
    """``statistics.max_memory_gb`` too small for the pairs: the run is refused
    before any trajectory or statistics output, and the message names the pair
    index, the item's state and the key."""
    from kelp.tracking import run_tracking

    n = 20000
    section = {
        "max_memory_gb": 1.0 / 1024.0,                # 1 MiB
        "pairs": {"max_cluster": 2},
        "output_path": "stats_out.zarr",
        "items": [{"name": "ps", "type": "pair_separation", "scales_km": [1.0, 2.0]}],
    }
    cfg = _info_config(tmp_path / "cap", section, [i // 2 + 1 for i in range(n)],
                       n_particles=n)
    with pytest.raises(ValueError) as exc_info:
        run_tracking(cfg, verbose=False)
    msg = str(exc_info.value)
    assert msg.startswith("statistics.max_memory_gb:"), msg
    assert f"pair index {16 * (n // 2)} B" in msg, msg
    assert f"ps {28 * (n // 2)} B" in msg, msg
    assert not Path(cfg.data.output_path).exists()
    assert not (tmp_path / "cap" / "stats_out.zarr").exists()


# ---------------------------------------------------------------------------
# kelp info and summary lines
# ---------------------------------------------------------------------------

def test_kelp_info_lines(tmp_path, capsys):
    """The item line with every key and with scales only, in ``kelp info`` with
    the seed file (500 pairs: the totals), with a seed file of unpaired rows
    (``0 B``, ``pairs: 0 pairs in 0 clusters``) and without the seed file
    (``needs the pair count``), and in the run summary."""
    from kelp.cli.main import main
    from kelp.statistics.config import format_bytes, info_lines

    section = {"pairs": {"max_cluster": 2},
               "items": [dict(FULL_ITEM), dict(SCALES_ITEM)]}
    t500 = format_bytes(28 * 500)

    cfg = _info_config(tmp_path / "with", section, _ids_500())
    lines = info_lines(cfg, None)
    assert "    item ps (pair_separation, by []): " + FULL_BODY.format(total=t500) in lines, lines
    assert "    item pss (pair_separation, by []): " + SCALES_BODY.format(total=t500) in lines, lines
    i_pairs = lines.index("    pairs: 500 pairs in 500 clusters (max_cluster 2)")
    assert lines[i_pairs - 1].startswith("    item pss "), lines

    cfg0 = _info_config(tmp_path / "zero", section, [0] * 1000)
    lines0 = info_lines(cfg0, None)
    assert "    item ps (pair_separation, by []): " + FULL_BODY.format(total="0 B") in lines0, lines0
    assert "    item pss (pair_separation, by []): " + SCALES_BODY.format(total="0 B") in lines0, lines0
    assert "    pairs: 0 pairs in 0 clusters (max_cluster 2)" in lines0, lines0

    cfgn = _info_config(tmp_path / "none", section, None)
    linesn = info_lines(cfgn, None)
    unk = "needs the pair count"
    assert "    item ps (pair_separation, by []): " + FULL_BODY.format(total=unk) in linesn, linesn
    assert "    item pss (pair_separation, by []): " + SCALES_BODY.format(total=unk) in linesn, linesn

    # The CLI prints the same lines
    yml = synth.case_2d_yaml(tmp_path / "cli", statistics=section, n_particles=1000, n_steps=4)
    _write_pair_seeds(tmp_path / "cli" / "seeds.dat", _ids_500())
    capsys.readouterr()
    assert main(["info", str(yml)]) == 0
    out = capsys.readouterr().out
    assert "    item ps (pair_separation, by []): " + FULL_BODY.format(total=t500) in out, out
    assert "    pairs: 500 pairs in 500 clusters (max_cluster 2)" in out, out

    # The run summary: the same item lines (without "item "), the pairs line
    st = _preflight_pairs(tmp_path / "run", section, _ids_500())
    slines = st.summary_lines()
    assert "    ps (pair_separation, by []): " + FULL_BODY.format(total=t500) in slines, slines
    assert "    pss (pair_separation, by []): " + SCALES_BODY.format(total=t500) in slines, slines
    assert "    pairs: 500 pairs in 500 clusters (max_cluster 2)" in slines, slines
    st0 = _preflight_pairs(tmp_path / "run0", section, [0] * 1000)
    s0 = st0.summary_lines()
    assert "    ps (pair_separation, by []): " + FULL_BODY.format(total="0 B") in s0, s0


def test_kelp_info_checks_the_ages(tmp_path):
    """Ages that are not whole steps of the configured ``numerics.dt`` are
    refused by ``kelp info`` with the run's message; without ``numerics.dt``
    the item line ends with the note that the check is made at run start; an
    item without ages has no such note."""
    from kelp.statistics.config import info_lines

    bad = {"pairs": {"max_cluster": 2},
           "items": [{"name": "ps", "type": "pair_separation",
                      "ages_days": [1.5 / 24.0], "moments": True},
                     dict(SCALES_ITEM)]}
    cfg = _info_config(tmp_path / "dt", bad, _ids_500())
    with pytest.raises(ValueError, match=r"statistics\.items\[0\]\.ages_days\[0\]"):
        info_lines(cfg, None)

    cfg_nodt = _info_config(tmp_path / "nodt", bad, _ids_500(), dt=None)
    lines = info_lines(cfg_nodt, None)
    (ps_line,) = [ln for ln in lines if ln.startswith("    item ps ")]
    assert ps_line.endswith("; ages: whole-step check known at run start"), ps_line
    (pss_line,) = [ln for ln in lines if ln.startswith("    item pss ")]
    assert "whole-step check" not in pss_line, pss_line

    good = {"pairs": {"max_cluster": 2},
            "items": [{"name": "ps", "type": "pair_separation",
                       "ages_days": [2.0 / 24.0], "moments": True}]}
    lines_ok = info_lines(_info_config(tmp_path / "ok", good, _ids_500()), None)
    (ok_line,) = [ln for ln in lines_ok if ln.startswith("    item ps ")]
    assert "whole-step check" not in ok_line, ok_line


def test_kelp_info_does_not_import_the_run(tmp_path):
    """``kelp info`` on a configuration with pairs and both item forms imports
    neither ``kelp.tracking``, the sampler nor ``kelp.statistics.analysis``."""
    section = {"pairs": {"max_cluster": 2},
               "items": [dict(FULL_ITEM), dict(SCALES_ITEM)]}
    yml = synth.case_2d_yaml(tmp_path / "iso", statistics=section, n_particles=40, n_steps=4)
    _write_pair_seeds(tmp_path / "iso" / "seeds.dat", _ids_500(40))
    code = (
        "import sys\n"
        "from kelp.cli.main import main\n"
        f"rc = main(['info', {str(yml)!r}])\n"
        "assert rc == 0, f'rc={rc}'\n"
        "bad = [m for m in ('kelp.tracking', 'kelp.statistics.sampler', "
        "'kelp.numerics.sampling', 'kelp.statistics.analysis') if m in sys.modules]\n"
        "print(bad)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert "item ps (pair_separation" in proc.stdout, proc.stdout
    assert proc.stdout.strip().endswith("[]"), proc.stdout
