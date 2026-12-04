"""The documentation of the in-run statistics (the ``statistics:`` section).

- the example configuration loads, and its ``statistics:`` block parses;
- ``docs/configuration.md`` §7 names every key of the section's schema as
  code text (the top-level keys, every item option, the keys of the named
  definitions, the ``by`` keys);
- ``docs/doc_map.yaml`` has the entries ``statistics`` and ``dev_statistics``
  with anchors that resolve (the checks of ``docs/check_doc_sync.py``);
- every YAML block with a ``statistics:`` key in the documentation and in the
  skill references loads through the real parser;
- the run labels listed in ``benchmarks/single_node/statistics_cost.md`` exist
  in ``statistics_cost.RUNS`` and every run's section parses.

Parse only: no path of an example has to exist.
"""
from __future__ import annotations

import importlib.util
import pathlib
import re

import pytest
import yaml

from kelp.core.config import load_config
from kelp.statistics.config import (_ITEM_KEYS, _PHASE2_BY, _TOP_KEYS, BY_KEYS,
                                    COHORT_KEYS, COUNT_STATUSES, WINDOW_EVERY,
                                    parse_statistics, store_format)

ROOT = pathlib.Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location("check_doc_sync",
                                               ROOT / "docs" / "check_doc_sync.py")
cds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cds)

EXAMPLE = ROOT / "examples" / "config_statistics.yaml"

#: The keys inside the named definitions and inside an item's options
#: (the ``_check_keys`` lists of ``kelp/statistics/config.py``).
SUB_KEYS = ("every_nth", "particles", "steps", "healpix", "box", "lonlat", "lon", "lat",
            "file", "var", "boxes", "polygons", "every", "every_days", "origin", "max_days",
            "bins_days", "edges_m", "labels", "layer", "inline", "coords", "depth_range",
            "segment_ids", "quantum", "units")

#: Files whose ``statistics:`` YAML blocks must parse.
DOCS_WITH_BLOCKS = (
    "docs/statistics.md",
    "docs/configuration.md",
    ".claude/skills/kelp-analysis/references/in-run-statistics.md",
    ".claude/skills/kelp-config/SKILL.md",
)

_FENCE = re.compile(r"^```ya?ml[^\n]*\n(.*?)^```", re.MULTILINE | re.DOTALL)


def _section7(text: str) -> str:
    """The text of ``## 7.`` up to the next ``## `` heading."""
    m = re.search(r"^## 7\. .*?(?=^## )", text, re.MULTILINE | re.DOTALL)
    assert m, "docs/configuration.md has no section '## 7.'"
    return m.group(0)


@pytest.mark.xfail(strict=True, reason=(
    "the example and the configuration reference do not yet describe the sums and field_events items"))
def test_example_config_parses(tmp_path):
    raw = yaml.safe_load(EXAMPLE.read_text())
    assert isinstance(raw, dict) and "statistics" in raw, \
        "examples/config_statistics.yaml has no statistics: section"
    stats = parse_statistics(raw["statistics"], EXAMPLE.parent)
    types = {it.type for it in stats.items}
    assert types == set(BY_KEYS), f"the example shows the item types {sorted(types)}"
    # the whole file loads as a run configuration (paths are resolved, not opened)
    cfg = load_config(str(EXAMPLE))
    assert cfg.statistics is not None
    assert cfg.mode.Fdrift3D, "the example's horizon item needs a 3-D run"


@pytest.mark.xfail(strict=True, reason=(
    "the example and the configuration reference do not yet describe the sums and field_events items"))
def test_configuration_doc_lists_every_key():
    section = _section7((ROOT / "docs" / "configuration.md").read_text())
    assert "statistics" in section.splitlines()[0]
    item_options = sorted({k for keys in _ITEM_KEYS.values() for k in keys})
    by_keys = sorted({k for keys in BY_KEYS.values() for k in keys} - set(_PHASE2_BY))
    wanted = (list(_TOP_KEYS) + item_options + list(SUB_KEYS) + by_keys
              + list(COHORT_KEYS) + list(COUNT_STATUSES) + list(WINDOW_EVERY)
              + sorted(BY_KEYS))
    missing = sorted({k for k in wanted if f"`{k}`" not in section
                      and not re.search(rf"`[^`\n]*\b{re.escape(k)}\b[^`\n]*`", section)})
    assert not missing, f"docs/configuration.md §7 does not name {missing}"


def test_doc_map_entries():
    doc_map = cds.load_map(ROOT / "docs" / "doc_map.yaml")
    for name in ("statistics", "dev_statistics"):
        assert name in doc_map, f"docs/doc_map.yaml has no entry {name!r}"
    sub = {name: doc_map[name] for name in ("statistics", "dev_statistics")}
    assert sub["statistics"]["doc"] == "docs/statistics.md"
    assert sub["dev_statistics"]["doc"] == "docs/dev/statistics.md"
    problems = cds.validate_structure(sub, ROOT) + cds.check_anchors(sub, ROOT)
    assert not problems, problems
    anchors = set(sub["statistics"]["code"])
    header = (ROOT / "docs" / "statistics.md").read_text().split("\n\n", 2)[1]
    for a in ("src/kelp/statistics/collection.py:StatisticsSet",
              "src/kelp/statistics/base.py:Statistic",
              "src/kelp/statistics/store.py:StatisticsStore",
              "src/kelp/statistics/merge.py:concat_statistics",
              "src/kelp/statistics/read.py:open_statistics"):
        assert a in anchors, f"the statistics entry has no anchor {a}"
        assert a in header, f"the header of docs/statistics.md does not name {a}"


@pytest.mark.parametrize("rel", DOCS_WITH_BLOCKS)
def test_statistics_yaml_blocks_parse(rel, tmp_path):
    text = (ROOT / rel).read_text()
    blocks = [yaml.safe_load(b) for b in _FENCE.findall(text)]
    found = [b for b in blocks if isinstance(b, dict) and "statistics" in b]
    assert found, f"{rel} has no YAML block with a statistics: key"
    for b in found:
        parse_statistics(b["statistics"], tmp_path)


def _load_statistics_cost():
    path = ROOT / "benchmarks" / "single_node" / "statistics_cost.py"
    spec = importlib.util.spec_from_file_location("statistics_cost_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _documented_cost_runs(md_text: str) -> set[str]:
    """Run labels named under ``## The runs`` in ``statistics_cost.md``."""
    m = re.search(r"^## The runs\b.*?(?=^## |\Z)", md_text, re.MULTILINE | re.DOTALL)
    assert m, "benchmarks/single_node/statistics_cost.md has no '## The runs' section"
    section = m.group(0)
    found: set[str] = set()
    # Expand single-letter ranges like (c)-(g) or (c)–(g).
    for a, b in re.findall(r"\(([a-z])\)\s*[\u2013-]\s*\(([a-z])\)", section):
        for code in range(ord(a), ord(b) + 1):
            found.add(chr(code))
    # Match bold bullet labels **(<run>)** and table first-column cells | (<run>) |.
    for label in re.findall(r"\*\*\(([a-z][a-z0-9]*)\)\*\*|\|\s*\(([a-z][a-z0-9]*)\)\s*\|",
                            section):
        found.add(label[0] or label[1])
    return found


def test_cost_benchmark_runs_match_docs():
    sc = _load_statistics_cost()
    md = (ROOT / "benchmarks" / "single_node" / "statistics_cost.md").read_text()
    doc_runs = _documented_cost_runs(md)
    assert doc_runs, "no run labels found under '## The runs' in statistics_cost.md"
    missing_in_script = sorted(doc_runs - set(sc.RUNS))
    assert not missing_in_script, (
        f"statistics_cost.md lists runs absent from RUNS: {missing_in_script}")
    missing_in_docs = sorted(set(sc.RUNS) - doc_runs)
    assert not missing_in_docs, (
        f"statistics_cost.RUNS defines runs missing from statistics_cost.md: {missing_in_docs}")
    assert set(sc.RUN_ORDER) == set(sc.RUNS)
    expected = {"a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "k6", "l", "ls", "m"}
    assert expected <= set(sc.RUNS), (
        f"statistics_cost.RUNS is missing expected runs: {sorted(expected - set(sc.RUNS))}")


def test_cost_benchmark_sections_parse(tmp_path):
    sc = _load_statistics_cost()
    field_file = tmp_path / "field.nc"
    ref_file = tmp_path / "ref.nc"
    for run in sc.RUN_ORDER:
        keys = sc.RUNS[run]
        if not keys:
            assert run == "a"
            continue
        sec = sc._section(keys, weighted=run in sc.WEIGHTED,
                          field_file=field_file, ref_file=ref_file)
        stats = parse_statistics(sec, tmp_path)
        want_fmt = 1 if run in {"b", "c", "d", "e", "f", "g", "h", "i", "j"} else 2
        assert store_format(stats) == want_fmt, f"run {run}: expected format {want_fmt}"
