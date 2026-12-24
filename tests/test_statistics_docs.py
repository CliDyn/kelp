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
  in ``statistics_cost.RUNS`` and every run's section parses;
- the face transports, the first line reached, the transport helpers, the
  velocity sampler and seeding by transport are described: their arrays,
  columns, attributes and helpers in ``docs/statistics.md``, their modules in
  ``docs/dev/statistics.md`` and ``docs/doc_map.yaml``, every key of the job
  file of ``utils/seed_by_transport.py`` in ``docs/statistics.md`` and
  ``utils/README.md``, and the example job passes the tool's job check;
- the derived scalars, the per-step changes of ``sums``, the instants, change
  sums and home rule of ``field_events``, the ``field_excursions`` item and the
  closing of open intervals by ``time.max_age_days`` are described: their
  columns, arrays, attributes, coordinates and units spellings in
  ``docs/statistics.md``, their modules in ``docs/dev/statistics.md`` and
  ``docs/doc_map.yaml``, and the example and the template show them.

Parse only: no path of an example has to exist.
"""
from __future__ import annotations

import importlib.util
import pathlib
import re
import sys

import pytest
import yaml

from kelp.core.config import load_config
from kelp.statistics.config import (BEYOND_MAX, BY_KEYS, COHORT_KEYS, COUNT_STATUSES,
                                    DERIVED_FORMULAS, HOLD_CANDIDATES, HOLD_RULES,
                                    WINDOW_EVERY, _ITEM_KEYS, _TOP_KEYS, parse_statistics,
                                    store_format)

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
            "segment_ids", "quantum", "units", "max", "u", "v", "offset", "days", "hold",
            "candidate", "offsets", "sample", "seed", "count", "shape", "decay_per_day",
            "depth", "mld", "max_cluster", "formula", "theta", "salinity")

#: Files whose ``statistics:`` YAML blocks must parse.
DOCS_WITH_BLOCKS = (
    "docs/statistics.md",
    "docs/configuration.md",
    ".claude/skills/kelp-analysis/references/in-run-statistics.md",
    ".claude/skills/kelp-config/SKILL.md",
)

_FENCE = re.compile(r"^```ya?ml[^\n]*\n(.*?)^```", re.MULTILINE | re.DOTALL)


def _pages(rel: str) -> list:
    """The index ``docs/<topic>.md`` of a guide and its pages in ``docs/<topic>/``."""
    index = ROOT / rel
    return [index, *sorted(index.with_suffix("").glob("*.md"))]


def _guide(rel: str) -> str:
    """The text of a guide: its index and all its pages."""
    return "\n".join(p.read_text() for p in _pages(rel))


def _headers(rel: str) -> str:
    """The header blocks (Covers, Code, ...) of a guide."""
    return "\n".join(p.read_text().split("\n\n", 2)[1] for p in _pages(rel))


def _anchors(doc_map: dict, rel: str) -> set:
    """The code anchors of all map entries of a guide."""
    pages = {p.relative_to(ROOT).as_posix() for p in _pages(rel)}
    return {a for e in doc_map.values() if e["doc"] in pages for a in e["code"]}


def _section7(text: str) -> str:
    """The text of ``## 7.`` up to the next ``## `` heading."""
    m = re.search(r"^## 7\. .*?(?=^## )", text, re.MULTILINE | re.DOTALL)
    assert m, "docs/configuration.md has no section '## 7.'"
    return m.group(0)


def test_example_config_parses(tmp_path):
    raw = yaml.safe_load(EXAMPLE.read_text())
    assert isinstance(raw, dict) and "statistics" in raw, \
        "examples/config_statistics.yaml has no statistics: section"
    stats = parse_statistics(raw["statistics"], EXAMPLE.parent)
    types = {it.type for it in stats.items}
    assert types == set(BY_KEYS), f"the example shows the item types {sorted(types)}"
    assert store_format(stats) == 2, "the example configuration must use store format 2"
    # the whole file loads as a run configuration (paths are resolved, not opened)
    cfg = load_config(str(EXAMPLE))
    assert cfg.statistics is not None
    assert cfg.mode.Fdrift3D, "the example's horizon item needs a 3-D run"


def test_configuration_doc_lists_every_key():
    section = _section7((ROOT / "docs" / "configuration.md").read_text())
    assert "statistics" in section.splitlines()[0]
    top_keys = sorted(_TOP_KEYS)
    doc_types = sorted(BY_KEYS)
    item_options = sorted({k for t in doc_types for k in _ITEM_KEYS[t]})
    by_keys = sorted({k for t in doc_types for k in BY_KEYS[t]})
    wanted = (top_keys + item_options + list(SUB_KEYS) + by_keys
              + list(COHORT_KEYS) + list(COUNT_STATUSES) + list(WINDOW_EVERY)
              + list(BEYOND_MAX) + list(HOLD_RULES) + list(HOLD_CANDIDATES)
              + list(DERIVED_FORMULAS) + doc_types)
    missing = sorted({k for k in set(wanted) if f"`{k}`" not in section
                      and not re.search(rf"`[^`\n]*\b{re.escape(k)}\b[^`\n]*`", section)})
    assert not missing, f"docs/configuration.md §7 does not name {missing}"


def _root_template_statistics(tmp_path):
    """The commented ``# statistics:`` block of ``config.yaml``, uncommented and parsed."""
    lines = (ROOT / "config.yaml").read_text().splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("# statistics:")), None)
    assert start is not None, "config.yaml has no commented '# statistics:' block"
    block = []
    for line in lines[start:]:
        if line.startswith("# "):
            block.append(line[2:])
        elif line == "#":
            block.append("")
        else:
            break
    raw = yaml.safe_load("\n".join(block))
    assert isinstance(raw, dict) and "statistics" in raw, \
        "uncommenting config.yaml's statistics block did not produce a statistics: mapping"
    return parse_statistics(raw["statistics"], tmp_path)


def test_root_config_template_statistics_block_parses(tmp_path):
    stats = _root_template_statistics(tmp_path)
    assert store_format(stats) == 2, \
        "config.yaml's commented statistics block does not show the format-2 keys"


def test_root_config_template_shows_the_per_particle_keys(tmp_path):
    """The template shows hash classes with an item by class, the end record,
    a budget item and an along_path item."""
    stats = _root_template_statistics(tmp_path)
    assert stats.classes is not None, "config.yaml's statistics block has no classes"
    assert stats.end_record, "config.yaml's statistics block has no end_record: true"
    types = {it.type for it in stats.items}
    assert {"budget", "along_path"} <= types, f"config.yaml shows the item types {sorted(types)}"
    assert any("class" in it.by for it in stats.items), "no item of config.yaml is by class"


def test_example_shows_classes_and_the_end_record():
    raw = yaml.safe_load(EXAMPLE.read_text())
    stats = parse_statistics(raw["statistics"], EXAMPLE.parent)
    assert stats.classes is not None and stats.end_record, \
        "the example sets neither classes nor end_record"
    assert any("class" in it.by for it in stats.items), "no item of the example is by class"


#: Names the per-particle part of ``docs/statistics.md`` must mention as code
#: text: columns of the tables, attributes and the post-run helpers.
_PER_PARTICLE_NAMES = (
    "release_lon", "release_lat", "release_z", "release_n",
    "path_m", "path_vertical_m", "exposure_s", "first_contact_n", "last_contact_n",
    "contact_entries", "steps_in_layer", "first_last_order", "extrema_units",
    "region_name", "decay_per_day", "position_states",
    "statistics_trajectories", "n_particles_run", "seed_grid", "n_without_bin",
)
_PER_PARTICLE_HELPERS = ("positions_at_age", "connectivity", "ftle", "ftle_from_positions",
                         "class_spread", "bin_table", "write_groups", "compare_statistics")


def test_statistics_doc_names_the_per_particle_columns():
    from kelp.statistics import analysis
    from kelp.statistics.budget import STATUSES
    from kelp.statistics.items import POSITION_STATES
    from kelp.statistics.records import _COLUMNS, END_STATUS, SET_STEP_RULES

    text = _guide("docs/statistics.md")
    wanted = ([c for c, _, _ in _COLUMNS] + list(SET_STEP_RULES) + list(STATUSES)
              + list(POSITION_STATES) + list(END_STATUS) + list(_PER_PARTICLE_NAMES)
              + list(_PER_PARTICLE_HELPERS))
    missing = sorted({k for k in wanted if f"`{k}`" not in text
                      and not re.search(rf"`[^`\n]*\b{re.escape(k)}\b[^`\n]*`", text)})
    assert not missing, f"docs/statistics.md does not name {missing}"
    for name in _PER_PARTICLE_HELPERS:
        assert callable(getattr(analysis, name, None)), f"kelp.statistics.analysis has no {name}"


def test_dev_notes_and_doc_map_name_the_per_particle_modules():
    dev = _guide("docs/dev/statistics.md")
    for module in ("records.py", "budget.py", "along_path.py"):
        assert f"statistics/{module}" in dev, f"docs/dev/statistics.md has no entry for {module}"
    doc_map = cds.load_map(ROOT / "docs" / "doc_map.yaml")
    dev_code = _anchors(doc_map, "docs/dev/statistics.md")
    for a in ("src/kelp/statistics/records.py:SetRecords",
              "src/kelp/statistics/budget.py:Budget",
              "src/kelp/statistics/along_path.py:AlongPath"):
        assert a in dev_code, f"the dev_statistics entry has no anchor {a}"
    user_code = _anchors(doc_map, "docs/statistics.md")
    for a in ("src/kelp/statistics/along_path.py:AlongPath",
              "src/kelp/statistics/budget.py:Budget",
              "src/kelp/statistics/records.py:SetRecords",
              "src/kelp/statistics/analysis.py:ftle",
              "src/kelp/statistics/analysis.py:class_spread"):
        assert a in user_code, f"the statistics entry has no anchor {a}"


def test_doc_map_entries():
    doc_map = cds.load_map(ROOT / "docs" / "doc_map.yaml")
    for name in ("statistics", "dev_statistics"):
        assert name in doc_map, f"docs/doc_map.yaml has no entry {name!r}"
    sub = {name: doc_map[name] for name in ("statistics", "dev_statistics")}
    assert sub["statistics"]["doc"] == "docs/statistics.md"
    assert sub["dev_statistics"]["doc"] == "docs/dev/statistics.md"
    problems = cds.validate_structure(sub, ROOT) + cds.check_anchors(sub, ROOT)
    assert not problems, problems
    anchors = _anchors(doc_map, "docs/statistics.md")
    header = _headers("docs/statistics.md")
    for a in ("src/kelp/statistics/collection.py:StatisticsSet",
              "src/kelp/statistics/base.py:Statistic",
              "src/kelp/statistics/store.py:StatisticsStore",
              "src/kelp/statistics/merge.py:concat_statistics",
              "src/kelp/statistics/read.py:open_statistics"):
        assert a in anchors, f"the statistics entry has no anchor {a}"
        assert a in header, f"the header of docs/statistics.md does not name {a}"


@pytest.mark.parametrize("rel", DOCS_WITH_BLOCKS)
def test_statistics_yaml_blocks_parse(rel, tmp_path):
    text = _guide(rel)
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
    expected = {"a", "b", "c", "d", "e", "f", "g", "h", "i", "j",
                "k", "k6", "l", "ls", "m", "n", "o", "rg", "u", "p", "q", "r", "v"}
    assert expected <= set(sc.RUNS), (
        f"statistics_cost.RUNS is missing expected runs: {sorted(expected - set(sc.RUNS))}")


def test_cost_benchmark_sections_parse(tmp_path):
    sc = _load_statistics_cost()
    field_file = tmp_path / "field.nc"
    ref_file = tmp_path / "ref.nc"
    groups_file = tmp_path / "groups.nc"
    for run in sc.RUN_ORDER:
        keys = sc.RUNS[run]
        if not keys:
            assert run == "a"
            continue
        sec = sc._section(keys, weighted=run in sc.WEIGHTED,
                          field_file=field_file, ref_file=ref_file,
                          groups_file=groups_file)
        stats = parse_statistics(sec, tmp_path)
        want_fmt = 1 if run in {"b", "c", "d", "e", "f", "g", "h", "i", "j"} else 2
        assert store_format(stats) == want_fmt, f"run {run}: expected format {want_fmt}"
        if run == "rg":
            assert stats.groups is not None
            assert "group" in stats.items[0].by
        else:
            assert stats.groups is None
    # u holds the items of k6, l, m, n and o in one section
    want_u = set(sc.RUNS["k6"] + sc.RUNS["l"] + sc.RUNS["m"] + sc.RUNS["n"] + sc.RUNS["o"])
    assert set(sc.RUNS["u"]) == want_u


#: Names of the face transports, the first line reached, the transport helpers,
#: the velocity sampler and seeding by transport that ``docs/statistics.md``
#: must mention as code text.
_TRANSPORT_NAMES = (
    "east", "north", "down", "outside", "lat_edge", "lon_edge", "depth_edge",
    "vertical_lo", "vertical_hi", "face", "east_weight", "north_weight", "down_weight",
    "outside_weight", "sign_convention", "vertical_from", "vertical_units", "lon_full_turn",
    "first_hit", "first_hit_outside", "first_hit_weight", "first_hit_outside_weight",
    "first_hit_order", "psi_north", "psi_east", "residual", "anchor", "lon_corner",
    "vertical_edge", "divergence", "time_division",
)
_TRANSPORT_HELPERS = ("face_divergence", "barotropic_streamfunction",
                      "overturning_streamfunction")


def test_statistics_doc_names_the_transport_names():
    from kelp.statistics import analysis
    from kelp.statistics.config import FACE_FAMILIES
    from kelp.statistics.items import FIRST_HIT_COLUMNS

    text = _guide("docs/statistics.md")
    wanted = (list(FACE_FAMILIES) + [c for c, _, _ in FIRST_HIT_COLUMNS]
              + list(_TRANSPORT_NAMES) + list(_TRANSPORT_HELPERS)
              + ["sample_velocity", "FlowSampler", "bed_depth", "release_instant",
                 "seed_by_transport.py", "n_pulses"])
    missing = sorted({k for k in wanted if f"`{k}`" not in text
                      and not re.search(rf"`[^`\n]*\b{re.escape(k)}\b[^`\n]*`", text)})
    assert not missing, f"docs/statistics.md does not name {missing}"
    for name in _TRANSPORT_HELPERS:
        assert callable(getattr(analysis, name, None)), f"kelp.statistics.analysis has no {name}"


def _seed_tool():
    path = ROOT / "utils" / "seed_by_transport.py"
    spec = importlib.util.spec_from_file_location("seed_by_transport_docs", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod        # the tool's dataclass looks up its module
    spec.loader.exec_module(mod)
    return mod


def test_seed_tool_job_keys_are_documented():
    tool = _seed_tool()
    for rel in ("docs/statistics.md", "utils/README.md"):
        text = _guide(rel)
        missing = [k for k in tool.JOB_KEYS if f"`{k}`" not in text
                   and not re.search(rf"`[^`\n]*\b{re.escape(k)}\b[^`\n]*`", text)]
        assert not missing, f"{rel} does not name the job keys {missing}"
        assert "seed_by_transport.py" in text, f"{rel} does not name seed_by_transport.py"


def test_seed_tool_example_job_passes_the_job_check(tmp_path):
    """The shipped example job, beside a minimal 3-D run configuration and a
    section file (neither is opened for data), passes ``load_job``."""
    import json

    tool = _seed_tool()
    (tmp_path / "section.geojson").write_text(json.dumps({
        "type": "FeatureCollection", "features": [{
            "type": "Feature", "properties": {"name": "gate"},
            "geometry": {"type": "LineString", "coordinates": [[5.0, 4.0], [5.0, 6.0]]}}]}))
    run = {
        "mode": {"Fdrift3D": True},
        "numerics": {"dt": 86400.0, "integrator": "euler"},
        "mesh": {"type": "fesom2", "path": "mesh.nc"},
        "data": {"ncinput": "data.nc", "inicloud": "seeds.dat", "output_path": "out.zarr"},
        "time": {"start_date": "2000-01-01", "n_steps": 3},
    }
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(run))
    job = tmp_path / "job.yaml"
    job.write_text((ROOT / "utils" / "seed_by_transport_example.yaml").read_text())
    j = tool.load_job(job)
    assert j.depth_edges is not None and j.max_transport > 0.0
    assert set(yaml.safe_load(job.read_text())) <= set(tool.JOB_KEYS)


def test_dev_notes_and_doc_map_name_the_transport_modules():
    dev = _guide("docs/dev/statistics.md")
    for module in ("face_walk.py", "face_transports.py", "velocity.py", "seeding.py"):
        assert f"statistics/{module}" in dev, f"docs/dev/statistics.md has no entry for {module}"
    doc_map = cds.load_map(ROOT / "docs" / "doc_map.yaml")
    dev_code = _anchors(doc_map, "docs/dev/statistics.md")
    for a in ("src/kelp/statistics/face_walk.py:find_face_crossings",
              "src/kelp/statistics/face_transports.py:FaceTransports",
              "src/kelp/statistics/velocity.py:FlowSampler",
              "src/kelp/statistics/seeding.py:seeds_by_transport"):
        assert a in dev_code, f"the dev_statistics entry has no anchor {a}"
    user_code = _anchors(doc_map, "docs/statistics.md")
    for a in ("src/kelp/statistics/face_transports.py:FaceTransports",
              "src/kelp/statistics/analysis.py:face_divergence",
              "src/kelp/statistics/analysis.py:barotropic_streamfunction",
              "src/kelp/statistics/analysis.py:overturning_streamfunction",
              "src/kelp/statistics/velocity.py:sample_velocity",
              "src/kelp/statistics/seeding.py:seeds_by_transport",
              "utils/seed_by_transport.py"):
        assert a in user_code, f"the statistics entry has no anchor {a}"


def _names_missing(text: str, names) -> list:
    """The names that ``text`` does not show as code text."""
    return sorted({k for k in names if f"`{k}`" not in text
                   and not re.search(rf"`[^`\n]*\b{re.escape(k)}\b[^`\n]*`", text)})


def test_statistics_doc_names_the_names_of_the_additions():
    """Every column, array, attribute, coordinate value and units spelling of the
    derived scalars, the per-step changes, the instants, change sums and home
    rule of field_events and the field_excursions item."""
    from kelp.statistics.collection import THETA_CELSIUS, THETA_KELVIN
    from kelp.statistics.excursions import BEGIN_KINDS, END_CAUSES, SIDE_CONVENTION
    from kelp.statistics.field_events import HOLD_INSTANT_COLUMNS

    text = _guide("docs/statistics.md")
    wanted = ([c for c, _ in HOLD_INSTANT_COLUMNS] + list(BEGIN_KINDS) + list(END_CAUSES)
              + list(THETA_KELVIN) + list(THETA_CELSIUS) + list(DERIVED_FORMULAS)
              + ["x_prop_<p>", "at_prop_<p>", "home_change", "returned", "returned_outside",
                 "returned_weight", "returned_outside_weight", "home", "x_ext",
                 "change_n", "change_invalid", "change_beyond", "change_outside",
                 "change_sum_<p>", "change_sum_<a>__<b>", "change_n_weight",
                 "change_wsum_<p>", "change_quantities", "change_products",
                 "change_mean_<p>", "change_cov_<a>__<b>", "change_<p>", "delta_<name>",
                 "log_instants", "change_sums", "derived", "sigma2_teos10", "kg m-3",
                 "intervals", "intervals_outside", "intervals_weight",
                 "intervals_outside_weight", "duration_lo_days", "duration_hi_days",
                 "offset_lo", "offset_hi", "side", "release_side", "duration_edges_days",
                 "begin_g", "begin_frac", "begin_kind", "max_pass", "begin_label",
                 "expired", "time.max_age_days", "run.time.max_age_days"])
    missing = _names_missing(text, wanted)
    assert not missing, f"docs/statistics.md does not name {missing}"
    for phrase in ("intervals by duration and largest offset passed", SIDE_CONVENTION,
                   "open intervals", "GSW-C 3.05.0-3", "Roquet et al. (2015)",
                   "quantum² / 6", "r + N <= last step"):
        assert phrase in text, f"docs/statistics.md does not say {phrase!r}"


def test_statistics_doc_quotes_the_kelp_info_lines_of_the_additions():
    """The kelp info lines quoted in the doc are those the tests pin."""
    text = _guide("docs/statistics.md")
    info_tests = (ROOT / "tests" / "test_statistics_info_keys.py").read_text()
    for fragment in ("(field_excursions, by [level, side]): 1 field x 2 levels, 2 offsets "
                     "(3 offset bins), 3 duration bins, 4 end causes, 288 bins (2.3 KiB)",
                     "interval state 128 B per particle (log_instants, change_sums)",
                     "derived: sigma2 = TEOS-10 sigma2 (75-term polynomial, 2000 dbar, "):
        assert fragment in text, f"docs/statistics.md does not quote {fragment!r}"
        flat = re.sub(r'"\s*\n\s*(?:f?")', "", info_tests)
        assert fragment in flat, f"tests/test_statistics_info_keys.py does not pin {fragment!r}"


def test_dev_notes_and_doc_map_name_the_modules_of_the_additions():
    dev = _guide("docs/dev/statistics.md")
    for module in ("eos.py", "excursions.py"):
        assert f"statistics/{module}" in dev, f"docs/dev/statistics.md has no entry for {module}"
    for name in ("_resolve_derived", "_sample_derived", "quantum_parent", "_home_filter",
                 "delta_parent", "_add_change_derived"):
        assert f"`{name}" in dev, f"docs/dev/statistics.md does not name {name}"
    doc_map = cds.load_map(ROOT / "docs" / "doc_map.yaml")
    header = _headers("docs/statistics.md")
    for a in ("src/kelp/statistics/excursions.py:FieldExcursions",
              "src/kelp/statistics/eos.py:sigma2_teos10"):
        assert a in _anchors(doc_map, "docs/dev/statistics.md"), \
            f"the dev_statistics entry has no anchor {a}"
        assert a in _anchors(doc_map, "docs/statistics.md"), f"the statistics entry has no anchor {a}"
        assert a in header, f"the header of docs/statistics.md does not name {a}"


def _shows_the_additions(stats, where: str) -> None:
    """``stats`` has a derived scalar, a sums item of delta quantities, a
    field_events item with log_instants, change_sums and a home hold, and a
    field_excursions item."""
    assert stats.derived, f"{where} defines no derived scalar"
    items = {it.type: [] for it in stats.items}
    for it in stats.items:
        items[it.type].append(it)
    assert any(q.startswith("delta_") for it in items.get("sums", [])
               for q in it.options["quantities"]), f"{where} has no sums of delta_<name>"
    fe = items.get("field_events", [])
    assert any(it.options.get("log_instants") for it in fe), f"{where} has no log_instants"
    assert any(it.options.get("change_sums") for it in fe), f"{where} has no change_sums"
    assert any(h["hold"] == "home" for it in fe for h in it.options.get("holds") or ()), \
        f"{where} has no hold: home"
    assert items.get("field_excursions"), f"{where} has no field_excursions item"


def test_example_shows_the_additions():
    raw = yaml.safe_load(EXAMPLE.read_text())
    _shows_the_additions(parse_statistics(raw["statistics"], EXAMPLE.parent),
                         "examples/config_statistics.yaml")


def test_root_config_template_shows_the_additions(tmp_path):
    _shows_the_additions(_root_template_statistics(tmp_path), "config.yaml")
