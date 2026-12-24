"""The worked examples of the documentation print what the documentation shows.

``docs/statistics/per_particle.md`` §6.21 (settled where, the fate of each release) and the
mass table of ``docs/oil/mass_budget.md`` §3 are run as printed: the YAML block in a small
synthetic run, then the Python blocks on its stores.
"""
from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import numpy as np

import yaml

from tests import _oil_case as oc
from tests import _shelf_case as shelf

DOCS = Path(__file__).resolve().parents[1] / "docs"


def _blocks(name: str, heading: str):
    """``(language, text)`` of the fenced blocks under a heading, up to the next one."""
    text = (DOCS / name).read_text(encoding="utf-8")
    start = text.index(heading)
    rest = text[start + len(heading):]
    end = re.search(r"^#{2,3} ", rest, re.MULTILINE)
    part = rest[:end.start()] if end else rest
    return re.findall(r"^```(\w+)\n(.*?)^```", part, re.MULTILINE | re.DOTALL)


def _printed(code: str) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, "documentation", "exec"), {"__name__": "example"})
    return out.getvalue()


def test_settled_where_and_fate_by_release(tmp_path, monkeypatch):
    blocks = _blocks("statistics/per_particle.md", "### 6.21 Recipes")
    assert [lang for lang, _ in blocks] == ["yaml", "python", "text", "python", "text"]
    case = shelf.build(tmp_path / "ocean", depth=shelf.shelf_depth)
    seeds = [[x, 60.2, 0.0] for x in np.arange(0.25, 0.96, 0.05)]
    cfg = shelf.config(
        case, tmp_path / "run", seeds, n_steps=84,
        time={"n_pulses": 2, "pulse_interval": 2 * 86400.0},
        statistics=yaml.safe_load(blocks[0][1])["statistics"],
        modules={"buoyancy": {"w_sink": {"source": "constant", "value": 5.0e-4},
                              "surface_outcome": "clamp_alive", "bed_outcome": "to_settled"}})
    assert shelf.kelp("run", cfg).code == 0
    monkeypatch.chdir(tmp_path / "run")
    assert _printed(blocks[1][1]) == blocks[2][1]
    assert _printed(blocks[3][1]) == blocks[4][1]


def test_oil_mass_table(tmp_path, monkeypatch):
    budget = [b for lang, b in _blocks("oil/mass_budget.md", "### Coupling with `statistics.weights`")
              if lang == "yaml"]
    blocks = _blocks("oil/mass_budget.md", "### The mass budget as a table")
    assert [lang for lang, _ in blocks] == ["python", "text", "python", "text"]
    files = oc.box(tmp_path / "box", hours=73)
    seeds = oc.spill_seeds(50, near_edge=20, masses=[2.0] * 50)
    oil = {"rho_kgm3": 880, "mu_pas": 0.05, "sigma_ow": 0.022, "pct_d": 15.0, "f_max": 0.6,
           "temp_var": "temp", "salt_var": "salt", "atmos_stream": "atmos",
           "waves_stream": "waves", "mass_max_kg": 2.0}

    def change(doc):
        doc["statistics"] = yaml.safe_load(budget[0])["statistics"]
        doc["numerics"]["beaching"] = {"enabled": True, "criteria": ["coastal_element"],
                                       "resuspension": "never"}
    cfg = oc.spill_config(tmp_path / "run", files, seeds, oil, n_steps=432, change=change,
                          aux=oc.streams(files, "atmos", "waves"), output="tracks_oil.nc")
    code, _log = oc.kelp("run", cfg)
    assert code == 0
    monkeypatch.chdir(tmp_path / "run")
    assert _printed(blocks[0][1]) == blocks[1][1]
    assert _printed(blocks[2][1]) == blocks[3][1]
