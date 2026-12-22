"""The line at the start of a run that names the statistics items without the particles its
modules bring to the sea surface or to the bed.

All runs are small synthetic FESOM2 runs (``tests/_shelf_case``).
"""
from __future__ import annotations

import pytest

from kelp.statistics import open_statistics
from tests import _shelf_case as shelf
from tests._shelf_case import kelp, line

FLOAT = {"buoyancy": {"w_sink": {"source": "constant", "value": -0.05},
                      "surface_outcome": "to_surfaced", "bed_outcome": "clamp_alive"}}
SINK = {"buoyancy": {"w_sink": {"source": "constant", "value": 0.005},
                     "surface_outcome": "to_surfaced", "bed_outcome": "to_settled"}}
PASSIVE = {"buoyancy": {"w_sink": {"source": "constant", "value": 0.0},
                        "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}}
SEEDS = [[0.5, 60.2, 0.0], [0.7, 60.1, 0.0]]


@pytest.fixture(scope="module")
def flat(tmp_path_factory):
    return shelf.build(tmp_path_factory.mktemp("flat"))


def _items(**status):
    return {"output_path": "s.zarr",
            "grids": {"g": {"lonlat": {"lon": [0.0, 2.0, 0.5], "lat": [60.0, 60.4, 0.2]}}},
            "items": [{"name": "presence", "type": "counts", "by": ["cell"], "grid": "g", **status},
                      {"name": "day1", "type": "snapshots", "by": ["cell"], "grid": "g",
                       "ages_days": [0.125], **status}]}


def _config(flat, folder, modules, stats):
    return shelf.config(flat, folder, SEEDS, n_steps=6, modules=modules, statistics=stats)


def test_the_map_of_floating_objects(flat, tmp_path):
    """Two objects at the surface for six steps: the default map is empty and the run says
    why, ``kelp info`` too; with the key the map holds the 12 particle steps.

    Red before: the map is empty and nothing is said."""
    text = ("without the surfaced particles: presence, day1 (status: [alive, surfaced] "
            "includes them)")
    cfg = _config(flat, tmp_path / "a", FLOAT, _items())
    assert line(kelp("info", cfg).out, "without the") == text
    assert line(kelp("run", cfg).out, "without the") == text
    assert int(open_statistics(tmp_path / "a" / "s.zarr").items["presence"]["count"].sum()) == 0
    cfg = _config(flat, tmp_path / "b", FLOAT, _items(status=["alive", "surfaced"]))
    ran = kelp("run", cfg)
    assert "without the" not in ran.out + kelp("info", cfg).out
    assert int(open_statistics(tmp_path / "b" / "s.zarr").items["presence"]["count"].sum()) == 12


def test_both_ends_and_sums(flat, tmp_path):
    stats = _items()
    stats["items"][0]["status"] = ["alive", "settled"]          # the user knows the key
    stats["items"].append({"name": "drift", "type": "sums", "by": ["cell"], "grid": "g",
                           "quantities": ["u"]})
    cfg = _config(flat, tmp_path, SINK, stats)
    assert line(kelp("info", cfg).out, "without the") == (
        "without the surfaced and settled particles: day1 (status: [alive, surfaced, settled] "
        "includes them); drift (sums: alive particles only, no such key)")


@pytest.mark.parametrize("modules", [{}, PASSIVE])
def test_no_line_when_nothing_can_surface_or_settle(flat, tmp_path, modules):
    cfg = _config(flat, tmp_path, modules, _items())
    assert "without the" not in kelp("info", cfg).out + kelp("run", cfg).out
