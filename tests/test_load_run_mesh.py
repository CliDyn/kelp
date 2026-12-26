"""``kelp.readers.load_run_mesh``: a reader whose ``load_mesh`` asks for the ``mode`` or the
``data`` section of the run gets it, in every entry that opens a run."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from kelp.cli.main import main as kelp
from kelp.readers import load_run_mesh
from kelp.readers.mitgcm.reader import MitgcmReader
from kelp.statistics import FlowSampler
from tests._mitgcm_files import box, uniform, write
from tests.test_mitgcm_reader import DATED, _yaml


def test_load_run_mesh_hands_over_what_is_asked():
    config = SimpleNamespace(mesh="mesh", mode="mode", data="data", modules=None)
    for load_mesh, got in (
            (lambda mesh_cfg: (mesh_cfg,), ("mesh",)),
            (lambda mesh_cfg, mode_cfg=None: (mesh_cfg, mode_cfg), ("mesh", "mode")),
            (lambda mesh_cfg, data_cfg: (mesh_cfg, data_cfg), ("mesh", "data")),
            (lambda mesh_cfg, data_cfg, mode_cfg: (mesh_cfg, mode_cfg, data_cfg), ("mesh", "mode", "data"))):
        assert load_run_mesh(SimpleNamespace(load_mesh=load_mesh), config) == got


@pytest.fixture
def asked(tmp_path, monkeypatch):
    """A run whose reader needs both sections for its mesh: the configuration file and the
    list of what each call of ``load_mesh`` was given."""
    write(tmp_path, "xmitgcm", uniform(0.3, -0.2), box(4.0, 0.25, 8, -1.0, 1.0, 8))
    path, calls, load_mesh = _yaml(tmp_path, three_d=True, time=DATED), [], MitgcmReader.load_mesh

    def with_sections(mesh_cfg, mode_cfg=None, data_cfg=None):
        calls.append((getattr(mode_cfg, "Fdrift3D", None), Path(getattr(data_cfg, "ncinput", "none")).name))
        return load_mesh(mesh_cfg)
    monkeypatch.setattr(MitgcmReader, "load_mesh", staticmethod(with_sections))
    return path, calls


def test_a_run_hands_them_over(asked):
    path, calls = asked
    assert kelp(["run", str(path)]) == 0
    assert calls == [(True, "data.nc")]


def test_kelp_info_hands_them_over(asked):
    path, calls = asked
    assert kelp(["info", str(path)]) == 0
    assert calls == [(True, "data.nc")]


def test_the_flow_sampler_hands_them_over(asked):
    path, calls = asked
    FlowSampler(str(path)).close()
    assert calls == [(True, "data.nc")]


def test_the_cell_size_tool_hands_them_over(asked):
    path, calls = asked
    file = Path(__file__).resolve().parents[1] / "utils" / "check_grid_hash_cell.py"
    spec = importlib.util.spec_from_file_location("check_grid_hash_cell_sections", file)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    assert tool.main([str(path)]) == 0
    assert calls == [(True, "data.nc")]
