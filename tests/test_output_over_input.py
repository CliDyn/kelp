"""An output that would replace a file the run reads is refused by ``kelp run`` and ``kelp info``, before the
file is touched.  Mutant: each of the two calls of the check taken out."""
import numpy as np
import pytest
import yaml

from kelp.cli.main import main as kelp
from tests._fvcom_files import Case, write


@pytest.mark.parametrize("data, output, stats", [
    ("a.nc", "a.nc", None), ("*.nc", "./b/../a.nc", None), ("in.zarr/a.nc", "in.zarr", None),
    ("a.nc", "seeds.dat.nc", None), ("in.zarr/a.nc", "out.nc", "in.zarr")],
    ids=["the_file", "a_glob", "the_folder_of_it", "the_seeds", "the_statistics"])
def test_an_output_over_an_input_is_refused(tmp_path, capsys, data, output, stats):
    for folder in ("b", "in.zarr"):
        (tmp_path / folder).mkdir()
    path = write(tmp_path / data.replace("*", "a"), Case())
    np.savetxt(tmp_path / "seeds.dat.nc", [[0.03, 0.03]])
    doc = {"mode": {"Fdrift2D": True}, "numerics": {"dt": 600.0, "integrator": "rk2", "temporal_interp": True},
           "mesh": {"type": "fvcom", "meshpath": str(path)}, "time": {"start_time_idx": 0, "n_steps": 2},
           "data": {"ncinput": data, "inicloud": "seeds.dat.nc", "output_path": output, "time_averaging": "instant"}}
    if stats:
        doc["statistics"] = {"output_path": stats, "windows": {"all": {"every": "1D"}},
                             "items": [{"name": "alive", "type": "budget", "by": ["window"], "window": "all"}]}
    config = tmp_path / "run.yaml"
    config.write_text(yaml.safe_dump(doc))
    before = {p: p.read_bytes() for p in (path, tmp_path / "seeds.dat.nc")}
    for command in ("info", "run"):
        capsys.readouterr()
        assert kelp([command, str(config)]) == 1
        said = capsys.readouterr().err
        assert "would replace" in said and ("inicloud" if output.startswith("seeds") else "meshpath") in said
        assert {p: p.read_bytes() for p in before} == before
