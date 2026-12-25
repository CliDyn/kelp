"""A 3-D run on a FESOM2 mesh with ice-shelf cavities says that nothing holds particles below the ice."""
import numpy as np
import pytest
import xarray as xr

from tests import _shelf_case as case

SEED = [[0.5, 60.2, 50.0]]
SAYS = "lie under an ice shelf"


@pytest.fixture(params=["node", "element"])
def shelf(request, tmp_path):
    """One node, or one element, whose first wet layer is not the top one."""
    shelf = case.build(tmp_path)
    ds = xr.load_dataset(shelf.mesh)
    of_node, of_elem = (np.ones(ds[n].size, "int32") for n in ("nlevels_nod2D", "nlevels"))
    (of_node if request.param == "node" else of_elem)[-1] = 4
    ds["ulevels_nod2D"] = (ds["nlevels_nod2D"].dims, of_node)
    ds["ulevels"] = (ds["nlevels"].dims, of_elem)
    ds.to_netcdf(shelf.mesh)
    return shelf


def test_a_3d_run_and_info_warn_once(shelf, tmp_path):
    """Mutant: the call left out of ``run_tracking`` or of ``kelp info``."""
    cfg = case.config(shelf, tmp_path / "r", SEED, n_steps=2)
    ran, told = case.kelp("run", cfg), case.kelp("info", cfg)
    assert ran.code == told.code == 0
    assert sum(SAYS in text for text in ran.warned) == 1
    assert told.err.count(SAYS) == 1


def test_a_2d_run_does_not_warn(shelf, tmp_path):
    ran = case.kelp("run", case.config(shelf, tmp_path / "r", SEED, three_d=False, n_steps=2))
    assert ran.code == 0 and not any(SAYS in text for text in ran.warned)


def test_a_mesh_without_cavities_does_not_warn(tmp_path):
    ran = case.kelp("run", case.config(case.build(tmp_path), tmp_path / "r", SEED, n_steps=2))
    assert ran.code == 0 and not any(SAYS in text for text in ran.warned)
