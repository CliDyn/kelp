"""What a run refuses about its options, the mesh and the layout of the currents, ``kelp info``
refuses with the same text and exit status 1, before any output."""
from __future__ import annotations

import dataclasses

import pytest

from tests import _shelf_case as shelf
from tests._shelf_case import kelp


def _both(cfg, *frags, output="tracks.nc"):
    info = kelp("info", cfg)
    assert info.code == 1, ("kelp info", info.err)
    run = kelp("run", cfg)
    assert run.code == 1
    assert info.err.splitlines()[-1] == run.err.splitlines()[-1]
    for frag in frags:
        assert frag in info.err, info.err
    assert not (cfg.parent / output).exists()


def _shelf(tmp_path, **sections):
    return shelf.config(shelf.build(tmp_path), tmp_path / "run", [[0.5, 60.2, 5.0]], n_steps=2, **sections)


def test_node_currents_with_the_default_interpolation(tmp_path):
    _both(_shelf(tmp_path, numerics={"uv_interp": "leastsq"}), "uv_interp", "barycentric")


def test_uv_vertical_that_the_mesh_does_not_have(tmp_path):
    _both(_shelf(tmp_path, three_d=False, mode={"uv_vertical": "linear"}), "uv_vertical")


def test_periodic_fold_on_a_rotated_mesh(tmp_path):
    _both(_shelf(tmp_path, mesh={"rotation": "fesom2"}, numerics={"periodic_lon": [0.0, 2.0]}),
          "numerics.periodic_lon", "mesh.rotation")


def test_rk45_in_3d(tmp_path):
    _both(_shelf(tmp_path, numerics={"integrator": "rk45"}), "'rk45' is 2-D only")


def test_record_by_record_with_another_step(tmp_path):
    _both(_shelf(tmp_path, numerics={"temporal_interp": False}), "dt")


def test_vertical_diffusion_in_2d(tmp_path):
    _both(_shelf(tmp_path, three_d=False,
                 numerics={"diffusion": {"enabled": True, "scheme": "uniform", "kh": 1.0,
                                         "az_enabled": True, "az_const": 1e-3}}), "az_enabled")


@pytest.fixture
def pixels(tmp_path):
    """A 2-D run with ``rk45`` on HEALPix pixels of 7 degrees with a search grid of 3 degrees, so
    that cells of it lie empty; ``exact`` is ``mesh.exact_nearest``."""
    pytest.importorskip("healpy")
    from tests.test_healpix_separate_stores import SEEDS_2D
    from tests.test_healpix_vertical_axes import _cfg, _vstore, _yaml

    def make(exact):
        cfg = _cfg(tmp_path, _vstore(tmp_path / "C.nc"), "P", levels=None, seeds=SEEDS_2D, sample=(),
                   Fdrift2D=True, Fdrift3D=False, integrator="rk45", uv_interp="leastsq")
        cfg = dataclasses.replace(cfg, mesh=dataclasses.replace(
            cfg.mesh, healpix_geometry="pixel", exact_nearest=exact, grid_hash_cell_size=3.0))
        return _yaml(tmp_path, cfg)
    return make


def test_rk45_on_pixels_without_the_exact_search(pixels):
    _both(pixels(False), "'rk45'", "mesh.exact_nearest", output="traj_P.nc")


def test_rk45_on_pixels_with_the_exact_search(pixels):
    cfg = pixels(True)
    assert kelp("info", cfg).code == 0
    done = kelp("run", cfg)
    assert done.code == 0, done.err
