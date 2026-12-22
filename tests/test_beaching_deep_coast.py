"""``numerics.beaching.criteria: [on_failure]`` over deep water: a particle whose step
leaves the mesh strands at its last position, whatever the depth there.

All runs are small synthetic FESOM2 runs over 400 m of water (``tests/_shelf_case``).
"""
from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from kelp.core.mesh import Mesh, build_boundary_info, find_containing_elements, find_nearest_nodes
from kelp.core.particles import ParticleStatus as S
from tests import _shelf_case as shelf
from tests._shelf_case import kelp, line
from tests.test_beaching import _grid_mesh

NAMES = ("lon", "lat", "z", "status")


@pytest.fixture(scope="module")
def flat(tmp_path_factory):
    return shelf.build(tmp_path_factory.mktemp("deep"))


def _tracks(path):
    with xr.open_dataset(path, decode_times=False) as ds:
        return {name: ds[name].values.copy() for name in NAMES if name in ds}


def _beach(*criteria, **kw):
    return {"beaching": {"enabled": True, "criteria": list(criteria), **kw}}


@pytest.mark.parametrize("name, three_d, numerics, mode", [
    ("euler_2d", False, {"integrator": "euler"}, {}),
    ("rk2_2d", False, {}, {}),
    ("rk4_walk", False, {"integrator": "rk4", "elem_search": "walk"}, {}),
    ("rk2_3d", True, {}, {}),
    ("rk2_3d_unfused", True, {"w_interp": "leastsq"}, {}),
    ("rk4_3d", True, {"integrator": "rk4"}, {}),
    ("backward", False, {}, {"time_dir": -1}),
])
@pytest.mark.parametrize("criteria", [["on_failure"], ["on_failure", "depth"]])
def test_a_particle_carried_over_the_edge_strands(flat, tmp_path, name, three_d, numerics, mode,
                                                  criteria):
    """A current of 0.1 m/s through the edge at 400 m depth: the two seeds beside it strand
    at a point inside the mesh, the third goes on.

    Red without the flags of the elements at the edge (the two are ``outside``)."""
    west = "time_dir" in mode
    rim = 0.01 if west else 1.99
    seeds = [[rim, 60.17, 0.0], [rim, 60.32, 0.0], [1.0, 60.2, 0.0]]
    cfg = shelf.config(flat, tmp_path, seeds, three_d=three_d, n_steps=12, mode=mode,
                       numerics={**numerics, **_beach(*criteria)},
                       time={"start_time_idx": 4 if west else 0})
    ran = kelp("run", cfg)
    assert ran.code == 0
    assert line(ran.out, "Particles at end:") == "Particles at end: alive 1, beached 2"
    got = _tracks(tmp_path / "tracks.nc")
    lon = got["lon"][:2, -1]
    assert np.all((lon >= 0.0) & (lon <= 2.0)) and np.all(np.abs(lon - rim) < 0.01)


KICK = {"diffusion": {"enabled": True, "scheme": "uniform", "seed": 3, "kh_zonal": 200.0,
                      "kh_meridional": 200.0}}


def _cloud(n, seed=1):
    rng = np.random.default_rng(seed)
    return np.c_[rng.uniform(0.0, 2.0, n), rng.uniform(60.0, 60.4, n), np.zeros(n)]


def test_kicks_over_the_edge(flat, tmp_path):
    """A random walk beside a coast: no particle is lost, also from the elements that touch
    the coast with a corner only.

    Red with the flags of the elements with an edge on the coast alone."""
    cfg = shelf.config(flat, tmp_path, _cloud(400), three_d=False, n_steps=48,
                       numerics={**KICK, **_beach("on_failure")})
    out = line(kelp("run", cfg).out, "Particles at end:")
    assert "outside" not in out and "beached" in out
    n = int(out.split("beached ")[1].split()[0])
    assert n > 60


def test_a_closed_coast_with_resuspension(flat, tmp_path):
    """``resuspension: auto`` puts the particle back into the water where the step began:
    all stay in the water and the density stays even up to the coast."""
    cfg = shelf.config(flat, tmp_path, _cloud(2000), three_d=False, n_steps=96,
                       numerics={**KICK, **_beach("on_failure", resuspension="auto")})
    assert line(kelp("run", cfg).out, "Particles at end:") == "Particles at end: alive 2000"
    lat = _tracks(tmp_path / "tracks.nc")["lat"][:, -1]
    share = np.histogram(lat, np.linspace(60.0, 60.4, 5))[0] / 500.0
    np.testing.assert_allclose(share, 1.0, atol=0.15)


def test_jobs_and_shards_of_the_run(flat, tmp_path):
    """Three jobs and two shards give the bytes of the uncut run, with stranding and a
    drawn release."""
    seeds = _cloud(60)
    num = {**KICK, **_beach("on_failure", resuspension="stochastic", t_resuspend=20000.0)}
    whole = shelf.config(flat, tmp_path / "whole", seeds, three_d=False, n_steps=30, numerics=num)
    assert kelp("run", whole).code == 0
    want = _tracks(tmp_path / "whole" / "tracks.nc")
    assert np.any(want["status"] == S.BEACHED) and not np.any(want["status"] == S.OUTSIDE)
    released = (want["status"][:, :-1] == S.BEACHED) & (want["status"][:, 1:] == S.ALIVE)
    assert released.any()

    legs = shelf.config(flat, tmp_path / "legs", seeds, three_d=False, n_steps=30, numerics=num)
    codes = [kelp("run", legs, "--resume", "--stop-every", "11").code for _ in range(3)]
    assert codes == [75, 75, 0]
    got = _tracks(tmp_path / "legs" / "tracks.nc")
    for k in want:
        np.testing.assert_array_equal(got[k], want[k], err_msg=k)

    for part, rows in enumerate((slice(0, 25), slice(25, 60))):
        cfg = shelf.config(flat, tmp_path / f"s{part}", seeds[rows], three_d=False, n_steps=30,
                           numerics=num, data={"particle_offset": rows.start})
        assert kelp("run", cfg).code == 0
        got = _tracks(tmp_path / f"s{part}" / "tracks.nc")
        for k in want:
            np.testing.assert_array_equal(got[k], want[k][rows], err_msg=k)


def test_the_flags_do_not_strand_a_moving_particle(flat, tmp_path):
    """``on_failure`` acts on a failed step only: a particle in an element at the coast goes on."""
    cfg = shelf.config(flat, tmp_path, [[0.02, 60.02, 0.0]], three_d=False, n_steps=6,
                       numerics=_beach("on_failure", "depth"))
    assert line(kelp("run", cfg).out, "Particles at end:") == "Particles at end: alive 1"


def test_touching_elements():
    """The elements with a corner on the coast: those with an edge on it and those between."""
    mesh: Mesh = _grid_mesh(np.linspace(0, 6, 7), np.linspace(0, 6, 7))
    build_boundary_info(mesh)
    edge, touch = mesh._elem_is_coastal, mesh._elem_touches_coast
    assert np.all(touch[edge]) and touch.sum() > edge.sum()
    lon, lat = np.array([3.4]), np.array([3.4])
    e, _ = find_containing_elements(mesh, lon, lat, find_nearest_nodes(mesh, lon, lat))
    assert not touch[e[0]]
    en = np.asarray(mesh.elem_nodes)
    on = np.isin(mesh.nodes_lon, (0, 6)) | np.isin(mesh.nodes_lat, (0, 6))
    want = np.array([any(on[n] for n in row if n >= 0) for row in en])
    np.testing.assert_array_equal(touch, want)
