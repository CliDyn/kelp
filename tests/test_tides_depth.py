"""``modules.tides`` in 3-D: over a slope a particle keeps its share of the depth, below an ice shelf there
is no tide, and the vertical speeds of the other modules add up with it."""
import numpy as np
import pytest

from tests import _cavity_case as cavity
from tests import _oil_case as oc
from tests import _shelf_case as shelf
from tests import _surface_drift_synth as sd
from tests._fesom2_synth import grid_geometry, write_meshdiag
from tests._tides_files import write_fes

LEVELS = np.arange(0.0, 161.0, 5.0)
#: a tide along the slope, about 7 km from end to end
M2 = 0.5


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


def depth(lon):
    """40 m at 9.8 E, 120 m at 10.2 E, flat beyond."""
    return np.clip(40.0 + 200.0 * (np.asarray(lon) - 9.8), 40.0, 120.0)


def slope(tmp, shear=0.0):
    """Still water over the slope, 1 x 1 degree around (10 E, 40 N); ``shear`` moves the rows of nodes
    along the parallel, by degrees per degree."""
    lon, lat, tri = grid_geometry(41, 21, 9.5, 39.75, 0.025)
    lon = lon + shear * (lat - 40.0)
    bed = depth(lon)
    elem = (tri - 1).astype(int)
    cell = bed[elem].max(axis=1)
    count = lambda h: np.searchsorted(LEVELS, h - 1e-9) + 1
    (tmp / "data").mkdir(parents=True, exist_ok=True)
    mesh = write_meshdiag(tmp / "data" / "fesom.mesh.diag.nc", "ugrid", geometry=(lon, lat, tri), zbar=-LEVELS,
                          zbar_n_bottom=-bed, nlevels=count(cell), ulevels=np.ones(len(tri)),
                          zbar_e_bottom=-cell, nlevels_nod2D=count(bed) + 1)
    return mesh, sd.fesom2_flow(tmp / "data" / "uv.nc", mesh, sd.hourly(30), 0.0, 0.0, 0.0)


def tides(folder, constituents=("m2",)):
    write_fes(folder, constituents, lambda c, x, y: M2 + 0j, lambda c, x, y: 0j)
    return {"tides": {"atlas": "fes2014", "path": str(folder), "constituents": list(constituents)}}


def go(folder, case, modules, seeds, *, dt=600.0, steps=150, **kw):
    return sd.traj(sd.run(sd.config(folder, *case, modules=modules, streams=None, dt=dt, n_steps=steps, seeds=seeds,
                                    three_d=True, **kw))["traj"])


@pytest.mark.parametrize("integrator,dt,rule", [("rk4", 600.0, "layer"), ("rk2", 600.0, "linear"),
                                                ("euler", 300.0, "layer")])
def test_share_of_the_depth(tmp_path, integrator, dt, rule):
    """Two tides over a slope of 1 : 210, with the current of the layer or linear in depth: every
    particle keeps z / H, near the surface and near the bed;
    the backward run from the end of the path comes back to the place and the depth of the start.

    The bed of a step is that of the nearest node, here up to 2.5 m above the slope: nearer to the
    bed than that a particle is held at it, as in a run without tides.

    Mutants: no vertical term -> red (z / H of the middle one changes by 0.1); the way of a midpoint step
    for Euler, or that of an Euler step for the others -> red."""
    case, module = slope(tmp_path), tides(tmp_path / "atlas")
    share = np.array([0.02, 0.5, 0.95])
    seeds = [(10.0, 40.0, float(s * depth(10.0))) for s in share]
    steps = int(24 * 3600 / dt)
    t = go(tmp_path / "f", case, module, seeds, integrator=integrator, dt=dt, steps=steps, uv_vertical=rule)
    assert (t["status"] == 1).all()
    way = t["lon"].max(axis=1) - t["lon"].min(axis=1)
    assert (way > 0.07).all()                                   # the depth changes by 15 m
    assert np.abs(t["z"] / depth(t["lon"]) - share[:, None]).max() < 0.002
    if integrator != "rk4":
        return
    last = [(float(t["lon"][k, -1]), float(t["lat"][k, -1]), float(t["z"][k, -1])) for k in range(3)]
    b = go(tmp_path / "b", case, module, last, dt=dt, steps=144, time_dir=-1.0, start=24)
    assert np.abs(b["z"] / depth(b["lon"]) - share[:, None]).max() < 0.002
    for k in range(3):
        assert np.hypot(*sd.local_m(*seeds[k][:2], float(b["lon"][k, -1]), float(b["lat"][k, -1]))) < 1.0
        assert b["z"][k, -1] == pytest.approx(seeds[k][2], abs=0.1)


def test_a_triangle_whose_corners_are_not_the_nearest_node(tmp_path):
    """Beside the long side of an obtuse triangle the nearest node is no corner of it; the depth is still that
    of the triangle.  Mutant: the depth of the nearest node there -> red (jumps of z / H)."""
    from kelp.core.config import MeshConfig
    from kelp.core.mesh import find_containing_elements, find_nearest_nodes
    from kelp.readers import get_reader
    case, module = slope(tmp_path, shear=2.0), tides(tmp_path / "atlas")
    seeds = [(10.0 + 0.002 * k, 40.012, float(0.5 * depth(10.0 + 0.002 * k))) for k in range(8)]
    t = go(tmp_path / "a", case, module, seeds, steps=75)
    mesh = get_reader("fesom2").load_mesh(MeshConfig(type="fesom2", meshpath=str(case[0])))
    lon, lat = t["lon"].ravel(), t["lat"].ravel()
    near = find_nearest_nodes(mesh, lon, lat)
    cell, inside = find_containing_elements(mesh, lon, lat, near)
    assert inside.all() and (mesh.elem_nodes[cell] != near[:, None]).all(axis=1).sum() > 10
    assert np.abs(t["z"] / depth(t["lon"]) - 0.5).max() < 0.002


def test_the_sub_steps_of_mixing_do_not_change_it(tmp_path):
    """A vertical step cut in parts by a sinking particle: z over a flat bed is that of the sinking alone, over
    the slope the tide adds its part once."""
    case, module = slope(tmp_path), tides(tmp_path / "atlas")
    sinking = {"buoyancy": {"w_sink": {"source": "constant", "value": 1.0e-4}, "surface_outcome": "clamp_alive",
                            "bed_outcome": "clamp_alive"}}
    seeds = [(10.0, 40.0, 40.0)]
    still = go(tmp_path / "a", case, sinking, seeds, steps=74)
    both = go(tmp_path / "b", case, {**module, **sinking}, seeds, steps=74)
    assert still["z"][0, -1] == pytest.approx(40.0 + 1.0e-4 * 74 * 600.0, abs=1e-6)
    # after a tide the particle is back: the sinking is stretched with the water on its way, no more
    assert both["lon"][0, -1] == pytest.approx(10.0, abs=2e-3)
    assert both["z"][0, -1] == pytest.approx(still["z"][0, -1], abs=0.6)
    assert np.abs(both["z"][0] - still["z"][0]).max() > 3.0


def test_no_tide_below_an_ice_shelf(tmp_path):
    """Under the ice a particle stands still and is not counted, and the run says so; in the open sea beside
    it the tide moves it.  Mutant: ``covered`` not looked at -> red."""
    case = cavity.build(tmp_path / "in", cavity.FRONT, u=0.0)
    module = tides(tmp_path / "atlas")
    cfg = shelf.config(case.shelf, tmp_path / "run", [(1.5, 60.2, 200.0), (0.5, 60.2, 200.0)], dt=1800.0,
                       n_steps=12, modules=module)
    rc, text = oc.kelp("run", cfg)[:2]
    assert rc == 0
    assert "0 of 2 points without a value, 1 below an ice shelf (KELP adds no tide there)" in text
    assert "Tidal atlas:" in text and "0 of 24 particle steps without a value (modules.tides)" in text
    t = sd.traj(tmp_path / "run" / "tracks.nc")
    assert (t["status"] == 1).all()
    assert np.ptp(t["lon"][0]) == 0.0 and np.ptp(t["lon"][1]) > 0.01
    assert list(t["tides_missing_steps"]) == [0, 0]
