"""``modules.tides`` in 3-D: over a slope a particle keeps its share of the depth, below an ice shelf its
share of the water between the ice and the bed, and the vertical speeds of the other modules add up with it."""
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


def test_share_of_the_depth_with_the_tide_of_the_nearest_water(tmp_path):
    """Over land of the atlas, with ``on_missing: nearest``, the depth follows the tide too.
    Mutant: the vertical part asks whether the atlas itself has a value -> red."""
    case, module = slope(tmp_path), tides(tmp_path / "atlas")
    write_fes(tmp_path / "atlas", ("m2",), lambda c, x, y: M2 + 0j, lambda c, x, y: 0j, lon=np.arange(8.0, 12.1, 0.25),
              lat=np.arange(38.0, 42.1, 0.25), dry=lambda x, y: (abs(x - 10.0) < 0.9) & (abs(y - 40.0) < 0.9))
    module["tides"]["on_missing"] = "nearest"
    t = go(tmp_path / "a", case, module, [(10.0, 40.0, float(0.5 * depth(10.0)))], steps=72)
    assert np.ptp(t["lon"]) > 0.07 and list(t["tides_missing_steps"]) == [72]
    assert np.abs(t["z"] / depth(t["lon"]) - 0.5).max() < 0.002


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


def below_the_ice(tmp, draft, seeds, *, dry=None, steps=24, **sections):
    """Still water below an ice shelf over a bed at 400 m, and the tide along the parallel; 12 h."""
    case = cavity.build(tmp / "in", draft, u=0.0)
    write_fes(tmp / "atlas", ("m2",), lambda c, x, y: M2 + 0j, lambda c, x, y: 0j, dry=dry,
              lon=np.arange(-1.0, 4.1, 0.25), lat=np.arange(59.0, 62.1, 0.25))
    module = {"tides": {"atlas": "fes2014", "path": str(tmp / "atlas")}}
    cfg = shelf.config(case.shelf, tmp / "run", seeds, dt=1800.0, n_steps=steps,
                       modules={**module, **sections.pop("modules", {})}, **sections)
    rc, text = oc.kelp("run", cfg)[:2]
    assert rc == 0, text
    return case, sd.traj(tmp / "run" / "tracks.nc"), text


def test_share_of_the_water_below_the_ice(tmp_path):
    """The base of the ice falls by 200 m over 28 km: a particle keeps its share of the way from the base to the
    bed, both linear between the nodes.  Mutants: no tide there -> red (at rest); the share of the whole depth
    -> red (no change of z)."""
    share = np.array([0.4, 0.7, 0.95])
    case = cavity.build(tmp_path / "look", cavity.RAMP, u=0.0)
    x, y, _ = cavity._grid()
    row = np.flatnonzero(np.isclose(y, 60.2))
    top = lambda lon: np.interp(lon, x[row], case.node_top[row])
    seeds = [(1.25, 60.2, float(top(1.25) + f * (400.0 - top(1.25)))) for f in share]
    _, t, _ = below_the_ice(tmp_path, cavity.RAMP, seeds)
    assert (t["status"] == 1).all() and (np.ptp(t["lon"], axis=1) > 0.1).all()
    assert (np.ptp(t["z"], axis=1) > [15.0, 7.0, 1.0]).all()
    got = (t["z"] - top(t["lon"])) / (400.0 - top(t["lon"]))
    assert np.abs(got - share[:, None]).max() < 0.002
    # backward the same; mutant: ``tide_sink`` without the direction of time -> red
    _, t, _ = below_the_ice(tmp_path / "back", cavity.RAMP, seeds, mode={"time_dir": -1.0}, time={"start_time_idx": 3})
    assert (t["status"] == 1).all() and (np.ptp(t["z"], axis=1) > [15.0, 7.0, 1.0]).all()
    got = (t["z"] - top(t["lon"])) / (400.0 - top(t["lon"]))
    assert np.abs(got - share[:, None]).max() < 0.002


def test_the_wind_stays_above_the_ice(tmp_path):
    """The tide moves a particle below the ice as one in the open sea, the wind beside it does not; a step
    without a value of the atlas is counted there too.  Mutant: ``covered`` not looked at for the wind, or
    looked at for the tide -> red."""
    from tests.test_ceiling_modules import _latlon
    wind = _latlon(tmp_path, "wind", "m s-1", u10=0.0, v10=10.0)
    seeds = [(1.5, 60.2, 8.0), (0.5, 60.2, 8.0), (1.9, 60.2, 8.0)]
    _, t, text = below_the_ice(tmp_path, cavity.STEP1, seeds, steps=6, dry=lambda x, y: x > 1.6,
                               data={"aux_streams": {"atmos": wind}},
                               modules={"windage": {"stream": "atmos", "wind_factor": 0.03, "depth": 10.0}})
    assert "1 of 3 points without a value (no tide there), 2 below an ice shelf" in text
    way = t["lon"][:, -1] - t["lon"][:, 0]
    assert way[1] > 0.05 and way[0] == pytest.approx(way[1], rel=1e-3) and way[2] == 0.0
    assert np.ptp(t["lat"][0]) < 1e-9 and t["lat"][1, -1] - 60.2 > 0.003
    assert list(t["tides_missing_steps"]) == [0, 0, 6]
