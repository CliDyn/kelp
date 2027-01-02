"""``modules.tides`` on cells with velocities on their sides whose layers follow the bottom (ROMS, CROCO), in 3-D.

The steps themselves keep a particle in its layer when it passes into the next cell and when the sea level moves; the
module adds the current and no vertical speed of its own.  The grids, their files and the reader are those of
``tests/_terrain_case.py``, the atlas is made up and uniform; expected paths are worked out here."""
import numpy as np
import pytest

from kelp.numerics.tides import power_law_share, time_factors
from tests import _surface_drift_synth as sd
from tests import test_buoyancy_resuspend_terrain as ponds
from tests._terrain_case import D, grid, write
from tests._tides_files import write_fes
from tests.test_terrain_modules import ALIVE, EVERY, K, SILL, STAY, TIDE, _run, slope    # noqa: F401 (slope: a fixture)
from tests.test_tides_run import CONS, tides

EAST = {"m2": 0.25 + 0.1j, "k1": -0.1 + 0.05j}


def tide(t, constants=EAST):
    """The eastward tide of the atlas ``t`` seconds after the first record, 1 January 2020."""
    days = float((np.datetime64("2020-01-01") - np.datetime64("2000-01-01T12:00")) / np.timedelta64(1, "D"))
    f = np.ravel(time_factors(CONS, days + t / 86400.0))
    return float(sum((constants[c] * f[k]).real for k, c in enumerate(CONS)))


def atlas(folder, constants=EAST):
    write_fes(folder, CONS, lambda c, x, y: constants[c], lambda c, x, y: 0j)
    return tides(folder)


def cell(x):
    """The cell of the channel at ``x`` degrees, counted in the raster."""
    return np.floor(np.asarray(x) / D).astype(int)


@pytest.mark.parametrize("flow,hc,time_dir", [(5.0, 0.0, 1.0), (5.0, 0.0, -1.0), (0.0, 20.0, 1.0)])
def test_current_plus_tide_over_a_sill(tmp_path, flow, hc, time_dir):
    """The way is that of the sum: the transport ``flow`` (m2/s) over the water of the cell, and the tide.  The particle
    keeps its layer and its place in it, in cells of 40 to 100 m and under a stretch of 0.5 to 1.4.
    Mutants: the vertical speed of z-levels on top -> z is off by metres; no tide -> the way is off by a kilometre."""
    g = grid(SILL, hc=hc)
    u = np.where(g.wet & np.roll(g.wet, 1, axis=1), flow / g.h_u.sum(axis=0), 0.0) * np.ones((K, 1, 1))
    u = u / TIDE[:, None, None, None]
    write(tmp_path, g, u, 0.0 * u, stretch=TIDE[:, None, None] * np.ones(g.wet.shape), seconds=EVERY)
    levels = np.vstack([np.zeros(g.wet.shape[1]), np.cumsum(g.cell_h[:, 3], axis=0)])           # (K + 1, column)
    water = lambda t: np.interp(t, EVERY * np.arange(5), TIDE)
    place, x0, y0 = np.array([0.4, 1.7, 2.5, 4.3]), 0.0853, -0.5 * D
    start, seconds = 0.0 if time_dir > 0 else 4 * EVERY, 3 * EVERY
    depth = lambda x, t: water(t) * np.interp(place, np.arange(K + 1), levels[:, int(cell(x))])
    out = _run(tmp_path, [(x0, y0, z) for z in depth(x0, start)], steps=int(seconds / 120), dt=120.0,
               modules=atlas(tmp_path / "atlas"), mode={"time_dir": time_dir},
               **({} if time_dir > 0 else {"time": {"start_date": "2020-01-01T12:00"}}))
    speed = lambda t, x, y: (time_dir * (flow / (levels[-1, cell(x)] * water(start + time_dir * t))
                                         + tide(start + time_dir * t)), 0.0)
    lon, _ = sd.rk4_geo([x0], [y0], speed, 10.0, int(seconds / 10))
    assert (out["status"] == ALIVE).all()
    assert np.abs(out["lon"][:, -1] - lon[0]).max() * 111e3 < 5.0
    assert cell(lon[0]) != cell(x0) and abs(lon[0] / D - np.rint(lon[0] / D)) * 1111.0 > 10.0
    np.testing.assert_allclose(out["z"][:, -1], depth(lon[0], start + time_dir * seconds), rtol=1e-3)


def test_the_stress_on_the_bed_holds_the_tide(tmp_path):
    """Grains in cells of 1, 4 and 60 m: the stress is that of the model current in the lowest layer and the share of
    the tide in its middle, here 0.10, 0.50 and 12.7 m above the bed.  Mutants: the whole tide; the share of one cell
    for every cell."""
    bed = ponds.Ponds(tmp_path, [1.0, 4.0, 60.0], ponds.SHEAR)
    east = {"m2": 0j, "k1": 0.4 + 0j}
    # the first step lets the grains settle, the second one starts after 600 s
    u = 0.3 + power_law_share(0.5 * bed.lowest, bed.depths) * tide(600.0, east)
    want = [ponds._tau(a, 0.5 * thick) for a, thick in zip(u, bed.lowest)]
    whole = [ponds._tau(0.3 + tide(600.0, east), 0.5 * thick) for thick in bed.lowest]
    assert min(abs(a / b - 1.0) for a, b in zip(whole, want)) > 0.03
    module = ponds._module(ponds._block())
    module["modules"].update(atlas(tmp_path / "atlas", east))
    seeds = bed.seeds(np.repeat([0, 1, 2], 2), ponds._around(*want))
    ponds._assert_bracketed(_run(tmp_path, seeds, steps=3, dt=600.0, **module)["status"])


def test_sinking_grains_in_the_tide(tmp_path):
    """Grains that sink at a speed of their own over a flat bed, in water at rest: the tide carries them away and does
    not change their depth."""
    g = grid(np.full((6, 24), 60.0))
    still = np.zeros((5, K, *g.wet.shape))
    write(tmp_path, g, still, still, seconds=EVERY)
    seeds = [(0.1, 0.0, z, 0.0, 0.0, 0.0, w) for z, w in ((5.0, 1e-3), (30.0, 2e-3), (40.0, -1e-3))]
    sinks = {"buoyancy": {"w_sink": {"source": "seed_column", "column": 7}, **STAY}}
    calm, moved = (_run(tmp_path, seeds, name, steps=36, dt=300.0, modules={**sinks, **more})
                   for name, more in (("calm", {}), ("tide", atlas(tmp_path / "atlas", {"m2": 0j, "k1": 0.2 + 0j}))))
    np.testing.assert_allclose(moved["z"], calm["z"], atol=1e-6)
    assert np.ptp(calm["z"], axis=1).min() > 4.0
    assert np.abs(moved["lon"][:, -1] - calm["lon"][:, -1]).min() * 111e3 > 500.0
