"""The edge walk (``numerics.elem_search: walk``) in runs with icebergs and with sea ice.

The walk looks for the element of a particle from the last one known, ``local`` from the nearest
node: every variable of the output is the same to the bit.  The cases are those of
``tests/_iceberg_case.py``, ``tests/_side_iceberg_case.py``, ``tests/_ice_strip.py`` and the
sea-ice run tests.  Runs in 3-D without ice on cell sides are in ``tests/test_side_walk_3d.py``.
"""
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.core.mesh import find_containing_elements, find_nearest_nodes
from kelp.core.particles import ParticleStatus
from kelp.engine import coast
from kelp.numerics import ice_drift
from tests import _ice_strip as strip, _iceberg_case as ic, _side_iceberg_case as case
from tests import test_sea_ice_consumers as pure, test_sea_ice_runs as ice
from tests import test_side_ice_runs as side
from tests.test_side_iceberg_runs import _same


@pytest.fixture(scope="module", autouse=True)
def _drivers(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.getbasetemp() / "walk_drivers"))
        yield


def _both(cfg, run):
    """What ``run(cfg)`` gives with ``local`` and with ``walk``, the first after a comparison."""
    out = []
    for how in ("local", "walk"):
        doc = yaml.safe_load(Path(cfg).read_text())
        doc["numerics"]["elem_search"] = how
        Path(cfg).write_text(yaml.safe_dump(doc, sort_keys=False))
        out.append(run(cfg))
    _same(out[1], out[0])
    return out[0]


def _store(path):
    """Every variable of a NetCDF store but the restart block, which holds the elements."""
    with xr.open_dataset(path, decode_times=False) as ds:
        return {name: a.values for name, a in ds.items() if not name.startswith("restart")}


@pytest.fixture
def elements(monkeypatch):
    """In a run with ``walk``, after every hold and slide of a berg and every step of pure ice: the
    elements the particles carry are those that hold them.  Gives the number looked at."""
    seen = [0]

    def check(state, mesh, on):
        if state.elem is None:
            return
        lon, lat = state.lon[on], state.lat[on]
        want, inside = find_containing_elements(mesh, lon, lat, find_nearest_nodes(mesh, lon, lat))
        assert inside.all()
        np.testing.assert_array_equal(state.elem[on], want)
        seen[0] += lon.size

    def hold(before, after, status0, reason0, mesh, **kw):
        state, held, slid = hold_at_coast(before, after, status0, reason0, mesh, **kw)
        check(state, mesh, (state.status == ParticleStatus.SURFACED) & ((held > 0) | (slid > 0)))
        return state, held, slid

    def step(state, vel, vel_next, dt_to_next, mesh, *args):
        end = ice_step_2d(state, vel, vel_next, dt_to_next, mesh, *args)
        check(end, mesh, end.alive_mask)
        return end
    hold_at_coast, ice_step_2d = coast.hold_at_coast, ice_drift.ice_step_2d
    monkeypatch.setattr(coast, "hold_at_coast", hold)
    monkeypatch.setattr(ice_drift, "ice_step_2d", step)
    return seen


# ---------------------------------------------------------------------------
# icebergs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("layout", ["node", "element", "healpix", "nemo", "nemo 2-D"])
def test_the_fleet(tmp_path, elements, layout):
    """Eight bergs over eight days: aground, afloat again, in the ice, along the coast, melted.
    Mutant: ``hold_at_coast`` keeps the element of the step that was undone -> red by the
    elements; the paths stay, as the walk looks anywhere from a wrong start."""
    if layout.startswith("nemo"):
        three_d = layout == "nemo"
        cfg = case.fleet(tmp_path, three_d=three_d, berg={} if three_d else ic.SURFACE)[0]
    elif layout == "node":
        cfg = ic.fleet(tmp_path)[0]
    else:
        days = np.arange(0.0, 9.1, 0.25)
        sea = ic.ocean(tmp_path, layout, days=days, half=4.0,
                       u=lambda d, z, lon, lat: 0.25 * np.exp(-z / 200.0) + 0.02 * (lat + 65),
                       v=lambda d, z, lon, lat: 0.03 * np.sin(d + lon) * np.exp(-z / 100.0))
        cfg = ic.fleet(tmp_path, sea, {
            "atmos": ic.wind(tmp_path, days, 8.0, 3.0),
            "ice": ic.ice(tmp_path, sea, days, lambda d, lon, lat: np.where(lon < -51.5, 0.95, 0.1),
                          0.1, 0.05, 2.5)})[0]
    out = _both(cfg, ic.run)
    assert out["berg_n_locked"].any()
    if layout != "healpix":                                # a wide patch: no berg gets to its rim
        assert out["berg_n_slid"].sum() + out["berg_n_held"].sum() > 0 and elements[0] > 0


@pytest.mark.parametrize("layout", ["healpix", "mitgcm"])
def test_along_a_coast(tmp_path, elements, layout):
    """Bergs pushed against the staircase of a HEALPix extract and the eastern border and an
    island of a MITgcm box."""
    days = np.arange(0.0, 11.1, 0.5)
    streams = {"atmos": ic.wind(tmp_path, np.arange(0.0, 11.1, 0.25), 6.0, 3.0)}
    if layout == "healpix":
        sea = ic.ocean(tmp_path, layout, days=days, u=0.06, v=0.2, half=6.0)
        seeds = [ic.row(ic.LON0 + 11.5, ic.LAT0 - 1.5, 1000, 800, 200),
                 ic.row(ic.LON0 + 9.0, ic.LAT0 + 2.0, 300, 200, 60)]
        cfg = ic.berg_config(tmp_path, sea, seeds, streams, dt=6 * ic.HOUR, n_steps=40)
    else:
        sea, _ = case.mitgcm(tmp_path, days=days, u=-0.2, v=0.1, islands=[(5, 4)])
        seeds = [ic.row(-50.6, -64.2, 1000, 800, 60), ic.row(-49.0, -64.8, 1000, 800, 60),
                 ic.row(-51.2, -65.6, 300, 200, 30)]
        cfg = case.config(tmp_path, sea, seeds, streams, dt=6 * ic.HOUR, n_steps=40)
    out = _both(cfg, ic.run)
    assert out["berg_n_slid"].sum() > 5 and elements[0] > 5


# ---------------------------------------------------------------------------
# sea ice
# ---------------------------------------------------------------------------

def _pure(cfg):
    pure._run(cfg)
    return _store(pure._store(cfg))


def test_pure_ice_fesom2(tmp_path, elements):
    """Drift, landfast ice and its release, and ends at the ice edge.
    Mutant: ``elem`` kept from the step before -> red by the elements."""
    out = _both(pure._scene(tmp_path, seeds=pure._lattice(), break_out=True), _pure)
    assert len(np.unique(out["status"])) > 1 and out["landfast_entries"].any()
    assert elements[0] > 0


def test_pure_ice_healpix(tmp_path, elements):
    """Seeds around the corner of the ice of the first day; some end in open water."""
    healpy = pytest.importorskip("healpy")
    paths = ice._healpix_paths(tmp_path / "stores", 6)
    lon, lat = healpy.pix2ang(16, healpy.xyf2pix(16, 4, 7, 5, nest=True), nest=True, lonlat=True)
    seeds = [(lon + a, lat + b) for a in np.linspace(-9.0, 9.0, 10) for b in (-3.0, 0.0, 4.0)]
    cfg = ice._healpix_case(tmp_path / "run", paths, seeds, time={"start_time_idx": 0,
                                                                "n_steps": 96})

    def run(path):
        return {name: a.values for name, a in ice._run(path)[0].items()
                if not name.startswith("restart")}
    out = _both(cfg, run)
    assert len(np.unique(out["status"][:, -1])) > 1 and elements[0] > 0


@pytest.mark.parametrize("layout", ["node", "elem"])
def test_two_state_fesom2(tmp_path, layout):
    """The moving ice edge passes a row of particles; those in the water also diffuse."""
    seeds = [(float(x), y) for x in range(100, 700, 40) for y in (-1.0, 0.3, 2.0)]
    cfg = strip.strip_case(tmp_path, layout=layout, **strip.world_a(
        x0=seeds, n_steps=230, kh=0.5, module={"counts": True}))
    out = _both(cfg, lambda path: dict(strip.run(path).t))
    assert out["ice_entries"].sum() > 5 and out["ice_releases"].sum() > 0


@pytest.mark.parametrize("mode", ["pure", "two_state", "two_state 3-D"])
@pytest.mark.parametrize("model", side.MODELS)
def test_ice_on_cell_sides(tmp_path, capsys, elements, model, mode):
    """Seeds in the ice, on the sides between its cells, over a shallow cell, in open water and
    before land; the ice goes three cells in the run.
    Mutant: the ice velocity of the start element at every stage -> red."""
    three_d = mode.endswith("3-D")
    levels = np.full((side.NY, side.NX) if model == "nemo" else (10, 12), 4)
    levels[side.SHALLOW] = 1
    levels[6:, 4] = 0
    files = side._files(tmp_path, model, levels=levels, speed=0.5, ocean=0.2, thin=20.0)
    x, y = np.meshgrid(np.arange(0.02, 0.8, 0.04), np.arange(0.11, 0.8, 0.07))
    seeds = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)][: 3 if three_d else 2])
    more = {"pure": {"diagnostics": True}} if mode == "pure" else {"module": {"counts": True}}
    cfg = side._config(tmp_path, model, files, seeds, three_d=three_d, n=16, dt=3600.0, **more)
    out = _both(cfg, lambda path: side._run(path, capsys)[1])
    cell = np.floor(np.column_stack([out["release_lon"], out["lon"]]) / 0.1)
    assert (cell[:, -1] != cell[:, 0]).mean() > 0.2 and len(np.unique(out["status"])) > 1
    assert (elements[0] > 0) == (mode == "pure")
