"""Cells of ROMS and CROCO that fall dry (``WET_DRY``): synthetic files of ``tests/_roms_files.py``.

A cell is dry with ``zeta + h <= Dcrit``; its water does not leave it.  ``h`` is below 0 where the ground
lies above the zero of the model.  Each test names the change of the source (mutant) that turns it red.
"""
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from kelp.core.particles import ParticleStatus
from kelp.core.side_grid import E, N, S, W
from kelp.readers.roms.reader import RomsReader as Reader
from kelp.readers.roms._grid import Layers, load_grid
from tests._roms_files import Case, make
from tests.test_roms_reader import HOUR, _cells, _on_cells, _open, _refused, _track, _yaml

DCRIT = 0.1
#: 6 x 8 rho points: from 5 m of water to ground 3 m above the zero of the model; land in one corner
H = 5.0 - 8.0 * np.arange(8) / 7.0 + 0.3 * np.arange(6)[:, None]
MASK = np.ones((6, 8), int)
MASK[0, :2] = MASK[2, 3] = 0


def _case(**more):
    return Case(**{"h": H, "mask": MASK, "K": 5, "south": 0.0, **more})


def _fields(c, records=2, seed=4):
    rng = np.random.default_rng(seed)
    ny, nx = c.h.shape
    zeta = np.maximum(np.linspace(1.5, -1.0, records)[:, None, None] + 0.1 * rng.normal(size=(records, ny, nx)),
                      DCRIT - c.h)
    return (0.2 * rng.normal(size=(records, c.K, ny, nx - 1)), 0.2 * rng.normal(size=(records, c.K, ny - 1, nx)), zeta)


def _still(c, u, v, zeta):
    """The speeds of the model: none between two dry cells."""
    dry = zeta + c.h <= DCRIT + 1e-9
    return np.where((dry[:, 1:] & dry[:, :-1])[None], 0, u), np.where((dry[1:] & dry[:-1])[None], 0, v)


@pytest.mark.parametrize("form,hc", [(2, 20.0), (2, 0.0)])
def test_layers_and_transports(tmp_path, form, hc):
    """Thickness of the layers, transports through the sides and W are those of the model, over ground above
    its zero too.  Mutants: the share of the layers from the depth of rest; the rim with the depth of rest;
    J without the lift of the ground."""
    c = _case(form=form, hc=hc)
    u, v, zeta = _fields(c)
    make(tmp_path / "a.nc", c, u, v, zeta, dcrit=DCRIT)
    mesh, ds, mode = _open(tmp_path / "a.nc")
    sides, z, (j, i) = mesh.sides, mesh.sides.vertical, _cells(mesh, c)
    n = sides.n_wet
    for k in range(2):
        vel = Reader.read_velocities(ds, k, mesh, mode)
        Hz, (a, b) = c.Hz(zeta[k])[::-1], _still(c, u[k], v[k], zeta[k])
        dry = zeta[k] + c.h <= DCRIT + 1e-9
        assert 0 < dry[j, i].sum() < n
        np.testing.assert_allclose(z.cell_h[:, :n] * vel.stretch[:n], Hz[:, j, i], rtol=1e-5)
        on_u, on_v = c.open_sides
        flux = _on_cells(mesh, c, np.where(on_u, a, 0) * 0.5 * (Hz[:, :, 1:] + Hz[:, :, :-1]),
                         np.where(on_v, b, 0) * 0.5 * (Hz[:, 1:] + Hz[:, :-1]))
        for side in (W, E, S, N):
            ids = sides.cell_sides[:n, side]
            np.testing.assert_allclose(vel.u[:, ids] * z.side_h[:, ids], flux[side], rtol=1e-5, atol=1e-9)
        np.testing.assert_allclose(vel.w[:, :n], c.model_w(a, b, zeta[k])[:, j - 1, i - 1], atol=3e-8)


def test_the_share_of_the_layers_by_hand():
    """2 m above the zero, hc = 20 m, one interface, s = -0.5 and C = -0.3: (-10 + 0.6) / 18 = -0.5222 of the
    water.  Form 1, 100 m deep: 34 m of 100."""
    s, C = np.array([-1.0, -0.5, 0.0]), np.array([-1.0, -0.3, 0.0])
    np.testing.assert_allclose(Layers(2, s, C, 20.0).share(np.array([-2.0]))[:, 0], [9.4 / 18, 8.6 / 18])
    np.testing.assert_allclose(Layers(1, s, C, 20.0).share(np.array([100.0]))[:, 0], [0.34, 0.66])


def test_water_without_a_number(tmp_path):
    """Means over a time in which a cell was dry all along hold no zeta, or 0 over ground above the zero:
    a film of water.  Mutant: refused, as a surface below the floor is."""
    c = _case()
    u, v, zeta = _fields(c)
    high = (0, c.K, 0), H < -1.0

    def of_means(d):
        d["zeta"].values[1][H < -2.0] = 1e37
        d["zeta"].values[1][(H < -1.0) & (H >= -2.0)] = 0.0
        return d
    make(tmp_path / "a.nc", c, u, v, zeta, dcrit=DCRIT, change=of_means)
    mesh, ds, mode = _open(tmp_path / "a.nc")
    j, i = _cells(mesh, c)
    at = high[1][j, i]
    vel = Reader.read_velocities(ds, 1, mesh, mode)
    np.testing.assert_allclose((mesh.sides.vertical.cell_h.sum(0) * vel.stretch)[:at.size][at], 0.01, rtol=1e-9)
    assert at.any() and np.isfinite(vel.w).all() and np.isfinite(vel.u).all()


def test_less_water_than_the_film(tmp_path):
    """A model with a Dcrit of 1 mm holds 4 mm of water in a wet cell: that is its depth.  Mutant: the film of
    1 cm in place of all water below it."""
    c = Case(h=np.full((4, 9), -1.0), mask=np.ones((4, 9), int), K=5, south=0.0, hc=0.0)
    zeta = np.full((2, 4, 9), 1.004)
    make(tmp_path / "a.nc", c, np.zeros((2, c.K, 4, 8)), np.zeros((2, c.K, 3, 9)), zeta, dcrit=0.001)
    mesh, ds, mode = _open(tmp_path / "a.nc")
    vel, n = Reader.read_velocities(ds, 0, mesh, mode), mesh.sides.n_wet
    np.testing.assert_allclose((mesh.sides.vertical.cell_h.sum(0) * vel.stretch)[:n], 0.004, rtol=1e-4)


def test_the_mask_in_the_files_of_the_scalars(tmp_path):
    """``wetdry_mask_rho`` given by ``data.ncinput_scalars`` alone says too that cells fall dry.  Mutant: looked
    for in the grid file and the files of the speeds only, which refuses the missing speeds of a later record."""
    c = _case()
    make(tmp_path / "all.nc", c, *_fields(c), dcrit=DCRIT)
    with xr.open_dataset(tmp_path / "all.nc", decode_cf=False) as d:
        d = d.load()
    clock = d["wetdry_mask_rho"].dims[0]
    d[["wetdry_mask_rho", *(v for v in d.variables if d[v].dims == (clock,))]].to_netcdf(tmp_path / "s.nc")
    d = d.drop_vars("wetdry_mask_rho")
    for name in ("CPP_options", "CPP-options"):
        d.attrs.pop(name, None)
    d.to_netcdf(tmp_path / "a.nc")
    for scalars, found in (("", False), (str(tmp_path / "s.nc"), True)):
        cfg = SimpleNamespace(ncinput=str(tmp_path / "a.nc"), ncinput_scalars=scalars)
        assert (load_grid(str(tmp_path / "a.nc"), cfg, three_d=False).model_h is not None) == found


@pytest.mark.parametrize("three_d", [True, False])
def test_a_particle_waits_for_the_water(tmp_path, three_d, capsys):
    """The ground under it falls dry between 1 and 2 h and has water again from 4 h on.  It moves with the speed
    between the records, 0 at a dry side, and keeps its part of the column.  Mutant: a missing speed refused."""
    c = Case(h=np.full((4, 9), -1.0), mask=np.ones((4, 9), int), K=5, south=0.0, hc=0.0)
    level = np.array([2.0, 1.6, 0.5, 0.5, 1.4, 2.0])
    zeta = level[:, None, None] * np.ones(c.h.shape)
    u = np.full((6, c.K, 4, 8), 0.5)
    make(tmp_path / "a.nc", c, u, np.zeros((6, c.K, 3, 9)), zeta, dcrit=DCRIT)
    path = _yaml(tmp_path, [[c.west + 0.01, 0.01, 0.25]], dt=300, n_steps=60, three_d=three_d)
    out = _track(path)
    assert ("cells can fall dry" in capsys.readouterr().out)
    t = 300.0 * np.arange(1, 61)
    hours, water = HOUR * np.arange(6), np.maximum(level - 1.0, DCRIT)
    fine = np.arange(0, 18001.0)
    # in 3-D it is the transport that goes evenly from record to record
    thick = water if three_d else np.ones(6)
    speed = np.interp(fine, hours, thick * [0.5, 0.5, 0, 0, 0.5, 0.5]) / np.interp(fine, hours, thick)
    way = np.concatenate([[0], np.cumsum(0.5 * (speed[1:] + speed[:-1]))])[t.astype(int)]
    # the lengths of the model and of KELP on its sphere differ by 0.15 %
    np.testing.assert_allclose((out["lon"][0] - c.west - 0.01) / c.d[0] / c.pm[0, 0], way, rtol=2.5e-3)
    waits = (t > 2 * HOUR) & (t <= 3 * HOUR)
    assert np.ptp(out["lon"][0][waits]) == 0.0 and (out["status"][0] == 1).all()
    if three_d:
        np.testing.assert_allclose(out["z"][0], 0.25 * np.interp(t, hours, water), rtol=1e-4)


@pytest.mark.parametrize("three_d", [True, False])
def test_stranded_while_dry(tmp_path, three_d):
    """``criteria: [on_failure, depth]`` with the mask of the model: the particle lies on the ground while the
    cell is dry and is free again with the water.  Mutants: the mask by the nearest corner; the wet
    mask taken for the dry one."""
    c = Case(h=np.full((4, 9), 1.0), mask=np.ones((4, 9), int), K=5, south=0.0, hc=0.0)
    zeta = np.ones((6, 4, 9))
    zeta[2:4, 1, 4:] = -1.0                     # in the lower of the two rows; its cells and corners differ in number
    make(tmp_path / "a.nc", c, np.zeros((6, c.K, 4, 8)), np.zeros((6, c.K, 3, 9)), zeta, dcrit=DCRIT)
    beach = {"enabled": True, "criteria": ["on_failure", "depth"], "dry_mask_var": "dry_rho",
             "resuspension": "auto", "min_wet_steps": 1}
    # the second falls dry; the nearest corners of both lie between the rows
    seeds = [[c.west + c.d[0] * x, c.d[1] * y, 0.1] for x, y in ((4.4, 1.2), (4.4, 0.8))]
    out = _track(_yaml(tmp_path, seeds, dt=600, n_steps=30, three_d=three_d, numerics={"beaching": beach}))
    dry = np.interp(600.0 * np.arange(30), HOUR * np.arange(6), [0, 0, 1, 1, 0, 0])
    status = np.asarray(out["status"])
    assert (status[0] == 1).all()
    np.testing.assert_array_equal(status[1][dry > 0.7] == ParticleStatus.BEACHED, True)
    np.testing.assert_array_equal(status[1][dry < 0.3] == 1, True)


def test_the_wet_mask_is_no_dry_mask(tmp_path, capsys):
    """Mutant: taken without a word."""
    c = _case()
    make(tmp_path / "a.nc", c, *_fields(c), dcrit=DCRIT)
    beach = {"enabled": True, "criteria": ["on_failure", "depth"], "dry_mask_var": "wetdry_mask_rho"}
    _refused_run(tmp_path, capsys, "set beaching.dry_mask_var: dry_rho", beach)


def test_a_run_without_the_mask(tmp_path, capsys):
    """No cell falls dry there; the text names the variable that is missing."""
    c = _case(h=H + 10.0)
    make(tmp_path / "a.nc", c, *_fields(c))
    beach = {"enabled": True, "criteria": ["on_failure", "depth"], "dry_mask_var": "dry_rho"}
    _refused_run(tmp_path, capsys, "wetdry_mask_rho", beach)


def _refused_run(folder, capsys, text, beach):
    from kelp.cli.main import main as kelp
    from tests._info_refusal import refusal
    path = _yaml(folder, [[5.03, 0.015, 0.1]], numerics={"beaching": beach})
    assert kelp(["info", str(path)]) == 1
    assert text in capsys.readouterr().err
    with refusal(Exception) as err:
        kelp(["run", str(path)])
    assert text in str(err.value) and not (folder / "run.zarr").exists()


def test_ground_above_the_reach_of_the_transform(tmp_path, capsys):
    """``h <= -hc``: the model itself has no layers there."""
    _refused(tmp_path, capsys, "layers without a thickness above 0", more={"h": H, "mask": MASK, "hc": 2.0, "rivers": []},
             change=lambda d: d.assign(wetdry_mask_rho=d.zeta * 0 + 1))
