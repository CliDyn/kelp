"""Icebergs on layers that follow the bottom (``mesh.type: roms`` in 3-D), files of ``tests/_roms_files.py``.

A berg of the draft ``D`` feels the mean of the water over ``D``: of the layers of the cell that holds it, which
have thicknesses of their own in every cell and move with the surface.  The answers are worked out here from
the layers of the model.  Each test names the change of the source (mutant) that turns it red."""
import numpy as np
import pytest
import xarray as xr

from kelp.engine.capabilities import RunFacts, check_capabilities
from tests import _iceberg_case as ic
from tests import _surface_drift_synth as sd
from tests._roms_files import Case, make
from tests.test_roms_reader import HOUR, _track, _yaml
from tests.test_terrain_modules import T0

AREA = {"lon": np.array([4.0, 5.0, 6.0]), "lat": np.array([-1.0, 0.0, 1.0])}
#: bergs that neither melt nor follow the ice
STILL = {"decay": False, "lock": False}
SPEED = np.array([0.4, 0.25, 0.1, 0.05, -0.05])        # of the layers, the top first


def _run(folder, seeds, berg, **more):
    sd.wind_file(folder / "calm.nc", T0 + HOUR * np.arange(12), 0.0, 0.0, **AREA)
    module = {**ic.SIZE_COLUMNS, "atmos_stream": "atmos", **STILL, **berg}
    return _track(_yaml(folder, seeds, modules={"iceberg": module},
                        data={"aux_streams": {"atmos": sd.stream(folder / "calm.nc", sd.WIND_ROLES)}}, **more))


def _mean(values, thick, depth):
    """The mean of the layers, the top first, over ``[0, depth]``."""
    low = np.cumsum(thick)
    part = np.clip(depth - (low - thick), 0.0, thick)
    return float((part * values).sum() / depth)


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
@pytest.mark.parametrize("form", [1, 2])
def test_the_mean_over_the_draft_on_a_slope(tmp_path, form):
    """The bed falls to the east, the surface rises with time.  A step moves a berg by the mean of the layers of
    its cell: in 3-D it is the transport of a layer that goes evenly between the records and across the cell.
    Mutants: the interfaces of the deepest cell for every cell; the layers at rest; the depth not divided by J."""
    c = Case(h=np.tile(20.0 + 12.0 * np.arange(9), (4, 1)), mask=np.ones((4, 9), int), K=5, south=0.0, form=form,
             hc=10.0)
    level = np.array([0.0, 2.0, 4.0, 6.0])
    make(tmp_path / "a.nc", c, np.tile(SPEED[None, :, None, None], (4, 1, 4, 8)), np.zeros((4, c.K, 3, 9)),
         level[:, None, None] * np.ones(c.h.shape))
    drafts, x0 = np.array([3.0, 15.0, 40.0, 70.0]), np.array([0.6, 1.9, 3.5, 5.2])      # in cells
    steps, dt = 15, 600.0
    seeds = [ic.row(c.west + c.d[0] * x, 0.012, 600.0, 500.0, d / ic.RATIO) for x, d in zip(x0, drafts)]
    out = _run(tmp_path, seeds, {}, dt=dt, n_steps=steps, numerics={"integrator": "euler"})
    Hz = np.stack([c.Hz(z)[::-1, 1] for z in level])                        # (record, layer, i)
    x = x0.copy()
    for n in range(steps):
        k, a = int(n * dt // HOUR), n * dt / HOUR % 1
        for b, d in enumerate(drafts):
            i, f = int(x[b]) + 1, x[b] % 1
            H = (1 - a) * Hz[k] + a * Hz[k + 1]
            carried = SPEED * ((1 - f) * 0.5 * (H[:, i - 1] + H[:, i]) + f * 0.5 * (H[:, i] + H[:, i + 1]))
            x[b] += dt * _mean(carried / H[:, i], H[:, i], d) * c.pm[1, i]
        # the lengths of the model and of KELP on its sphere differ by 0.15 %
        np.testing.assert_allclose(((out["lon"][:, n] - c.west) / c.d[0] - x0) / (x - x0), 1.0, atol=3e-3,
                                   err_msg=f"step {n}")
    assert (np.abs(x - x0) / c.pm[1, 1] > 100.0).all() and (np.floor(x) != np.floor(x0)).any()


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
def test_the_water_over_the_draft(tmp_path):
    """The melt follows the temperature over the draft and at the keel: 90 m of water that lie 30 m above the
    level at rest in stretched layers melt a berg as 90 m at rest in even layers do, where the temperature falls
    evenly with depth below the surface.
    Mutants: the scalar averaged over the interfaces of the deepest cell; its depth not divided by J."""
    melt = {}
    for hc, h, up in ((0.0, 60.0, 30.0), (1e6, 90.0, 0.0)):
        folder = tmp_path / f"hc{hc:g}"
        folder.mkdir()
        c = Case(h=np.full((4, 9), h), mask=np.ones((4, 9), int), K=60, south=0.0, hc=hc)
        c.h[:, 6:] = 200.0                               # the deepest cell has other layers
        zeta = np.full((4, 4, 9), up)
        mid = lambda z: 0.5 * (z[1:] + z[:-1])
        depth = up - mid(c.z_w(zeta[0]))[::-1]
        temp = np.broadcast_to(6.0 - 0.05 * depth, (4, *depth.shape))
        make(folder / "a.nc", c, np.zeros((4, 60, 4, 8)), np.zeros((4, 60, 3, 9)), zeta,
             scalars={"temp": temp, "salt": 0 * temp + 34.0},
             change=lambda d: d.assign(temp=d.temp.assign_attrs(units="Celsius")))
        seeds = [ic.row(c.west + 0.03, 0.012, 600.0, 500.0, d / ic.RATIO) for d in (5.0, 20.0, 50.0)]
        out = _run(folder, seeds, {"decay": True, "temp_var": "temp", "salt_var": "salt", "mass_quantum_kg": 1.0,
                                   "capsize": False, "basal_level": "keel", "side_melt": "merino2016"})
        melt[hc] = {n: out[n][:, -1].astype(float) for n in ("berg_melt_basal", "berg_melt_side")}
    for name, got in melt[0.0].items():
        assert (got > 0).all()
        np.testing.assert_allclose(got, melt[1e6][name], rtol=0.02, err_msg=name)


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
def test_a_berg_on_ground_that_falls_dry(tmp_path):
    """The water is that of the model in dry cells too, over ground above its zero; the berg lies aground while
    its draft is larger, and floats again.  Mutants: the depth at rest for that of the water; ``h`` of the
    model for the depth at rest."""
    c = Case(h=np.full((4, 9), -1.0), mask=np.ones((4, 9), int), K=5, south=0.0, hc=0.0)
    level = np.array([11.0, 5.0, 0.5, 0.5, 8.0, 11.0])
    make(tmp_path / "a.nc", c, np.zeros((6, c.K, 4, 8)), np.zeros((6, c.K, 3, 9)),
         level[:, None, None] * np.ones(c.h.shape), dcrit=0.1)
    drafts = np.array([0.9, 3.0, 8.0])
    seeds = [ic.row(c.west + 0.03, 0.012, 30.0, 20.0, d / ic.RATIO) for d in drafts]
    _run(tmp_path, seeds, {}, dt=600, n_steps=30)
    out = xr.open_zarr(tmp_path / "run.zarr", decode_times=False)
    water = np.interp(600.0 * np.arange(1, 31), HOUR * np.arange(6), np.maximum(level - 1.0, 0.1))
    np.testing.assert_allclose(out["berg_water_depth"], np.broadcast_to(water, (3, 30)), atol=2e-6)
    np.testing.assert_array_equal(out["status"], np.where(drafts[:, None] > water, ic.SETTLED, ic.SURFACED))
    assert list(out["berg_n_refloated"]) == [1, 1, 1]


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
@pytest.mark.parametrize("dcrit", [None, 0.1])
def test_a_berg_in_dense_ice(tmp_path, dcrit):
    """In ice denser than 86 % that is thick enough the berg goes with ``uice`` of the files, against the water; in
    thin cover with the water.  Mutants: the ice of the files not read in 3-D; no ice where cells can fall dry."""
    c = Case(h=np.tile(60.0 + 12.0 * np.arange(9), (4, 1)), mask=np.ones((4, 9), int), K=5, south=0.0)
    flow = np.full((4, c.K, 4, 8), -0.2)
    make(tmp_path / "a.nc", c, flow, np.zeros((4, c.K, 3, 9)), np.zeros((4, 4, 9)), dcrit=dcrit)
    clock = xr.open_dataset(tmp_path / "a.nc", decode_cf=False).ocean_time
    out = {}
    for name, cover in (("dense", 0.95), ("open", 0.05)):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "a.nc").symlink_to(tmp_path / "a.nc")
        fill = {"_FillValue": np.float32(1e37)}
        xr.Dataset({n: (("ocean_time", *d), np.full((4, *shape), x, "f4"), {**fill, "units": unit}) for n, d, shape, x, unit in (
            ("uice", ("eta_u", "xi_u"), (4, 8), 0.3, "meter second-1"),
            ("vice", ("eta_v", "xi_v"), (3, 9), 0.0, "meter second-1"),
            ("aice", ("eta_rho", "xi_rho"), (4, 9), cover, "1"), ("hice", ("eta_rho", "xi_rho"), (4, 9), 3.0 * cover, "meter"))},
            coords={"ocean_time": clock}).to_netcdf(folder / "ice.nc")
        sd.wind_file(folder / "calm.nc", T0 + HOUR * np.arange(12), 0.0, 0.0, **AREA)
        streams = {"atmos": sd.stream(folder / "calm.nc", sd.WIND_ROLES),
                   "ice": {"reader": "roms", "path": "ice.nc", "time_averaging": "instant",
                           "variables": {"u": "uice", "v": "vice", "conc": "aice", "volume": "hice"}}}
        module = {**ic.SIZE_COLUMNS, "atmos_stream": "atmos", "decay": False, "lock": True, "ice_stream": "ice",
                  "thickness_source": "volume"}
        out[name] = _track(_yaml(folder, [ic.row(c.west + 4.5 * c.d[0], 0.012, 600.0, 500.0, 40.0)], n_steps=12,
                                 modules={"iceberg": module}, data={"aux_streams": streams}))
    way = {n: (o["lon"][0, -1] - o["release_lon"][0]) * 111120.0 * np.cos(np.deg2rad(0.012)) / (12 * 600.0) for n, o in out.items()}
    held = [int(xr.open_zarr(tmp_path / n / "run.zarr", decode_times=False)["berg_n_locked"][0]) for n in ("dense", "open")]
    assert held == [12, 0]
    np.testing.assert_allclose([way["dense"], way["open"]], [0.3, -0.2], atol=0.01)


def test_the_row_of_the_table():
    """Mutant: the row that refuses every other module before that of the icebergs."""
    facts = dict(backend="numba", mesh="side", vertical="terrain", integrator="rk2", composition=None, time_dir=1.0)
    assert check_capabilities(RunFacts(diffusion="off", **facts), ["iceberg"])
    with pytest.raises(ValueError, match="a random walk stands for unresolved eddies"):
        check_capabilities(RunFacts(diffusion="uniform", **facts), ["iceberg"])
