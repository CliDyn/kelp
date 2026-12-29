"""The model's vertical diffusivity (``diffusion.var_az``) on HEALPix stores.

Stores of 192 pixels with four interfaces at 0, 10, 30 and 70 m.  South of the equator a column
has three layers, north of it two, so its bed is at 70 or at 30 m.  ``Kv`` lies on the interfaces
like the vertical velocity: ``1e-3 (k + 1) + 1e-6 pixel + 1e-4 record`` with the number of the
pixel in the nested order, down to the bed and missing below it.
"""
import warnings

import numpy as np
import pytest
import yaml

healpy = pytest.importorskip("healpy")
xr = pytest.importorskip("xarray")

from kelp.cli.main import main as cli_main
from kelp.core.config import DiffusionConfig, ModeConfig, load_config
from kelp.readers import _apply_max_levels
from kelp.readers import healpix as hx
from kelp.readers.healpix import HealpixReader
from kelp.tracking import run_tracking
from kelp.writers import load_trajectories
from tests.test_healpix_3d import _store_3d
from tests.test_healpix_reader import LEVELS_M, NPIX, NSIDE, NTIME, _mesh_cfg, _pix_lonlat, _wet

MODE = ModeConfig(Fdrift2D=False, Fdrift3D=True)
KICK = DiffusionConfig(enabled=True, az_enabled=True, var_az="Kv")


@pytest.fixture(autouse=True)
def _warn_again(monkeypatch):
    monkeypatch.setattr(hx, "_WARNED", set())


def _layers(order="nest"):
    """The number of layers with water in every pixel of the store."""
    lat = _pix_lonlat(NSIDE, order)[1]
    return np.where(_wet(lat), np.where(lat < 0, 3, 2), 0)


def _kv(order="nest"):
    """``Kv`` as the store holds it, ``(time, interface, pixel)``."""
    pix = np.arange(NPIX)
    if order == "ring":
        pix = healpy.ring2nest(NSIDE, pix)
    t, k = np.arange(NTIME)[:, None, None], np.arange(4)[None, :, None]
    n = _layers(order)
    return np.where((k <= n) & (n > 0), 1e-3 * (k + 1) + 1e-6 * pix + 1e-4 * t, np.nan)


def _store(tmp_path, *, order="nest", kv=None, padded=True, edit=None, name="hp.nc"):
    """A store with still water and ``Kv``; ``padded``: u and v on four levels, the last one
    empty, else on three, with ``Kv`` and w on an axis of their own."""
    raw = _store_3d(tmp_path, name="raw.nc", order=order, u_value=0.0, n_finite_levels=_layers(order))
    with xr.open_dataset(raw) as ds:
        ds = ds.load()
    raw.unlink()
    ds["Kv"] = (("time", "level", "value"), _kv(order) if kv is None else kv)
    if not padded:
        ds = ds.drop_vars("level")
        faces = ds[["Kv", "avg_wo"]].rename(level="level_w")
        ds = ds.drop_vars(["Kv", "avg_wo"]).isel(level=slice(0, 3)).assign(faces.data_vars)
    if edit is not None:
        ds = edit(ds)
    for var in ds.variables.values():
        var.encoding = {}
    ds.to_netcdf(tmp_path / name)
    return tmp_path / name


def _read(store, *, record=0, diffusion=KICK, max_levels=None, **mesh_keys):
    mesh = HealpixReader.load_mesh(_mesh_cfg(store, levels=LEVELS_M, **mesh_keys), mode_cfg=MODE)
    if max_levels:
        _apply_max_levels(mesh, ModeConfig(Fdrift2D=False, Fdrift3D=True, max_levels=max_levels))
    with HealpixReader.open_dataset(store, mode_cfg=MODE) as ds:
        return mesh, HealpixReader.read_velocities(ds, record, mesh, MODE, diffusion)


def _config(tmp_path, store, *, seeds=((0.0, -10.0, 5.0),), numerics=None, diffusion=None, data=None,
            n_steps=2, out="out.nc"):
    np.savetxt(tmp_path / "seeds.dat", np.asarray(seeds), fmt="%.10f")
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump({
        "mode": {"Fdrift2D": False, "Fdrift3D": True},
        "mesh": {"type": "healpix", "meshpath": str(store), "levels": list(LEVELS_M)},
        "numerics": {"uv_interp": "barycentric", "dt": 3600.0, "temporal_interp": True,
                     "diffusion": {"enabled": True, "az_enabled": True, "var_az": "Kv",
                                   **(diffusion or {})}, **(numerics or {})},
        "data": {"ncinput": str(store), "inicloud": str(tmp_path / "seeds.dat"),
                 "output_path": str(tmp_path / out), "time_averaging": "instant", **(data or {})},
        "time": {"start_time_idx": 0, "n_steps": n_steps}}))
    return path


def _refused(tmp_path, capsys, store, **kw):
    """The one text of ``kelp info`` and the run; no output exists."""
    path = _config(tmp_path, store, **kw)
    assert cli_main(["info", str(path)]) == 1
    told = capsys.readouterr().err.strip().splitlines()[-1]
    with pytest.raises(ValueError) as err:
        run_tracking(load_config(str(path)))
    assert told == f"error: {err.value}"
    assert not (tmp_path / "out.nc").exists()
    return str(err.value)


# ---------------------------------------------------------------------------
# the values
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("order", ["nest", "ring"])
def test_values_on_the_interfaces_of_the_nodes(tmp_path, order):
    """Each node has the column of its own pixel, whatever the order of the store.
    Mutant: the pixels taken in the order of the store -> red."""
    mesh, vel = _read(_store(tmp_path, order=order), record=2)
    deep = mesh.nodes_lat < 0
    want = 1e-3 * np.arange(1, 5)[:, None] + 1e-6 * mesh._healpix_node_pix + 2e-4
    assert vel.az.shape == (4, mesh.n_nodes) and vel.az.dtype == np.float64
    assert vel.az.flags.c_contiguous
    np.testing.assert_allclose(vel.az[:, deep], want[:, deep], rtol=1e-14)
    np.testing.assert_allclose(vel.az[:3, ~deep], want[:3, ~deep], rtol=1e-14)


def test_below_a_shallow_bed_nothing_mixes(tmp_path):
    """North of the equator the bed is the third interface: its value is kept, the missing one
    below it is 0."""
    mesh, vel = _read(_store(tmp_path))
    shallow = mesh.nodes_lat >= 0
    assert (mesh.depth[shallow] == 30.0).all() and (mesh.depth[~shallow] == 70.0).all()
    assert (vel.az[3, shallow] == 0.0).all()
    assert (vel.az[2, shallow] > 2.9e-3).all() and (vel.az[3, ~shallow] > 3.9e-3).all()


def test_an_axis_of_its_own(tmp_path):
    """u and v on three layers, ``Kv`` and w on ``level_w`` with the four interfaces."""
    _, padded = _read(_store(tmp_path))
    mesh, own = _read(_store(tmp_path, padded=False, name="own.nc"))
    assert own.az.shape == (4, mesh.n_nodes)
    np.testing.assert_array_equal(own.az, padded.az)


def test_max_levels_keeps_the_upper_interfaces(tmp_path):
    store = _store(tmp_path)
    _, whole = _read(store)
    _, cut = _read(store, max_levels=3)
    np.testing.assert_array_equal(cut.az, whole.az[:3])


def test_a_regional_extract(tmp_path):
    """A store of some of the pixels, which ``healpix_index`` names."""
    lon, lat = _pix_lonlat(NSIDE, "nest")
    held = np.flatnonzero((lon < 120.0) & (np.abs(lat) < 45.0))
    store = _store(tmp_path, edit=lambda ds: ds.isel(value=held).assign(
        healpix_index=("value", held)))
    mesh, vel = _read(store)
    assert 0 < mesh.n_nodes <= held.size
    np.testing.assert_allclose(vel.az[1], 2e-3 + 1e-6 * mesh._healpix_node_pix, rtol=1e-14)


def test_a_field_without_records(tmp_path):
    """A climatology with one field for the whole store holds in every record."""
    _, vel = _read(_store(tmp_path, edit=lambda ds: ds.assign(Kv=ds["Kv"].isel(time=0, drop=True))),
                   record=2)
    _, first = _read(_store(tmp_path, name="b.nc"), record=0)
    assert vel.az.max() > 4e-3
    np.testing.assert_array_equal(vel.az, first.az)


@pytest.mark.filterwarnings("ignore:numerics.diffusion.var_az = absent is not used")
def test_without_the_kick_it_is_not_read(tmp_path):
    """The name is of no variable of the store: nobody looks for it."""
    kick = DiffusionConfig(enabled=True, az_enabled=False, var_az="absent")
    assert _read(_store(tmp_path), diffusion=kick)[1].az is None


# ---------------------------------------------------------------------------
# refused, by `kelp info` as by the run
# ---------------------------------------------------------------------------

def test_a_field_on_the_layers(tmp_path, capsys):
    store = _store(tmp_path, padded=False, edit=lambda ds: ds.assign(
        Kv=ds["avg_uoe"] + 1e-3))
    assert _refused(tmp_path, capsys, store) == (
        "diffusion.var_az='Kv' is on the layers: 3 entries on its axis 'level', one for each layer "
        "between the K = 4 interfaces (mesh.levels); valid: a variable on the K interfaces between "
        "the layers, from the surface to the last one, as the vertical velocity")


def test_a_field_on_the_layers_with_an_empty_level(tmp_path, capsys):
    """All variables of the store have four levels, and that of a layer variable is empty in the
    layer below the bed: as many entries as interfaces, but half a layer higher."""
    store = _store(tmp_path, edit=lambda ds: ds.assign(Kv=ds["avg_uoe"] + 1e-3))
    text = _refused(tmp_path, capsys, store)
    assert text.startswith("diffusion.var_az='Kv' ends in every column with the last layer of "
                           "'avg_uoe', at time index 0 of the dataset read (time 2020-01-02T00:00:00)")
    assert "Valid: a variable on the K interfaces between the layers" in text


def test_another_number_of_levels(tmp_path, capsys):
    store = _store(tmp_path, edit=lambda ds: ds.assign(
        Kv=ds["Kv"].isel(level=slice(0, 2)).rename(level="level_k").drop_vars("level_k")))
    assert "has 2 entries on its axis 'level_k'; valid: a variable on the K interfaces" in _refused(
        tmp_path, capsys, store)


def test_a_field_without_levels(tmp_path, capsys):
    store = _store(tmp_path, edit=lambda ds: ds.assign(Kv=ds["Kv"].isel(level=1, drop=True)))
    assert "'Kv' has no level dim" in _refused(tmp_path, capsys, store)


def test_a_field_missing_in_the_water(tmp_path, capsys):
    """Missing in all water north of the equator: another land mask or another variable."""
    north = _pix_lonlat(NSIDE, "nest")[1] >= 0
    store = _store(tmp_path, kv=np.where(north, np.nan, _kv()))
    text = _refused(tmp_path, capsys, store)
    assert text.startswith("diffusion.var_az='Kv' has no value at the interface below the first "
                           "layer in ")
    assert "valid: a variable with values wherever u and v have them" in text


def test_a_field_missing_below_the_first_layer(tmp_path, capsys):
    """Written for the upper ocean alone: whole at the first interface, missing at the next in half of the
    columns.  Mutant: only the interface below the first layer looked at."""
    kv = _kv()
    kv[:, 2, _layers() == 3] = np.nan
    text = _refused(tmp_path, capsys, _store(tmp_path, kv=kv))
    assert text.startswith("diffusion.var_az='Kv' has no value in ")
    assert "of the" in text and "points above the bed" in text


def test_every_starting_record_is_looked_at(tmp_path):
    """The field ends with the second record, at which another realization starts."""
    kv = _kv()
    kv[1:] = np.nan
    store = _store(tmp_path, kv=kv)
    mesh = HealpixReader.load_mesh(_mesh_cfg(store, levels=LEVELS_M), mode_cfg=MODE)
    with xr.open_dataset(store) as ds:
        HealpixReader.check_var_az(mesh, ds, "Kv", [0], MODE)
        with pytest.raises(ValueError, match=r"has no value .* at time index 1 .*2020-01-03"):
            HealpixReader.check_var_az(mesh, ds, "Kv", [0, 1], MODE)


def test_a_direct_read_refuses_the_layers(tmp_path):
    """``read_velocities`` alone, without the checks of a run."""
    with pytest.raises(ValueError, match="'Kv' is on the layers"):
        _read(_store(tmp_path, padded=False, edit=lambda ds: ds.assign(Kv=ds["avg_uoe"] + 1e-3)))


# ---------------------------------------------------------------------------
# accepted, with a word
# ---------------------------------------------------------------------------

def test_a_few_missing_columns(tmp_path):
    """Masks of one store differ in some cells at the coast: no mixing there, and one warning."""
    kv = _kv()
    kv[:, :, np.flatnonzero(_layers() == 3)[:2]] = np.nan
    store = _store(tmp_path, kv=kv)
    with pytest.warns(RuntimeWarning, match="'Kv' has no value .* in 2 of the .* no mixing there"):
        _, vel = _read(store)
    assert (vel.az == 0.0).all(axis=0).sum() == 2


def test_the_bed_of_one_layer_is_no_gap(tmp_path):
    """Where a column has one layer the first interface is its bed: missing there, nothing is missing
    in the water.  Mutant: the share of all columns -> refused."""
    layers = _layers()
    layers[np.flatnonzero(layers)[::5]] = 1
    raw = _store_3d(tmp_path, name="raw.nc", u_value=0.0, n_finite_levels=layers)
    with xr.open_dataset(raw) as ds:
        ds = ds.load()
    k = np.arange(4)[None, :, None]
    ds["Kv"] = ("time", "level", "value"), np.where((k <= layers) & (layers > 1), 1e-3, np.nan) + np.zeros(
        (NTIME, 1, 1))
    ds.to_netcdf(tmp_path / "hp.nc")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mesh, vel = _read(tmp_path / "hp.nc")
    assert (vel.az[1] == np.where(mesh.depth > 10.0, 1e-3, 0.0)).all() and (mesh.depth == 10.0).any()


def test_a_viscosity_warns(tmp_path, capsys):
    store = _store(tmp_path, edit=lambda ds: ds.assign(
        Kv=ds["Kv"].assign_attrs(standard_name="ocean_vertical_momentum_diffusivity")))
    with pytest.warns(RuntimeWarning, match="Kv is a viscosity, the mixing of momentum"):
        assert cli_main(["info", str(_config(tmp_path, store))]) == 0


@pytest.mark.parametrize("with_w", [True, False])
def test_an_empty_bed_like_that_of_w(tmp_path, with_w):
    """Four levels everywhere and no value at the bed: accepted where the vertical velocity of the
    store has none there either, with a warning; without one to compare with, refused."""
    def edit(ds):
        above = ds["avg_uoe"].notnull()
        ds = ds.assign(Kv=ds["Kv"].where(above), avg_wo=ds["avg_wo"].where(above))
        return ds if with_w else ds.drop_vars("avg_wo")
    store = _store(tmp_path, edit=edit)
    mesh = HealpixReader.load_mesh(_mesh_cfg(store, levels=LEVELS_M), mode_cfg=MODE)
    with xr.open_dataset(store) as ds:
        if with_w:
            with pytest.warns(RuntimeWarning, match="'Kv' has no value at the bed of any column, like"):
                HealpixReader.check_var_az(mesh, ds, "Kv", [0])
        else:
            with pytest.raises(ValueError, match="ends in every column with the last layer"):
                HealpixReader.check_var_az(mesh, ds, "Kv", [0])


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------

def _cloud(tmp_path, store, **kw):
    """The depths of 200 particles after a day in water that mixes."""
    rng = np.random.default_rng(1)
    seeds = np.column_stack([rng.uniform(-60, 60, 200), rng.uniform(-40, 40, 200),
                             rng.uniform(1, 29, 200)])
    run_tracking(load_config(str(_config(tmp_path, store, seeds=seeds, n_steps=24, **kw))))
    z = np.asarray(load_trajectories(str(tmp_path / kw["out"]))["z"])
    assert np.abs(z[:, -1] - z[:, 0]).max() > 5.0
    return z


@pytest.mark.parametrize("way", ["prefetch", "shared"])
@pytest.mark.filterwarnings("error:shared_fields disabled")
def test_every_way_to_the_records_gives_the_same_run(tmp_path, monkeypatch, way):
    """Windows of records and the cache that processes share carry the field."""
    monkeypatch.setenv("KELP_SHARED_FIELDS_GENERATION", "one")
    store = _store(tmp_path)
    keys = {"prefetch": {"prefetch_size": 2}, "shared": {"shared_fields_dir": str(tmp_path / "shm")}}
    plain = _cloud(tmp_path, store, out="a.nc")
    other = _cloud(tmp_path, store, numerics=keys[way], out="b.nc")
    np.testing.assert_array_equal(plain, other)


def test_a_file_of_its_own(tmp_path, capsys):
    """``data.ncinput_scalars`` may hold it; ``kelp info`` says where it comes from."""
    whole = _store(tmp_path)
    with xr.open_dataset(whole) as ds:
        ds[["Kv", "crs"]].to_netcdf(tmp_path / "kv.nc")
        ds.drop_vars("Kv").to_netcdf(tmp_path / "flow.nc")
    a = _cloud(tmp_path, whole, out="a.nc")
    own = {"ncinput_scalars": [str(tmp_path / "kv.nc")]}
    b = _cloud(tmp_path, tmp_path / "flow.nc", data=own, out="b.nc")
    np.testing.assert_array_equal(a, b)
    assert cli_main(["info", str(tmp_path / "run.yaml")]) == 0
    assert f"    Kv: {tmp_path / 'kv.nc'}" in capsys.readouterr().out.splitlines()


def test_in_no_file(tmp_path, capsys):
    """The text names the key."""
    whole = _store(tmp_path)
    with xr.open_dataset(whole) as ds:
        ds[["avg_zos", "crs"]].to_netcdf(tmp_path / "other.nc")
        ds.drop_vars("Kv").to_netcdf(tmp_path / "flow.nc")
    path = _config(tmp_path, tmp_path / "flow.nc", data={"ncinput_scalars": [str(tmp_path / "other.nc")]})
    with pytest.raises(ValueError, match="'Kv' .*diffusion.var_az.* is in none of the stores"):
        run_tracking(load_config(str(path)))


def test_velocities_of_other_names(tmp_path, capsys):
    """``mode.var_u`` reaches the check, which compares the field with u."""
    store = _store(tmp_path, edit=lambda ds: ds.assign(Kv=ds["avg_uoe"] + 1e-3).rename(
        avg_uoe="east", avg_von="north"))
    path = _config(tmp_path, store)
    doc = yaml.safe_load(path.read_text())
    doc["mode"].update(var_u="east", var_v="north")
    path.write_text(yaml.safe_dump(doc))
    assert cli_main(["info", str(path)]) == 1
    assert "ends in every column with the last layer of 'east'" in capsys.readouterr().err


def test_an_even_column_stays_even(tmp_path):
    """Particles spread evenly over 70 m of still water, whose diffusivity goes from 1e-3 at the
    surface over 5e-2 m2/s at 10 m to 1e-4 at 30 m and 1e-3 at the bed, are as even after two
    days, and have moved.

    With 10 000 particles in ten layers the statistic has 9 degrees of freedom: 27.9 is passed by
    one even cloud in a thousand.  Which value stands where, the tests above say: an even cloud
    stays even in any field."""
    profile = np.array([1e-3, 5e-2, 1e-4, 1e-3])[None, :, None]
    store = _store(tmp_path, kv=np.where(np.isfinite(_kv()), profile, np.nan))
    rng = np.random.default_rng(3)
    P = 10_000
    seeds = np.column_stack([rng.uniform(-30, 30, P), rng.uniform(-40, -20, P),
                             70.0 * (rng.permutation(P) + 0.5) / P])
    run_tracking(load_config(str(_config(tmp_path, store, seeds=seeds, n_steps=48))))
    out = load_trajectories(str(tmp_path / "out.nc"))
    z = np.asarray(out["z"])
    assert z.shape[0] == P and np.isfinite(z[:, -1]).all()
    count = np.histogram(z[:, -1], np.linspace(0.0, 70.0, 11))[0]
    assert count.sum() == P and ((count - P / 10) ** 2).sum() / (P / 10) < 27.9
    upper = z[:, 0] < 10.0
    assert np.abs(z[upper, -1] - z[upper, 0]).mean() > 3.0          # the upper layer is stirred
