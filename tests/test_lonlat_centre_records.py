"""The records of currents at cell centres (``mesh.type: lonlat_centre``): speeds averaged to
the sides, the vertical velocity at the interfaces, scalars, files and time."""
import warnings

import numpy as np
import pytest
import xarray as xr

from kelp.cli.main import main as kelp
from kelp.core.config import load_config
from kelp.core.side_grid import E, N, S, W
from kelp.readers import _open_run_dataset, _prepare_dataset, get_reader, load_run_mesh, scalar_sources
from tests._centre_files import fields, layers, save, static
from tests.test_lonlat_centre_mesh import DEPTH, LAT, LEVELS, LON, Z, _cells, _refused, _run
from tests.test_mitgcm_reader import _track

M = 111120.0
ZW = np.array([0.0, 10.0, 22.5, 40.0, 60.0])
WIDE = 10.0 + 0.1 * np.arange(12), 0.1 * np.arange(-5, 6)           # lon, lat of a box of 11 x 12 cells
READER = get_reader("lonlat_centre")


def _open(path):
    config = load_config(str(path))
    mesh = load_run_mesh(READER, config)
    ds = _open_run_dataset(READER, mesh, config)
    _prepare_dataset(READER, mesh, ds, config.mode)
    return mesh, ds, config.mode


def _record(path, k=0, **more):
    mesh, ds, mode = _open(path)
    return mesh, READER.read_velocities(ds, k, mesh, mode, **more)


def _numbers(levels, n_z=4, seed=0):
    """Another number in every wet cell."""
    return layers(levels, n_z, np.random.default_rng(seed).normal(size=(n_z,) + np.shape(levels)))


def _box(folder, *, u=0.0, v=0.0, w=1e-12, depth=60.0, records=2, **more):
    """The box ``WIDE`` with even currents (m/s, w up), all of it wet."""
    lon, lat = WIDE
    shape = (records, 4, lat.size, lon.size)
    save(folder / "cur.nc", fields(lon, lat, Z, **{n: np.full(shape, a) for n, a in
                                                  (("uo", u), ("vo", v), ("wo", w))}, **more))
    save(folder / "static.nc", static(lon, lat, np.full(shape[2:], depth)))


# ---------------------------------------------------------------------------
# speeds on the sides
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("north_first", [False, True])
def test_side_speeds_by_hand(tmp_path, north_first):
    """The mean of the two cells, 0 against land and below the shallower floor, the cell's own
    speed at the rim of the cut-out."""
    u, v, turn = _numbers(LEVELS), _numbers(LEVELS, seed=1), slice(None, None, -1 if north_first else 1)
    save(tmp_path / "cur.nc", fields(LON, LAT[turn], Z, uo=u[None, :, turn], vo=v[None, :, turn],
                                     wo=u[None, :, turn]))
    save(tmp_path / "static.nc", static(LON, LAT, DEPTH))
    mesh, vel = _record(_run(tmp_path))
    cell, sides = _cells(mesh, LON, LAT), mesh.sides.cell_sides
    n = np.where(cell < 0, 0, mesh.sides.cell_levels[cell])
    assert vel.u.shape == (4, mesh.sides.n_sides) and vel.v.shape == (0,) and np.isfinite(vel.u).all()
    for j in range(3):
        for i in range(4):
            if cell[j, i] < 0:
                continue
            for place, a, jj, ii in ((W, u, j, i - 1), (E, u, j, i + 1), (S, v, j - 1, i), (N, v, j + 1, i)):
                rim = not (0 <= jj < 3 and 0 <= ii < 4)
                jj, ii = (j, i) if rim else (jj, ii)
                k = min(n[j, i], n[jj, ii])
                want = np.zeros(4)
                want[:k] = 0.5 * (a[:k, j, i] + a[:k, jj, ii])
                np.testing.assert_allclose(vel.u[:, sides[cell[j, i], place]], want, atol=1e-15)


def test_the_top_level_in_2d(tmp_path):
    u, v = _numbers(LEVELS), _numbers(LEVELS, seed=1)
    save(tmp_path / "cur.nc", fields(LON, LAT, Z, uo=u[None], vo=v[None]))
    path = _run(tmp_path, three_d=False)
    mesh, vel = _record(path, velocity_float32=True)
    e = _cells(mesh, LON, LAT)[1, 1]
    assert vel.w is None and vel.u.dtype == np.float32 and vel.u.shape == (mesh.sides.n_sides,)
    np.testing.assert_allclose(vel.u[mesh.sides.cell_sides[e]], 0.5 * np.array(
        [u[0, 1, 0] + u[0, 1, 1], u[0, 1, 1] + u[0, 1, 2], v[0, 0, 1] + v[0, 1, 1], v[0, 1, 1] + v[0, 2, 1]]),
        rtol=1e-6)
    save(tmp_path / "cur.nc", fields(LON, LAT, uo=u[None, 0], vo=v[None, 0]))          # a file of the surface
    np.testing.assert_array_equal(_record(path, velocity_float32=True)[1].u, vel.u)


def test_what_leaves_one_cell_enters_the_next(tmp_path):
    """The fluxes out of a basin with a coast all around add up to 0 in every layer."""
    rng = np.random.default_rng(3)
    levels = rng.integers(1, 5, (8, 9))
    levels[[0, -1]] = levels[:, [0, -1]] = levels[3, 4] = 0
    depth = ZW[levels] - 0.7 * rng.random(levels.shape) * np.diff(ZW)[levels - 1]
    lon, lat = 5.0 + 0.1 * np.arange(9), 50.0 + 0.1 * np.arange(8)
    save(tmp_path / "cur.nc", fields(lon, lat, Z, uo=_numbers(levels)[None], vo=_numbers(levels, seed=1)[None],
                                     wo=_numbers(levels, seed=2)[None]))
    save(tmp_path / "static.nc", static(lon, lat, depth))
    mesh, vel = _record(_run(tmp_path))
    s, zl = mesh.sides, mesh.sides.vertical
    for k in range(4):
        thick = np.where(zl.side_kb == k, zl.side_e3, zl.zw[k + 1] - zl.zw[k])
        out = (vel.u[k] * s.side_width * thick)[s.cell_sides[:s.n_wet]] * s.cell_side_sign[:s.n_wet] * [-1, 1, -1, 1]
        assert np.abs(out).sum() > 0 and abs(out.sum()) < 1e-12 * np.abs(out).sum()


@pytest.mark.parametrize("three_d", [False, True], ids=["2d", "3d"])
def test_a_uniform_flow_stays_uniform(tmp_path, three_d):
    """East and north by the metres per degree of KELP, over the seams of the cells."""
    _box(tmp_path, u=0.3, v=0.2)
    seeds = np.column_stack([np.linspace(10.3, 10.7, 9), np.linspace(-0.2, 0.2, 9), np.full(9, 12.0)])
    path = _run(tmp_path, three_d=three_d, seeds=seeds, dt=1800, n_steps=24)
    out, lon, lat = _track(path)
    t = 24 * 1800.0
    np.testing.assert_allclose(lat[:, -1] - lat[:, 0], 0.2 * t / M, rtol=1e-6)
    np.testing.assert_allclose(lon[:, -1] - lon[:, 0], 0.3 * t / M, rtol=2e-5)
    if three_d:
        np.testing.assert_allclose(out["z"][:, -1], 12.0, atol=1e-9)


def test_a_gap_in_a_later_record_is_refused(tmp_path):
    a = np.repeat(layers(LEVELS, 4, 0.1)[None], 2, axis=0)
    b = a.copy()
    b[1, 1, 1, :2] = np.nan
    save(tmp_path / "cur.nc", fields(LON, LAT, Z, uo=b, vo=a, wo=a))
    save(tmp_path / "static.nc", static(LON, LAT, DEPTH))
    mesh, ds, mode = _open(_run(tmp_path))
    with pytest.raises(ValueError, match="uo has no number in 2 wet cells in the record of 2020-01-02T12"):
        READER.read_velocities(ds, 1, mesh, mode)


# ---------------------------------------------------------------------------
# the vertical velocity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("up", [-1e-3, 1e-3], ids=["down", "up"])
def test_w_is_closed_at_floor_and_surface(tmp_path, up):
    """86 m in a day through 43 m of water: everybody stays in it, near its end."""
    _box(tmp_path, u=0.02, w=up, depth=43.0)
    seeds = np.column_stack([np.linspace(10.3, 10.7, 9), np.zeros(9), np.linspace(1.0, 42.0, 9)])
    out, *_ = _track(_run(tmp_path, seeds=seeds, dt=600, n_steps=144))
    z = np.column_stack([seeds[:, 2], out["z"]])
    assert (z > 0).all() and (z < 43.0).all()
    assert (z[:, -1] > 42.0).all() if up < 0 else (z[:, -1] < 1.0).all()


def test_w_in_numbers(tmp_path):
    """Linear between the levels, to 0 at the floor below the last number, nothing from under it.
    Depths of the levels 5, 15, 30, 50 m; interfaces 0, 10, 22.5, 40, 60 m."""
    w = np.full((1, 4, 3, 4), np.nan)
    w[0, :, 0, 0] = 1.0, 2.0, 4.0, 8.0                      # 45 m of water: the level of 50 m lies below
    w[0, :, 0, 3] = 1.0, 2.0, np.nan, np.nan                # 50 m of water, two numbers
    w[0, :, 0, 1] = w[0, :, 1, 3] = 1.0
    w[0, :, 1, :3] = w[0, :, 2] = np.arange(4.0)[:, None]
    a = layers(LEVELS, 4, 0.1)[None]
    save(tmp_path / "cur.nc", fields(LON, LAT, Z, uo=a, vo=a, wo=w))
    save(tmp_path / "static.nc", static(LON, LAT, DEPTH))
    mesh, vel = _record(_run(tmp_path))
    cell = _cells(mesh, LON, LAT)
    np.testing.assert_allclose(vel.w[:, cell[0, 0]], -np.array([0, 1.5, 3.0, 4.0 * 5.0 / 15.0, 0]))
    np.testing.assert_allclose(vel.w[:, cell[0, 3]], -np.array([0, 1.5, 2.0 * 27.5 / 35.0, 2.0 * 10 / 35.0, 0]))
    assert (vel.w[1:, cell[1, 3]] == 0).all()               # one layer: closed above and below
    assert (vel.w[:, mesh.sides.n_wet:] == 0).all() and vel.w.shape == (5, mesh.n_elements)


def test_w_on_its_own_levels(tmp_path):
    """Levels of w between those of u, the first one at the surface; w = -1e-5 (z + 3) upward."""
    a, z_w = layers(LEVELS, 4, 0.1)[None], np.array([0.0, 7.0, 21.0, 39.0, 58.0])
    save(tmp_path / "cur.nc", fields(LON, LAT, Z, uo=a, vo=a))
    save(tmp_path / "w.nc", fields(LON, LAT, z_w, wo=np.broadcast_to(
        -1e-5 * (z_w[:, None, None] + 3.0), (1, 5, 3, 4))))
    save(tmp_path / "static.nc", static(LON, LAT, np.full((3, 4), 59.0)))
    mesh, vel = _record(_run(tmp_path, data={"ncinput_w": "w.nc"}))
    n = mesh.sides.cell_levels
    for k in range(5):
        np.testing.assert_allclose(vel.w[k], np.where((0 < k) & (k < n), 1e-5 * (ZW[k] + 3.0), 0.0), atol=1e-18)


@pytest.mark.parametrize("given,rises", [("auto", True), ("down", False)])
def test_sign_of_w(tmp_path, given, rises):
    """Upward in the files unless the run says otherwise."""
    _box(tmp_path, w=2e-4)
    out, *_ = _track(_run(tmp_path, seeds=[10.5, 0.0, 25.0], n_steps=6, mode={"w_positive": given}))
    assert (out["z"][0, -1] < 24.0) if rises else (out["z"][0, -1] > 26.0)


def _still(folder, records, **more):
    """Six records, w without motion in ``records``."""
    a = np.full((6, 4, WIDE[1].size, WIDE[0].size), 1e-2)
    w = a * 1e-3
    w[list(records)] = 0.0
    save(folder / "cur.nc", fields(*WIDE, Z, **{"uo": a, "vo": a, "wo": w, **more}))
    save(folder / "static.nc", static(*WIDE, np.full(a.shape[2:], 60.0)))
    return _run(folder, seeds=[10.5, 0.0, 25.0], n_steps=96)


def _said(path, capsys, command="run"):
    """The warnings on w of one command."""
    capsys.readouterr()
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        assert kelp([command, str(path)]) == 0
    return [str(w.message) for w in told if "0 everywhere" in str(w.message)]


def test_records_without_w_warn_once(tmp_path, capsys):
    """At the opening with their number, in ``kelp info`` too."""
    path = _still(tmp_path, [0, 1, 3, 4])
    for command in ("info", "run"):
        text, = _said(path, capsys, command)
        assert "wo is 0 everywhere in 2 of the 3 records looked at (first, middle, last)" in text
        assert "mode.w_source: zero" in text


def test_a_record_without_w_between_the_others_warns_once(tmp_path, capsys):
    path = _still(tmp_path, [1, 2])
    assert _said(path, capsys, "info") == []
    text, = _said(path, capsys)
    assert "wo is 0 everywhere in the record of 2020-01-02T12" in text and "(said once)" in text


def test_still_water_is_no_record_without_w(tmp_path, capsys):
    still = np.zeros((6, 4, WIDE[1].size, WIDE[0].size))
    assert _said(_still(tmp_path, range(6), uo=still, vo=still), capsys) == []


def test_a_3d_run_without_w_is_refused(tmp_path, capsys):
    a = layers(LEVELS, 4, 0.1)[None]
    save(tmp_path / "cur.nc", fields(LON, LAT, Z, uo=a, vo=a))
    save(tmp_path / "static.nc", static(LON, LAT, DEPTH))
    _refused(_run(tmp_path), capsys, "no upward velocity in the files, which hold uo, vo; give "
             "data.ncinput_w, or set mode.w_source: zero")


def test_a_w_file_without_w_is_named(tmp_path, capsys):
    _box(tmp_path)
    xr.open_dataset(tmp_path / "cur.nc").drop_vars("wo").to_netcdf(tmp_path / "uv.nc")
    _refused(_run(tmp_path, data={"ncinput": "uv.nc", "ncinput_w": "uv.nc"}), capsys,
             "no upward velocity in the files, which hold uo, vo; these are the files of data.ncinput_w")


@pytest.mark.parametrize("data,text", [
    ({}, "which hold uo, vo, wo; if other files hold it, name them in data.ncinput_scalars"),
    ({"ncinput": "cru.nc"}, "error: cell-centre reader: data.ncinput: there is no file ")])
def test_what_is_missing_is_named_with_its_key(tmp_path, capsys, data, text):
    """A sampled variable, and the file of the currents, from which the mesh is taken too."""
    _box(tmp_path)
    _refused(_run(tmp_path, data=data, mode={"sample_vars": ["thetao"]}), capsys, text)


def test_exchanged_u_and_v_warn(tmp_path, capsys):
    """The label of a variable against ``mode.var_u``; the same in the run and in ``kelp info``."""
    _box(tmp_path)
    path = _run(tmp_path, seeds=[10.5, 0.0, 25.0], n_steps=2, mode={"var_u": "vo", "var_v": "uo"})
    text = ("vo is taken as u, but its standard_name is northward_sea_water_velocity; uo is taken as v, but "
            "its standard_name is eastward_sea_water_velocity")
    assert kelp(["info", str(path)]) == 0
    said = capsys.readouterr()
    assert f"warning: {text}" in said.err and "u = vo, v = uo (cur.nc), w = wo (cur.nc, positive up)" in said.out
    with pytest.warns(RuntimeWarning, match=text):
        assert kelp(["run", str(path)]) == 0


def test_an_interpolation_that_is_not_read_warns(tmp_path, capsys):
    _box(tmp_path)
    path = _run(tmp_path, seeds=[10.5, 0.0, 25.0], n_steps=2, numerics={"sample_interp": "barycentric"})
    text = "numerics.sample_interp: barycentric is not read with velocities on the cell sides"
    assert kelp(["info", str(path)]) == 0
    assert f"warning: {text}" in capsys.readouterr().err
    with pytest.warns(RuntimeWarning, match=text):
        assert kelp(["run", str(path)]) == 0


def test_w_source_zero(tmp_path, capsys):
    """The speeds on the sides keep their bits; no w is looked for, and nothing is said of a file
    whose w is 0.  Mutant: ``_reads_w`` without the key."""
    a = _numbers(LEVELS)[None]
    save(tmp_path / "static.nc", static(LON, LAT, DEPTH))
    vel = {}
    for key, w in ((None, a), ("zero", None), ("zero", 0.0 * a)):
        save(tmp_path / "cur.nc", fields(LON, LAT, Z, uo=a, vo=2 * a, **({} if w is None else {"wo": w})))
        path = _run(tmp_path, mode={"w_source": key})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            vel[key] = _record(path)[1]
        if key == "zero":
            np.testing.assert_array_equal(vel["zero"].u, vel[None].u)
            assert vel[None].w.any() and not vel["zero"].w.any() and vel["zero"].w.shape == vel[None].w.shape


# ---------------------------------------------------------------------------
# files, scalars, time
# ---------------------------------------------------------------------------

def _mark(records=2):
    """A number that names record, level, row and column of the box."""
    r, k, j, i = np.ogrid[:records, :4, :WIDE[1].size, :WIDE[0].size]
    return 1000.0 * r + 200.0 * k + 15.0 * j + i


def test_scalars_and_w_from_their_files(tmp_path):
    """Two files of T in any order, one of S and w; along the track the value of the cell:
    at 25 m on the line between the centres of its layers at 16.25 and 31.25 m."""
    _box(tmp_path, w=5e-4)
    mark = _mark()
    for name, k in (("t_b.nc", 0), ("t_a.nc", 1)):
        save(tmp_path / name, fields(*WIDE, Z, first=f"2020-01-0{k + 1}", thetao=mark[k:k + 1]))
    save(tmp_path / "sw.nc", fields(*WIDE, Z, so=mark + 0.5, wo=np.zeros(mark.shape)))
    path = _run(tmp_path, seeds=[10.31, 0.21, 25.0], dt=86400, n_steps=1,
                data={"ncinput_w": "sw.nc", "ncinput_scalars": ["t_*.nc", "sw.nc"]},
                mode={"sample_vars": ["thetao", "so"]}, numerics={"temporal_interp": False})
    mesh, ds, mode = _open(path)
    assert [p.rsplit("/")[-1] for p in scalar_sources(ds)["thetao"]] == ["t_b.nc", "t_a.nc"]
    assert not READER.read_velocities(ds, 0, mesh, mode).w.any()    # that of data.ncinput_w wins
    out, *_ = _track(path)
    here = 1000.0 + 200.0 * (2 - 6.25 / 15.0) + 15.0 * 7 + 3
    np.testing.assert_allclose([out["thetao"][0, 0], out["so"][0, 0]], [here, here + 0.5], rtol=1e-12)
    config = load_config(str(path))
    for var, want in (("u", ["cur.nc"]), ("thetao", ["t_b.nc", "t_a.nc"])):
        found = READER.variable_files(config, var)
        assert [p.rsplit("/")[-1] for p, _ in found] == want
        with found[0][1]() as first:
            assert "time" in first.dims


@pytest.mark.parametrize("which", ["w", "scalar"])
def test_files_of_other_points_or_times_are_refused(tmp_path, capsys, which):
    _box(tmp_path)
    name = "wo" if which == "w" else "thetao"
    path = _run(tmp_path, seeds=[10.5, 0.0, 25.0], data={"ncinput_w" if which == "w" else "ncinput_scalars": "more.nc"},
                mode={"sample_vars": ["thetao"] if which == "scalar" else []})
    lon, lat = WIDE
    save(tmp_path / "more.nc", fields(lon[1:], lat, Z, **{name: _mark()[..., 1:]}))
    _refused(path, capsys, "more.nc) has 11 x 11 points, ", "11 x 12")
    save(tmp_path / "more.nc", fields(lon + 0.02, lat, Z, **{name: _mark()}))
    _refused(path, capsys, "but longitude 0 is 10.02 against 10")
    save(tmp_path / "more.nc", fields(lon, lat, Z, first="2020-01-02", **{name: _mark()}))
    _refused(path, capsys, "All variables of a run must have the same times")


def test_a_scalar_on_other_levels_is_refused(tmp_path, capsys):
    _box(tmp_path)
    save(tmp_path / "more.nc", fields(*WIDE, Z[:3], thetao=_mark()[:, :3]))
    _refused(_run(tmp_path, seeds=[10.5, 0.0, 25.0], data={"ncinput_scalars": "more.nc"},
                  mode={"sample_vars": ["thetao"]}), capsys, "thetao has other levels than uo")


def test_packed_values(tmp_path):
    """Two-byte integers with a scale and a fill value; land stays land."""
    levels = np.full((3, 4), 4)
    levels[1, 1] = 0
    a = np.round(_numbers(levels), 2)[None]
    save(tmp_path / "static.nc", static(LON, LAT, np.full((3, 4), 60.0)))
    path, got = _run(tmp_path), []
    for packed in (False, True):
        save(tmp_path / "cur.nc", fields(LON, LAT, Z, uo=a, vo=-a, wo=a), packed=packed)
        got.append(_record(path))
    assert got[0][0].sides.n_wet == got[1][0].sides.n_wet == 11
    np.testing.assert_allclose(got[1][1].u, got[0][1].u, atol=1e-12)
    np.testing.assert_allclose(got[1][1].w, got[0][1].w, atol=1e-12)


def test_stamps(tmp_path, capsys):
    """Daily means stamped at 00:00 lie at 12:00."""
    _box(tmp_path, u=0.1, records=3)
    path = _run(tmp_path, seeds=[10.5, 0.0, 25.0])
    _, ds, _ = _open(path)
    np.testing.assert_array_equal(ds["time"].values.astype("datetime64[h]"),
                                  np.array(["2020-01-01T12", "2020-01-02T12", "2020-01-03T12"], "datetime64[h]"))
    capsys.readouterr()
    assert kelp(["info", str(path)]) == 0
    said = capsys.readouterr().out
    assert "resolved from data.time_stamp=start, data.time_window=1 d; first 2020-01-01T12:00" in said


def test_records_of_another_grid_or_of_ice_are_refused(tmp_path):
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        _box(tmp_path / name)
    lon, lat = WIDE
    a = np.zeros((1, 4, lat.size, lon.size))
    save(tmp_path / "two" / "cur.nc", fields(lon + 1.0, lat, Z, uo=a, vo=a, wo=a))
    save(tmp_path / "two" / "static.nc", static(lon + 1.0, lat, a[0, 0] + 60.0))
    mesh, ds, mode = _open(_run(tmp_path / "one"))
    with pytest.raises(ValueError, match="not on the points and levels of those the mesh was made from"):
        _prepare_dataset(READER, mesh, _open(_run(tmp_path / "two"))[1], mode)
    with pytest.raises(ValueError, match="the speeds of the sea ice cannot be the velocity of the run"):
        _prepare_dataset(READER, mesh, ds, mode, ice=True)


@pytest.mark.parametrize("mode, sign", [({}, "auto"), ({"w_source": "zero"}, None)])
def test_the_output_names_the_sign_of_w(tmp_path, mode, sign):
    """w comes from the files here, unlike on the other meshes with speeds on the sides.
    Mutant: the attribute left out for all of them."""
    _box(tmp_path, u=0.1)
    path = _run(tmp_path, seeds=[10.5, 0.0, 25.0], mode=mode)
    assert kelp(["run", str(path)]) == 0
    with xr.open_zarr(load_config(str(path)).data.output_path, consolidated=False) as out:
        assert out.attrs.get("w_positive") == sign and "w_interp" not in out.attrs
