"""The FVCOM reader: mesh, clock, choice of the velocities, layers, and runs against FESOM-C files and
hand calculations.  Files: ``tests/_fvcom_files.py``."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

xr = pytest.importorskip("xarray")
netCDF4 = pytest.importorskip("netCDF4")

from kelp import tracking  # noqa: E402
from kelp.core.config import (AppConfig, BeachingConfig, DataConfig, DiffusionConfig,  # noqa: E402
                              MeshConfig, ModeConfig, NumericsConfig, TimeConfig)
from kelp.readers import extract_time_info, get_reader, load_run_mesh, time_axis_epoch  # noqa: E402
from kelp.readers._sigma import layer_mean  # noqa: E402
from kelp.writers import load_trajectories  # noqa: E402
from tests._fvcom_files import DT, M, SIGLEV, Case, itime, write, write_fesomc  # noqa: E402

FVCOM = get_reader("fvcom")


def _config(files, tmp_path, seeds=((0.021, 0.022, 4.0),), three_d=True, kind="fvcom", mesh=None, out=None,
            n_steps=12, dt=600.0, integrator="rk2", mode=None, modules=None, **numerics):
    path = tmp_path / "seeds.dat"
    np.savetxt(path, np.asarray(seeds, float), fmt="%.17g")
    numerics.setdefault("w_interp", "barycentric")
    return AppConfig(
        mode=ModeConfig(Fdrift2D=not three_d, Fdrift3D=three_d, **(mode or {})),
        numerics=NumericsConfig(dt=dt, integrator=integrator, temporal_interp=True, **numerics),
        mesh=MeshConfig(type=kind, meshpath=str(mesh or (files[0] if isinstance(files, list) else files)),
                        r_earth=6.371e6),
        data=DataConfig(ncinput=files, inicloud=str(path), time_averaging="instant",
                        output_path=str(tmp_path / (out or f"{kind}.nc"))),
        time=TimeConfig(start_time_idx=0 if (mode or {}).get("time_dir", 1.0) > 0 else 3, n_steps=n_steps),
        **({"modules": modules} if modules else {}))


def _run(config):
    tracking.run_tracking(config)
    return load_trajectories(config.data.output_path)


def _same(a, b, metres=1e-4):
    for name, scale in (("lon", M), ("lat", M), ("z", 1.0)):
        assert np.all(np.isfinite(b[name])), name
        assert np.abs(a[name] - b[name]).max() * scale < metres, name


def _tide(**more):
    """A sloping bed, a surface that rises and tilts, shear, and a flow through the sigma levels."""
    return Case(bed=lambda x, y: 12.0 + 150.0 * x + 60.0 * y, zeta=lambda x, y, t: 1e-4 * t + 5.0 * x,
                u=lambda x, y, s, t: 0.10 * (1 + s) + 1e-6 * t + 0.5 * y, v=lambda x, y, s, t: 0.03 - 0.02 * s + x,
                omega=lambda x, y, s, t: 4e-4 * s * (1 + s) * (1 + 10 * x) * 4, **more)


SEEDS = ((0.021, 0.022, 4.0), (0.035, 0.031, 1.0), (0.028, 0.041, 9.0))


# --- the mesh -------------------------------------------------------------------------------------

@pytest.mark.parametrize("ucf", [False, True])
def test_the_triangles_count_from_one(tmp_path, ucf):
    """Also under ``grid1`` with the attribute ``start_index`` 0.  Mutant: the attribute followed -> red."""
    case = Case(lon0=276.0)
    mesh = FVCOM.load_mesh(MeshConfig(type="fvcom", meshpath=str(write(tmp_path / "a.nc", case, ucf=ucf))))
    assert np.array_equal(mesh.elem_nodes, case.tri)
    np.testing.assert_allclose(mesh.nodes_lon, case.lon - 360.0, atol=1e-9)
    np.testing.assert_allclose(mesh.elem_center_lon, mesh.nodes_lon[case.tri].mean(1), atol=1e-9)
    np.testing.assert_allclose(mesh.sigma, 1.0 + SIGLEV, atol=1e-7)
    assert mesh.vertical_coord == "sigma" and mesh.sigma[-1] == 0.0 and np.array_equal(mesh.depth, case.h)


@pytest.mark.parametrize("skip, message", [(("lon",), "no longitude and latitude"), (("h",), "no bathymetry"),
                                           (("siglev",), "no sigma levels")])
def test_a_file_without_the_mesh(tmp_path, skip, message):
    path = write(tmp_path / "a.nc", Case(), skip=skip)
    with pytest.raises(ValueError, match=message):
        load_run_mesh(FVCOM, _config(path, tmp_path))


def test_levels_that_differ_between_nodes(tmp_path):
    """3-D takes those of every node, the mean is refused, one layer runs.  Mutant: the table of the first node
    taken -> red."""
    case = Case(u=lambda x, y, s, t: 0.02 + 0.2 * s + 0 * x)
    case.siglev[2, 5:] -= 0.02
    path = write(tmp_path / "a.nc", case)
    mesh = load_run_mesh(FVCOM, _config(path, tmp_path))
    np.testing.assert_allclose(mesh.sigma_nodes, 1.0 + case.siglev, atol=1e-7)
    np.testing.assert_array_equal(mesh.sigma, [1.0, 0.75, 0.5, 0.25, 0.0])
    with pytest.raises(ValueError, match="mode.sigma_mean needs the same"):
        load_run_mesh(FVCOM, _config(path, tmp_path, three_d=False, mode={"sigma_mean": True}))
    out = _run(_config(path, tmp_path, three_d=False, mode={"sigma_layer": 3}))
    moved = (out["lon"][0, -1] - 0.021) * M
    assert moved == pytest.approx((0.02 - 0.16) * 7200.0, rel=1e-3)
    with pytest.raises(ValueError, match="sigma_layer: 4 is none of the 4 layers"):
        load_run_mesh(FVCOM, _config(path, tmp_path, three_d=False, mode={"sigma_layer": 4}))


# --- the clock ------------------------------------------------------------------------------------

def _seconds_clock(nc, seconds):
    t = nc.createVariable("time", "f8", ("time",))
    t[:], t.units = 377636400.0 - 2.4e-7 + np.asarray(seconds), "seconds since 2015-01-01 00:00:00"


@pytest.mark.parametrize("clock, epoch, first", [
    (itime, "seconds since 2023-02-25 00:00:00", "2023-02-25T00:00:00"),
    # the hour of the reference is not added: Itime2 counts from midnight
    (lambda nc, s: itime(nc, s, "2020-01-01 12:00:00", 10), "seconds since 2020-01-11 00:00:00", "2020-01-11"),
    (_seconds_clock, "seconds since 2026-12-19 19:00:00", "2026-12-19T19:00:00"),
    (lambda nc, s: itime(nc, s, "0.0", 3), None, None)])
def test_the_clock(tmp_path, clock, epoch, first):
    """Mutants: ``time`` (single precision) read in place of ``Itime``; the hour of the reference date
    added; no rounding to milliseconds -> red."""
    ds = FVCOM.open_dataset(str(write(tmp_path / "a.nc", Case(), clock=clock)))
    times, step = extract_time_info(ds)
    np.testing.assert_array_equal(times - times[0], DT * np.arange(4))
    assert step == DT
    said = time_axis_epoch(ds)
    assert said is None if epoch is None else said[0].startswith(epoch)
    if first is not None:
        assert ds["time"].values[0] == np.datetime64(first)
    ds.close()


def test_files_that_share_a_record_and_a_gap(tmp_path):
    """The record two files share is taken once, a missing one stays a gap."""
    case = _tide(n_times=7)
    parts = [write(tmp_path / f"{n}.nc", case, records=r) for n, r in
             (("b", slice(2, 4)), ("a", slice(0, 3)), ("c", slice(5, 7)))]
    ds = FVCOM.open_dataset([str(p) for p in parts])
    times, _ = extract_time_info(ds)
    np.testing.assert_array_equal(times, DT * np.array([0, 1, 2, 3, 5, 6]))
    np.testing.assert_array_equal(ds["u"].values, case.u[[0, 1, 2, 3, 5, 6]][:, 0])
    ds.close()


def test_a_file_of_means_says_so(tmp_path):
    """The title of the model becomes the usual warning about means taken as snapshots."""
    from kelp.readers import averaging_warnings
    config = _config(write(tmp_path / "a.nc", Case(), title="lake; Average output file!"), tmp_path)
    ds = FVCOM.open_dataset(config.data.ncinput, mode_cfg=config.mode, mesh=load_run_mesh(FVCOM, config))
    assert any("means, taken here as snapshots" in text for text, _ in averaging_warnings(config, ds))
    ds.close()


@pytest.mark.parametrize("records, days", [([0, 1, 2, 5, 6], 3), ([0, 1, 2, 3, 4], 0)])
def test_a_missing_file_among_snapshots_is_told(tmp_path, records, days):
    """The current between the two records is a straight line in time.  Mutant: only means looked at."""
    from kelp.readers import averaging_warnings
    config = _config(write(tmp_path / "a.nc", _tide(n_times=7), records=records), tmp_path)
    ds = FVCOM.open_dataset(config.data.ncinput, mode_cfg=config.mode, mesh=load_run_mesh(FVCOM, config))
    texts = [text for text, _ in averaging_warnings(config, ds) if "Where a record is missing" in text]
    ds.close()
    assert len(texts) == bool(days)
    if days:
        assert f"{days * DT / 86400:.6g} days lie between the stamps" in texts[0]
        assert "straight line" in texts[0] and "too early" not in texts[0]


def test_the_mixing_of_momentum_is_told(tmp_path):
    """``km`` mixes momentum, ``kh`` salt and heat."""
    from kelp.core.config import DiffusionConfig
    case = _tide()
    field = np.full((4, len(case.siglev), case.lon.size), 1e-3)
    case.extra = {n: (("time", "siglev", "node"), field) for n in ("km", "kh")}
    path = str(write(tmp_path / "a.nc", case))
    said = {}
    for name in ("km", "kh"):
        config = _config(path, tmp_path, diffusion=DiffusionConfig(enabled=True, az_enabled=True, var_az=name))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            FVCOM.open_dataset(path, mode_cfg=config.mode, mesh=load_run_mesh(FVCOM, config),
                               diffusion=config.numerics.diffusion).close()
        said[name] = [str(x.message) for x in w if "viscosity" in str(x.message)]
    assert len(said["km"]) == 1 and "take kh" in said["km"][0] and not said["kh"]


def test_a_file_of_fvcom_read_as_fesomc_is_named(tmp_path):
    path = write(tmp_path / "a.nc", Case())
    with pytest.raises(ValueError, match="FVCOM.*mesh.type: fvcom"):
        load_run_mesh(get_reader("fesomc"), _config(path, tmp_path, kind="fesomc"))


# --- runs -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("time_dir, integrator", [(1.0, "rk2"), (-1.0, "rk4")])
def test_the_tracks_of_the_same_flow_written_by_fesomc(tmp_path, time_dir, integrator):
    """Mutants: omega positive down, divided by the depth or read from ``ww``; zeta left out -> red."""
    case = _tide()
    more = dict(seeds=SEEDS, integrator=integrator, mode={"time_dir": time_dir})
    a = _run(_config(write(tmp_path / "a.nc", case), tmp_path, **more))
    b = _run(_config(write_fesomc(tmp_path / "b.nc", case), tmp_path, kind="fesomc", **more))
    _same(a, b)
    assert np.abs(b["z"][:, -1] - np.array(SEEDS)[:, 2]).min() > 0.05       # they do move in depth


def test_the_winding_does_not_matter(tmp_path):
    a, b = (_run(_config(write(tmp_path / f"{w}.nc", _tide(clockwise=w)), tmp_path, seeds=SEEDS, out=f"{w}_o.nc"))
            for w in (True, False))
    _same(a, b)


@pytest.mark.parametrize("up, share", [(1.0, 0.2), (-1.0, 0.4)])
def test_a_deepening_column_by_hand(tmp_path, up, share):
    """The column grows from 10 to 12 m along the way of 100 m in 100 s; the particle starts at 0.3 of it
    and crosses a tenth of the column by omega / H = 0.001 1/s."""
    x0 = 0.02
    case = Case(bed=lambda x, y: 10.0 + 0.02 * (x - x0) * M, step=0.005, u=lambda x, y, s, t: 1.0 + 0 * x)
    case.omega[:] = up * 1e-3 * case.h
    out = _run(_config(write(tmp_path / "a.nc", case), tmp_path, seeds=((x0, 0.012, 3.0),), n_steps=100, dt=1.0,
                       integrator="rk4"))
    assert (out["lon"][0, -1] - x0) * M == pytest.approx(100.0, rel=1e-4)
    assert out["z"][0, -1] == pytest.approx(12.0 * share, abs=2e-3)


def test_speeds_along_the_axes_of_a_projection(tmp_path):
    """A plane turned by 30 degrees: the reader turns u and v back, or takes the pair the model turned;
    without x and y it refuses.  Mutant: u and v taken as they are -> red."""
    want = _run(_config(write(tmp_path / "s.nc", _tide(), skip=("x", "y")), tmp_path, seeds=SEEDS, out="s_o.nc"))
    plane, c, s = _tide(), np.cos(np.pi / 6), np.sin(np.pi / 6)
    east, north = plane.u.copy(), plane.v.copy()
    plane.u, plane.v = c * east + s * north, -s * east + c * north
    path = write(tmp_path / "p.nc", plane, system="Cartesian", skip=("x", "y"))
    with pytest.raises(ValueError, match="must hold x and y"):
        _run(_config(path, tmp_path, seeds=SEEDS, out="p_o.nc"))
    k = 6_371_000.0 * np.pi / 180.0
    px, py = plane.lon * k, plane.lat * k           # at the equator the cosine is 1 within 1e-6
    plane.extra = {"x": (("node",), c * px + s * py), "y": (("node",), -s * px + c * py)}
    path = write(tmp_path / "q.nc", plane, system="Cartesian")
    _same(_run(_config(path, tmp_path, seeds=SEEDS, out="q_o.nc")), want, metres=0.01)
    dims = ("time", "siglay", "nele")
    plane.extra = {"u_EAST": (dims, east), "v_NORTH": (dims, north)}
    path = write(tmp_path / "r.nc", plane, system="Cartesian", skip=("x", "y"))
    _same(_run(_config(path, tmp_path, seeds=SEEDS, out="r_o.nc")), want)


def test_the_turn_far_from_the_equator(tmp_path):
    """A projection whose x runs with the longitude alone: at 45 degrees a metre of it is cos(45) metres of the
    earth.  Zeros in place of x and y are no positions.  Mutants: the cosine left out; the radius of the model
    instead of ``mesh.r_earth`` -> red."""
    case, k = Case(lat0=45.0), 6.4e6 * np.pi / 180.0
    case.extra = {"x": (("node",), case.lon * k), "y": (("node",), case.lat * k)}
    config = _config(write(tmp_path / "a.nc", case, system="Cartesian"), tmp_path)
    config.mesh.r_earth = 6.4e6
    mesh = load_run_mesh(FVCOM, config)
    cos = np.cos(np.deg2rad(mesh.elem_center_lat))
    for got, want in zip(mesh.reader_data.turn, (cos, 0 * cos, 0 * cos, 0 * cos + 1)):
        np.testing.assert_allclose(got, want, atol=1e-8)
    from kelp.readers import _open_run_dataset
    from kelp.readers._velocities import velocity_line
    assert "turned to east and north" in velocity_line(FVCOM, _open_run_dataset(FVCOM, mesh, config), config)
    case.extra = {"x": (("node",), 0 * case.lon), "y": (("node",), 0 * case.lat)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config = _config(write(tmp_path / "b.nc", case), tmp_path)
        assert load_run_mesh(FVCOM, config).reader_data.turn is None
        assert "turned" not in velocity_line(
            FVCOM, _open_run_dataset(FVCOM, load_run_mesh(FVCOM, config), config), config)


def test_a_file_that_does_not_name_its_coordinates(tmp_path):
    with pytest.warns(RuntimeWarning, match="in which coordinates the model ran"):
        FVCOM.open_dataset(str(write(tmp_path / "a.nc", Case(), system=None)))


def test_a_surface_file_and_the_depth_mean(tmp_path):
    """2-D: ``u_surface`` without sigma levels is taken by itself; ``ua`` only by its name."""
    case = Case()
    case.extra = {"u_surface": (("time", "nele"), case.u[:, 0] * 2), "v_surface": (("time", "nele"), case.v[:, 0]),
                  "ua": (("time", "nele"), case.u[:, 0] * 3), "va": (("time", "nele"), case.v[:, 0])}
    layers = ("u", "v", "omega", "ww", "siglay", "siglev")
    path = write(tmp_path / "a.nc", case, skip=layers)
    a = _run(_config(path, tmp_path, three_d=False, out="s_o.nc"))
    b = _run(_config(path, tmp_path, three_d=False, out="m_o.nc", mode={"var_u": "ua", "var_v": "va"}))
    for out, factor in ((a, 2), (b, 3)):
        assert (out["lon"][0, -1] - 0.021) * M == pytest.approx(factor * 720.0, rel=1e-3)
    case.extra.pop("u_surface")
    with pytest.raises(ValueError, match="ua and va: set mode.var_u"):
        _run(_config(write(tmp_path / "b.nc", case, skip=layers), tmp_path, three_d=False))


@pytest.mark.parametrize("mode, text", [
    ({"sigma_layer": 1}, "mode.sigma_layer: 1 asks for a layer below the surface, and u_surface has no layers"),
    ({"sigma_mean": True}, "mode.sigma_mean asks for the mean over the layers, and u_surface has no layers"),
    ({"sigma_layer": 1, "var_u": "ua", "var_v": "va"}, "mode.sigma_layer: 1 .* and ua has no layers")])
def test_a_layer_of_a_file_without_layers_is_refused(tmp_path, mode, text):
    """The mesh file is complete, the velocity that of the surface alone or a mean.  Mutant: the one velocity
    there is taken without a word."""
    case = Case()
    mesh = write(tmp_path / "mesh.nc", case)
    case.extra = {n: (("time", "nele"), a[:, 0]) for n, a in (
        ("u_surface", case.u), ("v_surface", case.v), ("ua", case.u), ("va", case.v))}
    path = write(tmp_path / "a.nc", case, skip=("u", "v", "omega", "ww", "siglay", "siglev"))

    def config(**more):
        return _config(path, tmp_path, three_d=False, mesh=mesh, **more)
    with pytest.raises(ValueError, match=text):
        _run(config(mode=mode))
    assert not (tmp_path / "fvcom.nc").exists()
    _run(config(mode={"sigma_layer": 0}))
    _run(config(mode={"sigma_mean": True, "var_u": "ua", "var_v": "va"}, out="mean.nc"))


@pytest.mark.parametrize("mode, text", [
    ({"var_u": "u_EAST", "var_v": "v"}, "u_EAST and mode.var_v: v lie along other axes.* u_EAST and v_NORTH, or u and v"),
    ({"var_u": "u", "var_v": "v_NORTH"}, "u and mode.var_v: v_NORTH lie along other axes.* u_EAST and v_NORTH, or u and v"),
    ({"var_u": "u_EAST"}, "set mode.var_u and mode.var_v together, or neither"),
    ({"var_v": "va"}, "set mode.var_u and mode.var_v together, or neither")])
def test_half_a_pair_of_speeds_is_refused(tmp_path, mode, text):
    """Files of a projection with the speeds along its axes and those to east and north.  Mutants: both turned or
    neither; the missing name filled in."""
    case, dims = Case(), ("time", "siglay", "nele")
    case.extra = {"u_EAST": (dims, case.u), "v_NORTH": (dims, case.v), "va": (("time", "nele"), case.v[:, 0])}
    path = write(tmp_path / "a.nc", case, system="Cartesian")
    with pytest.raises(ValueError, match=text):
        _run(_config(path, tmp_path, three_d=False, mode=mode))
    _run(_config(path, tmp_path, three_d=False, mode={"var_u": "u_EAST", "var_v": "v_NORTH"}))


def test_the_mean_over_the_layers(tmp_path):
    case = Case(u=lambda x, y, s, t: 0.1 * s + 0 * x)
    out = _run(_config(write(tmp_path / "a.nc", case), tmp_path, three_d=False, mode={"sigma_mean": True}))
    assert (out["lon"][0, -1] - 0.021) * M == pytest.approx(-0.05 * 7200.0, rel=1e-3)


def test_the_mean_of_a_field_between_the_layers():
    """Each layer takes the mean of its two interfaces.  Mutant: the upper one alone -> red."""
    levels = np.array([1.0, 0.9, 0.5, 0.0])
    field = np.array([[1.0], [3.0], [7.0], [5.0]])
    assert layer_mean(field, levels)[0] == pytest.approx(0.1 * 2.0 + 0.4 * 5.0 + 0.5 * 6.0)
    assert layer_mean(np.array([[2.0], [5.0], [6.0]]), levels)[0] == pytest.approx(5.2)


@pytest.mark.parametrize("kind", ["fvcom", "fesomc"])
def test_the_mean_of_a_cut_column_is_refused(tmp_path, kind):
    path = (write if kind == "fvcom" else write_fesomc)(tmp_path / "a.nc", Case())
    config = _config(path, tmp_path, kind=kind, three_d=False, mode={"sigma_mean": True, "max_levels": 3})
    with pytest.raises(ValueError, match="mean over all 4 layers.*would keep 2 of them; remove mode.max_levels"):
        _run(config)
    assert not (tmp_path / f"{kind}.nc").exists()


def test_a_cut_column_and_sampled_fields(tmp_path):
    """``mode.max_levels`` keeps the upper levels; layers and interfaces are cut alike."""
    case = Case()
    lay = 0.5 * (SIGLEV[1:] + SIGLEV[:-1])
    case.extra = {"temp": (("time", "siglay", "node"), np.broadcast_to(lay[:, None] * 10, (4, 4, 63)).copy()),
                  "kh": (("time", "siglev", "node"), np.broadcast_to(SIGLEV[:, None] * -1.0, (4, 5, 63)).copy())}
    config = _config(write(tmp_path / "a.nc", case), tmp_path, mode={"max_levels": 4, "sample_vars": ["temp"]},
                     diffusion=DiffusionConfig(enabled=True, scheme="uniform", az_enabled=True, var_az="kh"))
    mesh = load_run_mesh(FVCOM, config)
    from kelp.readers import _open_run_dataset
    ds = _open_run_dataset(FVCOM, mesh, config)
    rec = FVCOM.read_velocities(ds, 1, mesh, config.mode, config.numerics.diffusion, ["temp"])
    assert (rec.u.shape, rec.w.shape, rec.az.shape, rec.scalars["temp"].shape) == ((3, 96), (4, 63), (4, 63), (3, 63))
    np.testing.assert_allclose(rec.scalars["temp"][:, 7], lay[:3] * 10)
    np.testing.assert_allclose(rec.az[:, 7], -SIGLEV[:4])
    ds.close()
    assert np.isfinite(_run(config)["temp"]).all()


def test_dry_nodes(tmp_path):
    """``dry_nodes`` is 1 where ``wet_nodes`` is 0 and strands a particle; ``wet_nodes`` as the mask is
    refused.  Mutant: the mask not turned round -> red."""
    case = Case()
    wet = np.ones((4, case.lon.size), int)
    wet[:, case.lon > 0.025] = 0
    path = write(tmp_path / "a.nc", case, wet=wet)

    def config(mask):
        return _config(path, tmp_path, three_d=False, seeds=((0.021, 0.022, 0.0), (0.004, 0.022, 0.0)),
                       beaching=BeachingConfig(enabled=True, criteria=["depth"], depth_min=0.1, dry_mask_var=mask))

    out = _run(config("dry_nodes"))
    assert list(out["status"][:, -1]) == [2, 1]
    with pytest.raises(ValueError, match="set beaching.dry_mask_var: dry_nodes"):
        _run(config("wet_nodes"))


def test_a_flat_that_falls_dry_and_is_flooded_again(tmp_path):
    """The bed lies 0.5 m above the zero level: dry for the second record alone.  The particle stops there and
    goes on afterwards.  Mutant: ``use_eta`` off -> it never moves again."""
    case = Case(bed=lambda x, y: -0.5 + 0 * x, zeta=lambda x, y, t: 0 * x + (0.51 if t == DT else 1.5))
    wet = np.ones((4, case.lon.size), int)
    wet[1] = 0
    case.u[1] = 0.0
    beaching = dict(enabled=True, criteria=["depth"], depth_min=0.05, rewet_hysteresis=0.02,
                    dry_mask_var="dry_nodes", resuspension="auto")
    path = write(tmp_path / "a.nc", case, wet=wet)
    flooded, never = (_run(_config(path, tmp_path, three_d=False, seeds=((0.011, 0.022, 0.0),), n_steps=17, Dmin=0.05,
                                   z0b_min=0.02, out=f"{eta}.nc",
                                   beaching=BeachingConfig(use_eta=eta, **beaching))) for eta in (True, False))
    status = flooded["status"][0]
    assert 2 in status and status[0] == status[-1] == 1
    assert flooded["lon"][0, -1] > flooded["lon"][0, np.argmax(status == 2)] + 100.0 / M
    assert (never["status"][0] == 2).all()


@pytest.mark.parametrize("skip, mode, message", [
    (("omega",), {}, "omega is not in the files.*mode.w_source: zero"),
    (("zeta",), {}, "zeta is not in the files"),
    ((), {"var_w": "ww"}, "ww is the vertical velocity in space"),
    (("u",), {}, "u is not in the files")])
def test_what_a_3d_run_needs(tmp_path, skip, mode, message):
    config = _config(write(tmp_path / "a.nc", Case(), skip=skip), tmp_path, mode=mode)
    with pytest.raises(ValueError, match=message):
        _run(config)
    assert not (tmp_path / "fvcom.nc").exists()


def test_levels_the_wrong_way_round(tmp_path):
    path = write(tmp_path / "a.nc", Case(siglev=SIGLEV[::-1]))
    with pytest.raises(ValueError, match="does not go from 0 at the surface down to -1"):
        _run(_config(path, tmp_path))


def test_a_key_the_reader_does_not_act_on(tmp_path):
    config = _config(write(tmp_path / "a.nc", Case()), tmp_path, three_d=False, mode={"Vpuls": True})
    with pytest.raises(ValueError, match="fvcom does not support mode.Vpuls"):
        _run(config)
    assert not (tmp_path / "fvcom.nc").exists()


def test_without_vertical_motion_no_omega_is_needed(tmp_path):
    out = _run(_config(write(tmp_path / "a.nc", Case(), skip=("omega",)), tmp_path, mode={"w_source": "zero"}))
    np.testing.assert_allclose(out["z"], 4.0, atol=1e-6)


def test_a_bed_that_moves(tmp_path):
    case = Case()
    case.extra = {"h_morpho": (("time", "node"), np.repeat(case.h[None], 4, 0))}
    path = write(tmp_path / "a.nc", case)
    with pytest.raises(ValueError, match="the bed moves"):
        _run(_config(path, tmp_path))
    with pytest.raises(ValueError, match="take it at rest"):
        _run(_config(path, tmp_path, three_d=False, beaching=BeachingConfig(enabled=True)))
    assert np.isfinite(_run(_config(path, tmp_path, three_d=False))["lon"]).all()


@pytest.mark.parametrize("dmin, warned", [(0.5, True), (0.05, False)])
def test_water_thinner_than_the_run_resolves(tmp_path, dmin, warned):
    """Only wet nodes count: the dry one has 0.01 m."""
    case = Case()
    case.h[3], case.h[4] = 0.2, 0.01
    wet = np.ones((4, case.lon.size), int)
    wet[:, 4] = 0
    config = _config(write(tmp_path / "a.nc", case, wet=wet), tmp_path, Dmin=dmin, z0b_min=0.01)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        FVCOM.check_run(load_run_mesh(FVCOM, config), config)
    assert [("0.2 m of water" in str(w.message)) for w in said] == ([True] if warned else [])


def test_files_of_another_mesh(tmp_path):
    a, b = write(tmp_path / "a.nc", Case()), write(tmp_path / "b.nc", Case(nx=8))
    with pytest.raises(ValueError, match="files of another mesh"):
        _run(_config(b, tmp_path, mesh=a))


@pytest.mark.parametrize("modules, depth", [
    ({"buoyancy": {"w_sink": {"source": "constant", "value": 1.0e-3}, "surface_outcome": "clamp_alive",
                   "bed_outcome": "clamp_alive"}}, 7.6),
    ({"dvm": {"rule": "fixed_band", "band": [11.0, 12.0], "w_down": 0.004, "w_up": 0.004}}, None)])
def test_sinking_and_swimming(tmp_path, modules, depth):
    """Modules on sigma layers know no model: 1 mm/s sinks 3.6 m in an hour, a swimmer reaches its band."""
    out = _run(_config(write(tmp_path / "a.nc", Case()), tmp_path, n_steps=6, modules=modules))
    z = out["z"][0, -1]
    assert z == pytest.approx(depth, abs=1e-3) if depth else 11.0 - 1e-6 <= z <= 12.0 + 1e-6


def test_a_grain_is_lifted_off_the_bed(tmp_path):
    """It settles in the slack water of the first two records and is in the water again in the current."""
    case = Case(bed=lambda x, y: 5.0 + 0 * x, u=lambda x, y, s, t: 0 * x + (0.0 if t <= DT else 0.8), step=0.03)
    out = _run(_config(write(tmp_path / "a.nc", case), tmp_path, n_steps=17, seeds=((0.03, 0.06, 4.0),), modules={
        "buoyancy": {"w_sink": {"source": "constant", "value": 1.0e-3}, "surface_outcome": "clamp_alive",
                     "bed_outcome": "to_settled",
                     "resuspend": {"rate": 1.0, "height": 1.0, "critical_stress": 0.1, "roughness": 4.0e-4}}}))
    status = list(out["status"][0])
    assert 7 in status and 1 in status[status.index(7):]
