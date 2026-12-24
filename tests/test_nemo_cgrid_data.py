"""Data-gated (``KELP_TEST_NEMO_DATA``): the exact C-grid path on real NEMO
crops (built by ``utils/fetch_nemo_test_data.py``): partial-cell W against the model's W (ORCA05), z* detection and
halo-free T-pivot layouts (eORCA025), the global topologies (ORCA05 F-pivot,
ORCA2 T-pivot with halos), input robustness.  Skips when the directory or a
file in it is missing."""
import functools
import os
from pathlib import Path

import numpy as np
import pytest

from kelp.core.config import MeshConfig, ModeConfig
from kelp.readers import get_reader
from tests.test_nemo_cgrid import _ji

# absolute: a relative value would break the symlinks made in tmp_path
_d = os.path.abspath(os.environ["KELP_TEST_NEMO_DATA"]) if os.environ.get("KELP_TEST_NEMO_DATA") else None
pytestmark = pytest.mark.skipif(not _d, reason="KELP_TEST_NEMO_DATA not set")


def _read(mesh_file, grid_t, var_u, var_v):
    mode = ModeConfig(Fdrift3D=True, var_u=var_u, var_v=var_v)
    rd = get_reader("nemo")
    mesh = rd.load_mesh(MeshConfig(type="nemo", meshpath=str(mesh_file), options={"nemo_grid": "cgrid"}))
    ds = rd.open_dataset(str(grid_t), mode_cfg=mode)
    rd.prepare(mesh, ds)
    return mesh, ds, rd.read_velocities(ds, 0, mesh, mode_cfg=mode)


def test_orca05_partial_cell_w_equals_model_w():
    d = Path(_d)
    mesh, ds, vel = _read(d / "orca05_equatorial_mesh.nc", d / "orca05_equatorial_grid_T.nc",
                          "vozocrtx", "vomecrty")
    import xarray as xr
    with xr.open_dataset(d / "orca05_equatorial_grid_W.nc") as dw:        # the model's W
        wn = next(n for n in ("vovecrtz", "wo", "w") if n in dw.variables)
        wf = -np.nan_to_num(dw[wn].isel({dw[wn].dims[0]: 0}).values.astype(float))   # positive down
    K = wf.shape[0]
    nw = mesh.sides.n_wet
    w = vel.w[:-1, :nw].astype(float)
    wf = wf.reshape(K, -1)[:, mesh.reader_data.cells[:nw]]
    wet = np.arange(K)[:, None] < mesh.sides.cell_levels[:nw]
    err = np.abs(w - wf)[wet].max()
    assert np.abs(wf).max() > 1e-5 and err < 5e-6 * np.abs(wf).max()


def test_the_deepest_level_of_a_thick_column_moves():
    """ORCA05, Southern Ocean: the last level of the deepest columns is up to twice as thick as its
    reference layer; the water below the reference depth moves like the water above it."""
    from kelp.numerics.side_velocity import cell_floor, interp_side_velocity_3d, level_coord
    d = Path(_d)
    mesh, _, vel = _read(d / "orca05_southern_mesh.nc", d / "orca05_southern_grid_T.nc",
                         "vozocrtx", "vomecrty")
    zw, n = mesh.sides.vertical.zw, mesh.sides.cell_levels
    floor = cell_floor(mesh, np.arange(mesh.n_elements), np.ones(mesh.n_elements, bool))
    e = np.flatnonzero((n > 0) & (floor - zw[n] > 100.0))
    assert e.size > 200
    ok, lon, lat = np.ones(e.size, bool), mesh.elem_center_lon[e], mesh.elem_center_lat[e]
    above, below = (np.hypot(*interp_side_velocity_3d(
        lon, lat, level_coord(mesh, e, ok, z=zw[n[e]] + dz), ok, mesh, vel,
        mesh.elem_nodes[e, 0], 1.0, elems=e)[:2]) for dz in (-1.0, 1.0))
    assert (above > 0.0).mean() > 0.9
    np.testing.assert_allclose(below, above, rtol=1e-9)


@pytest.mark.parametrize("region", ["equatorial", "southern", "arctic"])
def test_orca05_field_from_grid_w(region):
    """``votkeavt`` of the grid_W file as ``data.ncinput_scalars``: the numbers of the file at
    every interface in the water, 0 at the floor, and in the cells thicker than their reference
    layer one line down to it."""
    import netCDF4

    from kelp.core.config import (AppConfig, DataConfig, DiffusionConfig, NumericsConfig,
                                  TimeConfig)
    from tests._az_reference import value_slope
    from kelp.readers import _open_run_dataset, check_az_source
    d, rd = Path(_d), get_reader("nemo")
    grid_w = d / f"orca05_{region}_grid_W.nc"
    config = AppConfig(
        mode=ModeConfig(Fdrift2D=False, Fdrift3D=True, var_u="vozocrtx", var_v="vomecrty"),
        mesh=MeshConfig(type="nemo", meshpath=str(d / f"orca05_{region}_mesh.nc"),
                        options={"nemo_grid": "cgrid"},
                        rotation="fesom2" if region == "arctic" else None),
        data=DataConfig(ncinput=str(d / f"orca05_{region}_grid_T.nc"), ncinput_scalars=str(grid_w),
                        time_averaging="instant"),
        numerics=NumericsConfig(dt=600.0, diffusion=DiffusionConfig(
            enabled=True, az_enabled=True, var_az="votkeavt")),
        time=TimeConfig(start_time_idx=0, n_steps=1, num_runs=3, run_interval=1))
    mesh = rd.load_mesh(config.mesh)
    ds = _open_run_dataset(rd, mesh, config)
    check_az_source(config, rd, mesh, ds)
    lay, n_wet = mesh.reader_data.layout, mesh.sides.n_wet
    # the crops hold their halo: raster and canonical raster have one shape
    assert lay.shape == lay.raw_shape
    j, i = np.divmod(mesh.reader_data.cells[:n_wet], lay.shape[1])
    n, e = mesh.sides.cell_levels[:n_wet], np.arange(n_wet)
    z, floor = mesh.sides.az_columns
    zw = mesh.sides.vertical.zw
    thick = e[floor[e] - zw[n] > 1e-3]
    assert thick.size == {"southern": 334}.get(region, thick.size)
    for record in range(3):
        with netCDF4.Dataset(grid_w) as nc:
            raw = np.ma.filled(nc["votkeavt"][record].astype(np.float64), np.nan)[:, j, i]
        az = rd.read_velocities(ds, record, mesh, config.mode,
                                diffusion=config.numerics.diffusion).az
        assert az.shape == (z.size, mesh.n_elements)
        wet = np.arange(raw.shape[0])[:, None] < n
        np.testing.assert_array_equal(az[:raw.shape[0], :n_wet][wet], raw[wet])
        assert raw[wet].max() > 1e-3
        for c in [*e[::max(1, n_wet // 500)], *thick]:
            assert abs(value_slope(az, z, c, floor[c], floor[c])[0]) < 1e-12
        for c in thick:
            top = zw[n[c] - 1]
            np.testing.assert_allclose(
                value_slope(az, z, c, 0.5 * (top + floor[c]), floor[c])[0],
                0.5 * raw[n[c] - 1, c], rtol=1e-12, atol=1e-18)


def test_eorca025_zstar_warns_and_runs():
    d = Path(_d)
    mesh_file = d / "eorca025_equatorial_domain_cfg.nc"
    grid_t = d / "eorca025_equatorial_split" / "eorca025_1m_19760101_19760229_grid_T.nc"
    for f in (mesh_file, grid_t):
        if not f.exists():
            pytest.skip(f"{f.name} missing under KELP_TEST_NEMO_DATA")
    with pytest.warns(RuntimeWarning, match="z\\*/vvl"):
        mesh, ds, vel = _read(mesh_file, grid_t, "uo", "vo")
    assert np.isfinite(vel.w).all()


@pytest.mark.parametrize("region", ["equatorial", "southern"])
def test_eorca025_moving_layers(tmp_path, region):
    """The layers move by themselves: ``e3t`` is one factor per column, ``e3u`` and ``e3v`` are read,
    and W is nearer to the model's than with the layers at rest.  The files follow the column rule.
    (Where rain and evaporation are as large as the motion of the surface W says nothing about the
    layers: it is compared in the south only.)"""
    from kelp.core.config import AppConfig, DataConfig, NumericsConfig, TimeConfig
    from kelp.readers import _open_run_dataset, _prepare_dataset
    from kelp.readers._sides import side_stretch
    from kelp.readers.nemo.reader import _read_side_stretch
    import warnings
    import xarray as xr
    mesh_file, grid_t = _link_eorca025(tmp_path, region)
    rd, W = get_reader("nemo"), {}
    for moving in ("auto", "off"):
        config = AppConfig(
            mode=ModeConfig(Fdrift2D=False, Fdrift3D=True, var_u="uo", var_v="vo"),
            mesh=MeshConfig(type="nemo", meshpath=str(mesh_file), rotation="fesom2",
                            options={"nemo_grid": "cgrid", "moving_layers": moving}),
            data=DataConfig(ncinput=str(grid_t), time_averaging="instant"),
            numerics=NumericsConfig(dt=600.0), time=TimeConfig(start_time_idx=0, n_steps=1))
        mesh = rd.load_mesh(config.mesh)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore" if moving == "off" else "error")
            ds = _open_run_dataset(rd, mesh, config)
            _prepare_dataset(rd, mesh, ds, config.mode)
        vel = rd.read_velocities(ds, 1, mesh, config.mode)
        W[moving] = vel.w[1:-1, :mesh.sides.n_wet]
        if moving == "off":
            assert vel.stretch is None and mesh.sides.moving is None
            continue
        sides, J = mesh.sides, vel.stretch
        assert sides.moving.side_thickness == "files"
        rows, n = mesh.reader_data, sides.n_wet
        lay = rows.layout
        with xr.open_dataset(grid_t) as dt:
            e3t = dt["e3t"].isel({dt["e3t"].dims[0]: 1}).values.astype(float)
        j, i = np.divmod(rows.cells[:n], lay.shape[1])
        i = i - int(lay.pad_cols)
        rest = sides.vertical.zw[sides.cell_levels[:n] - 1] + sides.vertical.cell_bottom_e3[:n]
        wet = np.arange(e3t.shape[0])[:, None] < sides.cell_levels[:n]
        np.testing.assert_allclose(J[:n], np.where(wet, e3t[:, j, i], 0.0).sum(0) / rest, rtol=1e-12)
        np.testing.assert_allclose((e3t[:, j, i] / np.diff(sides.vertical.zw)[:, None])[0], J[:n], rtol=2e-7)
        edge = (sides.side_cells[:, 1] < 0) & ~sides.closed_sides
        inner = (np.arange(e3t.shape[0])[:, None] < rows.face_levels) & ~edge
        far = np.abs(side_stretch(J, sides, "column") / _read_side_stretch(ds, 1, mesh) - 1.0)[inner]
        assert np.quantile(far, 0.999) < 1e-6
    if region == "southern":
        with xr.open_dataset(Path(_d) / "eorca025_southern_W.nc") as dw:
            wo = -np.nan_to_num(dw["wo"].isel({dw["wo"].dims[0]: 1}).values.astype(float))[1:, j, i]
        rms = {k: np.sqrt(np.mean((a - wo)[wet[1:]] ** 2)) for k, a in W.items()}
        assert rms["auto"] < 0.25 * rms["off"] and rms["auto"] < 1e-3 * np.sqrt(np.mean(wo[wet[1:]] ** 2))


# --- topology on real grids ----------------------------------------------------
# ORCA05 (F-pivot, halo columns + halo row), eORCA025 (T-pivot, halo-free), ORCA2
# (T-pivot with halos; CMIP5 output, topology only).  Directories are looked up
# next to / above ``KELP_TEST_NEMO_DATA`` (``nemo_orca05/``, ``esgf_orca2/data/``).
def _sib(*parts):
    for base in (Path(_d), Path(_d).parent, Path(_d).parent.parent):
        if (base.joinpath(*parts)).exists():
            return base.joinpath(*parts)
    pytest.skip(f"{'/'.join(parts)} not found near KELP_TEST_NEMO_DATA")


def _mesh(mesh_file, rotation=None):
    return get_reader("nemo").load_mesh(MeshConfig(
        type="nemo", meshpath=str(mesh_file), options={"nemo_grid": "cgrid"}, rotation=rotation))


def _link_eorca025(tmp_path, region):
    """The eORCA025 crops have no ``grid_T`` token in their names: link them."""
    d = Path(_d)
    for src, dst in ((f"eorca025_{region}_T.nc", "x_grid_T.nc"), (f"eorca025_{region}_U.nc", "x_grid_U.nc"),
                     (f"eorca025_{region}_V.nc", "x_grid_V.nc"), (f"eorca025_{region}_W.nc", "x_grid_W.nc")):
        (tmp_path / dst).symlink_to(d / src)
    return d / f"eorca025_{region}_domain_cfg.nc", tmp_path / "x_grid_T.nc"


def _flux_balance_and_special_edges(mesh, ds, mode):
    """Model normal flux balance over every shared edge (relative), and the
    number of edges that join non-neighbouring raster cells (seam / fold)."""
    from kelp.core.mesh import build_elem_neighbors
    vel = get_reader("nemo").read_velocities(ds, 0, mesh, mode_cfg=mode)
    sd, nw = mesh.sides, mesh.sides.n_wet
    j, i = _ji(mesh)[:nw].T
    nb = build_elem_neighbors(mesh)[:nw]
    cs = sd.cell_sides[:nw]
    flux = sd.cell_side_sign[:nw] * vel.u[cs].astype(float) * sd.side_width[cs]     # W, E, S, N
    out = np.stack([-flux[:, 2], flux[:, 1], flux[:, 3], -flux[:, 0]], 1)
    e, k = np.nonzero((nb >= 0) & (nb < nw))
    n = nb[e, k]
    k2 = np.array([int(np.flatnonzero(nb[b] == a)[0]) for a, b in zip(e, n)])
    special = (np.abs(i[e] - i[n]) > 1) | (np.abs(j[e] - j[n]) > 1)
    return np.abs(out[e, k] + out[n, k2]).max() / np.abs(out).max(), int(special.sum())


def test_orca05_full_mesh_counts():
    from kelp.core.mesh import build_elem_neighbors
    mesh = _mesh(_sib("nemo_orca05", "mesh_mask.nc"), "fesom2")
    nw = mesh.sides.n_wet                                     # the wet cells (the ring follows them)
    assert (np.unique(mesh.elem_nodes[:nw]).size, nw) == (229958, 224514)
    nb = build_elem_neighbors(mesh)[:nw]
    assert int(((nb >= 0) & (nb < nw)).sum()) // 2 == 443446
    lay = mesh.reader_data.layout
    assert (lay.fold, lay.halo_cols, lay.halo_row, lay.periodic) == ("F", True, True, True)


def test_orca05_arctic_fold_flux_balance_and_particles_stay_alive(tmp_path):
    from kelp.core.config import AppConfig, DataConfig, NumericsConfig, TimeConfig
    from kelp.core.particles import ParticleStatus
    from kelp.tracking import run_tracking
    from kelp.writers import load_trajectories
    import xarray as xr
    d = Path(_d)
    mode = ModeConfig(Fdrift2D=True, Fdrift3D=False, var_u="vozocrtx", var_v="vomecrty")
    mesh = _mesh(d / "orca05_arctic_mesh.nc", "fesom2")
    lay = mesh.reader_data.layout
    assert (lay.fold, lay.halo_cols, lay.halo_row) == ("F", True, True) and lay.shape == (71, 722)
    ds = get_reader("nemo").open_dataset(str(d / "orca05_arctic_grid_T.nc"), mode_cfg=mode)
    err, n_special = _flux_balance_and_special_edges(mesh, ds, mode)
    assert err < 1e-6 and n_special > 100            # seam + fold edges
    m = xr.open_dataset(d / "orca05_arctic_mesh.nc")
    lat, lon, wet = (m[v].values.squeeze() for v in ("gphit", "glamt", "tmask"))
    wet = wet[0] if wet.ndim == 3 else wet
    jj, ii = np.nonzero((wet > 0.5) & (lat > 86.0))
    pick = np.linspace(0, jj.size - 1, 20).astype(int)
    seeds = [(float(lon[jj[p], ii[p]]), float(lat[jj[p], ii[p]])) for p in pick]
    sf = tmp_path / "seeds.dat"
    sf.write_text("".join(f"{a:.9f} {b:.9f}\n" for a, b in seeds))
    out = tmp_path / "t.nc"
    cfg = AppConfig(
        mode=mode, numerics=NumericsConfig(dt=3600.0, integrator="rk4", output_freq=24, uv_interp="side"),
        mesh=MeshConfig(type="nemo", meshpath=str(d / "orca05_arctic_mesh.nc"), options={"nemo_grid": "cgrid"},
                        rotation="fesom2"),
        data=DataConfig(ncinput=str(d / "orca05_arctic_grid_T.nc"), inicloud=str(sf),
                        output_path=str(out), time_averaging="instant"),
        time=TimeConfig(start_time_idx=0, n_steps=24 * 30, on_exhausted="cycle"))
    run_tracking(cfg, temporal_interp=True)           # sub-steps between the monthly records
    tr = load_trajectories(str(out))
    assert (tr["status"][:, -1] == int(ParticleStatus.ALIVE)).all()


def test_eorca025_arctic_tpivot_halo_free(tmp_path):
    mf, gt = _link_eorca025(tmp_path, "arctic")
    mesh = _mesh(mf, "fesom2")
    lay = mesh.reader_data.layout
    assert (lay.fold, lay.halo_cols, lay.halo_row, lay.periodic) == ("T", False, False, True)
    assert lay.raw_shape == (70, 1440) and lay.shape == (71, 1442)
    mode = ModeConfig(Fdrift2D=True, Fdrift3D=False, var_u="uo", var_v="vo")
    ds = get_reader("nemo").open_dataset(str(gt), mode_cfg=mode)
    err, n_special = _flux_balance_and_special_edges(mesh, ds, mode)
    assert err < 1e-6 and n_special > 100            # seam + fold edges


def test_eorca025_southern_band_is_halo_free_periodic(tmp_path, capsys):
    mf, _gt = _link_eorca025(tmp_path, "southern")   # stale NFold flag on a crop below the fold
    mesh = _mesh(mf, "fesom2")
    lay = mesh.reader_data.layout
    assert (lay.fold, lay.halo_cols, lay.periodic, lay.shape) == (None, False, True, (28, 1442))
    assert "north fold the raster does not show" in capsys.readouterr().out


def test_orca05_equatorial_box_has_open_edges(capsys):
    mesh = _mesh(Path(_d) / "orca05_equatorial_mesh.nc")      # stale Iperio / NFold flags
    lay = mesh.reader_data.layout
    assert (lay.fold, lay.periodic) == (None, False)
    assert "E-W periodicity the raster does not show" in capsys.readouterr().out
    assert "N, E, W" in lay.label()


def test_orca2_cmip5_tpivot_with_halos_topology_only():
    """IPSL-CM5A-LR ORCA2 (T-pivot, halos, no mesh_mask): the layout from the T
    coordinates alone, and the u / v / thetao copies are the canonical ones
    (u, v with the fold sign)."""
    import xarray as xr
    from kelp.readers.nemo._layout import detect_nemo_cgrid_layout, nemo_cgrid_to_canonical
    d = _sib("esgf_orca2", "data")
    th = xr.open_dataset(d / "thetao_t0.nc")
    lay, notes = detect_nemo_cgrid_layout(th["lon"].values, th["lat"].values)
    assert (lay.fold, lay.halo_cols, lay.halo_row) == ("T", True, True) and not notes
    assert lay.shape == (149, 182) and lay.J == 147
    for name, kind, vec in (("thetao_t0.nc", "T", False), ("uo_t0.nc", "U", True), ("vo_t0.nc", "V", True)):
        ds = xr.open_dataset(d / name)
        a = ds[name.split("_")[0]].isel(time=0).values
        a = np.where(np.abs(a) > 1e10, np.nan, a)            # land fill
        nemo_cgrid_to_canonical(a, lay, kind, vector=vec, check=True, name=name)


# --- input robustness: domain_cfg without tmask, files per grid, explicit grid paths ----
def test_eorca025_domain_cfg_without_tmask_gives_the_same_mesh(tmp_path):
    import xarray as xr
    src = Path(_d) / "eorca025_equatorial_domain_cfg.nc"
    with xr.open_dataset(src) as ds:
        ds.drop_vars("tmask").to_netcdf(tmp_path / "domain_cfg.nc")
    a, b = _mesh(src), _mesh(tmp_path / "domain_cfg.nc")
    assert (a.n_nodes, a.n_elements) == (b.n_nodes, b.n_elements)
    assert (a.sides.cell_levels == b.sides.cell_levels).all()


def test_eorca025_files_split_in_time_join_along_time():
    d = Path(_d)
    sp = d / "eorca025_equatorial_split"
    rd = get_reader("nemo")
    mode = ModeConfig(Fdrift3D=True, var_u="uo", var_v="vo")
    ds = rd.open_dataset(str(sp / "*_grid_T.nc"), mode_cfg=mode)
    one = rd.open_dataset(str(d / "eorca025_equatorial_split" / "eorca025_1m_19760301_19760331_grid_T.nc"), mode_cfg=mode)
    assert ds.sizes["time"] == 3 and (ds["time"].values[2:] == one["time"].values).all()
    mesh = rd.load_mesh(MeshConfig(type="nemo", meshpath=str(d / "eorca025_equatorial_domain_cfg.nc"), options={"nemo_grid": "cgrid"}))
    for t in (0, 2):
        u = rd.read_velocities(ds, t, mesh, mode_cfg=mode).u
        assert np.isfinite(u).all() and np.abs(u).max() > 0
    assert (rd.read_velocities(ds, 2, mesh, mode_cfg=mode).u == rd.read_velocities(one, 0, mesh, mode_cfg=mode).u).all()


def test_eorca025_crops_without_the_grid_token_via_explicit_paths():
    d = Path(_d)
    mode = ModeConfig(Fdrift3D=True, var_u="uo", var_v="vo")
    ds = get_reader("nemo").open_dataset(
        str(d / "eorca025_equatorial_T.nc"), u_path=str(d / "eorca025_equatorial_U.nc"),
        v_path=str(d / "eorca025_equatorial_V.nc"), mode_cfg=mode)
    assert {"u", "v"} <= set(ds.variables)


def _skip_if_files_missing(fn):
    """A data directory that is only partly filled skips, never errors."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except FileNotFoundError as err:
            pytest.skip(f"missing under KELP_TEST_NEMO_DATA: {err.filename or err}")
    return wrapper


for _n, _f in list(globals().items()):
    if _n.startswith("test_") and callable(_f):
        globals()[_n] = _skip_if_files_missing(_f)
