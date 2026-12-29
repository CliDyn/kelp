"""Auxiliary streams from FESOM 1.4 files (``data.aux_streams`` with ``reader: fesom14``) and the
files of a variable (``variable_files``).

Ice, wind and other fields of the run's own model on the 2-D nodes, level-wise fields and vectors
over the 3-D nodes on the levels, each stream with its own clock.  The hand mesh of 5 columns and
13 3-D nodes; all data is synthetic and every expected value is the one written.
"""
from __future__ import annotations

import contextlib
import io
from types import SimpleNamespace

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")
pytest.importorskip("cftime")

from kelp.core.config import ModeConfig, parse_aux_streams  # noqa: E402
from kelp.numerics.stream_sampling import rotate_record_vectors  # noqa: E402
from kelp.readers.fesom14 import Fesom14Reader  # noqa: E402

from tests.test_fesom14_open import DAILY, _raw_months, _restart, _write_nc  # noqa: E402
from tests.test_fesom14_read import HAND_LAT, HAND_LON, LEVELS, WET, _cut, _hand_mesh  # noqa: E402

M2, M3 = ModeConfig(), ModeConfig(Fdrift3D=True)
T = np.arange(3.0)[:, None]
#: (time, node) and (time, level, node)
SURFACE = 1.0 + T + np.arange(5) / 8.0
DEEP = np.where(WET, 10.0 + T[..., None] + np.arange(4)[:, None] / 4.0 + np.arange(5) / 64.0, np.nan)
#: record 1 on the levels, below the bed the last value above it
FILLED = np.take_along_axis(DEEP[1], np.minimum(np.arange(4)[:, None], WET.sum(axis=0) - 1), axis=0)


def _file(path, fields, *, days=(1.0, 2.0, 3.0), epoch="1948-01-01", calendar="noleap",
          coords=None, levels=LEVELS):
    """A file of the model's writer: stamps in seconds at the end of each day; ``fields`` =
    ``{name: (dims, values)}``, NaN written as the fill value 1e30."""
    dims, variables = {"time": None}, [
        ("time", ("time",), np.asarray(days) * 86400.0,
         {"units": f"seconds since {epoch} 0:0:0", "calendar": calendar})]
    for name, (along, values) in fields.items():
        values = np.asarray(values, dtype=np.float32)
        dims.update(zip(along[1:], values.shape[1:]))
        variables.append((name, along, np.where(np.isfinite(values), values, np.float32(1e30)),
                          {"_FillValue": np.float32(1e30)}))
    if "depth" in dims:
        variables.append(("depth", ("depth",), np.asarray(levels, float), {}))
    if coords is not None:
        dims.setdefault("nodes_2d", len(coords[0]))
        variables += [(n, ("nodes_2d",), np.asarray(c, float), {}) for n, c in zip(("lon", "lat"), coords)]
    path.parent.mkdir(parents=True, exist_ok=True)
    return _write_nc(path, dims, variables, {"output_schedule": DAILY})


SEA, NODES, LEV = ("time", "nodes_2d"), ("time", "nodes_3d"), ("time", "depth", "nodes_2d")


def _spec(path, variables, **kw):
    kw = kw or {"time_averaging": "instant"}
    return parse_aux_streams({"ice": {"reader": "fesom14", "path": str(path), "variables": variables, **kw}},
                             None)["ice"]


def _opened(tmp_path, path, variables, mode=M3, *, mesh=None, clock=None, **kw):
    mesh = mesh if mesh is not None else _hand_mesh(tmp_path)
    spec = _spec(path, variables, **(clock or {}))
    ds = Fesom14Reader.open_stream(spec, mesh, mode, **kw)
    return ds, Fesom14Reader.stream_grid(ds, spec, mesh, mode)


def _read(ds, grid, names, index=1, level=None, mode=M3, **kw):
    return Fesom14Reader.read_stream_record(ds, index, grid, names, level, mode, **kw)


def _refused(tmp_path, path, variables, *frags, mode=M3, **kw):
    with pytest.raises(ValueError) as info:
        _opened(tmp_path, path, variables, mode, **kw)
    text = str(info.value)
    assert text.startswith("data.aux_streams.ice: ") and "data.ncinput" not in text, text
    for frag in frags:
        assert frag in text, text


# -- the values ---------------------------------------------------------------------------------

def test_surface_fields(tmp_path):
    """One file for each variable, as the model writes them; the members of a role are summed."""
    _file(tmp_path / "d" / "swr_run_19480101.nc", {"swr": (SEA, SURFACE)})
    _file(tmp_path / "d" / "lwr_run_19480101.nc", {"lwr": (SEA, 2 * SURFACE)})
    ds, grid = _opened(tmp_path, tmp_path / "d", {"swr": "swr", "both": ["swr", "lwr"]})
    assert dict(grid.layouts) == {"swr": "2d", "lwr": "2d"} and grid.n_nodes == 5
    assert "u" not in ds.data_vars and ds["swr"].chunks[0] == (1, 1, 1)
    got = _read(ds, grid, {"swr": "swr", "both": ["swr", "lwr"]})
    np.testing.assert_array_equal(got["swr"], SURFACE[1])
    np.testing.assert_array_equal(got["both"], 3 * SURFACE[1])
    assert got["swr"].dtype == np.float64


@pytest.mark.parametrize("form", ["levelwise", "nodes3d"])
def test_a_field_on_the_levels(tmp_path, form):
    """The levels in use of a 3-D run, below the bed the column's last value."""
    _file(tmp_path / "chl.nc", {"chl": (LEV, DEEP) if form == "levelwise" else (NODES, DEEP[:, WET])})
    mesh = _hand_mesh(tmp_path)
    ds, grid = _opened(tmp_path, tmp_path / "chl.nc", {"chl": "chl"}, mesh=mesh)
    assert grid.layouts["chl"] == "interface"
    np.testing.assert_array_equal(_read(ds, grid, ["chl"])["chl"], FILLED)
    np.testing.assert_array_equal(_read(ds, grid, ["chl"], level="top")["chl"], FILLED[0])
    _cut(mesh, 2)
    np.testing.assert_array_equal(_read(ds, grid, ["chl"])["chl"], FILLED[:2])


def test_a_2d_run_takes_one_level(tmp_path):
    _file(tmp_path / "chl.nc", {"chl": (LEV, DEEP)})
    mode = ModeConfig(sigma_layer=2)
    ds, grid = _opened(tmp_path, tmp_path / "chl.nc", {"chl": "chl"}, mode)
    np.testing.assert_array_equal(_read(ds, grid, ["chl"], mode=mode)["chl"], FILLED[2])
    np.testing.assert_array_equal(_read(ds, grid, ["chl"], mode=mode, level="top")["chl"], FILLED[0])


def test_a_surface_field_of_the_level_wise_writer(tmp_path):
    """It calls the 2-D nodes ``nodes_3d`` too: the size tells a surface field from a vector."""
    _file(tmp_path / "s.nc", {"sic": (NODES, SURFACE)})
    ds, grid = _opened(tmp_path, tmp_path / "s.nc", {"conc": "sic"})
    assert grid.layouts["sic"] == "2d"
    np.testing.assert_array_equal(_read(ds, grid, {"conc": "sic"})["conc"], SURFACE[1])


# -- the clock ----------------------------------------------------------------------------------

def test_daily_records_beside_monthly_currents(tmp_path):
    """A stream has its own records: days, with the windows the options name, while u is monthly.
    The output schedule of the files is not read."""
    for var in ("uo", "vo", "wo"):
        _raw_months(tmp_path, var)
    _file(tmp_path / "ice" / "sic.nc", {"sic": (SEA, SURFACE)})
    run = Fesom14Reader.open_dataset(str(tmp_path), mode_cfg=M3)
    ds, _ = _opened(tmp_path, tmp_path / "ice", {"conc": "sic"},
                    clock={"time_stamp": "end", "time_window": "calendar_day"})
    from kelp.readers.streams import source_vars
    assert run.sizes["time"] == ds.sizes["time"] == 3
    assert [t.isoformat() for t in source_vars(ds)[0].instants] == [
        "1948-01-01T12:00:00", "1948-01-02T12:00:00", "1948-01-03T12:00:00"]
    assert run["time"].values[0].isoformat() == "1948-01-16T12:00:00"


def test_the_engine_reads_the_records_around_an_instant(tmp_path):
    """``StreamCache`` of the run on the opened stream: halfway between two days their mean."""
    from kelp.engine import streams as es
    _file(tmp_path / "sic.nc", {"sic": (SEA, SURFACE)})
    ds, grid = _opened(tmp_path, tmp_path / "sic.nc", {"conc": "sic"})
    field = SimpleNamespace(role="conc", north=None, evaluator=None, module="m", level=None)
    es._check_grid("ice", _spec(tmp_path / "sic.nc", {"conc": "sic"}), grid, ds, [field], M3)
    assert es._record_values(grid, "sic", field, M3) == 5
    seconds = np.array([0.0, 86400.0, 172800.0])
    lo, hi, w = es.stream_records(1.5 * 86400.0, seconds, 1e-3)
    a, b = (_read(ds, grid, {"conc": "sic"}, i)["conc"] for i in (lo, hi))
    np.testing.assert_allclose((1 - w) * a + w * b, 0.5 * (SURFACE[1] + SURFACE[2]))


def _grid_run(tmp_path, monkeypatch, fields, modules, *, roles, seeds=((12.1, 41.6, 0.0),), three_d=False):
    """``kelp info``, then a run of a day over still water on the grid of 5 x 5 columns; every module
    reads the stream ``s``, twelve records 12 h apart of ``fields``."""
    import yaml
    from tests import test_fesom14_tracking as ft
    from tests._shelf_case import kelp
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "generated"))
    data = ft._data(tmp_path / "data", {v: ft._zero for v in ("uo", "vo", "wo")})
    _file(tmp_path / "s.nc", fields, days=0.5 * np.arange(12), epoch="2000-01-01",
          calendar="proleptic_gregorian")
    cfg = tmp_path / "run.yaml"
    cfg.write_text(yaml.safe_dump({
        "mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d},
        "numerics": {"dt": 3600.0, "integrator": "rk2", "temporal_interp": True,
                     "uv_interp": "barycentric", **({"w_interp": "barycentric"} if three_d else {})},
        "mesh": {"type": "fesom14", "meshpath": str(data)},
        "data": {"ncinput": str(data), "inicloud": str(ft._seeds(tmp_path / "seeds.dat", seeds)),
                 "output_path": str(tmp_path / "tracks.nc"),
                 "aux_streams": {"s": {"reader": "fesom14", "path": str(tmp_path / "s.nc"),
                                       "variables": roles, "time_averaging": "instant"}}},
        "time": {"start_time_idx": 0, "n_steps": 24}, "modules": modules}))
    info = kelp("info", cfg)
    assert info.code == 0, info.err
    done = kelp("run", cfg)
    assert done.code == 0, done.err
    with netCDF4.Dataset(str(tmp_path / "tracks.nc")) as nc:
        return info.out, {n: np.ma.filled(v[:], np.nan) if v.dtype.kind == "f" else np.asarray(v[:])
                          for n, v in nc.variables.items()}


def _east(out):
    """The speed to the east, m/s, over the hours of the output."""
    hours = np.arange(out["lon"].shape[1])                  # one record a step of an hour
    east = (out["lon"][0] - out["lon"][0, 0]) * 111120.0 * np.cos(np.deg2rad(out["lat"][0, 0]))
    return east[1:] / (3600.0 * hours[1:])


def test_a_run_reads_a_field_on_the_levels(tmp_path, monkeypatch):
    from kelp.engine import registry
    from tests import test_fesom14_tracking as ft
    from tests.test_aux_streams_time import StreamProbe
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(StreamProbe)
    chl = np.where(ft.WET, 1.0 + np.arange(12)[:, None, None], np.nan)
    monkeypatch.setattr(StreamProbe, "preflight", lambda self, context: __import__("kelp.api").api.Preflight())
    info, out = _grid_run(tmp_path, monkeypatch, {"chl": (LEV, chl)},
                          {"stream_probe": {"stream": "s"}}, roles={"chl": "chl"},
                          seeds=ft.SEEDS, three_d=True)
    assert "the run mesh (25 nodes), 3-D on 4 levels" in info, info
    assert (out["stream_probe_missing"] == 0).all()


def test_windage_with_the_wind_of_the_model(tmp_path, monkeypatch):
    """2 % of 10 m/s over still water, in every hour."""
    wind = np.full((12, 25), 10.0)
    _, out = _grid_run(tmp_path, monkeypatch, {"uwind": (SEA, wind), "vwind": (SEA, 0 * wind)},
                       {"windage": {"stream": "s", "wind_factor": 0.02}},
                       roles={r: {"name": n, "units": "m s-1"} for r, n in (("u10", "uwind"), ("v10", "vwind"))})
    np.testing.assert_allclose(_east(out), 0.2, rtol=1e-3)


@pytest.mark.parametrize("cover,speed", [(0.9, 0.1), (0.0, 0.0)], ids=["ice", "open water"])
def test_a_particle_in_the_ice_of_the_model(tmp_path, monkeypatch, cover, speed):
    """Frozen in, it moves with the ice; the speed the model keeps without ice moves nothing."""
    one = np.ones((12, 25))
    _, out = _grid_run(tmp_path, monkeypatch, {
        "siu": (SEA, 0.1 * one), "siv": (SEA, 0 * one), "sic": (SEA, cover * one)},
        {"sea_ice": {"mode": "two_state", "stream": "s", "A_in": 0.3, "A_out": 0.15}},
        roles={"u": {"name": "siu", "units": "m s-1"}, "v": {"name": "siv", "units": "m s-1"},
               "conc": {"name": "sic", "units": "1"}})
    np.testing.assert_allclose(_east(out), speed, rtol=1e-3, atol=1e-9)


# -- the ice ------------------------------------------------------------------------------------

def _ice(tmp_path, *, u, v, conc, hice=None):
    hice = np.ones(5) if hice is None else hice
    _file(tmp_path / "ice.nc", {n: (SEA, np.tile(a, (3, 1))) for n, a in
                                (("siu", u), ("siv", v), ("sic", conc), ("sithick", hice))})
    ds, grid = _opened(tmp_path, tmp_path / "ice.nc",
                       {"u": "siu", "v": "siv", "conc": "sic", "thickness": "sithick"},
                       vector_roles=("u", "v"))
    return _read(ds, grid, {"u": "siu", "v": "siv", "conc": "sic", "thickness": "sithick"},
                 open_water_ok=("conc", "u", "v", "thickness"), ice_guard=("conc", "u", "v", 1.0, 0.15))


def test_a_speed_without_ice_is_kept(tmp_path):
    """The model leaves the last speed where the ice is gone; the mask of the module, not the
    reader, takes such nodes out."""
    speed = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    got = _ice(tmp_path, u=speed, v=-speed, conc=np.zeros(5))
    np.testing.assert_allclose(got["u"], speed, rtol=1e-6)
    np.testing.assert_allclose(got["v"], -speed, rtol=1e-6)


def test_missing_values_of_the_ice(tmp_path):
    """Published files leave open water out: no concentration is 0, no speed without ice is 0; the
    thickness stays missing."""
    gap = np.array([np.nan, 0.2, 0.3, 0.4, 0.5])
    got = _ice(tmp_path, u=gap, v=gap, conc=gap, hice=gap)
    assert got["conc"][0] == 0.0 and got["u"][0] == 0.0 and got["v"][0] == 0.0
    assert np.isnan(got["thickness"][0])


def test_other_roles_keep_their_missing_values(tmp_path):
    _file(tmp_path / "w.nc", {"uwind": (SEA, np.where(np.arange(5) == 3, np.nan, SURFACE))})
    ds, grid = _opened(tmp_path, tmp_path / "w.nc", {"u10": "uwind"})
    np.testing.assert_array_equal(np.isnan(_read(ds, grid, {"u10": "uwind"})["u10"]), np.arange(5) == 3)


def test_vectors_are_handed_over_to_the_east_and_north(tmp_path):
    """On a rotated mesh too: the engine turns the pairs of a record, once."""
    _file(tmp_path / "ice.nc", {"siu": (SEA, SURFACE), "siv": (SEA, 0 * SURFACE)})
    mesh = _hand_mesh(tmp_path, rotation=[50.0, 15.0, -90.0])
    ds, grid = _opened(tmp_path, tmp_path / "ice.nc", {"u": "siu", "v": "siv"}, mesh=mesh,
                       vector_roles=("u", "v"))
    rec = _read(ds, grid, {"u": "siu", "v": "siv"})
    np.testing.assert_array_equal(rec["u"], SURFACE[1])
    turned = rotate_record_vectors(rec, grid, [("u", "v")])
    c, s = mesh._vec_rot_factors["node"]
    np.testing.assert_allclose(turned["u"], c * SURFACE[1], rtol=1e-12)
    np.testing.assert_allclose(turned["v"], s * SURFACE[1], rtol=1e-12)
    assert np.abs(turned["v"]).max() > 0.1


# -- what is refused ----------------------------------------------------------------------------

def test_a_mesh_of_another_reader(tmp_path):
    _file(tmp_path / "sic.nc", {"sic": (SEA, SURFACE)})
    _refused(tmp_path, tmp_path / "sic.nc", {"conc": "sic"}, "mesh.type: fesom14",
             mesh=SimpleNamespace(name="fesom2", n_nodes=5, metadata={}))


def test_another_number_of_nodes(tmp_path):
    _file(tmp_path / "sic.nc", {"sic": (SEA, SURFACE[:, :4])})
    _refused(tmp_path, tmp_path / "sic.nc", {"conc": "sic"}, "'sic'", "4", "5 2-D nodes", "13")


def test_the_nodes_of_another_mesh(tmp_path):
    """As many nodes in another order: the coordinates of the file tell."""
    _file(tmp_path / "sic.nc", {"sic": (SEA, SURFACE)}, coords=(HAND_LON[::-1], HAND_LAT[::-1]))
    _refused(tmp_path, tmp_path / "sic.nc", {"conc": "sic"}, "node coordinates", "data.aux_streams.ice.path")


def test_other_levels(tmp_path):
    _file(tmp_path / "chl.nc", {"chl": (LEV, DEEP)}, levels=[0.0, 10.0, 30.0, 50.0])
    _refused(tmp_path, tmp_path / "chl.nc", {"chl": "chl"}, "at level 2", "30 m")


def test_a_restart_file(tmp_path):
    """Its vectors are in the rotated frame of the model."""
    _refused(tmp_path, _restart(tmp_path / "run.1948.oce.nc"), {"u": "u"}, "restart", "rotated")


def test_the_same_file_twice_in_time(tmp_path):
    for name in ("a.nc", "b.nc"):
        _file(tmp_path / "d" / name, {"sic": (SEA, SURFACE)})
    _refused(tmp_path, tmp_path / "d", {"conc": "sic"}, "overlap")


# -- variable_files -----------------------------------------------------------------------------

def _config(path, **mode):
    return SimpleNamespace(data=SimpleNamespace(ncinput=str(path), ncinput_v="", ncinput_w=""),
                           mode=ModeConfig(**mode))


def test_the_files_of_a_variable_in_the_order_of_their_times(tmp_path):
    """Not of their names; a file without a record is left out; the openers give the numbers of the
    file, whose records add up to those of the dataset."""
    _file(tmp_path / "a.nc", {"sic": (SEA, SURFACE)}, epoch="1949-01-01")
    _file(tmp_path / "b.nc", {"sic": (SEA, SURFACE[:2])}, days=(1.0, 2.0))
    _file(tmp_path / "c.nc", {"sithick": (SEA, SURFACE)})
    _file(tmp_path / "d.nc", {"sic": (SEA, SURFACE[:0])}, days=())
    found = Fesom14Reader.variable_files(_config(tmp_path), "sic")
    assert [p.rsplit("/", 1)[1] for p, _ in found] == ["b.nc", "a.nc"]
    sizes = []
    for _, opener in found:
        with opener() as ds:
            sizes.append(ds.sizes["time"])
            assert ds["time"].attrs["units"].startswith("seconds since") and "sic" in ds
    assert sizes == [2, 3]


def test_the_files_of_u(tmp_path):
    with contextlib.redirect_stdout(io.StringIO()):
        _raw_months(tmp_path, "uo")
        _raw_months(tmp_path, "vo")
    names = [p.rsplit("/", 1)[1] for p, _ in Fesom14Reader.variable_files(_config(tmp_path), "u")]
    assert names == ["uo_run_19480101.nc"]
    assert Fesom14Reader.variable_files(_config(tmp_path), "sic") == []
    assert len(Fesom14Reader.variable_files(_config(tmp_path, var_u="vo"), "u")) == 1


def test_the_concentration_of_a_run_in_segments(tmp_path):
    """The engine's use of ``variable_files``: one segment for each file, their records those of
    the run."""
    import xarray as xr
    from kelp.engine.primary_ice import conc_segments
    _file(tmp_path / "b.nc", {"sic": (SEA, SURFACE)}, epoch="1949-01-01")
    _file(tmp_path / "a.nc", {"sic": (SEA, SURFACE)})
    run = xr.Dataset({"sic": ("time", np.zeros(6))})
    got = conc_segments("fesom14", run, _config(tmp_path), "sic", np.arange(1, 6), 1)
    assert [s.label.rsplit("/", 1)[1] for s in got] == ["a.nc", "b.nc"]
    assert [s.merged.tolist() for s in got] == [[0, 1, 2], [3, 4, 5]]
    assert got[1].stamps[0].startswith("1949-01-02")
