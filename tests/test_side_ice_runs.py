"""``modules.sea_ice`` in runs with velocities on the cell sides: what is accepted, what is refused
and what ``kelp info`` says, on small boxes of the two C-grid readers.

The ocean is at rest and the ice goes east at 0.1 m/s, 360 m in a step of an hour.  A strip of the
box has no ice: its concentration is 0 and its sides without ice beside them have no speed at all,
as in files that hold a number only where there is ice.  Positions are in degrees; a cell is 0.1.
"""
import json
import shutil
from types import SimpleNamespace

import numba
import numpy as np
import pytest
import xarray as xr
import yaml

from kelp import tracking
from kelp.cli.main import main as kelp
from kelp.core.config import load_config, parse_aux_streams
from kelp.core.mesh import build_boundary_info
from kelp.core.particles import FailureReason, ParticleStatus
from kelp.engine.capabilities import RunFacts, verdict
from kelp.readers import get_reader
from kelp.statistics import open_statistics
from kelp.writers import load_trajectories
from tests import _side_reader, _surface_drift_synth as sd
from tests import _mitgcm_files as mit
from tests._nemo_cgrid_orca import strip
from tests.test_nemo_cgrid import _orca_case, _orca_fields
from tests.test_nemo_cgrid3d import DZ, K, NX, NY, _write_case
from tests.test_side_reader_contract import H, Flow, _write

ALIVE, SURFACED, BEACHED, OUTSIDE, RETIRED = (int(ParticleStatus[n]) for n in (
    "ALIVE", "SURFACED", "BEACHED", "OUTSIDE", "RETIRED"))
FROZEN_IN, ICE_ABSENT = int(FailureReason.FROZEN_IN), int(FailureReason.ICE_ABSENT)
DT, DAY = 3600.0, 86400
SPEED, M = 0.1, 111120.0
#: s of 2020-01-01 on the clock of the wind files
T0 = float((np.datetime64("2020-01-01") - np.datetime64("2005-01-01")) / np.timedelta64(1, "s"))
MODELS = ("nemo", "mitgcm")
NAMES = {"nemo": ("siu", "siv", "siconc", "sithic"),
         "mitgcm": ("SIuice", "SIvice", "SIarea", "SIheff")}
#: the columns without ice, and one shallow cell (row, column) of 3-D boxes
OPEN_WATER, SHALLOW = slice(5, 7), (4, 2)


def _ice(shape, levels, *, first, speed, thin=0.0):
    """Speeds at the U and V points, concentration (%) and thickness (m).  ``first``: the U point
    of a cell is its west side (else the east one); ``thin``: the concentration of the strip
    without ice."""
    wet = levels > 0
    a = np.where(wet, 90.0, 0.0)
    a[:, OPEN_WATER] = thin
    u, v = np.full(shape, speed), np.zeros(shape)
    west, east = (np.roll(wet, 1, 1), wet) if first else (wet, np.roll(wet, -1, 1))
    south, north = (np.roll(wet, 1, 0), wet) if first else (wet, np.roll(wet, -1, 0))
    u[~(west & east)] = 0.0
    v[~(south & north)] = 0.0
    there, back = a > 0, 1 if first else -1     # no number where neither cell of a side has ice
    u[~(there | np.roll(there, back, 1))] = np.nan
    v[~(there | np.roll(there, back, 0))] = np.nan
    return u, v, a, np.where(a > 0, 2.0, 0.0)


def _files(folder, model, *, levels=None, every=DAY, speed=SPEED, thin=0.0, ocean=0.0,
           bottom=None):
    """An ocean that goes north at ``ocean`` m/s (at rest by default) and three records of ice in
    ``ice.nc``, ``every`` seconds apart; gives the mesh section and the ocean file.  ``bottom``: of
    the lowest wet level of each column, its thickness (m, NEMO) or open share (MITgcm)."""
    folder.mkdir(parents=True, exist_ok=True)
    if model == "nemo":
        shape = (NY, NX)
        levels = np.full(shape, K) if levels is None else levels
        zero = np.zeros((K, *shape))
        wet = np.arange(K)[:, None, None] < levels
        north = ocean * (wet & np.roll(wet, -1, 1))
        _write_case(folder, levels, np.full(shape, DZ) if bottom is None else bottom, zero, north,
                    n_time=3)
        for g in "TUV":                                             # every eight hours, not one
            ds = xr.load_dataset(folder / f"E_grid_{g}.nc")
            ds = ds.assign_coords(time_counter=ds.time_counter.values[0]
                                  + np.arange(3) * np.timedelta64(8, "h"))
            (folder / f"E_grid_{g}.nc").unlink()
            ds.to_netcdf(folder / f"E_grid_{g}.nc")
        mesh, water = {"meshpath": "mesh_mask.nc", "nemo_grid": "cgrid"}, "E_grid_T.nc"
        dims, coords = {n: ("time_counter", "y", "x") for n in NAMES[model]}, {}
    else:
        shape = (10, 12)
        grid = mit.box(0.0, 0.1, 12, 0.0, 1.0, 10)
        grid.levels[:] = 4 if levels is None else levels
        grid.share[:] = 1.0 if bottom is None else bottom
        levels = grid.levels
        g, _ = mit.write(folder, "xmitgcm", mit.uniform(0.0, ocean), grid)
        mesh, water = {"meshpath": "grid.nc"}, "data.nc"
        t, _, _, _, y, yg, x, xg = mit.DIMS["xmitgcm"]
        dims = dict(zip(NAMES[model], ((t, y, xg), (t, yg, x), (t, y, x), (t, y, x))))
        coords = {d: g[d] for d in (y, yg, x, xg)}
    fields = _ice(shape, levels, first=model == "mitgcm", speed=speed, thin=thin)
    time = dims[NAMES[model][0]][0]
    ds = xr.Dataset({n: (dims[n], np.repeat(a[None], 3, 0), {"units": unit})
                     for n, a, unit in zip(NAMES[model], fields, ("m s-1", "m s-1", "%", "m"))},
                    coords={**coords, time: (time, every * np.arange(3.0), {
                        "units": "seconds since 2020-01-01", "calendar": "standard"})})
    ds.to_netcdf(folder / "ice.nc")
    return {"type": model, **mesh}, water


def _config(folder, model, files, seeds, *, three_d=False, pure=None, module=None, n=4, dt=DT,
            stream=None, **sections):
    """``pure``: the settings of pure-ice mode (the ice file is the run's own velocity), else the
    two-state run with the settings ``module``."""
    mesh, ocean = files
    u, v, conc, thick = NAMES[model]
    np.savetxt(folder / "s.dat", seeds, fmt="%.17g")
    raw = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d, "track_failure_reason": True},
           "numerics": {"dt": dt, "integrator": "rk4", "temporal_interp": True}, "mesh": mesh,
           "data": {"ncinput": ocean, "inicloud": "s.dat", "output_path": "out.zarr",
                    "time_averaging": "instant"},
           "time": {"start_time_idx": 0, "n_steps": n}}
    if pure is not None:
        raw["mode"].update(var_u=u, var_v=v)
        raw["data"]["ncinput"] = "ice.nc"
        if model == "nemo":
            raw["data"].update(ncinput_u="ice.nc", ncinput_v="ice.nc")
        raw["modules"] = {"sea_ice": {"conc_var": conc, **pure}}
    else:
        raw["data"]["aux_streams"] = {"ice": {
            "reader": model, "path": "ice.nc", "time_averaging": "instant",
            "variables": {"u": u, "v": v, "conc": conc, "thickness": thick}, **(stream or {})}}
        raw["modules"] = {"sea_ice": {"mode": "two_state", "stream": "ice", **(module or {})}}
    for key, value in sections.items():
        raw[key] = {**raw.get(key, {}), **value}
    (folder / "run.yaml").write_text(yaml.safe_dump(raw))
    return folder / "run.yaml"


def _run(path, capsys):
    """The words of ``kelp info``, the output, its attributes and the way (m) of every step."""
    capsys.readouterr()
    code = kelp(["info", str(path)])
    said = capsys.readouterr()
    assert code == 0, said.err
    assert kelp(["run", str(path)]) == 0
    out = load_trajectories(str(path.parent / "out.zarr"))
    way = np.diff(np.column_stack([out["release_lon"], out["lon"]]), axis=1) * M
    way *= np.cos(np.deg2rad(out["lat"]))
    with xr.open_zarr(path.parent / "out.zarr", consolidated=False) as ds:
        out.update({n: a.values for n, a in ds.items() if a.dims == ("trajectory",)})
        return said.out, out, dict(ds.attrs), way


def _refused(path, capsys, *words):
    """``kelp info`` and the run refuse with the same words; the folder stays as it was."""
    before = sorted(p.name for p in path.parent.iterdir())
    capsys.readouterr()
    assert kelp(["info", str(path)]) == 1
    said = capsys.readouterr()
    with pytest.raises((ValueError, NotImplementedError)) as why:
        tracking.run_tracking(load_config(str(path)))
    for text in (said.out + said.err, str(why.value)):
        assert all(w in text for w in words), text
    assert sorted(p.name for p in path.parent.iterdir()) == before


# ---------------------------------------------------------------------------
# one short run for each of the three
# ---------------------------------------------------------------------------

def _seeds(model, three_d=False):
    """In the ice, in the shallow cell and in the open water, in 3-D at the surface.  Column ``i``
    of the first raster is ``[i - 1, i]`` and of the second ``[i, i + 1]`` tenths of a degree."""
    y = 0.42 if model == "mitgcm" else 0.35
    first = 0.0 if model == "mitgcm" else -0.1
    xy = np.array([[0.32, y], [0.23, y], [0.62, y]]) + [first, 0.0]
    return np.column_stack([xy, np.zeros(3)]) if three_d else xy


@pytest.mark.parametrize("model", MODELS)
def test_pure_ice(tmp_path, capsys, model):
    """In the ice 360 m a step; in open water the drift ends where it began, for want of an ice
    velocity.  Mutants: the first record read without its gaps -> refused; the concentration not
    opened with the file -> refused."""
    path = _config(tmp_path, model, _files(tmp_path, model), _seeds(model), pure={
        "diagnostics": True, "thickness_var": NAMES[model][3], "landfast": True})
    info, out, attrs, way = _run(path, capsys)
    np.testing.assert_allclose(way[:2], SPEED * DT, rtol=2e-3)
    assert (out["status"][:2] == ALIVE).all() and (out["status"][2] == RETIRED).all()
    assert (out["failure_reason"][2] == ICE_ABSENT).all() and (abs(way[2]) < 1e-6).all()
    assert out["ice_end_kind"].tolist() == [0, 0, 2]
    assert out["ice_thick_max"][:2].tolist() == [2.0, 2.0]
    block = info[info.index("pure-ice mode"):]
    assert "taken as normal speeds at the U and V points" in block
    assert "vector frame:  none: speeds through the cell sides" in block
    assert "node" not in block and "stencil" not in block
    assert attrs["ice_conc_interp"] == "cell value"
    assert attrs["ice_vector_frame"] == "none: speeds through the cell sides"
    assert "no ice velocity in the cell" in attrs["ice_end_meaning"]


@pytest.mark.parametrize("model", MODELS)
def test_the_bed_of_landfast_ice(tmp_path, capsys, model):
    """The gate ``depth`` of landfast ice in 2-D reads the floor of the cell: slow ice over the
    shallow cell (10 m, among cells of 50 m) is held, over the others it goes on.  Mutant: the
    depth at the nearest node, which is that of the deepest cell beside it -> nothing is held."""
    levels = np.full((NY, NX) if model == "nemo" else (10, 12), 4)
    levels[SHALLOW] = 1
    path = _config(tmp_path, model, _files(tmp_path, model, levels=levels), _seeds(model), pure={
        "landfast": True, "landfast_gate": "depth", "depth_max": 12.0, "u_fast": 0.5, "n_fast": 1})
    _, out, _, way = _run(path, capsys)
    assert out["status"][:2, -1].tolist() == [ALIVE, BEACHED]
    assert out["landfast_entries"].tolist() == [0, 1, 0]
    np.testing.assert_allclose(way[0], SPEED * DT, rtol=2e-3)


@pytest.mark.parametrize("three_d", [False, True], ids=["2d", "3d"])
@pytest.mark.parametrize("model", MODELS)
def test_two_state(tmp_path, capsys, model, three_d):
    """At rest in the water in the first step, then frozen in and 360 m a step; in open water at
    rest.  In 3-D ``H_entrain`` lets in the particle over the shallow cell alone: the bed is the
    floor of its cell.  Mutant: the depth at the nearest node -> it stays in the water."""
    shape = (NY, NX) if model == "nemo" else (10, 12)
    levels = np.full(shape, 4)
    if three_d:
        levels[SHALLOW] = 1
    module = {"diagnostics": True, "thickness_source": "thickness", "counts": True}
    if three_d:
        module["H_entrain"] = 12.0
    files = _files(tmp_path, model, levels=levels)
    path = _config(tmp_path, model, files, _seeds(model, three_d), three_d=three_d, module=module)
    info, out, _, way = _run(path, capsys)
    frozen = [1] if three_d else [0, 1]
    free = [p for p in range(3) if p not in frozen]
    np.testing.assert_allclose(way[frozen, 1:], SPEED * DT, rtol=2e-3)
    assert (abs(way[:, 0]) < 1e-6).all() and (abs(way[free]) < 1e-6).all()
    assert (out["status"][frozen] == SURFACED).all() and (out["status"][free] == ALIVE).all()
    assert (out["failure_reason"][frozen] == FROZEN_IN).all()
    assert (out["ice_thick_max"][frozen] == 2.0).all()
    assert "ice.nc (1 file)" in info and "covered" in info
    assert "2020-01-01T00:00" in info and "2020-01-03T00:00" in info
    assert "ice velocity: taken as normal speeds at the U and V points" in info


def _beside_land(tmp_path, model, mode, *, three_d=False, speed, dt, **numerics):
    """One step from the last wet cell before a coast, 0.8 cells from the land; the particle is
    in the ice from the start."""
    levels = np.full((NY, NX) if model == "nemo" else (10, 12), 4)
    levels[:, 4:] = 0
    files = _files(tmp_path, model, levels=levels, speed=speed)
    more = {"pure": {"diagnostics": True}} if mode == "pure" else {"module": {
        "diagnostics": True, "counts": True, "initial_state": "ice"}}
    return _config(tmp_path, model, files, _seeds(model, three_d)[:1], three_d=three_d, n=1, dt=dt,
                   numerics=numerics, **more)


@pytest.mark.parametrize("resuspension", [None, "never", "auto"])
@pytest.mark.parametrize("mode", ["pure", "two_state"])
@pytest.mark.parametrize("model", MODELS)
def test_a_step_onto_land_is_no_time_in_ice(tmp_path, capsys, model, mode, resuspension):
    """An Euler step of 11.5 km ends in a land cell at the shore: the particle ends as outside, or
    with beaching on strands, at its last position.  That is no ice end, no release and no time in
    the ice.  Mutant: the step not marked as one that ended outside -> 28800 s in the ice of the
    pure mode.  (Two-state ice that strands and floats again within the step counts the step: its
    kernel knows a stranded step by the status alone, on every mesh.)"""
    beaching = {} if resuspension is None else {"beaching": {
        "enabled": True, "criteria": ["on_failure"], "resuspension": resuspension}}
    path = _beside_land(tmp_path, model, mode, speed=0.5, dt=8 * DT, integrator="euler", **beaching)
    _, out, _, way = _run(path, capsys)
    status, reason = int(out["status"][0, -1]), int(out["failure_reason"][0, -1])
    assert (status, reason) == {None: (OUTSIDE, int(FailureReason.OUT_OF_BOUNDS)),
                                "never": (BEACHED, 0), "auto": (ALIVE, 0)}[resuspension]
    assert abs(way[0, 0]) < 1e-6
    if (mode, resuspension) != ("two_state", "auto"):
        assert out["ice_time_in"].tolist() == [0.0]
    if mode == "pure":
        assert out["ice_end_kind"].tolist() == [0]
    else:
        assert out["ice_forced_releases"].tolist() == [0]


@pytest.mark.parametrize("mode, three_d", [("pure", False), ("two_state", False),
                                           ("two_state", True)])
@pytest.mark.parametrize("model", MODELS)
def test_a_stage_on_land_has_no_speed(tmp_path, capsys, model, mode, three_d):
    """The midpoint of an RK2 step lies in a land cell, where the ice is at rest as the water is:
    the particle stays where it is and in the ice.  Red with a land cell taken as a cell without
    ice: ICE_ABSENT, or released."""
    path = _beside_land(tmp_path, model, mode, three_d=three_d, speed=1.0, dt=8 * DT,
                        integrator="rk2")
    _, out, _, way = _run(path, capsys)
    state = (int(out["status"][0, -1]), int(out["failure_reason"][0, -1]))
    assert state == ((ALIVE, 0) if mode == "pure" else (SURFACED, FROZEN_IN))
    assert abs(way[0, 0]) < 1e-6 and out["ice_time_in"].tolist() == [8 * DT]


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------

UNIFORM = {"diffusion": {"enabled": True, "scheme": "uniform", "kh_zonal": 1.0,
                         "kh_meridional": 1.0}}
ON_SIDES = "meshes with velocities on the cell sides"


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("more, words", [
    (dict(three_d=True), ["sea_ice", "a 3-D run takes", "sea_ice with mode: two_state"]),
    (dict(numerics=UNIFORM), ["pure-ice mode", ON_SIDES, "horizontal diffusion off"]),
    (dict(numerics={"elem_search": "walk"}), ["elem_search"]),
    (dict(numerics={"temporal_reconstruction": "pchip"}), ["pchip"]),
    (dict(numerics={"integrator": "rk45"}), ["rk45"]),
], ids=["3d", "diffusion", "walk", "pchip", "rk45"])
def test_pure_ice_refuses(tmp_path, capsys, model, more, words):
    three_d = more.get("three_d", False)
    path = _config(tmp_path, model, _files(tmp_path, model), _seeds(model, three_d), pure={}, **more)
    _refused(path, capsys, *words)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("pure", [None, {}], ids=["two_state", "pure"])
def test_records_more_than_a_day_apart(tmp_path, capsys, model, pure):
    """Steps are planned over the first two records, two days apart."""
    path = _config(tmp_path, model, _files(tmp_path, model, every=2 * DAY), _seeds(model), pure=pure)
    _refused(path, capsys, "172800")


def test_ice_on_latitudes_and_longitudes(tmp_path, capsys):
    grid = {c: np.linspace(-1.0, 2.0, 7) for c in ("lon", "lat")}
    files = _files(tmp_path, "nemo")
    sd.wind_file(tmp_path / "wind.nc", np.arange(3) * 86400.0, 0.1, 0.0, **grid)
    path = _config(tmp_path, "nemo", files, _seeds("nemo"), stream={
        "reader": "cf_latlon", "path": "wind.nc",
        "variables": {"u": "u10", "v": "v10", "conc": "u10"}})
    _refused(path, capsys, "must be on the run's own mesh", ON_SIDES[7:], "reader cf_latlon")


def test_statistics_of_the_velocity_with_a_lock(tmp_path, capsys):
    """The velocity of a frozen-in particle is not the ocean's."""
    path = _config(tmp_path, "nemo", _files(tmp_path, "nemo"), _seeds("nemo"), statistics={
        "grids": {"g": {"lonlat": {"lon": [-1, 2, 0.5], "lat": [-1, 2, 0.5]}}},
        "items": [{"name": "m", "type": "sums", "grid": "g", "by": ["cell"],
                   "quantities": ["u", "v"]}]})
    _refused(path, capsys, "statistics", "the run locks particles to the ice velocity")


def _facts(**more):
    return RunFacts(**{**dict(backend="numba", mesh="side", vertical="2d", integrator="rk4",
                              diffusion="off", composition=None, time_dir=1.0,
                              uv_interp="side"), **more})


def test_the_rows():
    """Both modes in 2-D, two-state ice alone in 3-D, oil in both; icebergs are refused, and the
    text names no module that it refuses."""
    for vertical in ("2d", "z_level"):
        facts = _facts(vertical=vertical)
        assert verdict(facts, "sea_ice/two_state").allowed
        assert verdict(facts, "sea_ice/pure").allowed == (vertical == "2d")
        assert verdict(facts, "oil").allowed
        row = verdict(facts, "iceberg")
        assert not row.allowed and "side" not in row.reason.replace("cell sides", "")
        assert vertical == "2d" or "iceberg" not in row.reason
    assert not verdict(_facts(diffusion="uniform"), "sea_ice/pure").allowed
    for mode in ("pure", "two_state"):
        row = verdict(_facts(mesh="nemo", uv_interp="barycentric"), f"sea_ice/{mode}")
        assert not row.allowed and ON_SIDES in row.reason


# ---------------------------------------------------------------------------
# the configuration, and the cells beside land
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw", [{}, {"reader": 3}], ids=["none", "a number"])
def test_a_stream_without_a_reader(raw):
    """The refusal lists the readers of C-grid models too.  Red on a fixed list of three."""
    with pytest.raises(ValueError, match="valid: cf_latlon, fesom2, healpix, mitgcm, nemo"):
        parse_aux_streams({"ice": {"path": "a.nc", "variables": {"u": "u"}, **raw}}, None)


def test_coastal_cells(tmp_path):
    """The wet cells beside land and no other: not those at an open edge, not those along a joint of
    two tiles.  Mutant: a side that belongs to one cell counts as the coast -> the edges, red."""
    _write(tmp_path, Flow.uniform(0.0, 0.0))        # land: the column x = -24 and four islands
    cls = _side_reader.SideReader
    mesh = cls.load_mesh(SimpleNamespace(meshpath=str(tmp_path / "grid.nc"), rotation=None,
                                         crop_bbox=None))
    build_boundary_info(mesh)
    n = mesh.sides.n_wet
    x = np.floor(mesh.elem_center_lon / H).astype(int) + 25
    y = np.floor(mesh.elem_center_lat / H).astype(int) + 25
    land = np.zeros((50, 50), bool)
    land[x[n:], y[n:]] = True
    beside = np.zeros_like(land)
    beside[1:-1, 1:-1] = land[:-2, 1:-1] | land[2:, 1:-1] | land[1:-1, :-2] | land[1:-1, 2:]
    got = np.asarray(mesh._elem_is_coastal, bool)
    np.testing.assert_array_equal(got[:n], beside[x[:n], y[:n]])
    assert 50 < got[:n].sum() < 80


def test_the_sources_of_the_time_axis(tmp_path):
    """The records of a speed that has a file of its own come from that file."""
    from kelp.engine.primary_ice import _conc_sources
    files = _files(tmp_path, "nemo")
    cfg = load_config(str(_config(tmp_path, "nemo", files, _seeds("nemo"), pure={})))
    with get_reader("nemo").open_dataset(cfg.data.ncinput, u_path=cfg.data.ncinput_u,
                                         v_path=cfg.data.ncinput_v, mode_cfg=cfg.mode) as ds:
        for var in NAMES["nemo"][:3]:
            ((path, opener),) = _conc_sources("nemo", ds, cfg, var)
            assert "ice.nc" in path
            with opener() as raw:
                assert var in raw and "time" in raw.dims


def test_the_shared_cache_knows_the_gaps(tmp_path, monkeypatch):
    """The snapshots of a pure-ice run keep the sides without a number, and the tag of the shared
    cache says so.  Mutant: the mark on HEALPix alone -> red."""
    cfg = load_config(str(_config(tmp_path, "nemo", _files(tmp_path, "nemo"), _seeds("nemo"), pure={})))
    cfg.numerics.shared_fields_generation = "a"
    seen, dumps = [], json.dumps
    monkeypatch.setattr(json, "dumps", lambda o, *a, **kw: seen.append(o) or dumps(o, *a, **kw))
    tracking._shared_fields_tag(cfg)
    tracking._shared_fields_tag(cfg, primary_mask=("sea_ice", "siconc", 0.01))
    assert ["ice_no_zero" in o for o in seen if "generation" in o] == [False, True]


# ---------------------------------------------------------------------------
# whole runs: the way of every step, by hand
# ---------------------------------------------------------------------------

#: m a step of an hour: with the ice to the east, with the water to the north
ICE_WAY, WATER_WAY = SPEED * DT, 0.05 * DT


def _lat(model):
    """A latitude in the middle of row 4 of the box."""
    return 0.42 if model == "mitgcm" else 0.35


def _edge(model):
    """The longitude where the strip without ice begins."""
    return 0.5 if model == "mitgcm" else 0.4


def _west_of(lon, lat, metres):
    """The longitude ``metres`` west of ``lon``."""
    return lon - metres / (M * np.cos(np.deg2rad(lat)))


def _ways(out):
    """``(east, north)``: the way (m) of every particle in every step."""
    lon = np.column_stack([out["release_lon"], out["lon"]])
    lat = np.column_stack([out["release_lat"], out["lat"]])
    return np.diff(lon) * M * np.cos(np.deg2rad(out["lat"])), np.diff(lat) * M


@pytest.mark.parametrize("integrator", ["euler", "rk4"])
@pytest.mark.parametrize("model", MODELS)
def test_pure_run(tmp_path, capsys, model, integrator):
    """Ice west of an edge, open water east of it.  A particle that starts 500 m west of the edge
    goes 360 m.  In the second step Euler, whose one stage is in the ice, ends 220 m past the edge
    and the drift ends there for the concentration; a later stage of RK4 finds no ice, so the drift
    ends where the step began.  ``siconc`` of a record is that of the cell the particle is in, 70 %
    in the cell of particle 0 and 90 % in that of particle 1; NaN once the drift has ended.
    Mutant: the concentration after the step read at the step start -> Euler goes a step further."""
    y, edge = _lat(model), _edge(model)
    conc = NAMES[model][2]
    seeds = [[_west_of(edge, y, 15000.0), y], [_west_of(edge, y, 500.0), y],
             [_west_of(edge, y, -1200.0), y]]
    files = _files(tmp_path, model)
    with xr.open_dataset(tmp_path / "ice.nc", decode_times=False) as ds:
        ds = ds.load()
    ds[conc][:, 4, 3] = 70.0
    (tmp_path / "ice.nc").unlink()
    ds.to_netcdf(tmp_path / "ice.nc")
    path = _config(tmp_path, model, files, seeds, pure={"diagnostics": True},
                   mode={"sample_vars": [conc]}, numerics={"integrator": integrator})
    _, out, _, _ = _run(path, capsys)
    east, north = _ways(out)
    np.testing.assert_allclose(east[0], ICE_WAY, atol=1.0)
    np.testing.assert_allclose(north[0], 0.0, atol=1e-3)
    euler = integrator == "euler"
    np.testing.assert_allclose(east[1, :2], [ICE_WAY, ICE_WAY if euler else 0.0], atol=1.0)
    assert out["status"][1].tolist() == [ALIVE] + [RETIRED] * 3
    assert out["status"][2].tolist() == [RETIRED] * 4 and abs(east[2, 0]) < 1e-6
    assert out["ice_end_kind"].tolist() == [0, 1 if euler else 2, 2]
    assert out["ice_end_n"][1:].tolist() == [2 if euler else 1, 0]
    np.testing.assert_allclose(out["ice_end_conc"][1:], [0.0 if euler else 0.9, 0.0])
    np.testing.assert_allclose(out[conc][0], 70.0)
    np.testing.assert_allclose(out[conc][1], [90.0, np.nan, np.nan, np.nan])
    assert np.isnan(out[conc][2]).all()


@pytest.mark.parametrize("model", MODELS)
def test_pure_run_back(tmp_path, capsys, model):
    """Four steps forward and four back from where they ended: the release to 1e-3 m.  Mutant: the
    ice speed not turned round with the time -> twice the way."""
    seeds = [[_west_of(_edge(model), _lat(model), 5000.0), _lat(model)]]
    files = _files(tmp_path, model)
    _, out, _, _ = _run(_config(tmp_path, model, files, seeds, pure={}), capsys)
    end = [[out["lon"][0, -1], out["lat"][0, -1]]]
    np.testing.assert_allclose(_ways(out)[0], ICE_WAY, atol=1.0)
    back = _config(tmp_path, model, files, end, pure={}, mode={"time_dir": -1},
                   time={"start_time_idx": 1})
    shutil.rmtree(tmp_path / "out.zarr")
    _, out, _, _ = _run(back, capsys)
    np.testing.assert_allclose(_ways(out)[0], -ICE_WAY, atol=1.0)
    assert abs(out["lon"][0, -1] - seeds[0][0]) * M < 1e-3
    assert abs(out["lat"][0, -1] - seeds[0][1]) * M < 1e-3


def _state(out, p):
    return [(int(s), int(r)) for s, r in zip(out["status"][p], out["failure_reason"][p])]


WATER, ICE = (ALIVE, 0), (SURFACED, FROZEN_IN)


def _two_state_case(folder, model, three_d, *, z_release, flat=False):
    """An ocean to the north, ice to the east, a strip with 10 % ice (under ``A_out``) and, in 3-D
    unless ``flat``, a cell of 10 m where particle 0 leaves the ice.  Particles 0 and 1 start 500 m
    west of the strip (rows 4 and 2), 2 starts 5 km west of it, 3 in it."""
    levels = np.full((NY, NX) if model == "nemo" else (10, 12), 4)
    if three_d and not flat:
        levels[4, OPEN_WATER.start] = 1
    files = _files(folder, model, levels=levels, thin=10.0, ocean=0.05)
    y, edge = _lat(model), _edge(model)
    low = 0.2 if model == "mitgcm" else 0.15
    xy = [[_west_of(edge, y, 500.0), y], [_west_of(edge, low, 500.0), low],
          [_west_of(edge, y, 5000.0), y], [_west_of(edge, y, -500.0), y]]
    seeds = [[*p, 0.0] for p in xy] if three_d else xy
    module = {"diagnostics": True, "counts": True}
    if three_d:
        module.update(z_release=z_release, z_entrain=40.0)
    return files, seeds, module


@pytest.mark.parametrize("three_d", [False, True], ids=["2d", "3d"])
@pytest.mark.parametrize("model", MODELS)
def test_two_state_run(tmp_path, capsys, model, three_d):
    """Six steps.  Water in the first (180 m north), frozen in at its end, then 360 m east; past
    the edge in the third, released at its end into 10 % ice, then the ocean again.  The release is
    at ``z_release`` = 30 m, over the cell of 10 m at its bed.  Mutant: the bed at the nearest node
    -> released at 30 m below that bed."""
    files, seeds, module = _two_state_case(tmp_path, model, three_d, z_release=30.0)
    path = _config(tmp_path, model, files, seeds, three_d=three_d, module=module, n=6)
    _, out, _, _ = _run(path, capsys)
    east, north = _ways(out)
    for p in (0, 1):
        np.testing.assert_allclose(east[p], [0, ICE_WAY, ICE_WAY, 0, 0, 0], atol=1.0)
        np.testing.assert_allclose(north[p], [WATER_WAY, 0, 0] + [WATER_WAY] * 3, atol=1.0)
        assert _state(out, p) == [ICE, ICE] + [WATER] * 4
    np.testing.assert_allclose(east[2], [0] + [ICE_WAY] * 5, atol=1.0)
    assert _state(out, 2) == [ICE] * 6
    np.testing.assert_allclose(north[3], WATER_WAY, atol=1.0)
    np.testing.assert_allclose(east[3], 0.0, atol=1e-3)
    assert _state(out, 3) == [WATER] * 6
    assert out["ice_entry_n"].tolist() == [1, 1, 1, -1]          # -1: never
    assert out["ice_exit_n"].tolist() == [3, 3, -1, -1]
    assert out["ice_forced_releases"].tolist() == [0, 0, 0, 0]
    if three_d:
        for p, depth in ((0, 10.0 - 1e-3), (1, 30.0)):
            np.testing.assert_allclose(out["z"][p], [0, 0] + [depth] * 4, atol=1e-9)


@pytest.mark.parametrize("model", MODELS)
def test_two_state_at_the_surface_3d_is_2d(tmp_path, capsys, model):
    """A flat floor, released at the surface: the same positions to 1e-9 m.  Mutant: the ocean
    speed of the layered step halved -> the water part of the way."""
    ways = []
    for three_d in (False, True):
        folder = tmp_path / str(three_d)
        files, seeds, module = _two_state_case(folder, model, three_d, z_release=0.0, flat=True)
        _, out, _, _ = _run(_config(folder, model, files, seeds, three_d=three_d, module=module,
                                    n=6), capsys)
        ways.append(out)
    for name in ("lon", "lat"):
        assert np.abs(ways[0][name] - ways[1][name]).max() * M < 1e-9
    assert (ways[0]["status"] == ways[1]["status"]).all()


@pytest.mark.parametrize("three_d", [False, True], ids=["2d", "3d"])
@pytest.mark.parametrize("model", MODELS)
def test_kh_moves_only_the_water_half(tmp_path, capsys, model, three_d):
    """With ``Kh`` the steps in the ice are still 360 m east and nothing north; the steps in the
    water are not the ocean's alone.  Mutant: the kick not undone for locked particles."""
    files, seeds, module = _two_state_case(tmp_path, model, three_d, z_release=0.0, flat=True)
    kh = {"diffusion": {"enabled": True, "scheme": "uniform", "kh_zonal": 5.0,
                        "kh_meridional": 5.0, "seed": 3}}
    path = _config(tmp_path, model, files, seeds[2:], three_d=three_d, module=module, n=6,
                   numerics=kh)
    _, out, _, _ = _run(path, capsys)
    east, north = _ways(out)
    assert _state(out, 0) == [ICE] * 6 and _state(out, 1) == [WATER] * 6
    np.testing.assert_allclose(east[0, 1:], ICE_WAY, atol=1.0)
    np.testing.assert_allclose(north[0, 1:], 0.0, atol=1e-3)
    assert (np.hypot(east[1], north[1] - WATER_WAY) > 1.0).all()


# ---------------------------------------------------------------------------
# landfast ice, wind, land
# ---------------------------------------------------------------------------

def _shore_box(model, rows=4):
    """Levels with land east of the last wet column, and the longitude of that shore."""
    levels = np.full((NY, NX) if model == "nemo" else (10, 12), rows)
    levels[:, 4:] = 0
    return levels, 0.4 if model == "mitgcm" else 0.3


@pytest.mark.parametrize("mode", ["pure", "two_state"])
@pytest.mark.parametrize("model", MODELS)
def test_landfast(tmp_path, capsys, model, mode):
    """Slow packed ice: after three steps the particle in the cell beside land is held where it
    is, the one in the next cell goes on.  Mutant: the coastal flag of the mesh border -> nothing
    is held."""
    levels, shore = _shore_box(model)
    files = _files(tmp_path, model, levels=levels, speed=0.005)
    y = _lat(model)
    more = {"pure": {"landfast": True, "n_fast": 3, "diagnostics": True}} if mode == "pure" else {
        "module": {"landfast": True, "n_fast": 3, "diagnostics": True, "initial_state": "ice"}}
    path = _config(tmp_path, model, files, [[shore - 0.05, y], [shore - 0.15, y]], n=5, **more)
    _, out, _, _ = _run(path, capsys)
    moving = (ALIVE, 0) if mode == "pure" else ICE
    held = (BEACHED, int(FailureReason.LANDFAST))
    assert _state(out, 0) == [moving] * 2 + [held] * 3
    assert _state(out, 1) == [moving] * 5
    assert out["landfast_entries"].tolist() == [1, 0]
    assert out["landfast_first_n"][0] == 3
    east = _ways(out)[0]
    assert (east[0, :3] > 1.0).all() and (np.abs(east[0, 3:]) < 1e-6).all()
    assert (east[1] > 1.0).all()


@pytest.mark.parametrize("model", MODELS)
def test_landfast_by_depth_in_3d(tmp_path, capsys, model):
    """``depth_max`` 20 m: the floor of 14 m (a partial cell) is held after one step, the floor of
    50 m is not, though both have deeper cells around.  Mutant: the depth at the nearest node."""
    shape = (NY, NX) if model == "nemo" else (10, 12)
    shallow, deep = (4, 2), (2, 2)
    if model == "nemo":                             # levels of 10 m; the lowest wet one (m)
        levels, bottom = np.full(shape, K), np.full(shape, DZ)
        levels[shallow], bottom[shallow] = 2, 4.0
    else:                                           # levels of 10, 20, 30 m; its open share
        levels, bottom = np.full(shape, 4), np.ones(shape)
        levels[shallow], bottom[shallow] = 2, 0.2
        levels[deep], bottom[deep] = 3, 2.0 / 3.0
    files = _files(tmp_path, model, levels=levels, bottom=bottom)
    low = 0.2 if model == "mitgcm" else 0.15
    x = 0.25 if model == "mitgcm" else 0.15
    seeds = [[x, _lat(model), 0.0], [x, low, 0.0]]
    path = _config(tmp_path, model, files, seeds, three_d=True, module={
        "landfast": True, "landfast_gate": "depth", "depth_max": 20.0, "u_fast": 0.5, "n_fast": 1,
        "diagnostics": True, "initial_state": "ice"})
    _, out, _, _ = _run(path, capsys)
    assert _state(out, 0) == [(BEACHED, int(FailureReason.LANDFAST))] * 4
    assert _state(out, 1) == [ICE] * 4
    assert out["landfast_entries"].tolist() == [1, 0]


def _with_wind(path, folder, east, north):
    """``windage`` (3 % of a 10-m wind that is the same everywhere) added to a configuration."""
    grid = {c: np.linspace(-1.0, 2.0, 7) for c in ("lon", "lat")}
    sd.wind_file(folder / "wind.nc", T0 + 3600.0 * np.arange(8), east, north, **grid)
    raw = yaml.safe_load(path.read_text())
    raw["data"]["aux_streams"]["atmos"] = sd.stream("wind.nc", sd.WIND_ROLES)
    raw["modules"]["windage"] = {"stream": "atmos", "wind_factor": 0.03}
    if raw["mode"]["Fdrift3D"]:
        raw["modules"]["windage"]["depth"] = 10.0
    path.write_text(yaml.safe_dump(raw))
    return path


@pytest.mark.parametrize("three_d", [False, True], ids=["2d", "3d"])
@pytest.mark.parametrize("model", MODELS)
def test_with_wind(tmp_path, capsys, model, three_d):
    """A wind of 10 m/s to the north, 1080 m a step.  The particle in the ice has it in the step
    before it freezes in and never after; the one in 10 % ice has it in every step.  Mutant: the
    wind added after the lock -> the frozen-in particle goes north."""
    files = _files(tmp_path, model, thin=10.0)
    y, edge = _lat(model), _edge(model)
    xy = [[_west_of(edge, y, 5000.0), y], [_west_of(edge, y, -1200.0), y]]
    seeds = [[*p, 0.0] for p in xy] if three_d else xy
    path = _config(tmp_path, model, files, seeds, three_d=three_d, module={})
    _, out, _, _ = _run(_with_wind(path, tmp_path, 0.0, 10.0), capsys)
    east, north = _ways(out)
    np.testing.assert_allclose(north, [[1080.0, 0, 0, 0], [1080.0] * 4], atol=1.0)
    np.testing.assert_allclose(east, [[0] + [ICE_WAY] * 3, [0] * 4], atol=1.0)
    assert _state(out, 0) == [ICE] * 4 and _state(out, 1) == [WATER] * 4


@pytest.mark.parametrize("element", [False, True], ids=["on_failure", "coastal_element"])
@pytest.mark.parametrize("model", MODELS)
def test_onto_land(tmp_path, capsys, model, element):
    """Beaching, a wind of 10 m/s to the shore in the east (1080 m a step), and ice south of
    row 3 only; both particles start 1500 m west of the shore.  The one without ice is released in
    the first step, comes within 420 m of the shore in the second and strands there: by the third
    step, which would end on land, or at once by ``coastal_element``.  The frozen-in one has no
    wind and no coastal criterion: the ice goes to rest at the shore, so it comes nearer by the
    factor exp(-0.1 m/s dt / cell width) a step.  Mutant: the frozen-in particle among those the
    criteria apply to -> it strands by ``coastal_element``."""
    levels, shore = _shore_box(model)
    files = _files(tmp_path, model, levels=levels)
    with xr.open_dataset(tmp_path / "ice.nc", decode_times=False) as ds:
        ds = ds.load()
    ds[NAMES[model][2]][:, 3:, :] = 0.0
    (tmp_path / "ice.nc").unlink()
    ds.to_netcdf(tmp_path / "ice.nc")
    y = _lat(model)
    seeds = [[_west_of(shore, v, 1500.0), v] for v in (0.15, y)]
    criteria = ["on_failure", "coastal_element"] if element else ["on_failure"]
    path = _config(tmp_path, model, files, seeds, module={"initial_state": "ice", "counts": True,
                                                          "diagnostics": True},
                   numerics={"beaching": {"enabled": True, "criteria": criteria,
                                          "resuspension": "never"}})
    _, out, _, _ = _run(_with_wind(path, tmp_path, 10.0, 0.0), capsys)
    to_shore = (shore - out["lon"]) * M * np.cos(np.deg2rad(out["lat"]))
    width = 0.1 * M * np.cos(np.deg2rad(0.15))
    np.testing.assert_allclose(to_shore[0], 1500.0 * np.exp(-SPEED * DT / width) ** np.arange(1, 5),
                               atol=2.0)
    assert _state(out, 0) == [ICE] * 4
    np.testing.assert_allclose(to_shore[1], [1500.0] + [420.0] * 3, atol=1.0)
    stranded = [(BEACHED, 0)] * (3 if element else 2)
    assert _state(out, 1) == [WATER] * (4 - len(stranded)) + stranded
    assert out["ice_forced_releases"].tolist() == [0, 1]
    assert out["ice_time_in"].tolist() == [4 * DT, 0.0]


# ---------------------------------------------------------------------------
# cut and split runs
# ---------------------------------------------------------------------------

STATISTICS = {
    "windows": {"hour": {"every_days": 1.0 / 24.0}},
    "grids": {"map": {"lonlat": {"lon": [-1.0, 2.0, 0.5], "lat": [-1.0, 2.0, 0.5]}}},
    "items": [{"name": "f", "type": "failures", "grid": "map", "by": ["cell"]},
              {"name": "b", "type": "budget", "by": ["window"], "window": "hour"}]}
BYTES = ("lon", "lat", "z", "status", "failure_reason", "vel_u", "vel_v", "ice_entry_n",
         "ice_exit_n", "ice_time_in")


def _result(path):
    """``kelp run``, again after every stop: the exit codes and what the run wrote."""
    codes = [kelp(["run", str(path)])]
    while codes[-1] == 75 and len(codes) < 9:
        codes.append(kelp(["run", str(path)]))
    name = yaml.safe_load(path.read_text())["data"]["output_path"]
    out = dict(load_trajectories(str(path.parent / name)))
    with xr.open_zarr(path.parent / name, consolidated=False) as ds:
        out.update({n: a.values for n, a in ds.items() if a.dims == ("trajectory",)})
    return codes, out


def _same(got, want, names):
    for name in names:
        a, b = np.asarray(got[name]), np.asarray(want[name])
        assert a.dtype == b.dtype and a.shape == b.shape, name
        assert a.tobytes() == b.tobytes(), name


@pytest.mark.parametrize("model", MODELS)
def test_cut_and_split(tmp_path, model):
    """Three particles for six steps: one that freezes in and is released, one that stays in the
    ice, one that stays in the water.  Resumed after step 3, two shards, 1 and 8 threads with and
    without reading ahead, and with a shared cache: the same bytes; the transitions and the budget by hand.
    Mutant: the module's state of a particle not restored from the checkpoint."""
    files, seeds, module = _two_state_case(tmp_path, model, True, z_release=30.0)
    seeds = [seeds[0], seeds[2], seeds[3]]

    def run(tag, *, rows=seeds, header="", threads=1, statistics=True, **numerics):
        sections = {"statistics": STATISTICS} if statistics else {}
        path = _config(tmp_path, model, files, rows, three_d=True, module=module, n=6,
                       numerics=numerics, data={"inicloud": f"{tag}.dat",
                                                "output_path": f"{tag}.zarr"}, **sections)
        np.savetxt(tmp_path / f"{tag}.dat", rows, fmt="%.17g")
        if header:
            seed_file = tmp_path / f"{tag}.dat"
            seed_file.write_text(header + seed_file.read_text())
        before = numba.get_num_threads()
        numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
        try:
            codes, out = _result(path)
        finally:
            numba.set_num_threads(before)
        if statistics:
            res = open_statistics(str(tmp_path / f"{tag}_stats.zarr"))
            out.update({f"{i}.{v}": res.items[i][v].values for i in res.items
                        for v in res.items[i].variables})
        return codes, out

    codes, whole = run("whole", prefetch_background=0)
    assert codes == [0]
    stats = [n for n in whole if "." in n]
    res = open_statistics(str(tmp_path / "whole_stats.zarr"))
    f = res.items["f"]["count"]
    got = {n: int(f.sel(transition=n).sum()) for n in f.transition.values}
    assert {n: c for n, c in got.items() if c} == {"alive_to_surfaced": 2, "surfaced_to_alive": 1}
    b = res.items["b"]["count"]
    assert b.sel(status="alive").values[:6].tolist() == [1, 1, 2, 2, 2, 2]
    assert b.sel(status="surfaced").values[:6].tolist() == [2, 2, 1, 1, 1, 1]

    codes, cached = run("cached", shared_fields_dir=str(tmp_path / "cache"),
                        shared_fields_generation="a")
    assert codes == [0] and any((tmp_path / "cache").rglob("*"))
    _same(cached, whole, [*BYTES, *stats])
    codes, cut = run("cut", resume="auto", stop_every=3)
    assert codes == [75, 0]
    _same(cut, whole, [*BYTES, *stats])
    codes, many = run("threads", threads=8, prefetch_background=2)
    assert codes == [0]
    _same(many, whole, [*BYTES, *stats])
    parts = [run("first", rows=seeds[:1], header="# kelp particle_offset 0\n", statistics=False)[1],
             run("second", rows=seeds[1:], header="# kelp particle_offset 1\n", statistics=False)[1]]
    _same({n: np.concatenate([p[n] for p in parts]) for n in BYTES}, whole, BYTES)


def test_a_shared_cache_beside_a_run_without_ice(tmp_path):
    """An ice cell whose side towards the particle has no number: a pure-ice run finds no ice
    there, a run without ice reads 0.  With one ``shared_fields_dir`` each still reads its own.
    NEMO alone: the MITgcm reader refuses such a file without ice.
    Mutant: the tag without what a pure-ice run adds to it
    -> the pure run takes the snapshot of the other."""
    model = "nemo"
    files = _files(tmp_path, model)
    with xr.open_dataset(tmp_path / "ice.nc", decode_times=False) as ds:
        ds = ds.load()
    u = NAMES[model][0]
    ds[u][:, 4, 3] = np.nan                         # the east side of the particle's cell
    (tmp_path / "ice.nc").unlink()
    ds.to_netcdf(tmp_path / "ice.nc")
    seeds = [[0.23, _lat(model)]]
    shared = {"shared_fields_dir": str(tmp_path / "cache"), "shared_fields_generation": "a"}

    def run(tag, pure, **numerics):
        path = _config(tmp_path, model, files, seeds, pure={}, numerics=numerics,
                       data={"output_path": f"{tag}.zarr"})
        if not pure:
            raw = yaml.safe_load(path.read_text())
            del raw["modules"]
            path.write_text(yaml.safe_dump(raw))
        return _result(path)[1]

    names = ("lon", "lat", "status", "failure_reason", "vel_u", "vel_v")
    alone = {"pure": run("pure", True), "plain": run("plain", False)}
    assert alone["pure"]["status"][0, -1] == RETIRED
    assert alone["pure"]["failure_reason"][0, -1] == ICE_ABSENT
    assert alone["plain"]["status"][0, -1] == ALIVE
    _same(run("plain_shared", False, **shared), alone["plain"], names)
    assert any((tmp_path / "cache").rglob("*"))
    _same(run("pure_shared", True, **shared), alone["pure"], names)


# ---------------------------------------------------------------------------
# the north fold, in the frame of the earth and in a rotated one
# ---------------------------------------------------------------------------

def _orca_ice(folder):
    """The strip of ``_orca_case`` without halo, three daily records: an ocean at rest and ice that
    goes north at 0.5 m/s with no speed on a closed side."""
    g, _, _, tmask, *_, u, v = _orca_fields("F", False, 0.5)
    wet = tmask > 0
    u = np.where(wet & np.roll(wet, -1, 1), u, 0.0)
    v = np.where(wet & np.roll(wet, -1, 0), v, 0.0)
    seeds = [[1.4, -0.4], [0.3, -0.4]]
    _orca_case(folder, "F", False, seeds=seeds)
    day = np.arange(3) * np.timedelta64(1, "D")
    for name, var, field, ice in (("T", "ssh", None, "siconc"), ("U", "uo", u, "siu"),
                                  ("V", "vo", v, "siv")):
        ds = xr.load_dataset(folder / f"EXP_grid_{name}.nc")
        ds = xr.concat([ds] * 3, "time_counter").assign_coords(
            time_counter=ds.time_counter.values[0] + day)
        if field is None:
            ds[ice] = (ds[var].dims, np.full(ds[var].shape, 90.0), {"units": "%"})
        else:
            ds[ice] = (ds[var].dims[:1] + ("y", "x"),
                       np.repeat(strip(field, False)[None], 3, 0), {"units": "m s-1"})
            ds[var] = ds[var] * 0.0
        (folder / f"EXP_grid_{name}.nc").unlink()
        ds.to_netcdf(folder / f"EXP_grid_{name}.nc")
    (folder / "s.dat").write_text("".join(f"{a} {b}\n" for a, b in seeds))
    parts = [xr.load_dataset(folder / f"EXP_grid_{n}.nc")[[k]]
             for n, k in (("T", "siconc"), ("U", "siu"), ("V", "siv"))]
    xr.merge(parts).to_netcdf(folder / "ice.nc")
    return np.array(seeds)


@pytest.mark.parametrize("mode", ["pure", "two_state"])
def test_rotated_and_global(tmp_path, capsys, mode):
    """Across the seam and the north fold of a tripolar-like strip, 900 m a step: by hand north,
    and the same path with ``mesh.rotation`` to the accuracy of the cell interpolation, which is not
    the same in the two frames: 4.4 m on cells of this size, with ocean speeds as with ice speeds.
    Mutant: the side speeds of the ice turned with the rotated frame."""
    seeds, n, dt = _orca_ice(tmp_path), 60, 1800.0
    ends = []
    for rotation in (None, "fesom2"):
        raw = {"mode": {"Fdrift2D": True, "Fdrift3D": False, "track_failure_reason": True},
               "numerics": {"dt": dt, "integrator": "rk4", "temporal_interp": True},
               "mesh": {"type": "nemo", "nemo_grid": "cgrid", "meshpath": "mesh_mask.nc"},
               "data": {"ncinput": "EXP_grid_T.nc", "inicloud": "s.dat",
                        "time_averaging": "instant", "output_path": "out.zarr"},
               "time": {"start_time_idx": 0, "n_steps": n}}
        if mode == "pure":
            raw["mode"].update(var_u="siu", var_v="siv")
            raw["data"].update(ncinput="EXP_grid_T.nc", ncinput_u="EXP_grid_U.nc",
                               ncinput_v="EXP_grid_V.nc")
            raw["modules"] = {"sea_ice": {"conc_var": "siconc"}}
        else:
            raw["data"]["aux_streams"] = {"ice": {
                "reader": "nemo", "path": "ice.nc", "time_averaging": "instant",
                "variables": {"u": "siu", "v": "siv", "conc": "siconc"}}}
            raw["modules"] = {"sea_ice": {"mode": "two_state", "stream": "ice",
                                          "initial_state": "ice"}}
        if rotation:
            raw["mesh"]["rotation"] = rotation
        path = tmp_path / "run.yaml"
        path.write_text(yaml.safe_dump(raw))
        if (tmp_path / "out.zarr").exists():
            shutil.rmtree(tmp_path / "out.zarr")
        _, out, _, _ = _run(path, capsys)
        assert (out["status"] == (ALIVE if mode == "pure" else SURFACED)).all()
        ends.append(out)
    plain, turned = ends
    np.testing.assert_allclose(plain["lat"][:, -1], seeds[:, 1] + 0.5 * dt * n / M, atol=2e-3)
    np.testing.assert_allclose(plain["lon"][:, -1], seeds[:, 0], atol=2e-3)
    off = np.hypot(turned["lon"] - plain["lon"], turned["lat"] - plain["lat"]) * M
    assert off.max() < 6.0
