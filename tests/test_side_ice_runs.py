"""``modules.sea_ice`` in runs with velocities on the cell sides: what is accepted, what is refused
and what ``kelp info`` says, on small boxes of the two C-grid readers.

The ocean is at rest and the ice goes east at 0.1 m/s, 360 m in a step of an hour.  A strip of the
box has no ice: its concentration is 0 and its sides without ice beside them have no speed at all,
as in files that hold a number only where there is ice.  Positions are in degrees; a cell is 0.1.
"""
import json
from types import SimpleNamespace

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
from kelp.writers import load_trajectories
from tests import _side_reader, _surface_drift_synth as sd
from tests import _mitgcm_files as mit
from tests.test_nemo_cgrid3d import DZ, K, NX, NY, _write_case
from tests.test_side_reader_contract import H, Flow, _write

ALIVE, SURFACED, BEACHED, OUTSIDE, RETIRED = (int(ParticleStatus[n]) for n in (
    "ALIVE", "SURFACED", "BEACHED", "OUTSIDE", "RETIRED"))
FROZEN_IN, ICE_ABSENT = int(FailureReason.FROZEN_IN), int(FailureReason.ICE_ABSENT)
DT, DAY = 3600.0, 86400
SPEED, M = 0.1, 111120.0
MODELS = ("nemo", "mitgcm")
NAMES = {"nemo": ("siu", "siv", "siconc", "sithic"),
         "mitgcm": ("SIuice", "SIvice", "SIarea", "SIheff")}
#: the columns without ice, and one shallow cell (row, column) of 3-D boxes
OPEN_WATER, SHALLOW = slice(5, 7), (4, 2)


def _ice(shape, levels, *, first, speed):
    """Speeds at the U and V points, concentration (%) and thickness (m).  ``first``: the U point
    of a cell is its west side (else the east one)."""
    wet = levels > 0
    a = np.where(wet, 90.0, 0.0)
    a[:, OPEN_WATER] = 0.0
    u, v = np.full(shape, speed), np.zeros(shape)
    west, east = (np.roll(wet, 1, 1), wet) if first else (wet, np.roll(wet, -1, 1))
    south, north = (np.roll(wet, 1, 0), wet) if first else (wet, np.roll(wet, -1, 0))
    u[~(west & east)] = 0.0
    v[~(south & north)] = 0.0
    there, back = a > 0, 1 if first else -1     # no number where neither cell of a side has ice
    u[~(there | np.roll(there, back, 1))] = np.nan
    v[~(there | np.roll(there, back, 0))] = np.nan
    return u, v, a, np.where(a > 0, 2.0, 0.0)


def _files(folder, model, *, levels=None, every=DAY, speed=SPEED):
    """An ocean at rest and three records of ice in ``ice.nc``, ``every`` seconds apart; gives the
    mesh section and the ocean file."""
    folder.mkdir(parents=True, exist_ok=True)
    if model == "nemo":
        shape = (NY, NX)
        levels = np.full(shape, K) if levels is None else levels
        zero = np.zeros((K, *shape))
        _write_case(folder, levels, np.full(shape, DZ), zero, zero, n_time=3)
        for g in "TUV":                                             # every eight hours, not one
            ds = xr.load_dataset(folder / f"E_grid_{g}.nc")
            ds = ds.assign_coords(time_counter=ds.time_counter.values[0]
                                  + np.arange(3) * np.timedelta64(8, "h"))
            (folder / f"E_grid_{g}.nc").unlink()
            ds.to_netcdf(folder / f"E_grid_{g}.nc")
        mesh, ocean = {"meshpath": "mesh_mask.nc", "nemo_grid": "cgrid"}, "E_grid_T.nc"
        dims, coords = {n: ("time_counter", "y", "x") for n in NAMES[model]}, {}
    else:
        shape = (10, 12)
        grid = mit.box(0.0, 0.1, 12, 0.0, 1.0, 10)
        grid.levels[:] = 4 if levels is None else levels
        grid.share[:] = 1.0
        levels = grid.levels
        g, _ = mit.write(folder, "xmitgcm", mit.uniform(0.0, 0.0), grid)
        mesh, ocean = {"meshpath": "grid.nc"}, "data.nc"
        t, _, _, _, y, yg, x, xg = mit.DIMS["xmitgcm"]
        dims = dict(zip(NAMES[model], ((t, y, xg), (t, yg, x), (t, y, x), (t, y, x))))
        coords = {d: g[d] for d in (y, yg, x, xg)}
    fields = _ice(shape, levels, first=model == "mitgcm", speed=speed)
    time = dims[NAMES[model][0]][0]
    ds = xr.Dataset({n: (dims[n], np.repeat(a[None], 3, 0), {"units": unit})
                     for n, a, unit in zip(NAMES[model], fields, ("m s-1", "m s-1", "%", "m"))},
                    coords={**coords, time: (time, every * np.arange(3.0), {
                        "units": "seconds since 2020-01-01", "calendar": "standard"})})
    ds.to_netcdf(folder / "ice.nc")
    return {"type": model, **mesh}, ocean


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
    """Both modes in 2-D, two-state ice alone in 3-D; oil and icebergs are refused, and each text
    names no module that it refuses."""
    for vertical in ("2d", "z_level"):
        facts = _facts(vertical=vertical)
        assert verdict(facts, "sea_ice/two_state").allowed
        assert verdict(facts, "sea_ice/pure").allowed == (vertical == "2d")
        for name in ("oil", "iceberg"):
            row = verdict(facts, name)
            assert not row.allowed and "side" not in row.reason.replace("cell sides", "")
            assert vertical == "2d" or name not in row.reason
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
