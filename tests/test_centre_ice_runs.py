"""Whole runs with the sea ice of ``lonlat_centre``, ICON-O, MOM6 and ROMS: pure ice, two states, icebergs
frozen in.  The ice covers the west of the box and goes east; the water is at rest."""
import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.cli.main import main as kelp
from kelp.core.particles import ParticleStatus
from kelp.writers import load_trajectories
from tests import _icon_files as icon, _mom6_files as mom6, _roms_files as roms
from tests._centre_files import axes, save, static

ALIVE, SURFACED = int(ParticleStatus.ALIVE), int(ParticleStatus.SURFACED)
MODELS = ("lonlat_centre", "icon", "mom6", "roms")
M, SPEED, DT, STEPS = 111120.0, 0.1, 3600.0, 6
WEST, SOUTH, EDGE = 10.0, 60.0, 11.02       #: the ice lies west of EDGE
DAYS = {"units": "days since 2020-01-01 00:00:00", "calendar": "proleptic_gregorian"}
#: the clock of the synthetic ocean files, where they have one of their own
EPOCHS = {"mom6": mom6.EPOCH}
NAMES = {"lonlat_centre": ("usi", "vsi", "siconc", "sithick"), "icon": ("siu", "siv", "siconc", "sithick"),
         "mom6": ("siu", "siv", "siconc", "sithick"), "roms": ("uice", "vice", "aice", "hice")}


def _write(path, model, dims, lon, wet, *, land, sides=None, coords=None, old=0.0):
    """Two records of ice, a day apart.  ``old``: the speed in water without ice, where the speeds lie at the
    cell centres; ``sides``: the raster ``(lon, wet)`` of u and of v, where they lie there."""
    ice = np.asarray(lon) < EDGE
    fields = {}
    for name, (values, there, d, unit) in zip(NAMES[model], (
            (np.where(ice, SPEED, old), wet, dims, "m s-1"), (0.0 * ice, wet, dims, "m s-1"),
            (np.where(ice, 90.0, 0.0), wet, dims, "%"), (np.where(ice, 2.0, 0.0), wet, dims, "m"))):
        fields[name] = values, there, d, unit
    if sides is not None:
        for name, (x, there, d) in zip(NAMES[model], sides):
            fields[name] = np.where(x < EDGE + 0.01, SPEED if name == NAMES[model][0] else 0.0, 0.0), there, d, "m s-1"
    fill = {} if np.isnan(land) else {"_FillValue": land}
    xr.Dataset({n: (("time", *d), np.repeat(np.where(there, a, land)[None], 2, 0), {"units": unit, **(
        {"standard_name": {"usi": "eastward_sea_ice_velocity", "vsi": "northward_sea_ice_velocity"}[n]}
        if n in ("usi", "vsi") else {})}) for n, (a, there, d, unit) in fields.items()},
        coords={**(coords or {}), "time": ("time", [0.0, 1.0], {**DAYS, "units": EPOCHS.get(model, DAYS["units"])})}
    ).to_netcdf(path, encoding={n: fill for n in fields})


def _patch():
    p = icon.Patch(nx=8, ny=8, west=WEST - 0.3, south=SOUTH - 0.2, island=False)
    p.levels[p.levels > 0] = 3
    return p


def _files(folder, model, three_d):
    """The files of the ocean and ``ice.nc``; gives the sections ``mesh`` and ``data``."""
    d, ny, nx = 0.1, 8, 20
    lon, lat = WEST + d * (np.arange(nx) + 0.5), SOUTH + d * (np.arange(ny) + 0.5)
    wet = np.ones((ny, nx), bool)
    wet[0], wet[:, 0] = False, False
    if model == "lonlat_centre":
        depth, z = np.where(wet, 50.0, np.nan), np.array([5.0, 15.0, 35.0])
        save(folder / "static.nc", static(lon, lat, depth))
        still = np.where(wet, 0.0, np.nan) * np.ones((2, 3, 1, 1))
        ds = xr.Dataset({n: (("time", "depth", "latitude", "longitude"), still) for n in ("uo", "vo")},
                        coords={**axes(lon, lat, z), "time": ("time", [0.0, 1.0], DAYS)})
        save(folder / "cur.nc", ds)
        _write(folder / "ice.nc", model, ("latitude", "longitude"), np.tile(lon, (ny, 1)), wet, land=np.nan,
               coords=axes(lon, lat), old=np.nan)
        return ({"meshpath": "static.nc"},
                {"ncinput": "cur.nc", "time_stamp": "instant", "time_window": "1 d"}, {"w_source": "zero"})
    if model == "icon":
        p = _patch()
        still = np.zeros((2, 3, p.size))
        icon.write(folder, p, still, still, times=[0.0, 1.0])
        _write(folder / "ice.nc", model, ("ncells",), p.clon, p.levels > 0, land=1e20, old=0.3)
        return {"meshpath": "grid.nc"}, {"ncinput": "oce.nc", "time_averaging": "instant"}, {}
    if model == "mom6":
        c = mom6.Case(np.where(wet, 50.0, 0.0), np.array([0.0, 10.0, 25.0, 50.0]), west=WEST, south=SOUTH, d=(d, d))
        zero = np.zeros((2, 3, ny, nx + 1)), np.zeros((2, 3, ny + 1, nx))
        mom6.write(folder, c, *zero, times=[0.0, 1.0], speeds=not three_d, transports=three_d)
        _write(folder / "ice.nc", model, ("yT", "xT"), np.tile(lon, (ny, 1)), wet, land=1e20)
        return ({"meshpath": "static.nc", "rho0": 1035.0}, {"ncinput": "out.nc", "time_averaging": "instant"}, {})
    c = roms.Case(h=np.full((ny, nx), 50.0), mask=wet.astype(float), west=WEST + d, south=SOUTH + d, d=(d, d), K=3)
    X = np.tile(WEST + d * (np.arange(nx) + 0.5), (ny, 1))
    u, v = c.open_sides
    roms.make(folder / "history.nc", c, np.zeros((2, 3, ny, nx - 1)), np.zeros((2, 3, ny - 1, nx)), np.zeros((2, ny, nx)),
              times=[0.0, 86400.0])
    _write(folder / "ice.nc", model, ("eta_rho", "xi_rho"), X, wet, land=1e37, sides=[
        (X[:, 1:] - 0.5 * d, u, ("eta_rho", "xi_u")), (X[1:], v, ("eta_v", "xi_rho"))])
    return {"meshpath": "history.nc"}, {"ncinput": "history.nc", "time_averaging": "instant"}, {}


def _seeds(model):
    """In the ice, in its last cell, in open water."""
    last, lat = 10.93, 60.45
    if model == "icon":
        p = _patch()
        at = np.flatnonzero((p.levels > 0) & (p.clon < EDGE) & (abs(p.clat - 60.4) < 0.05))
        last, lat = p.clon[at].max() - 0.01, p.clat[at][p.clon[at].argmax()]
    return np.array([[10.45, 60.45, 0.0], [last, lat, 0.0], [11.55, 60.45, 0.0]])


def _run(folder, capsys, model, *, three_d=False, pure=None, modules=None):
    """``kelp info``, then the run: the words of the first, the output and the way east (m)."""
    mesh, data, mode = _files(folder, model, three_d)
    np.savetxt(folder / "s.dat", _seeds(model), fmt="%.10g")
    u, v, conc, thick = NAMES[model]
    clock = {k: data[k] for k in ("time_averaging", "time_stamp", "time_window") if k in data}
    if pure is not None:
        data, mode = {**data, "ncinput": "ice.nc"}, {"var_u": u, "var_v": v}
        modules = {"sea_ice": {"mode": "pure", "conc_var": conc, **pure}}
    else:
        data["aux_streams"] = {"ice": {"reader": model, "path": "ice.nc", **clock, "variables": {
            "u": u, "v": v, "conc": conc, "volume" if model == "roms" else "thickness": thick}}}
    raw = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d, "track_failure_reason": True,
                    **(mode if three_d or pure is not None else {})},
           "numerics": {"dt": DT, "integrator": "rk2", "temporal_interp": True}, "mesh": {"type": model, **mesh},
           "data": {**data, "inicloud": "s.dat", "output_path": "out.zarr"},
           "time": {"start_time_idx": 0, "n_steps": STEPS}, "modules": modules}
    (folder / "run.yaml").write_text(yaml.safe_dump(raw))
    capsys.readouterr()
    code = kelp(["info", str(folder / "run.yaml")])
    said = capsys.readouterr()
    assert code == 0, said.err
    assert kelp(["run", str(folder / "run.yaml")]) == 0
    out = load_trajectories(str(folder / "out.zarr"))
    way = np.diff(np.column_stack([out["release_lon"], out["lon"]]), axis=1) * M * np.cos(np.deg2rad(60.45))
    return said.out, out, way


@pytest.mark.parametrize("model", MODELS)
def test_pure_ice(tmp_path, capsys, model):
    """The ice goes with its full speed up to its last cell, whatever stands in the water beside it.
    Mutants: a side with the mean of ice and water -> slower at the edge, or lost where the water has no
    number; the land of the first record of the ice -> refused or beached."""
    _, out, way = _run(tmp_path, capsys, model, pure={"conc_min": 0.15})
    np.testing.assert_allclose(way[:2], SPEED * DT, rtol=5e-3)
    assert (out["status"][:2] == ALIVE).all() and out["status"][2, -1] != ALIVE
    assert (abs(np.nan_to_num(way[2])) < 1e-6).all()


@pytest.mark.parametrize("three_d", [False, True], ids=["2d", "3d"])
@pytest.mark.parametrize("model", MODELS)
def test_two_state(tmp_path, capsys, model, three_d):
    """At rest in the water for a step, then frozen in; the one in open water stays.  Mutant: the cover not
    handed to the reader -> the ice of ICON-O at the edge has the old speed of the water in it."""
    info, out, way = _run(tmp_path, capsys, model, three_d=three_d, modules={"sea_ice": {
        "mode": "two_state", "stream": "ice", "diagnostics": True,
        "thickness_source": "volume" if model == "roms" else "thickness",
        **({"z_entrain": 5.0} if model == "roms" and three_d else {})}})
    np.testing.assert_allclose(way[:2, 1:], SPEED * DT, rtol=5e-3)
    assert (abs(way[:, 0]) < 1e-6).all() and (abs(way[2]) < 1e-6).all()
    assert (out["status"][:2, 1:] == SURFACED).all() and (out["status"][2] == ALIVE).all()
    assert "ice.nc (1 file)" in info
