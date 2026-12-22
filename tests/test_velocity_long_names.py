"""What ``vel_u``, ``vel_v`` and ``vel_w`` say of themselves: the velocity that moved the
particle in a run with velocity terms, the velocity of the water beside a particle that
sinks, and the unchanged attributes of every other run."""
from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pytest
import xarray as xr

from tests import _ice_strip as strip
from tests import _shelf_case as shelf
from tests import _surface_drift_synth as sd

FLOW = {"vel_u": "eastward flow velocity at the particle (geographic)",
        "vel_v": "northward flow velocity at the particle (geographic)",
        "vel_w": "vertical flow velocity at the particle, positive down (sigma meshes: the "
                 "dia-sigma flux)"}
WATER_W = ("vertical velocity of the water at the particle, positive down (sigma meshes: the "
           "dia-sigma flux), without the particle's own speed ({})")


@pytest.fixture(autouse=True)
def _drivers(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "generated"))


def _run(cfg):
    from kelp.cli.main import main
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(["run", str(cfg)]) == 0


def _open(path):
    with xr.open_dataset(path, decode_times=False) as ds:
        return {k: (ds[k].values.copy(), dict(ds[k].attrs)) for k in FLOW if k in ds}


@pytest.mark.parametrize("output", ["out.nc", "out.zarr"])
def test_windage_is_named(tmp_path, output):
    """3 % of a wind of 10 m/s in a current of 0.1 m/s: ``vel_u`` is 0.4 m/s and says what it
    adds up.  Red before: "eastward flow velocity"."""
    mesh = sd.fesom2_mesh(tmp_path, lon0=-1.0, lat0=-1.0, nx=9, ny=9, step=0.25)
    times = sd.hourly(6)
    flow = sd.fesom2_flow(tmp_path / "uv.nc", mesh, times, 0.1, 0.0, None)
    grid = dict(lon=np.arange(-2.0, 2.1, 0.5), lat=np.arange(-2.0, 2.1, 0.5))
    wind = sd.wind_file(tmp_path / "wind.nc", times, 10.0, 0.0, **grid)
    streams = {"atmos": sd.stream(wind, {"u10": "u10", "v10": "v10"})}
    texts = {}
    for name, modules in (("plain", None), ("wind", {"windage": {"stream": "atmos",
                                                                 "wind_factor": 0.03}})):
        cfg = sd.config(tmp_path / name, mesh, flow, modules=modules, n_steps=6,
                        streams=streams if modules else None, seeds=[(0.0, 0.0)], output=output)
        _run(cfg)
        got = _open(tmp_path / name / output)
        texts[name] = {k: a["long_name"] for k, (_v, a) in got.items()}
        assert np.nanmax(got["vel_u"][0]) == pytest.approx(0.4 if modules else 0.1, rel=1e-6)
        assert got["vel_u"][1]["comment"].startswith(
            "velocity (the same sign" if modules else "flow velocity (the same sign")
    assert texts["plain"] == {k: FLOW[k] for k in ("vel_u", "vel_v")}
    assert texts["wind"] == {
        "vel_u": "eastward velocity of the particle (geographic): ocean current plus windage",
        "vel_v": "northward velocity of the particle (geographic): ocean current plus windage"}


def test_the_sinking_speed_is_not_in_vel_w(tmp_path):
    """A grain sinks at 5 mm/s in still water: ``vel_w`` is 0 and names the variable with the
    speed.  Red before: "vertical flow velocity" alone."""
    case = shelf.build(tmp_path / "in")
    sink = {"buoyancy": {"w_sink": {"source": "constant", "value": 0.005},
                         "surface_outcome": "to_surfaced", "bed_outcome": "to_settled"}}
    got = {}
    for name, modules in (("plain", {}), ("sink", sink)):
        _run(shelf.config(case, tmp_path / name, [[0.5, 60.2, 10.0]], modules=modules))
        got[name] = _open(tmp_path / name / "tracks.nc")
    assert {k: a["long_name"] for k, (_v, a) in got["plain"].items()} == FLOW
    assert np.nanmax(np.abs(got["sink"]["vel_w"][0])) == 0.0
    assert {k: a["long_name"] for k, (_v, a) in got["sink"].items()} == {
        **FLOW, "vel_w": WATER_W.format("w_sink")}
    assert "ALIVE or SURFACED" in got["sink"]["vel_u"][1]["comment"]


def test_ice(tmp_path):
    """The ice velocity: in the place of the current for a particle in the ice, and alone in a
    pure-ice run."""
    _run(strip.strip_case(tmp_path / "two", **strip.world_a(n_steps=4)))
    _run(strip.pure_case(tmp_path / "pure", x0=300.0, n_steps=4, u=-0.1, conc=0.9))
    two, pure = (_open(tmp_path / k / "out.nc") for k in ("two", "pure"))
    assert two["vel_u"][1]["long_name"] == ("eastward velocity of the particle (geographic): "
                                            "ocean current; in sea ice the ice velocity in its "
                                            "place")
    assert pure["vel_v"][1]["long_name"] == ("northward sea-ice velocity at the particle "
                                             "(geographic)")


def test_every_combination_of_terms():
    """The texts from the kernels of the modules: the sum, the ice blend and the own speeds."""
    from types import SimpleNamespace as N
    from kelp.engine.registry import velocity_long_names

    def mod(name, *hooks):
        return N(name=name, kernels=tuple(N(hook=h, inputs=i) for h, i in hooks))

    prop = N(name="oil_w", to_write=True, scope="record")
    got = velocity_long_names(N(
        modules=(mod("windage", ("velocity_add", ())), mod("stokes", ("velocity_add", ())),
                 mod("mine", ("velocity_add", ())),
                 mod("oil", ("velocity_lock", ()), ("vertical_velocity", ("oil_w", "time_dir"))),
                 mod("dvm", ("vertical_velocity", ("t",)))),
        properties=(prop,), primary_mask=None, lock_writer="oil", field_lock=True))
    assert got["vel_u"] == (
        "eastward velocity of the particle (geographic): ocean current plus windage plus Stokes "
        "drift plus the velocity of modules.mine; in sea ice blended with the ice velocity")
    assert got["vel_w"] == WATER_W.format("oil_w, modules.dvm")
    assert velocity_long_names(None) == {}
    assert velocity_long_names(N(modules=(mod("bgc_traits", ("update_state", ())),), properties=(),
                                 primary_mask=None, lock_writer=None, field_lock=False)) == {}
