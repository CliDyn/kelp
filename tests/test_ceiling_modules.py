"""Physics modules below the base of an ice shelf: the column step with a top per particle, the
surface outcomes, the proposals of ``post_step`` and the release there, and wind, waves and light
that do not reach under the ice.

The mesh is that of ``tests/_cavity_case.py``.  The records are daily means, so a run starts at
noon of 1 January 2010.  60.2 N is a grid line of the mesh, so the seeds lie beside it.

Each test names in its docstring the change of the source (mutant) that turns it red.
"""
import dataclasses
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from kelp.backends.numba.hook_drivers import (ColumnDriver, PostDriver, layout_of,
                                              render_column_driver, render_post_driver)
from kelp.core.particles import ParticleStatus as S
from kelp.engine import column
from kelp.numerics.bed import bed_of
from tests._info_refusal import refusal
from tests import _cavity_case as cavity
from tests import _physics_post as post_kernels
from tests import _shelf_case as case
from tests import _surface_drift_synth as sd
from tests import test_column_driver as column_case
from tests import test_post_driver as post_case
from tests._cavity_case import FRONT, RAMP, STEP1
from tests.test_buoyancy_resuspend_waves import _tau
from tests.test_ceiling_mixing import BINS, LARGE_ON_THE_BASE, _even, _share

LAT = 60.23
UNDER, OPEN = 1.73, 0.53                #: a longitude under the ice of every draft, one without ice
DAY = 86400.0
DAY0 = 1826 * DAY                       #: 1 January 2010 on the clock of the streams (2005)
BASE_LINE = ("under an ice shelf a particle that reaches the ice stays alive on its base; "
             "surface_outcome holds in the open sea")


def _run(c, folder, seeds, *, dt=1800.0, n_steps=6, command="run", **sections):
    """``(records, printed text)`` of a run with a record after each step."""
    ran = case.kelp(command, case.config(c.shelf, folder, seeds, dt=dt, n_steps=n_steps,
                                         **sections))
    assert ran.code == 0, ran.err
    if command != "run":
        return None, ran.out
    with xr.open_dataset(folder / "tracks.nc", decode_times=False) as ds:
        return SimpleNamespace(**{k: ds[k].values for k in ds.variables}), ran.out


def _seeds(z, *lons):
    return [[lon, LAT, z] for lon in lons]


def _buoyancy(speed, **more):
    return {"w_sink": {"source": "constant", "value": speed}, "surface_outcome": "clamp_alive",
            "bed_outcome": "clamp_alive", **more}


def _latlon(folder, name, units, hole=None, **values):
    """The ``data.aux_streams`` entry of a stream on a latitude-longitude grid around the shelf,
    steady over 5 days, a record every 3 hours; NaN where ``hole(lon)``."""
    masks = None if hole is None else dict.fromkeys(values, lambda t, lon, lat: hole(lon))
    path = sd._latlon_file(folder / f"{name}.nc", DAY0 + DAY / 8 * np.arange(41), values,
                           dict.fromkeys(values, units), lon=np.arange(-1.0, 3.1, 0.25),
                           lat=np.arange(59.0, 62.1, 0.25), masks=masks)
    return sd.stream(path, {k: k for k in values})


def _ice(folder, conc=1.0):
    """The entry of a stream of sea ice at rest on the nodes of the mesh."""
    n = cavity._grid()[0].size
    days = DAY0 + DAY * np.arange(20)
    xr.Dataset({k: (("time", "nod2"), np.full((days.size, n), v))
                for k, v in (("a_ice", conc), ("uice", 0.0), ("vice", 0.0))},
               coords=sd._time(days)).to_netcdf(folder / "ice.nc")
    return sd.stream(folder / "ice.nc", {"conc": {"name": "a_ice", "units": "1"}, "u": "uice",
                                         "v": "vice"}, reader="fesom2")


# ---------------------------------------------------------------------------
# the drivers
# ---------------------------------------------------------------------------

#: sha256 of the texts of the source before the drivers knew a top per particle
OLD_COLUMN = {
    "kick": "752e2c9bf43f580160bd3380fa9ad84800c97ad8aa7c2e5d192931d822728649",
    "sinker": "a6caa4db336b1455ed486913435d960b949ce0ba273491331364be312bdbd969",
    "echo": "cddc521f5959f9360adb8c6344c55e3264093686ca5b40782104135ec9ad38ea",
    "kick stretch": "e10679d39b59aa16d6df4df131a000bb9f266dac75240e8be71d9c65a74b3020",
    "sinker stretch": "538f02007fb1501c4d5213d9184825996eb85fba5b404ba68755c2194f70b394",
    "echo stretch": "a3bd6f8b353599d722cc186202d9d89be86cc674b8a583f43319ce5c6c912dcb"}
OLD_POST = {"two": "611435e56a48eca85e155a5aef3e284022ef641ff77101de5e0796d1205c5926",
            "inputs": "5a12cc135445191f9ee1aa135ca36357605007cfaacca790cb8eccef5129d07d"}


def _terms():
    echo, sinker = column_case._echo_term()[0], column_case._sinker_term()
    return {"kick": (), "sinker": (sinker,), "echo": (echo, sinker)}


def _post_kernels():
    return {"two": [post_case._kernel(post_kernels.post_two, ("status0",), post_case.TWO),
                    post_case._kernel(post_kernels.post_echo, ("status0", "reason0", "z_bot"))],
            "inputs": [post_case._kernel(post_kernels.post_input, pair,
                                         module_id=post_case.MODULE + k)
                       for k, pair in enumerate(post_case.INPUT_PAIRS)]}


def test_driver_text_without_ice():
    """The texts of the drivers of a mesh without cavities are those of the source before, byte
    for byte.

    Mutant: ``zt = z_top`` rendered always."""
    def sha(text):
        return hashlib.sha256(text.encode()).hexdigest()
    got = {}
    for name, terms in _terms().items():
        layout = layout_of(terms, "vertical_velocity")
        got[name] = sha(render_column_driver(terms, layout))
        got[f"{name} stretch"] = sha(render_column_driver(terms, layout, stretch=True))
    assert got == OLD_COLUMN
    assert {name: sha(render_post_driver(ks, layout_of(ks, "post_step")))
            for name, ks in _post_kernels().items()} == OLD_POST


@pytest.fixture
def generated(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize("field", [True, False], ids=["field", "constant"])
@pytest.mark.parametrize("name", ["kick", "echo"])
def test_column_driver_with_a_top_per_particle(generated, name, field):
    """Particles with the tops 0, 5 and 20 m in one call: each has the depth of the driver without
    ``tops`` with that one top.  The outcome of the surface holds for the top 0 only; at the
    others the particle is on the top and its sub-steps go on.

    Mutants: ``z_top`` left in the kick, in the terms or in the limit; ``top_stop`` without the
    condition."""
    terms = _terms()[name]
    layout = layout_of(terms, "vertical_velocity")
    new = ColumnDriver(terms, layout, folder=generated, tops=True)
    old = ColumnDriver(terms, layout, folder=generated)
    assert (new.takes_tops, old.takes_tops) == (True, False)
    P = 3000
    c = column_case._column_case(P, 5, z_top=0.0, field=field)
    c["z_bot"] = np.maximum(c["z_bot"], 25.0)
    tops = np.tile([0.0, 5.0, 20.0], P // 3)
    c["z"] = np.clip(c["z"], tops, c["z_bot"])
    c["w_col"] = c["w_col"] - 4e-3                        # more of them rise
    consts = None
    if name == "echo":
        values = column_case._echo_term()[1]
        consts = np.array([values[k] for k in layout.constants])
    codes = {"clamp": (0, 0, False), "surface": (6, 3, True), "bed": (7, 4, True)}

    def call(driver, z_top, top, **kw):
        return driver(c["alive"], c["z"], c["z_bot"], c["nn"], c["release_g"], pid_offset=7,
                      seed=11, real_id=0, g=40, t_n=1e6, time_dir=1.0, dt=3600.0, dt_sub=900.0,
                      n_sub=4, kick=True, zlevel=True, has_field=field, az_field=c["az_field"],
                      az_const=1e-3, z_levels=c["z_levels"], z_top=z_top, top=top,
                      bottom=codes["bed"], consts=consts,
                      particle={k: c[k] for k in layout.particle}, **kw)

    z, status, reason = call(new, 0.0, codes["surface"], tops=tops)
    for top in (0.0, 5.0, 20.0):
        at = tops == top
        one = call(old, top, codes["surface" if top == 0.0 else "clamp"])
        for a, b in zip((z, status, reason), one):
            np.testing.assert_array_equal(a[at], b[at])
    if name == "echo":
        assert (status[tops == 0.0] == S.SURFACED).sum() > 50
        assert (z[tops > 0.0] == tops[tops > 0.0]).sum() > 50
    with pytest.raises(ValueError, match="kelp: tops: this driver was made for one top"):
        call(old, 0.0, codes["clamp"], tops=tops)
    with pytest.raises(ValueError, match="kelp: tops"):
        call(new, 0.0, codes["clamp"])
    with pytest.raises(ValueError, match="tops and stretch"):
        render_column_driver(terms, layout, stretch=True, tops=True)


def test_post_driver_with_a_top_per_particle(generated):
    """A kernel that reads ``z_top`` gets the top of its particle.  Mutant: the scalar."""
    kernels = [post_case._kernel(post_kernels.post_input, ("status0", "z_top"))]
    layout = layout_of(kernels, "post_step")
    driver = PostDriver(kernels, layout, folder=generated, tops=True)
    state = post_case._state(9)
    tops = np.linspace(0.0, 80.0, 9)

    def call(driver, **kw):
        return driver(np.ones(9, bool), z_top=0.5, release_g=state["release_g"], pid_offset=0,
                      seeds=None, g=12, real_id=0, t=0.0, dt=600.0, time_dir=1.0,
                      particle={k: state[k] for k in layout.particle},
                      **{k: state[k] for k in ("status0", "reason0", "status", "reason", "z_bot")},
                      **kw)

    (status, _reason, z), = call(driver, tops=tops)
    assert (status != 0).sum() > 5
    np.testing.assert_array_equal(z[status != 0], tops[status != 0])
    with pytest.raises(ValueError, match="kelp: tops"):
        call(driver)
    with pytest.raises(ValueError, match="kelp: tops: this driver was made for one top"):
        call(PostDriver(kernels, layout, folder=generated), tops=tops)


@pytest.mark.parametrize("draft", [FRONT, None], ids=["ice", "no ice"])
def test_info_and_run_name_the_same_driver(tmp_path, monkeypatch, draft):
    """``kelp info`` renders the drivers that the run builds, with ``tops`` under an ice shelf and
    without elsewhere.

    Mutant: ``tops`` not handed to the render of the preflight."""
    from kelp.backends.numba import hook_drivers
    from kelp.engine import preflight
    shown, built = {}, {}
    render, build = preflight._render, hook_drivers._HookDriver._build

    def _render(kernels, hook, kind, *args, **kw):
        out = render(kernels, hook, kind, *args, **kw)
        shown[kind] = out[:2]
        return out

    def _build(self, *args, **kw):
        build(self, *args, **kw)
        built[self._kind] = (self.source, self.fingerprint)

    monkeypatch.setattr(preflight, "_render", _render)
    monkeypatch.setattr(hook_drivers._HookDriver, "_build", _build)
    c = (cavity.build(tmp_path, draft) if draft is not None
         else SimpleNamespace(shelf=case.build(tmp_path)))
    section = {"buoyancy": _buoyancy(-1e-3, surface_outcome="to_surfaced",
                                     reentrain={"tau": 3600.0, "depth": [1.0, 2.0]})}
    _run(c, tmp_path / "i", _seeds(200.0, UNDER), modules=section, command="info")
    info = {k: shown[k] for k in ("init", "column", "post")}
    _run(c, tmp_path / "r", _seeds(200.0, UNDER), modules=section, n_steps=2)
    assert {k: built[k] for k in info} == info
    for k in ("column", "post"):
        assert ("tops" in info[k][0]) == (draft is not None)


# ---------------------------------------------------------------------------
# the outcome of the surface
# ---------------------------------------------------------------------------

def test_rising_particle_rests_on_the_base(tmp_path):
    """14 days up with 1 mm/s from 350 m: under the ice ALIVE on its base at 200 m, in the open
    sea SURFACED at 0 m.

    Old source: 178.4 m, a step above the base in every record.  Mutant: ``top_stop`` without
    ``zt <= z_top``: SURFACED at 200 m."""
    c = cavity.build(tmp_path, RAMP, n_records=16)
    t, _ = _run(c, tmp_path / "r", _seeds(350.0, UNDER, 0.5), dt=DAY / 4, n_steps=56,
                modules={"buoyancy": _buoyancy(-1e-3, surface_outcome="to_surfaced")})
    np.testing.assert_array_equal(t.z[:, -1], [200.0, 0.0])
    np.testing.assert_array_equal(t.status[:, -1], [S.ALIVE, S.SURFACED])


@pytest.mark.parametrize("outcome, n", [("to_surfaced", 1), ("clamp_alive", 0)])
def test_the_line_on_surface_outcome(tmp_path, outcome, n):
    """Once in a run and once in ``kelp info``, not when a particle stays ALIVE at the surface
    anyway, and not without an ice shelf.

    Mutant: the line for every module."""
    ice = cavity.build(tmp_path / "ice", FRONT)
    plain = SimpleNamespace(shelf=case.build(tmp_path / "plain"))
    section = {"buoyancy": _buoyancy(-1e-3, surface_outcome=outcome)}
    for k, (c, want) in enumerate(((ice, n), (plain, 0))):
        for command in ("info", "run"):
            _t, text = _run(c, tmp_path / f"{command}{k}", _seeds(200.0, UNDER), modules=section,
                            command=command)
            assert text.count(BASE_LINE) == want
            assert text.count(f"\n  modules.buoyancy:  {BASE_LINE}\n") == want


# ---------------------------------------------------------------------------
# release and post_step
# ---------------------------------------------------------------------------

def _two_state(folder, state):
    return dict(data={"aux_streams": {"ice": _ice(folder)}},
                modules={"sea_ice": {"mode": "two_state", "stream": "ice",
                                     "initial_state": state}})


def test_released_on_the_surface_under_ice(tmp_path):
    """Particles that start in the sea ice: under the shelf there is none, the particle is ALIVE
    on the base from its first record on; the one in the open sea is SURFACED at 0 m.  Released at
    the start and after two steps.

    Old source: SURFACED at 0 m.  Mutant: ``tops`` not handed to the init step."""
    c = cavity.build(tmp_path, FRONT)
    seeds = [[lon, LAT, 0.0, start] for start in (0.0, 3600.0) for lon in (UNDER, OPEN)]
    t, _ = _run(c, tmp_path / "r", seeds, **_two_state(tmp_path, "ice"))
    for first, rows in ((0, slice(0, 2)), (2, slice(2, 4))):
        np.testing.assert_array_equal(t.z[rows, first:].T, np.tile([100.0, 0.0], (6 - first, 1)))
        np.testing.assert_array_equal(t.status[rows, first:].T,
                                      np.tile([S.ALIVE, S.SURFACED], (6 - first, 1)))


def test_no_freezing_in_under_the_shelf(tmp_path):
    """Sea ice of concentration 1 in the file everywhere: a particle at 5 m, on the base of the
    shelf, stays ALIVE there, the one at 5 m in the open sea freezes in.

    Mutants: the proposal of a surface under the ice not dropped: SURFACED at 5 m; the proposals
    checked against the scalar top: the run stops."""
    c = cavity.build(tmp_path, STEP1)
    t, _ = _run(c, tmp_path / "r", _seeds(5.0, UNDER, OPEN), **_two_state(tmp_path, "water"))
    np.testing.assert_array_equal(t.status[:, -1], [S.ALIVE, S.SURFACED])
    np.testing.assert_array_equal(t.z[:, -1], [5.0, 0.0])


def _grains(rest_stress, height, waves=False):
    resuspend = {"critical_stress": rest_stress, "rate": 1e3, "height": height}
    if waves:
        resuspend["waves"] = {"stream": "waves", "grain_diameter": 2e-4}
    return {"buoyancy": _buoyancy(1e-6, bed_outcome="to_settled", seed=5, resuspend=resuspend)}


def test_lifted_grain_stays_below_the_ice(tmp_path):
    """Grains lifted up to 1000 m off a bed at 400 m, under ice with its base at 300 m: the first
    depth after the lift is 300 m or more, for most of them the base itself.

    Old source: above the base.  Mutant: the scalar top in the post driver."""
    c = cavity.build(tmp_path, lambda x: np.where(x > 1.0, 300.0, 0.0), u=0.5)
    t, _ = _run(c, tmp_path / "r", _seeds(400.0, *np.linspace(1.41, 1.59, 40)), dt=600.0,
                n_steps=2, modules=_grains(0.12, 1000.0))
    np.testing.assert_array_equal(t.status[:, 0], S.SETTLED)
    up = t.status[:, 1] == S.ALIVE
    assert up.all()
    assert t.z[:, 1].min() >= 300.0
    assert (t.z[:, 1] < 300.01).sum() > 20


def test_a_bed_above_the_base(tmp_path, monkeypatch):
    """On an edge the bed and the base can be those of two elements: where the bed, here at 50 m, lies
    above the base at 100 m, the column of a sinking particle is the base alone, and that is the bed
    of the ``post_step`` kernels too.

    Old source: at 50 m, in the ice.  Mutants: the bed not raised to ``tops`` in either step."""
    c = cavity.build(tmp_path, FRONT)
    beds, call = [], PostDriver.__call__

    def shallow(mesh):
        bed = bed_of(mesh)
        under = np.asarray(mesh.nodes_lon)[np.asarray(mesh.elem_nodes)[:, :3]].mean(axis=1) > 1.0
        return dataclasses.replace(bed, depth=np.where(under, 50.0, bed.depth))

    def seen(self, *args, **kw):
        beds.append(kw["z_bot"].copy())
        return call(self, *args, **kw)

    monkeypatch.setattr(column, "bed_of", shallow)
    monkeypatch.setattr(PostDriver, "__call__", seen)
    t, _ = _run(c, tmp_path / "r", _seeds(100.0, UNDER, OPEN), n_steps=3, modules=_grains(0.12, 1.0))
    np.testing.assert_array_equal(t.z[0], 100.0)
    np.testing.assert_array_equal(beds, [[100.0, np.nextafter(400.0, 0.0)]] * 3)


# ---------------------------------------------------------------------------
# wind, waves and light
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("missing", [False, True], ids=["wind", "no wind"])
def test_wind_does_not_push_under_ice(tmp_path, missing):
    """A current to the east and a wind of 10 m/s to the north: at the base of the ice at 5 m only
    the current moves the particle, at 5 m in the open sea both do.  Where the wind has no value
    under the ice the particle there goes on.

    Old source: pushed to the north, or stopped.  Mutant: ``covered`` left out."""
    c = cavity.build(tmp_path, STEP1, u=0.05)
    wind = _latlon(tmp_path, "wind", "m s-1", (lambda lon: lon > 1.2) if missing else None,
                   u10=0.0, v10=10.0)
    t, _ = _run(c, tmp_path / "r", _seeds(5.0, UNDER, OPEN), data={"aux_streams": {"atmos": wind}},
                modules={"windage": {"stream": "atmos", "wind_factor": 0.03, "depth": 10.0}})
    np.testing.assert_array_equal(t.status[:, -1], S.ALIVE)
    assert t.lat[0, -1] == pytest.approx(LAT, abs=1e-6)
    assert t.lat[1, -1] - LAT == pytest.approx(0.15 * 6 * 1800.0 / 111120.0, rel=1e-3)
    np.testing.assert_allclose(t.lon[:, -1] - [UNDER, OPEN],
                               0.05 * 6 * 1800.0 / (111120.0 * np.cos(np.radians(LAT))), rtol=2e-3)


def test_waves_are_zero_under_ice(tmp_path):
    """A swell of 10 m and 25 s reaches a bed at 400 m: in the open sea it lifts the grains, under
    the ice they go as in a run with waves of height 0.  There the period is 0 too, which counts as
    a step without waves.

    Mutant: the samples left as they are."""
    c = cavity.build(tmp_path, FRONT, u=0.01)
    seeds = _seeds(400.0, *np.linspace(1.71, 1.79, 5), *np.linspace(0.51, 0.59, 5))
    got = {}
    for hs in (10.0, 0.0):
        folder = tmp_path / f"hs{hs:g}"
        folder.mkdir()
        waves = _latlon(folder, "waves", "m", hs=hs, tm02=25.0)
        waves["variables"] = {"hs": "hs", "tm02": {"name": "tm02", "units": "s"}}
        with xr.load_dataset(waves["path"]) as ds:
            ds["tm02"].attrs["units"] = "s"
            ds.to_netcdf(waves["path"])
        got[hs], _ = _run(c, folder / "r", seeds, data={"aux_streams": {"waves": waves}},
                          modules=_grains(0.5 * _tau(400.0, 10.0, 25.0), 5.0, waves=True))
    for k in ("lon", "lat", "z", "status", "buoyancy_n_lifts"):
        np.testing.assert_array_equal(getattr(got[10.0], k)[:5], getattr(got[0.0], k)[:5])
    np.testing.assert_array_equal(got[10.0].buoyancy_n_lifts > 0, np.arange(10) >= 5)
    np.testing.assert_array_equal(got[10.0].buoyancy_n_no_waves > 0, np.arange(10) < 5)


SWITCH = {"rule": "solar_switch", "w_down": 0.05, "day_band": [300.0, 350.0],
          "night_band": [0.0, 20.0], "write_phase": True}
ISOLUME = {"rule": "isolume", "w_down": 0.05, "i_pref": 7e-4}


def _down_in_the_open_sea(tmp_path, section, **sections):
    """Two hours from noon with swimmers released at 200 m: under the ice up to the base at 100 m,
    in the open sea down to where the light leads them."""
    c = cavity.build(tmp_path, FRONT)
    t, _ = _run(c, tmp_path / "r", _seeds(200.0, UNDER, OPEN), dt=1200.0,
                modules={"dvm": section}, **sections)
    np.testing.assert_array_equal(t.status[:, -1], S.ALIVE)
    assert t.z[0, -1] == pytest.approx(100.0, abs=1e-6)
    assert 280.0 < t.z[1, -1] < 330.0
    return t


def test_night_under_ice_solar_switch(tmp_path):
    """The night band and the phase 0 of the output.

    Old source: down to the day band.  Mutant: ``under_ice`` not read by the kernels."""
    t = _down_in_the_open_sea(tmp_path, SWITCH)
    np.testing.assert_array_equal(t.dvm_phase[:, :3], [[0, 0, 0], [1, 1, 1]])


@pytest.mark.parametrize("light", ["solar", "solar chl", "field", "field chl"])
def test_night_under_ice_isolume(tmp_path, light):
    """The light of the sun and that of a field, with a constant attenuation and with that of
    chlorophyll (0 under the ice, where the light is 0 too).

    Old source: down.  Mutants: ``under_ice`` not read; the samples left as they are."""
    section, streams = dict(ISOLUME), {}
    if light.startswith("field"):
        section["light"] = {"source": "swr", "stream": "sun", "units": "W m-2"}
        streams["sun"] = _latlon(tmp_path, "sun", "W m-2", swr=280.0)
    else:
        section["light"] = {"source": "solar", "i_zen": 1000.0}
    if light.endswith("chl"):
        section["attenuation"] = {"kind": "chl", "stream": "green", "k_w": 0.02, "a_chl": 0.02}
        streams["green"] = _latlon(tmp_path, "green", "mg m-3", chl=1.0)
    _down_in_the_open_sea(tmp_path, section, **({"data": {"aux_streams": streams}}
                                                if streams else {}))


@pytest.mark.parametrize("deep", [True, False], ids=["with depth", "surface"])
def test_a_field_with_a_depth_is_left_under_ice(tmp_path, monkeypatch, deep):
    """Chlorophyll on the nodes of the mesh: with a depth it is that of the water below the ice,
    without one it is what the file has at the surface, 0 there, and not missing where the file
    has no value.  With a depth the default ``sample_interp`` is refused: it takes neighbours in the ice.

    Old source: not refused.  Mutants: every field of a stream made 0 where ``covered``; ``ok``
    left as it is there."""
    from kelp.engine import velocity_terms
    lon, sampled = cavity._grid()[0], []
    days = DAY0 + DAY * np.arange(5)
    dims, shape = (("time", "nz1", "nod2"), (5, cavity.N_LAYERS, lon.size)) if deep else (
        ("time", "nod2"), (5, lon.size))
    chl = np.where(deep or lon < 1.2, np.full(shape, 2.0), np.nan)
    xr.Dataset({"chl": (dims, chl, {"units": "mg m-3"})},
               coords=sd._time(days)).to_netcdf(tmp_path / "chl.nc")
    sample = velocity_terms.sample_passive

    def seen(*args, **kw):
        sampled.append(sample(*args, **kw))
        return sampled[-1]

    monkeypatch.setattr(velocity_terms, "sample_passive", seen)
    section = {**ISOLUME, "light": {"source": "solar", "i_zen": 1000.0},
               "attenuation": {"kind": "chl", "stream": "green"}}
    _run(cavity.build(tmp_path, FRONT), tmp_path / "r", _seeds(200.0, UNDER, OPEN), n_steps=2,
         modules={"dvm": section}, data={"aux_streams": {"green": sd.stream(
             tmp_path / "chl.nc", {"chl": "chl"}, reader="fesom2")}},
         numerics={"sample_interp": "barycentric" if deep else "leastsq"})
    assert len(sampled) == 2
    if deep:
        with refusal(ValueError, match="numerics.sample_interp 'leastsq'.*green.chl"):
            _run(cavity.build(tmp_path / "far", FRONT), tmp_path / "far" / "r",
                 _seeds(200.0, UNDER, OPEN), n_steps=2, modules={"dvm": section},
                 data={"aux_streams": {"green": sd.stream(tmp_path / "chl.nc", {"chl": "chl"},
                                                          reader="fesom2")}})
    for step in sampled:
        (field, ok), = step.values()
        np.testing.assert_allclose(field, [2.0 if deep else 0.0, 2.0], rtol=1e-12)
        np.testing.assert_array_equal(ok, 1.0)


# ---------------------------------------------------------------------------
# mixing with an active column step
# ---------------------------------------------------------------------------

def test_mixing_with_a_module_keeps_the_column_even(tmp_path):
    """An even column between the base at 100 m and the bed stays even in a mixing that is largest
    on the base, with a module that makes the column step run.

    Old source: particles in the ice after a kick, put on the base in the next step.  Mutant: the
    scalar ``z_top`` in the kick of the driver."""
    n = 4000
    c = cavity.build(tmp_path, FRONT, az=np.tile(LARGE_ON_THE_BASE, (8, 1)))
    seeds = np.column_stack([np.full(n, UNDER), np.full(n, LAT), _even(n, 100.0, 400.0)])
    t, _ = _run(c, tmp_path / "r", seeds, dt=3600.0, n_steps=48,
                numerics={"diffusion": {"enabled": True, "az_enabled": True, "var_az": "Av",
                                        "seed": 3}, "output_freq": 12},
                modules={"buoyancy": _buoyancy(0.0)})
    assert t.z.min() >= 100.0 and np.abs(t.z[:, -1] - seeds[:, 2]).mean() > 30.0
    share = _share(t.z.ravel(), BINS)
    np.testing.assert_allclose(share, 1.0, atol=0.15)
