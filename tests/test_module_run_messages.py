"""What a run says at its start and its end about modules and streams whose result a reader may
take for something else.

Each warning is a ``UserWarning`` issued once by the run and one line ``warning: ...`` of ``kelp
info``; a set-up that is right gives none.  The cases run on the small synthetic FESOM2 patches of
``tests/_oil_case.py`` and ``tests/_surface_drift_synth.py`` and on the ice strip."""
import contextlib
import io
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from tests._info_refusal import refusal
from tests import _ice_strip as strip
from tests import _oil_case as oc
from tests import _surface_drift_synth as sd

ALIVE, OUTSIDE, SURFACED = 1, 3, 6


def _speed(w, surface="clamp_alive", bed="clamp_alive"):
    """A ``buoyancy`` section with one speed, m/s, positive down."""
    return {"w_sink": {"source": "constant", "value": w}, "surface_outcome": surface,
            "bed_outcome": bed}


FLOATS = _speed(-1.0e-2, "to_surfaced")


@pytest.fixture(autouse=True, scope="module")
def _drivers(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        yield


def _kelp(command, cfg):
    """``(printed text, texts of the UserWarnings)`` of ``kelp <command> <cfg>``."""
    from kelp.cli.main import main
    out = io.StringIO()
    with contextlib.redirect_stdout(out), warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        assert main([command, str(cfg)]) == 0
    return out.getvalue(), [str(w.message) for w in got if w.category is UserWarning]


def _told(cfg, start):
    """The warnings of ``cfg`` that begin with ``start``: the same from ``kelp info`` (one line
    each, no UserWarning) and from ``kelp run`` (one UserWarning each, no line); and the log of
    the run."""
    info, issued = _kelp("info", cfg)
    assert not [t for t in issued if t.startswith(start)], issued
    lines = [x.split("warning: ", 1)[1] for x in info.splitlines() if "warning: " in x]
    lines = [x for x in lines if x.startswith(start)]
    log, texts = _kelp("run", cfg)
    texts = [t for t in texts if t.startswith(start)]
    assert len(set(texts)) == len(texts) and texts == lines, (texts, lines)
    assert not any(t in log for t in texts)
    return texts, log


@pytest.fixture(scope="module")
def water(tmp_path_factory):
    """A 3-D box with a weak current, 24 h."""
    return oc.box(tmp_path_factory.mktemp("water"), hours=24)


def _drifters(folder, files, modules, *, z=20.0, n=4, n_steps=24, numerics=None, **kw):
    seeds = [(4.5 + 0.1 * i, 4.5, z, 0.0, 1000.0) for i in range(n)]
    return oc.spill_config(folder, files, seeds, None, others=modules, n_steps=n_steps,
                           numerics=numerics, **kw)


# --- a weight that decays only in the water ------------------------------------------------------

def test_weight_stands_still(water, tmp_path):
    """Eggs that float up from 20 m and stay at the surface: one warning at the start names the
    status, and the last line of the module counts the particles and their weight, the numbers of
    the last record.  With ``clamp_alive`` neither appears.  Mutants: the statuses of the run not
    read (always or never a warning) -> red; ``surfaced`` left out of the closing line -> red."""
    m0 = 5.0e-5
    cfg = _drifters(tmp_path / "float", water, {"bgc_traits": {"m0": m0}, "buoyancy": FLOATS})
    texts, log = _told(cfg, "modules.bgc_traits: a particle that becomes")
    assert len(texts) == 1 and texts[0].startswith(
        "modules.bgc_traits: a particle that becomes surfaced in this run keeps its weight")
    t = oc.arrays(cfg.parent / "out.nc")
    assert (t["status"][:, -1] == SURFACED).all()
    total = t["bgc_n"][:, -1].sum()
    assert total > 1.2 * 4000.0 * math.exp(-m0 * 24 * oc.DT)
    assert (f"bgc_traits: the weight of 4 of 4 particles stands still at the end (4 surfaced): "
            f"{total:.6g} of {total:.6g} individuals") in log
    right = {**FLOATS, "surface_outcome": "clamp_alive"}
    texts, log = _told(_drifters(tmp_path / "right", water,
                                 {"bgc_traits": {"m0": m0}, "buoyancy": right}),
                       "modules.bgc_traits: a particle that becomes")
    assert texts == [] and "stands still" not in log


def test_weight_stands_still_on_the_coast_and_the_bed(water, tmp_path):
    """``to_settled`` and beaching with resuspension are named too; beaching for good, where the
    particle's drift is over, is not.  Mutant: ``resuspension`` not read -> red."""
    for name, modules, beaching, words in (
            ("bed", {"buoyancy": _speed(1.0e-2, bed="to_settled")}, "never", ["settled"]),
            ("coast", {}, "auto", ["beached"]), ("ashore", {}, "never", [])):
        numerics = ({} if name == "bed" else
                    {"beaching": {"enabled": True, "criteria": ["depth"], "resuspension": beaching}})
        out, _ = _kelp("info", _drifters(tmp_path / name, water,
                                         {"bgc_traits": {"m0": 1e-5}, **modules},
                                         numerics=numerics))
        got = re.findall(r"warning: modules.bgc_traits: a particle that becomes (\w+) in", out)
        assert got == words, (name, out[-2000:])


# --- the time step of the oil --------------------------------------------------------------------

def test_oil_time_step(water, tmp_path):
    """The run closes with the smallest ``1/Q`` met, here that of an independent evaluation of
    the entrainment rate at the warmest and calmest state of the box within 2 %, beside ``dt``;
    a step above 0.3 of it is warned of with the step to take, and a run with that step is not;
    ``kelp info`` says nothing of it.  Mutants: the smallest rate in place of the largest -> red
    (a droplet's 0); the warning whatever the step -> red; no warning -> red."""
    from tests import _oil_reference as ref
    line = re.compile(r"oil: smallest time scale of the mixing into the water ([\d.]+) s; dt = "
                      r"([\d.]+) s, ([\d.]+) of it")
    oil = dict(oc_oil(), mu_pas=0.05)
    seeds = [(4.5 + 0.1 * i, 4.5, 0.0) for i in range(6)]
    rho_w = 1027.0
    wind = math.hypot(*oc.WIND)
    q = float(ref.entrainment_rate(np.array([SURFACED]), np.array([True]), rho_w,
                                            oil["rho_kgm3"], oil["mu_pas"], oil["sigma_ow"],
                                            oc.HS, oc.TP, wind)[0][0])
    step = None
    for dt in (600.0, None):
        dt = step if dt is None else dt
        n = 3 if step is None else 12
        cfg = oc.spill_config(tmp_path / f"dt{dt:g}", water, seeds, oil, n_steps=n,
                              aux=oc.streams(water, "atmos", "waves"), numerics={"dt": dt})
        assert "smallest time scale" not in _kelp("info", cfg)[0]
        log, texts = _kelp("run", cfg)
        got = line.search(log)
        assert abs(float(got[1]) * q - 1.0) < 0.02 and float(got[2]) == dt, (got, q)
        assert abs(float(got[3]) - dt * q) < 0.06
        texts = [t for t in texts if t.startswith("modules.oil: the time step is too long")]
        if step is None:
            assert len(texts) == 1 and "too much of it evaporates" in texts[0]
            step = float(re.search(r"valid: numerics.dt of ([\d.e+]+) s or less", texts[0])[1])
            assert abs(step * q - 0.3) < 0.02
            step = math.floor(step)
        else:
            assert texts == []


def test_oil_time_step_under_ice(water, tmp_path):
    """Ice damps the waves: the time scale of a slick is ``1 / (Q (1 - A))`` with the ice
    concentration ``A`` of the entrainment.  Under full ice no oil is mixed in, and neither the line
    nor the warning appears, also not for a slick that drifts out of the mesh; half covered the
    scale is twice that of open water.  Mutants: the rate without the ice -> red; a particle that
    leaves the mesh counted -> red."""
    line = re.compile(r"oil: smallest time scale of the mixing into the water ([\d.e+]+) s")
    seeds = [(4.5 + 0.1 * i, 4.5, 0.0) for i in range(6)]
    tau = {}
    for name, conc, u, dt in (("open", 0.0, 0.0, 600.0), ("half", 0.5, 0.0, 600.0),
                              ("full", 1.0, 0.0, 600.0), ("leaving", 1.0, 10.0, 3600.0)):
        folder = tmp_path / name
        ice = oc.add_ice(folder, water, conc, u, hours=12)
        ice["variables"]["conc"] = {"name": "a_ice", "units": "1"}
        cfg = oc.spill_config(folder, water, seeds, dict(oc_oil(), ice_ramp=True, ice_stream="ice"),
                              n_steps=6, numerics={"dt": dt},
                              aux={**oc.streams(water, "atmos", "waves"), "ice": ice})
        log, texts = _kelp("run", cfg)
        warned = [t for t in texts if t.startswith("modules.oil: the time step is too long")]
        status = oc.arrays(cfg.parent / "out.nc")["status"][:, -1]
        assert (status == OUTSIDE).any() == (name == "leaving"), (name, status)
        got = line.search(log)
        if conc == 1.0:
            assert got is None and warned == [] and "smallest time scale" not in log, (name, log)
        else:
            assert len(warned) == 1
            tau[name] = float(got[1])
    assert abs(tau["half"] / tau["open"] - 2.0) < 0.03, tau


def oc_oil():
    return {"rho_kgm3": 880.0, "mu_pas": 0.05, "sigma_ow": 0.022, "temp_var": "temp",
            "salt_var": "salt", "evaporation": "fingas_log", "pct_d": 18.0, "f_max": 0.6,
            "atmos_stream": "atmos", "waves_stream": "waves"}


# --- a stream smaller than the mesh --------------------------------------------------------------

@pytest.mark.parametrize("rotation", [None, "fesom2"])
def test_stream_smaller_than_the_mesh(rotation, tmp_path):
    """A wind file that ends in the middle of the ocean mesh: the block of the stream gives its
    area, the share of the mesh outside and the particles that start there; those are warned of;
    the end of the run counts the particles stopped at the edge (the one that starts outside and
    the one that drifts out), not the one that leaves the mesh, nor the one inside.  A file that
    covers the mesh says nothing.  Mutants: the closing count of every ``outside`` particle ->
    red (3); the seeds' positions in the frame of a rotated mesh not turned back -> red."""
    mesh = sd.fesom2_mesh(tmp_path / "data", lon0=-1.0, lat0=-1.0, nx=13, ny=9, step=0.25)
    times = sd.hourly(8)
    # the strip north of 0.75 N flows north, out of the mesh
    flow = sd.fesom2_flow(tmp_path / "data" / "uv.nc", mesh, times, 0.0,
                          lambda t, lon, lat: np.where(lat > 0.8, 1.0, 0.0))
    lat = np.arange(-2.0, 2.1, 0.5)
    small = sd.wind_file(tmp_path / "small.nc", times, 10.0, 0.0, lon=np.arange(-2.0, 0.6, 0.5),
                         lat=lat)
    full = sd.wind_file(tmp_path / "full.nc", times, 10.0, 0.0, lon=np.arange(-2.0, 3.1, 0.5),
                        lat=lat)
    modules = {"windage": {"stream": "atmos", "wind_factor": 0.1}}
    seeds = [(-0.5, 0.0), (0.48, 0.0), (1.5, 0.0), (-0.5, 0.99)]
    cfg = sd.config(tmp_path / "small", mesh, flow, modules=modules, n_steps=6, seeds=seeds,
                    rotation=rotation, streams={"atmos": sd.stream(small, sd.WIND_ROLES)})
    texts, log = _told(cfg, "data.aux_streams.atmos: ")
    assert texts == ["data.aux_streams.atmos: 1 of 4 particles start outside the area of the "
                     "stream (longitude -2 .. 0.5, latitude -2 .. 2); windage stops such a particle "
                     "in the first step that needs a value there (status 'outside'): take a forcing "
                     "file that covers the seeds"]
    area = ("    area:      longitude -2 .. 0.5, latitude -2 .. 2: smaller than the ocean mesh "
            "(46.2 % of the mesh nodes lie outside, 1 of 4 particles start outside); a particle "
            "that leaves the area is stopped by windage and gets the status 'outside'")
    assert area in log.splitlines() and area in _kelp("info", cfg)[0].splitlines()
    status = sd.traj(cfg.parent / "out.nc")["status"][:, -1]
    assert status.tolist() == [ALIVE, OUTSIDE, OUTSIDE, OUTSIDE]
    assert ("  Stream atmos:      2 of 4 particles were stopped because they left the area of the "
            "stream (longitude -2 .. 0.5, latitude -2 .. 2); their status is 'outside' although "
            "they are still inside the ocean mesh") in log.splitlines()
    log, texts = _kelp("run", sd.config(
        tmp_path / "full", mesh, flow, modules=modules, n_steps=12, rotation=rotation,
        seeds=[(-0.5, 0.0), (1.95, 0.0)], streams={"atmos": sd.stream(full, sd.WIND_ROLES)}))
    assert texts == [] and "area: " not in log and "Stream atmos:" not in log
    status = sd.traj(tmp_path / "full" / "out.nc")["status"][:, -1]
    assert status.tolist() == [ALIVE, OUTSIDE]     # the second one left the mesh itself


@pytest.mark.parametrize("rotation", [None, "fesom2"])
def test_missing_values_inside_the_area(rotation, tmp_path):
    """A particle stopped at a masked cell of the wind file is told apart from one that left its
    area, also on a rotated mesh.  Mutants: every stop booked as an area left -> red; the position
    taken in the frame of the rotated mesh -> red."""
    mesh = sd.fesom2_mesh(tmp_path / "data", lon0=-1.0, lat0=-1.0, nx=13, ny=9, step=0.25)
    times = sd.hourly(4)
    flow = sd.fesom2_flow(tmp_path / "data" / "uv.nc", mesh, times, 0.0, 0.0)
    wind = sd.wind_file(tmp_path / "hole.nc", times,
                        lambda t, lon, lat: np.where(lon > 0.9, np.nan, 10.0), 0.0,
                        lon=np.arange(-2.0, 3.1, 0.5), lat=np.arange(-2.0, 2.1, 0.5))
    log, _ = _kelp("run", sd.config(
        tmp_path / "run", mesh, flow, n_steps=2, seeds=[(-0.5, 0.0), (1.5, 0.0)],
        rotation=rotation,
        modules={"windage": {"stream": "atmos", "wind_factor": 0.03}},
        streams={"atmos": sd.stream(wind, sd.WIND_ROLES)}))
    assert ("  Stream atmos:      1 of 2 particles were stopped at a place where the stream has "
            "no value; their status is 'outside' although they are still inside the ocean mesh"
            ) in log.splitlines()


def _hole(folder, reader, times):
    """``(ocean, mesh section, wind stream, seeds)`` of a run on the mesh of ``reader`` with a wind
    file on the same mesh that has no value east of its middle; the second seed lies there."""
    wind = lambda t, lon, lat: np.where(lon > MIDDLE[reader], np.nan, 10.0)
    if reader == "fesom2":
        mesh = sd.fesom2_mesh(folder, lon0=-1.0, lat0=-1.0, nx=13, ny=9, step=0.25)
        flow = sd.fesom2_flow(folder / "uv.nc", mesh, times, 0.0, 0.0)
        path = sd.fesom2_flow(folder / "wind.nc", mesh, times, wind, 0.0)
        return flow, {"type": reader, "meshpath": str(mesh)}, sd.stream(
            path, {r: {"name": r[0], "units": "m s-1"} for r in ("u10", "v10")},
            reader=reader), [(-0.5, 0.0), (1.5, 0.0)]
    from tests.test_surface_drift_runs import NSIDE, _hp_block, _hp_store
    healpy = pytest.importorskip("healpy")
    still = np.full(12 * NSIDE ** 2, np.nan)
    still[_hp_block(10.0, 40.0, 4)] = 0.0
    lon, _lat = healpy.pix2ang(NSIDE, np.arange(still.size), nest=True, lonlat=True)
    flow = _hp_store(folder / "ocean.nc", {"uo": still, "vo": still}, times)
    path = _hp_store(folder / "wind.nc", {"u10": wind(0.0, lon, 0.0), "v10": 0.0}, times)
    return flow, {"type": reader, "meshpath": str(flow)}, sd.stream(
        path, sd.WIND_ROLES, reader=reader), [(8.5, 40.0), (20.0, 40.0)]


MIDDLE = {"fesom2": 0.9, "healpix": 11.0}


@pytest.mark.parametrize("reader", ["fesom2", "healpix"])
def test_missing_values_on_the_mesh_of_the_run(reader, tmp_path):
    """A wind file on the run's own mesh has no area to leave: a particle where it has no value is
    counted at a missing value, and the run comes to its end.  Mutant: the text of the area formed
    for every stream -> red (the run fails after its last step)."""
    times = sd.hourly(4)
    flow, mesh, stream, seeds = _hole(tmp_path / "data", reader, times)
    cfg = sd.config(tmp_path / "run", mesh["meshpath"], flow, n_steps=2, seeds=seeds,
                    modules={"windage": {"stream": "atmos", "wind_factor": 0.03}},
                    streams={"atmos": stream})

    def on_the_mesh(doc):
        doc["mesh"] = mesh
        if reader == "healpix":
            doc["mode"].update(var_u="uo", var_v="vo")
    oc.edit(cfg, on_the_mesh)
    assert "area: " not in _kelp("info", cfg)[0]
    log, _ = _kelp("run", cfg)
    assert ("  Stream atmos:      1 of 2 particles were stopped at a place where the stream has "
            "no value; their status is 'outside' although they are still inside the ocean mesh"
            ) in log.splitlines()
    assert "left the area" not in log
    assert sd.traj(cfg.parent / "out.nc")["status"][:, -1].tolist() == [ALIVE, OUTSIDE]


def test_a_stop_belongs_to_the_module_that_stops(tmp_path):
    """Wind and waves that end at different longitudes, the waves with ``on_missing``: a missing
    wave takes no part in the end of a particle under ``zero`` and does under ``fail``, where a
    particle outside both files counts for both and one outside the waves alone for them only.
    Mutants: every stream without a value booked, whichever module stopped the particle -> red;
    only the first module booked -> red."""
    mesh = sd.fesom2_mesh(tmp_path / "data", lon0=-1.0, lat0=-1.0, nx=13, ny=9, step=0.25)
    times = sd.hourly(4)
    flow = sd.fesom2_flow(tmp_path / "data" / "uv.nc", mesh, times, 0.0, 0.0)
    lat = np.arange(-2.0, 2.1, 0.5)
    wind = sd.wind_file(tmp_path / "wind.nc", times, 1.0, 0.0, lon=np.arange(-2.0, 1.1, 0.5),
                        lat=lat)
    waves = sd.wave_file(tmp_path / "waves.nc", times, 0.01, 0.0, lon=np.arange(-2.0, 0.1, 0.5),
                         lat=lat)
    streams = {"atmos": sd.stream(wind, sd.WIND_ROLES),
               "waves": sd.stream(waves, {"ust0": "ust0", "vst0": "vst0"})}
    seeds = [(-0.5, 0.0), (0.5, 0.0), (1.5, 0.0)]
    for on_missing, want, counts in (
            ("zero", [ALIVE, ALIVE, OUTSIDE], {"atmos": "1"}),
            ("fail", [ALIVE, OUTSIDE, OUTSIDE], {"atmos": "1", "waves": "2"})):
        cfg = sd.config(tmp_path / on_missing, mesh, flow, n_steps=2, seeds=seeds, streams=streams,
                        modules={"windage": {"stream": "atmos", "wind_factor": 0.03,
                                             "stokes_attribution": "fitted_without_stokes"},
                                 "stokes": {"stream": "waves", "on_missing": on_missing}})
        log, _ = _kelp("run", cfg)
        assert sd.traj(cfg.parent / "out.nc")["status"][:, -1].tolist() == want
        assert dict(re.findall(r"^  Stream (\w+): +(\d) of 3 particles were stopped because they "
                               r"left the area", log, re.M)) == counts, log


# --- a floating object that does not float --------------------------------------------------------

WINDAGE = {"windage": {"stream": "atmos", "wind_factor": 0.03}}
MIXING = {"diffusion": {"enabled": True, "az_enabled": True, "az_const": 1.0e-2}}
_REACH = "modules.windage: "


def test_windage_out_of_reach(water, tmp_path):
    """In 3-D the wind acts in the top 0.1 m: seeds below it, vertical mixing and, without
    mixing, seeds at the surface that nothing keeps there are warned of; with a rising
    ``buoyancy`` none is, nor is a 2-D run.  Mutants: the seeds' depth not read -> red; the
    check without its ``buoyancy`` exception -> red; a sinking ``buoyancy`` taken for one -> red."""
    aux = oc.streams(water, "atmos")
    rises = {"buoyancy": _speed(-0.05)}
    sinks = {"buoyancy": _speed(0.0005)}
    below = "modules.windage: 4 of 4 seeds lie below the reach of the wind"
    mixed = "modules.windage: the vertical diffusion mixes the particles down"
    leaves = "modules.windage: nothing keeps the particles at the surface"
    for name, z, more, numerics, want in (
            ("deep", 1.0, {}, None, [below]), ("mixed", 0.0, {}, MIXING, [mixed]),
            ("both", 1.0, sinks, MIXING, [below, mixed]), ("surface", 0.0, {}, None, [leaves]),
            ("held", 0.0, rises, None, []),
            ("floats", 1.0, rises, MIXING, [])):
        cfg = _drifters(tmp_path / name, water, {**WINDAGE, **more}, z=z, n_steps=2, aux=aux,
                        numerics=numerics)
        texts, _log = _told(cfg, _REACH)
        assert len(texts) == len(want), (name, texts)
        assert all(t.startswith(w) for t, w in zip(texts, want)), (name, texts)
    flat = oc.box(tmp_path / "flat_data", hours=3, three_d=False)
    cfg = _drifters(tmp_path / "flat", flat, WINDAGE, z=1.0, n_steps=2, aux=oc.streams(flat, "atmos"))
    assert _told(cfg, _REACH)[0] == []


def test_surfaced_for_good(water, tmp_path):
    """``to_surfaced`` without a way back in a run with vertical diffusion: one line says that
    the mixing no longer acts and names the setting; with ``reentrain``, with ``clamp_alive`` and
    without mixing it is not there; a settling law is not offered ``reentrain``.  Mutants: the
    line without the mixing test -> red; ``reentrain`` offered to the law -> red."""
    text = ("modules.buoyancy:  a particle that reaches the surface stays there for good: the "
            "vertical diffusion does not act on it any more; for an exchange with the water below: "
            "surface_outcome: clamp_alive")
    law = {"law": "stokes", "surface_outcome": "to_surfaced", "bed_outcome": "clamp_alive",
           "fixed_water": {"temp": 10.0, "salt": 35.0},
           "particle": {**{axis: {"source": "constant", "value": 1.0e-4} for axis in "abc"},
                        "rho_p": {"source": "constant", "value": 900.0}}}
    for name, buoyancy, numerics, end in (
            ("speed", FLOATS, MIXING, ", or reentrain"), ("law", law, MIXING, ""),
            ("back", {**FLOATS, "reentrain": {"tau": 3600.0, "depth": [1.0, 5.0]}}, MIXING, None),
            ("clamp", {**FLOATS, "surface_outcome": "clamp_alive"}, MIXING, None),
            ("still", FLOATS, None, None)):
        out, _ = _kelp("info", _drifters(tmp_path / name, water, {"buoyancy": buoyancy},
                                         numerics=numerics))
        got = [x.strip() for x in out.splitlines() if "stays there for good" in x]
        assert got == ([] if end is None else [text + end]), (name, got)


# --- each warning once ---------------------------------------------------------------------------

def test_unread_roles_told_once(tmp_path):
    """Three mapped variables no module reads: one sentence, once in ``kelp info`` and once in
    the run (they were told at every resolution of the configuration, one by one).  Mutant: the
    sentence left out -> red."""
    mesh = sd.fesom2_mesh(tmp_path / "data", lon0=-1.0, lat0=-1.0, nx=13, ny=9, step=0.25)
    times = sd.hourly(4)
    flow = sd.fesom2_flow(tmp_path / "data" / "uv.nc", mesh, times, 0.0, 0.0)
    waves = sd.wave_file(tmp_path / "waves.nc", times, 0.08, 0.06, 2.0, 6.0,
                         lon=np.arange(-2.0, 3.1, 0.5), lat=np.arange(-2.0, 2.1, 0.5))
    cfg = sd.config(tmp_path / "run", mesh, flow, modules={"stokes": {"stream": "waves"}},
                    n_steps=1, seeds=[(0.0, 0.0)], streams={"waves": sd.stream(
                        waves, {"ust0": "ust0", "vst0": "vst0", "hs": "hs", "tm01": "tm01"})})
    texts, _log = _told(cfg, "data.aux_streams.waves: ")
    assert texts == ["data.aux_streams.waves: no module reads the variables hs, tm01; they are "
                     "not opened"]


# --- ice that is not there -----------------------------------------------------------------------

def _ice_units(cfg, value):
    import yaml
    doc = yaml.safe_load(Path(cfg).read_text())
    roles = doc["data"]["aux_streams"]["ice"]["variables"]
    roles["conc"] = {"name": "a_ice", "units": value}
    Path(cfg).write_text(yaml.safe_dump(doc))
    return cfg


def test_run_without_any_ice(tmp_path):
    """A concentration that is 0 in every record of the file: refused, naming the setting that
    solves it; with the units declared the run is accepted and is the run without ice, in
    two-state mode (the stream) and in pure mode (``conc_units``; every particle ends there for
    want of ice).  Mutant: the declared units not passed to the decision -> red."""
    def case(name, **kw):
        return strip.strip_case(tmp_path / name, x0=600.0, n_steps=8, ocean_u=0.1, conc=0.0,
                                ice_u=0.1, **kw)
    with refusal(ValueError, match="no record with ice") as exc:
        _kelp("run", case("refused"))
    assert 'conc: {name: a_ice, units: "1"} (fraction) or "%"' in str(exc.value)
    for units, word in (("1", "fraction"), ("%", "percent")):
        cfg = _ice_units(case(f"declared_{word}"), units)
        assert "a_ice" in _kelp("info", cfg)[0]
        _kelp("run", cfg)
        t = sd.traj(cfg.parent / "out.nc")
        assert (t["status"] == ALIVE).all() and t["lon"][0, -1] > t["lon"][0, 0]
        assert sd.attrs(cfg.parent / "out.nc")["ice_conc_units_decision"].startswith(
            f"{word} (declared; no record of ")

    pure = dict(x0=600.0, n_steps=8, u=0.1, conc=0.0)
    with refusal(ValueError, match="no record with ice") as exc:
        _kelp("run", strip.pure_case(tmp_path / "pure_refused", **pure))
    assert 'valid: modules.sea_ice.conc_units: "1" (fraction) or "%"' in str(exc.value)
    cfg = strip.pure_case(tmp_path / "pure", module={"conc_units": "1"}, **pure)
    _kelp("run", cfg)
    assert (sd.traj(cfg.parent / "out.nc")["status"][:, -1] == 8).all()


def test_declared_units_against_the_attribute_without_ice(tmp_path):
    """A file without any ice whose ``units`` attribute contradicts the declared units: one
    sentence, that the declaration is taken; nothing is said of values, which decide nothing here.
    With ice in the file the values decide, and the old sentence stands.  Mutant: the sentence
    about the values whatever decided -> red."""
    import xarray as xr

    def percent(path):
        with xr.open_dataset(path, decode_times=False) as ds:
            ds = ds.load()
        ds["a_ice"].attrs["units"] = "%"
        ds.to_netcdf(path)

    def said(cfg, path):
        percent(cfg.parent / path)
        _, texts = _kelp("run", cfg)
        return [t for t in texts if "units" in t]

    def two_state(name, conc):
        return _ice_units(strip.strip_case(tmp_path / name, x0=600.0, n_steps=4, ocean_u=0.1,
                                           conc=conc, ice_u=0.1), "1")

    def pure(name, conc):
        return strip.pure_case(tmp_path / name, module={"conc_units": "1"}, x0=600.0, n_steps=4,
                               u=0.1, conc=conc)
    wins = ("data.aux_streams.ice: variables.conc: the units: entry '1' wins over the units "
            "attribute '%' of a_ice")
    values = "the units attribute '%' of a_ice disagrees with the values; using fraction (max 0.9"
    assert said(two_state("stream", 0.0), "ice.nc") == [wins]
    texts = said(two_state("stream_ice", 0.9), "ice.nc")
    assert len(texts) == 2 and wins in texts and any(t.startswith(values) for t in texts)
    cfg = pure("pure", 0.0)
    texts = said(cfg, "ocean.nc")
    assert len(texts) == 1 and texts[0].startswith(
        "the units attribute '%' of a_ice disagrees with modules.sea_ice.conc_units: '1'; using "
        "fraction (declared; no record of ") and "values" not in texts[0], texts
    texts = said(pure("pure_ice", 0.9), "ocean.nc")
    assert len(texts) == 1 and texts[0].startswith(values)
