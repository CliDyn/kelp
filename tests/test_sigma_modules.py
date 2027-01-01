"""Physics modules on sigma layers (``mesh.type: fvcom`` and ``fesomc``).

Over a flat bed and under a surface at rest, sigma layers are z-levels.  The first tests write one flow
twice, as FVCOM and as FESOM2 write it, and every module must give one answer: the modules on z-levels
have tests of their own.  The others have a slope and a tide, and the answer is worked out here.
Each test names the change of the source (mutant) that turns it red."""
from __future__ import annotations

import netCDF4
import numba
import numpy as np
import pytest
import xarray as xr
import yaml

from kelp import tracking
from kelp.backends.numba import driver_gen
from kelp.core.config import load_config
from kelp.core.particles import ParticleStatus
from tests import _surface_drift_synth as sd
from tests._fvcom_files import DT, M, SIGLEV, Case, write, write_fesomc

ALIVE, SURFACED, SETTLED = (int(ParticleStatus[n]) for n in ("ALIVE", "SURFACED", "SETTLED"))
#: the first record of the files of the model on the clock of the wind and wave files (s)
T0 = float((np.datetime64("2023-02-25") - np.datetime64("2005-01-01")) / np.timedelta64(1, "s"))
AREA = {"lon": np.array([-0.5, 0.0, 0.5]), "lat": np.array([-0.5, 0.0, 0.5])}
STAY = {"surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}
FLAT = 40.0
#: fields with one value per layer, from the surface down
LAYERS = {"temp": ([14.0, 11.0, 8.0, 5.0], "degC"), "salt": ([30.0, 31.0, 33.0, 34.0], "1"),
          "DIN": ([0.5, 2.0, 6.0, 12.0], "mmol m-3"), "DiaC": ([4.0, 3.0, 1.5, 0.5], "mmol m-3"),
          "NPPd3D": ([5.0, 2.0, 0.6, 0.1], "mmol m-3 d-1")}
U, V = np.array([0.20, 0.12, 0.06, 0.02]), np.array([-0.05, 0.0, 0.03, 0.04])


@pytest.fixture(scope="module", autouse=True)
def generated(tmp_path_factory):
    """One folder of generated drivers, run as plain Python: to compile those of all modules takes minutes."""
    def as_python(*args, build=driver_gen.build, **kw):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(numba.config, "DISABLE_JIT", True)
            return build(*args, **kw)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        patch.setattr(driver_gen, "build", as_python)
        yield


def _add_units(path, units):
    with netCDF4.Dataset(str(path), "a") as nc:
        for name, unit in units.items():
            nc[name].units = unit


@pytest.fixture(scope="module")
def twins(tmp_path_factory):
    """``{kind: the file of the mesh, the file of the flow}`` of one flow on sigma layers and on z-levels, and
    the wind and the waves of both."""
    folder = tmp_path_factory.mktemp("twins")
    n_t = 8
    per = lambda values: lambda x, y, s, t: values[int(np.argmin(np.abs(0.5 * (SIGLEV[:-1] + SIGLEV[1:]) - s)))] + 0 * x
    case = Case(bed=lambda x, y: FLAT + 0 * x, u=per(U), v=per(V), n_times=n_t)
    stack = lambda a, n: np.broadcast_to(np.asarray(a, float)[None, :, None], (n_t, 4, n)).copy()
    case.extra = {k: (("time", "siglay", "node"), stack(v, case.lon.size)) for k, (v, _) in LAYERS.items()}
    fvcom = write(folder / "fvcom.nc", case)
    _add_units(fvcom, {k: u for k, (_, u) in LAYERS.items()})
    mesh = sd.fesom2_mesh(folder, lon0=0.0, lat0=0.0, nx=9, ny=7, step=0.01, z_levels=-SIGLEV * FLAT)
    n = sd.mesh_points(mesh)[0].size
    rows = {"unod": stack(U, n), "vnod": stack(V, n), **{k: stack(v, n) for k, (v, _) in LAYERS.items()}}
    ds = xr.Dataset({**{k: (("time", "nz1", "nod2"), a) for k, a in rows.items()},
                     "w": (("time", "nz", "nod2"), np.zeros((n_t, 5, n))), "ssh": (("time", "nod2"), np.zeros((n_t, n)))},
                    coords=sd._time(T0 + DT * np.arange(n_t)))
    for k, (_, u) in LAYERS.items():
        ds[k].attrs["units"] = u
    ds.to_netcdf(folder / "fesom2.nc")
    t = T0 + 3 * DT * np.arange(4)
    sd.wind_file(folder / "wind.nc", t, 9.0, -4.0, **AREA)
    sd.wave_file(folder / "waves.nc", t, 0.08, 0.03, 2.5, 6.0, period_name="tp", **AREA)
    return {"fvcom": (fvcom, fvcom), "fesom2": (mesh, folder / "fesom2.nc"), "folder": folder}


def _streams(folder):
    waves = {"ust0": "ust0", "vst0": "vst0", "hs": "hs", "tp": "tp"}
    return {"atmos": sd.stream(folder / "wind.nc", sd.WIND_ROLES), "waves": sd.stream(folder / "waves.nc", waves)}


def _run(folder, tag, kind, mesh, data, seeds, modules, *, steps=12, dt=600.0, integrator="rk2", streams=None,
         three_d=True, mode=None, start=0, **numerics):
    """The run: every variable of its trajectory file."""
    np.savetxt(folder / f"{tag}.dat", np.asarray(seeds, float), fmt="%.17g")
    names = {"var_u": "unod", "var_v": "vnod", "var_w": "w", "var_eta": "ssh"} if kind == "fesom2" else {}
    doc = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d, **names, **(mode or {})},
           "numerics": {"dt": dt, "integrator": integrator, "temporal_interp": True, "w_interp": "barycentric",
                        "uv_interp": "barycentric" if kind == "fesom2" else "leastsq", **numerics},
           "mesh": {"type": kind, "meshpath": str(mesh)},
           "data": {"ncinput": str(data), "inicloud": f"{tag}.dat", "time_averaging": "instant",
                    "output_path": f"{tag}.nc"},
           "time": {"start_time_idx": start, "n_steps": steps}, "modules": modules}
    if streams:
        doc["data"]["aux_streams"] = streams
    path = folder / f"{tag}.yaml"
    path.write_text(yaml.safe_dump(doc))
    tracking.run_tracking(load_config(str(path)))
    with xr.open_dataset(folder / f"{tag}.nc", decode_times=False) as ds:
        return {k: ds[k].values for k in ds.variables}


OIL = {"rho_kgm3": 890.0, "mu_pas": 0.08, "sigma_ow": 0.025, "temp_var": "temp", "salt_var": "salt",
       "evaporation": "fingas_log", "pct_d": 20.0, "f_max": 0.4, "seed": 7, "atmos_stream": "atmos",
       "waves_stream": "waves", "entrainment": True}
FILM = {"r_pl": 1e-3, "rho_pl": 920.0, "a0": 5.1e11, "law": "dietrich1982", "growth": "npp", "collision_eff": 0.0,
        "algae_vars": ["DiaC"], "npp_vars": ["NPPd3D"], "npp_units": "mmol_m3_d", "temp_var": "temp",
        "salt_var": "salt", **STAY}
GROUPS = {
    "drift": {"windage": {"stream": "atmos", "wind_factor": 0.03, "depth": 10.0,
                          "stokes_attribution": "fitted_without_stokes"},
              "stokes": {"stream": "waves", "period_kind": "tp"}},
    "oil": {"oil": OIL},
    "cells": {"regulated_sinking": {"tau": 5.0, "w_max": 900.0, "din_var": "DIN", **STAY},
              "bgc_traits": {"m0": 2e-5, "q10": 2.0, "t_ref": 20.0, "temp_var": "temp"}},
    "film": {"biofouling": FILM}}


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
@pytest.mark.parametrize("group", list(GROUPS))
def test_the_answer_is_that_of_z_levels(twins, group):
    """Mutants: a depth of the profile as a share; ``layer_dz`` as a share; ``on_bed`` always 0; the samples of
    another layer."""
    rng = np.random.default_rng(3)
    n = 24
    seeds = np.column_stack([rng.uniform(0.02, 0.05, n), rng.uniform(0.025, 0.035, n),
                             np.zeros(n) if group == "oil" else np.r_[0.0, FLAT, rng.uniform(0.1, FLAT, n - 2)]])
    need = {"drift": ("atmos", "waves"), "oil": ("atmos", "waves")}.get(group, ())
    streams = {k: v for k, v in _streams(twins["folder"]).items() if k in need}
    out = {kind: _run(twins["folder"], f"{group}_{kind}", kind, *twins[kind], seeds, GROUPS[group], streams=streams,
                      z0b_min=0.0) for kind in ("fvcom", "fesom2")}
    a, b = out["fvcom"], out["fesom2"]
    np.testing.assert_array_equal(a["status"], b["status"])
    compared = 0
    for name in sorted(set(b) - {"time", "trajectory", "status"}):
        scale = {"lon": M, "lat": M}.get(name, 1.0)
        np.testing.assert_allclose(a[name] * scale, b[name] * scale, rtol=1e-7, atol=1e-5, err_msg=name)
        compared += 1
    assert compared > 6 and set(a) == set(b)
    if group == "cells":
        assert np.ptp(b["bgc_n"][:, -1]) > 0.01 and (b["z"][:, -1] - seeds[:, 2]).max() > 5.0
    if group == "film":
        assert np.ptp(b["bf_a"][:, -1]) > 0
    if group == "oil":
        assert {ALIVE, SURFACED} <= set(np.unique(b["status"]))
    if group == "drift":
        assert np.ptp(b["lon"][:, -1] - seeds[:, 0]) * M > 300.0


# ---------------------------------------------------------------------------
# a slope and a tide
# ---------------------------------------------------------------------------

#: a bed that falls to the east and a surface that rises by up to 3 m; linear in x, as the levels per node
#: below, so that the values between the nodes are those of the formulas
BED = lambda x: 12.0 + 400.0 * x
TIDE = lambda t: 3.0 * t / (3 * DT)
UNEVEN = lambda h: -np.array([[0.0], [0.1], [0.3], [0.6], [1.0]]) + np.array(
    [[0.0], [0.05], [0.1], [0.1], [0.0]]) * (h - 12.0) / 32.0


def _share(kind, number, x):
    """The share of the water above the layer number ``number`` at ``x``."""
    levels = -UNEVEN(BED(x))[:, 0] if kind == "levels_per_node" else -SIGLEV
    return np.interp(number, np.arange(5), levels)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("kind", ["fvcom", "levels_per_node", "fesomc", "fvcom_2d", "fesomc_2d"])
def test_wind_and_waves_over_a_slope_with_a_tide(tmp_path, kind):
    """No current: a particle goes along its layer, at the depth where the layer is at that instant and
    place.  The wind factor falls to 0 at 10 m, the Stokes speed as ``exp(-2 k z)``.
    Mutants: the depth of the start of the run; the depth over the water at rest; the profile of a 2-D run."""
    case = Case(nx=9, ny=7, bed=lambda x, y: BED(x), zeta=lambda x, y, t: TIDE(t) + 0 * x,
                u=lambda x, y, s, t: 0 * x, n_times=5,
                siglev=UNEVEN if kind == "levels_per_node" else SIGLEV)
    flat, name = kind.endswith("2d"), "fesomc" if kind.startswith("fesomc") else "fvcom"
    data = (write_fesomc if name == "fesomc" else write)(tmp_path / "flow.nc", case)
    t = T0 + 3 * DT * np.arange(3)
    sd.wind_file(tmp_path / "wind.nc", t, 9.0, 0.0, **AREA)
    sd.wave_file(tmp_path / "waves.nc", t, 0.1, 0.0, 2.5, 6.0, period_name="tp", **AREA)
    numbers = np.zeros(4) if flat else np.array([0.0, 0.5, 1.2, 2.1])
    x0 = np.array([0.015, 0.02, 0.025, 0.03])
    z0 = [_share(kind, n, x) * BED(x) for n, x in zip(numbers, x0)]
    modules = {"windage": {"stream": "atmos", "wind_factor": 0.02, "depth": 10.0,
                           "stokes_attribution": "fitted_without_stokes"},
               "stokes": {"stream": "waves", "period_kind": "tp", "profile": "monochromatic"}}
    out = _run(tmp_path, "run", name, data, data, np.column_stack([x0, np.full(4, 0.03), z0]), modules,
               steps=36, dt=300.0, three_d=not flat, streams=_streams(tmp_path), z0b_min=0.0)
    # Breivik et al. (2014), equations 8 and 35: the transport of the waves V = c 2 pi / T * hs^2 / 16, c = 0.86
    k = 0.1 / (2.0 * 0.86 * (2.0 * np.pi / 6.0) * 2.5 ** 2 / 16.0)
    x, dt = x0.copy(), 10.0

    def speed(x, t):
        if flat:
            return np.full(4, 0.18 + 0.1)
        z = np.array([_share(kind, n, a) * (BED(a) + TIDE(t)) for n, a in zip(numbers, x)])
        return 0.18 * np.clip(1.0 - z / 10.0, 0.0, None) + 0.1 * np.exp(-2.0 * k * z)
    scale = M * np.cos(np.deg2rad(0.03))
    for i in range(1080):
        mid = x + 0.5 * dt * speed(x, i * dt) / scale
        x = x + dt * speed(mid, (i + 0.5) * dt) / scale
    np.testing.assert_allclose((out["lon"][:, -1] - x) * M, 0.0, atol=0.05)
    assert (out["status"] == ALIVE).all() and (x - x0).max() * M > 2500.0
    if not flat:
        z = [_share(kind, n, a) * (BED(a) + TIDE(3 * DT)) for n, a in zip(numbers, x)]
        np.testing.assert_allclose(out["z"][:, -1], z, atol=2e-3)


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
@pytest.mark.parametrize("kind", ["fvcom", "fesomc"])
def test_a_particle_on_the_bed_stays_on_it_under_a_tide(tmp_path, kind):
    """Heavy spheres go along a sloping bed while the surface rises and falls: on the bed the film only
    decays, ``A = A0 exp(-(m_a + r20 q10^((T - 20) / 10)) t)``.  One that starts 1 cm above it grows in
    the first step.  Mutants: ``on_bed`` always 0; the bed of the water at rest; a band of 2 cm at the bed."""
    case = Case(nx=9, ny=7, bed=lambda x, y: BED(x), n_times=5, u=lambda x, y, s, t: 0.05 + 0 * x,
                zeta=lambda x, y, t: 1.5 * np.sin(2 * np.pi * t / (4 * DT)) + 0 * x)
    dims = ("time", "siglay", "node") if kind == "fvcom" else ("time", "sigmam1", "node")
    shape = (5, 4, case.lon.size)
    values = {"temp": 12.0, "salt": 33.0, "DiaC": 3.0, "NPPd3D": 9.0}
    data = (write_fesomc if kind == "fesomc" else write)(tmp_path / "flow.nc", case)
    with netCDF4.Dataset(str(data), "a") as nc:
        for name, value in values.items():
            nc.createVariable(name, "f8", dims)[:] = np.full(shape, value)
            nc[name].units = LAYERS[name][1]
    x0 = np.array([0.015, 0.03, 0.045, 0.02])
    z0 = BED(x0) - 0.1 - np.array([0.0, 0.0, 0.0, 0.01])
    out = _run(tmp_path, "run", kind, data, data, np.column_stack([x0, np.full(4, 0.03), z0]),
               {"biofouling": {**FILM, "rho_pl": 1400.0}}, steps=36, dt=300.0)
    t = 300.0 * np.arange(1, 37)
    decay = np.exp(-(0.39 + 0.1 * 2.0 ** (-0.8)) / 86400.0 * t)
    np.testing.assert_allclose(out["bf_a"][:3] / FILM["a0"], np.tile(decay, (3, 1)), rtol=1e-6)
    assert out["bf_a"][3, 0] / FILM["a0"] > 1.0
    assert np.ptp(out["z"][0]) > 1.5 and (out["status"] == ALIVE).all()
