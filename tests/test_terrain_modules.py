"""Physics modules, beaching and fields of ``A_z`` on layers that follow the bottom.

The grids, their files and the reader are those of ``tests/_terrain_case.py``.  The answers are
worked out here from the thickness of the layers at rest and the stretch ``J`` of the column at the
instant, with none of the functions of the package.  The tides go from ``J = 0.5`` to 1.4, as in
shallow tidal water.  Each test names the change of the source (mutant) that turns it red."""
import numba
import numpy as np
import pytest
import xarray as xr
import yaml

from kelp import readers
from kelp.api import seawater
from kelp.backends.numba import driver_gen
from kelp.core.particles import ParticleStatus
from kelp.numerics.side_velocity import BED_GAP
from kelp.writers import load_trajectories
from kelp.numerics.diffusion import _loop_az_kick_sub_steps
from tests._info_refusal import refusal
from tests import _oil_reference as oil_ref, _surface_drift_synth as sd
from tests._shelf_case import kelp
from tests._terrain_case import DECLARATION, D, M, TerrainReader, grid, mesh_of, write

ALIVE, SURFACED, SETTLED, OUTSIDE, BEACHED = (
    int(ParticleStatus[n]) for n in ("ALIVE", "SURFACED", "SETTLED", "OUTSIDE", "BEACHED"))
K, HOUR, DAY = 5, 3600.0, 86400.0
#: a sill in the middle of a channel of 24 x 6 cells (m)
SILL = np.broadcast_to(100.0 - 60.0 * np.exp(-((np.arange(24) - 11.5) / 4.0) ** 2), (6, 24))
STAY = {"surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}
#: a grain whose speed follows from the water around it, about 2.3 mm/s
GRAIN = {"a": 1.45e-4, "b": 1.45e-4, "c": 1.45e-4, "rho_p": 1300.0}


@pytest.fixture(scope="module", autouse=True)
def slope(tmp_path_factory):
    """The reader, and one folder of generated drivers for the module."""
    readers.register("slope", DECLARATION)(TerrainReader)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        yield
    del readers._READERS["slope"], readers._DECLARATIONS["slope"]


@pytest.fixture
def plain_drivers(monkeypatch):
    """The generated drivers run as plain Python: to compile those of all modules takes a minute."""
    def as_python(*args, build=driver_gen.build, **kw):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(numba.config, "DISABLE_JIT", True)
            return build(*args, **kw)
    monkeypatch.setattr(driver_gen, "build", as_python)


def _path(folder, seeds, tag, *, steps, dt, integrator="rk4", **sections):
    np.savetxt(folder / f"{tag}.dat", seeds, fmt="%.17g")
    raw = {"mode": {"Fdrift2D": False, "Fdrift3D": True},
           "numerics": {"dt": dt, "integrator": integrator, "temporal_interp": True},
           "mesh": {"type": "slope", "meshpath": str(folder / "grid.nc")},
           "data": {"ncinput": str(folder / "data.nc"), "inicloud": f"{tag}.dat",
                    "time_averaging": "instant", "output_path": f"{tag}.nc"},
           "time": {"start_date": "2020-01-01T00:00", "n_steps": steps}}
    for name, block in sections.items():
        raw[name] = {**raw.get(name, {}), **block}
    path = folder / f"{tag}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def _run(folder, seeds, tag="run", **kw):
    """The run: ``lon``, ``lat`` and ``z`` with the release first, everything else as it is stored."""
    path = _path(folder, seeds, tag, **kw)
    ran = kelp("run", path)
    assert ran.code == 0, ran
    out = dict(load_trajectories(str(path.with_suffix(".nc"))))
    for name, a in zip(("lon", "lat", "z"), np.asarray(seeds, float).T):
        out[name] = np.column_stack([a, out[name]])
    return out


# ---------------------------------------------------------------------------
# a current over a sill, under a tide
# ---------------------------------------------------------------------------

#: records every three hours and the stretch of all columns in them
TIDE, EVERY = np.array([1.0, 0.5, 1.4, 0.8, 1.2]), 3 * HOUR
#: transport per metre of width (m2/s), the same at every side at every time
Q = 40.0


def _depth(x):
    """Depth of the water at rest at ``x`` cells east of the origin of the channel."""
    return SILL[0][np.clip((np.asarray(x)).astype(int) - 1, 0, 23)]


@pytest.fixture(scope="module")
def channel(tmp_path_factory):
    """Layers that are the same parts of every column, and a transport spread evenly over the depth:
    no water passes an interface, so on every metre of its way a grain sinks through the part
    ``w / Q`` of the column, whatever the depth and the stretch of the moment."""
    folder, g = tmp_path_factory.mktemp("channel"), grid(SILL, hc=0.0)
    open_u = g.wet & np.roll(g.wet, 1, axis=1)
    u = np.where(open_u, Q / g.h_u.sum(axis=0), 0.0) * np.ones((K, 1, 1))
    u = u / TIDE[:, None, None, None]
    write(folder, g, u, 0.0 * u, stretch=TIDE[:, None, None] * np.ones(g.wet.shape), seconds=EVERY)
    return folder


@pytest.mark.parametrize("ends", ["settled", "held"])
def test_a_grain_meets_the_bed_of_the_moment(channel, ends):
    """Six grains, three heavy and three light, from the hand: the way until the bed is
    ``(1 - p) Q / w`` (``p`` the part of the column above the start), until the surface ``p Q / w``,
    wherever that lies on the sill; the clock is ``integral(H dx) / Q = integral(dt / J)``.
    What has settled stays at its place and goes up and down with the floor, ``J H``; what is held
    at the bed goes on with the bottom current, up the sill and down again.
    Mutants: the bed at rest; the floor of the nominal axis."""
    w, dt, steps = 0.004, 60.0, 540
    p = np.array([0.2, 0.5, 0.8, 0.2, 0.5, 0.7])
    x0 = np.array([3.2, 4.5, 5.6, 5.2, 4.5, 2.7])
    sinks = np.arange(6) < 3
    seeds = np.column_stack([x0 * D, np.full(6, -0.5 * D), p * _depth(x0), np.zeros((6, 3)),
                             np.where(sinks, w, -w)])
    out = _run(channel, seeds, ends, steps=steps, dt=dt, modules={"buoyancy": {
        "w_sink": {"source": "seed_column", "column": 7}, "surface_outcome": "to_surfaced",
        "bed_outcome": "to_settled" if ends == "settled" else "clamp_alive"}})
    x, z, status = out["lon"] / D, out["z"], out["status"]
    t = np.arange(steps + 1) * dt
    J = np.interp(t, np.arange(5) * EVERY, TIDE)
    clock = np.r_[0.0, np.cumsum(0.5 * (1.0 / J[1:] + 1.0 / J[:-1])) * dt]
    edges, along = np.arange(1, 26), np.r_[0.0, np.cumsum(SILL[0] * M / Q)]
    way = np.where(sinks, 1.0 - p, p) * Q / w / M                # cells
    for i in range(6):
        there = np.interp(x0[i] + way[i], edges, along) - np.interp(x0[i], edges, along)
        first = int(np.argmax(status[i] != ALIVE)) if ends == "settled" or not sinks[i] else None
        if first is not None:
            assert abs(np.interp((first + 1) * dt, t, clock) - there) < 0.01 * there + 2 * dt
        if sinks[i] and ends == "settled":
            assert status[i, -1] == SETTLED and (x[i, first + 1:] == x[i, first + 1]).all()
            assert abs(x[i, -1] - x0[i] - way[i]) < 1.5 * (x[i, first] - x[i, first - 1])     # one step
            moves, on_bed = clock <= there, np.arange(steps + 1) > first
        else:
            assert (status[i] == ALIVE).all() if sinks[i] else status[i, -1] == SURFACED
            moves, on_bed = np.ones(steps + 1, bool), clock > there + 2 * dt
        # the way of the water of every layer, before and after the contact
        gone = np.interp(x[i], edges, along) - np.interp(x0[i], edges, along)
        np.testing.assert_allclose(gone[moves], clock[moves], atol=0.01 * clock[-1])
        end = J * _depth(x[i]) - BED_GAP if sinks[i] else 0.0 * J
        assert on_bed.sum() > 100
        np.testing.assert_allclose(z[i, on_bed], end[on_bed], atol=1e-9)
        assert (np.abs(z[i, ~on_bed] - end[~on_bed])[:-4] > 1e-3).all()
    if ends == "held":      # over the top of the sill and down behind it
        assert (np.ptp(_depth(x[:3, -300:]), axis=1) > 20.0).all()


# ---------------------------------------------------------------------------
# still water over an uneven bottom, under a tide
# ---------------------------------------------------------------------------

UNITS = {"temp": "degC", "salt": "psu", "DIN": "mmol/m3", "DiaC": "mmol/m3", "NPPd3D": "mmol m-3 d-1"}
RANGES = {"temp": (2.0, 28.0), "salt": (20.0, 36.0), "DIN": (0.0, 15.0), "DiaC": (1.0, 3.0),
          "NPPd3D": (0.2, 3.0)}


class Bay:
    """8 x 9 cells 6 to 70 m deep, every one with a tide and with scalars of its own in every
    layer.  The water does not move but with its layers, so a particle that nothing else moves
    stays in its cell and keeps its part of the column."""

    def __init__(self, folder, records=4, every=2 * HOUR):
        rng = np.random.default_rng(3)
        self.folder, self.every = folder, every
        self.h = rng.uniform(6.0, 70.0, (8, 9))
        self.g = g = grid(self.h)
        self.J = np.where(g.wet, rng.uniform(0.5, 1.4, (records,) + g.wet.shape), 1.0)
        self.values = {n: rng.uniform(*r, (records,) + g.h_u.shape) for n, r in RANGES.items()}
        zero = np.zeros((records,) + g.h_u.shape)
        write(folder, g, zero, zero, stretch=self.J, seconds=every, units=UNITS, **self.values)
        self.south = -D * g.wet.shape[0] / 2

    def seeds(self, n, seed=5, part=(0.02, 0.98)):
        """Positions in the wet cells and depths, parts of the column of the first record."""
        rng = np.random.default_rng(seed)
        j, i = rng.integers(0, 8, n), rng.integers(0, 9, n)
        lon = (1 + i + rng.uniform(0.2, 0.8, n)) * D
        lat = self.south + (1 + j + rng.uniform(0.2, 0.8, n)) * D
        return np.column_stack([lon, lat, rng.uniform(*part, n) * self.J[0, j + 1, i + 1] * self.h[j, i]])

    def cells(self, lon, lat):
        return np.floor((lat - self.south) / D).astype(int), np.floor(lon / D).astype(int)

    def stretch(self, lon, lat, t):
        """``J`` at the positions ``(n, times)`` at the times ``t``."""
        k = np.minimum((t / self.every).astype(int), len(self.J) - 2)
        a, (j, i) = t / self.every - k, self.cells(lon, lat)
        return (1.0 - a) * self.J[k, j, i] + a * self.J[k + 1, j, i]

    def floor(self, lon, lat):
        """The depth of the water at rest."""
        return self.g.cell_h[(slice(None), *self.cells(lon, lat))].sum(axis=0)

    def layer(self, lon, lat, z, t):
        """The layer that holds ``z`` at the times ``t`` and its thickness then."""
        J, thick = self.stretch(lon, lat, t), self.g.cell_h[(slice(None), *self.cells(lon, lat))]
        k = np.minimum((J * np.cumsum(thick, axis=0) <= z).sum(axis=0), K - 1)
        return k, J * np.take_along_axis(thick, k[None], axis=0)[0]

    def sample(self, name, lon, lat, z, t):
        """The scalar at the depth ``z``: linear between the centres of the layers of the cell as
        they lie at the time ``t``, and in time between the records."""
        J, (j, i) = self.stretch(lon, lat, t), self.cells(lon, lat)
        out = np.empty(np.shape(z))
        for at in np.ndindex(out.shape):
            column = (slice(None), j[at], i[at])
            thick = J[at] * self.g.cell_h[column]
            k = min(int(t[at[1]] / self.every), len(self.J) - 2)
            a = t[at[1]] / self.every - k
            f = (1.0 - a) * self.values[name][k][column] + a * self.values[name][k + 1][column]
            out[at] = np.interp(z[at], np.cumsum(thick) - 0.5 * thick, f)
        return out


@pytest.fixture(scope="module")
def bay(tmp_path_factory):
    return Bay(tmp_path_factory.mktemp("bay"))


def _track(bay, tag, modules, n=60, *, steps=18, dt=1200.0, part=(0.02, 0.98), **kw):
    """A run in the bay: the output, the times, ``J`` at them and the bed a module holds a particle at."""
    out = _run(bay.folder, bay.seeds(n, part=part), tag, steps=steps, dt=dt, modules=modules, **kw)
    t = np.arange(steps + 1) * dt
    J = bay.stretch(out["lon"], out["lat"], t)
    return out, t, J, J * bay.floor(out["lon"], out["lat"]) - BED_GAP


def _once(bay, tag, name):
    """A variable with one number for every particle."""
    with xr.open_dataset(bay.folder / f"{tag}.nc", decode_times=False) as ds:
        return ds[name].values


def test_a_law_reads_the_layer_it_is_in(bay):
    """The way of every grain in every step: with its layer, and by Stokes' law in the water at its
    depth at the start of the step, down to the bed at the end.  The counter of the law takes the
    thickness of the layer in that cell at that time.
    Mutants: the samples, the layer of ``module_layer`` or its thickness at rest."""
    law = {"law": "stokes", "temp_var": "temp", "salt_var": "salt",
           "particle": {k: {"source": "constant", "value": v} for k, v in GRAIN.items()}, **STAY}
    out, t, J, bed = _track(bay, "law", {"buoyancy": law})
    at = [a[:, :-1] for a in (out["lon"], out["lat"], out["z"])]
    temp, salt = (bay.sample(n, *at, t[:-1]) for n in ("temp", "salt"))
    rho, nu = np.vectorize(seawater.state)(temp, salt, at[2], 0.0)
    way = (GRAIN["rho_p"] - rho) / rho * 9.81 * GRAIN["a"] ** 2 / (18.0 * nu) * 1200.0
    want = at[2] * J[:, 1:] / J[:, :-1] + way
    low = want > bed[:, 1:]
    assert low.sum() > 200 and (~low).sum() > 200 and np.ptp(way) > 1.0
    np.testing.assert_allclose(out["z"][:, 1:], np.minimum(want, bed[:, 1:]), rtol=1e-9)
    thick = bay.layer(*at, t[:-1])[1]
    crossed = np.abs(way) > 0.5 * thick
    assert 100 < crossed.sum() < crossed.size - 100
    np.testing.assert_array_equal(_once(bay, "law", "buoyancy_layer_cross_steps"), crossed.sum(axis=1))


def test_a_swimmer_keeps_its_band_in_metres(bay):
    """The band is 10 to 20 m below the surface of the moment; where the water is shallower the
    swimmer goes to the bed and stays there.
    Mutant: the bed at rest."""
    swim = {"rule": "fixed_band", "w_down": 0.02, "w_up": 0.02, "band": [10.0, 20.0]}
    out, t, J, bed = _track(bay, "swim", {"dvm": swim})
    z, top, low = out["z"][:, 1:], np.minimum(10.0, bed[:, 1:]), np.minimum(20.0, bed[:, 1:])
    ride = out["z"][:, :-1] * J[:, 1:] / J[:, :-1]
    want = np.where(ride < top, np.minimum(ride + 24.0, top), np.maximum(ride - 24.0, low))
    want = np.where((ride >= top) & (ride <= low), ride, want)
    assert (want != ride).sum() > 200 and (low < 15.0).sum() > 50
    np.testing.assert_allclose(z, want, rtol=1e-9)


@pytest.mark.filterwarnings("ignore:.*biofilm-depth coupling")
def test_growth_loss_and_regulation_follow_the_layer(bay, plain_drivers):
    """Sinking phytoplankton with a mortality, then fouled plastic: every step from the nitrate, the
    temperature and the production at the depth of its start.  On the bed the biofilm is only lost.
    Mutants: the samples at rest; ``on_bed`` with the bed at rest."""
    dt = 1200.0
    out, t, J, bed = _track(bay, "cells", {
        "regulated_sinking": {"tau": 5.0, "w_max": 900.0, **STAY},
        "bgc_traits": {"m0": 2e-5, "q10": 2.0, "t_ref": 20.0, "temp_var": "temp"}})
    at = [a[:, :-1] for a in (out["lon"], out["lat"], out["z"])]
    target = 1.95 / (1.95 + bay.sample("DIN", *at, t[:-1]))
    index = np.zeros((60, 19))
    for k in range(18):
        index[:, k + 1] = target[:, k] + (index[:, k] - target[:, k]) * np.exp(-dt / (5.0 * HOUR))
    np.testing.assert_allclose(out["rs_s"], index[:, 1:], rtol=1e-9)
    ride = at[2] * J[:, 1:] / J[:, :-1]
    want = np.minimum(ride + 900.0 / DAY * index[:, 1:] * dt, bed[:, 1:])
    np.testing.assert_allclose(out["z"][:, 1:], want, rtol=1e-9)
    temp = bay.sample("temp", *at, t[:-1])
    left = np.cumprod(np.exp(-2e-5 * 2.0 ** ((temp - 20.0) / 10.0) * dt), axis=1)
    np.testing.assert_allclose(out["bgc_n"], left, rtol=1e-9)

    out, t, J, bed = _track(bay, "film", {"biofouling": {
        "r_pl": 1e-3, "rho_pl": 920.0, "a0": 5.1e11, "law": "dietrich1982", "growth": "npp",
        "collision_eff": 0.0, "algae_vars": ["DiaC"], "npp_vars": ["NPPd3D"],
        "npp_units": "mmol_m3_d", **STAY}}, part=(0.6, 0.999))
    at = [a[:, :-1] for a in (out["lon"], out["lat"], out["z"])]
    np.testing.assert_allclose(out["z"][:, 1:], np.clip(at[2] * J[:, 1:] / J[:, :-1] + out["bf_w"] * dt,
                                                        0.0, bed[:, 1:]), rtol=1e-9, atol=1e-12)
    temp, npp, algae = (bay.sample(n, *at, t[:-1]) for n in ("temp", "NPPd3D", "DiaC"))
    lies = np.isclose(at[2], bed[:, :-1], rtol=0, atol=1e-9)
    assert lies.sum() > 100 and (~lies).sum() > 100
    rate = np.where(lies, 0.0, np.minimum(npp / algae, 1.85)) - 0.39 - 0.1 * 2.0 ** ((temp - 20.0) / 10.0)
    np.testing.assert_allclose(np.log(out["bf_a"][:, 1:] / out["bf_a"][:, :-1]), rate[:, 1:] * dt / DAY,
                               atol=1e-9)


# ---------------------------------------------------------------------------
# wind, waves, oil, ice, the coast
# ---------------------------------------------------------------------------

#: the start of the files of the bay on the clock of the wind files (s)
T0 = float((np.datetime64("2020-01-01") - np.datetime64("2005-01-01")) / np.timedelta64(1, "s"))
AREA = {"lon": np.array([-0.5, 0.0, 0.5]), "lat": np.array([-0.5, 0.0, 0.5])}


def _forced(bay, tag, wind, waves):
    """The section ``data`` with the streams ``atmos`` and ``waves``."""
    t = T0 + 6 * HOUR * np.arange(3)
    sd.wind_file(bay.folder / f"{tag}_wind.nc", t, *wind, **AREA)
    sd.wave_file(bay.folder / f"{tag}_waves.nc", t, *waves, **AREA)
    return {"aux_streams": {"atmos": sd.stream(bay.folder / f"{tag}_wind.nc", sd.WIND_ROLES),
                            "waves": sd.stream(bay.folder / f"{tag}_waves.nc", sd.WAVE_ROLES)}}


@pytest.mark.parametrize("resuspension", ["never", "auto"])
def test_wind_and_waves_push_by_the_depth_in_metres(bay, resuspension):
    """The wind pushes east down to 10 m, less with the depth, the waves north with the
    exponential profile; both by the depth below the surface of the moment, which the tide changes.
    Who comes to the coast strands where its step began and goes up and down with its layer.
    Mutants: a depth that is off by a factor; the depth of a stranded particle left as it was."""
    more = _forced(bay, resuspension, (6.0, 0.0), (0.0, 0.06, 2.0, 6.0))
    out, t, J, _ = _track(bay, resuspension, {
        "windage": {"stream": "atmos", "wind_factor": 0.03, "depth": 10.0,
                    "stokes_attribution": "fitted_without_stokes"},
        "stokes": {"stream": "waves", "profile": "monochromatic"}},
        part=(0.0, 0.5), integrator="euler", data=more,
        numerics={"beaching": {"enabled": True, "criteria": ["on_failure"], "min_wet_steps": 1,
                               "resuspension": resuspension}})
    z, status = out["z"], out["status"]
    x, y = out["lon"] * 111120.0, out["lat"] * 111120.0
    east = 0.18 * np.clip(1.0 - z[:, :-1] / 10.0, 0.0, 1.0) * 1200.0
    k = 0.06 / (2.0 * 0.86 * 2.0 * np.pi / 6.0 * 4.0 / 16.0)
    north = 0.06 * np.exp(-2.0 * k * z[:, :-1]) * 1200.0
    walls = 10 * M, (bay.south / D + 9) * M
    ends = (x[:, :-1] + east > walls[0]) | (y[:, :-1] + north > walls[1])
    held = status == BEACHED
    assert 5 <= ends.any(axis=1).sum() < 55 and np.isin(status, (ALIVE, BEACHED)).all()
    if resuspension == "never":
        np.testing.assert_array_equal(held, np.logical_or.accumulate(ends, axis=1))
    else:
        assert not held.any()
    stays = ends if resuspension == "auto" else held
    np.testing.assert_allclose(np.diff(x), np.where(stays, 0.0, east), atol=1e-4)
    np.testing.assert_allclose(np.diff(y), np.where(stays, 0.0, north), atol=1e-2)
    same = (np.diff(np.stack(bay.cells(out["lon"], out["lat"]))) == 0).all(axis=0)
    ride = z[:, :-1] * J[:, 1:] / J[:, :-1]
    assert (same & stays).sum() > 20 and np.ptp((ride - z[:, :-1])[stays]) > 0.3
    np.testing.assert_allclose(z[:, 1:][same], ride[same], rtol=1e-9, atol=1e-12)


def test_droplets_between_the_surface_and_the_bed(bay, plain_drivers):
    """Waves of 6 m throw the slick down to 6.9 to 11.1 m, in shallower water to the bed of that
    moment; the droplets rise in the water of their layer and come back to the surface.
    Mutants: the bed at rest under the waves; the samples at rest."""
    more = _forced(bay, "oil", (6.0, 0.0), (0.0, 0.0, 6.0, 8.0))
    del more["aux_streams"]["waves"]["variables"]["tm01"]
    ds = xr.load_dataset(bay.folder / "oil_waves.nc")
    ds["tp"] = ds["tm01"]
    ds.to_netcdf(bay.folder / "oil_waves_tp.nc")
    more["aux_streams"]["waves"] = sd.stream(bay.folder / "oil_waves_tp.nc", {"hs": "hs", "tp": "tp"})
    oil = {"rho_kgm3": 890.0, "mu_pas": 0.08, "sigma_ow": 0.025, "temp_var": "temp", "salt_var": "salt",
           "evaporation": "none", "seed": 7, "atmos_stream": "atmos", "waves_stream": "waves",
           "entrainment": True}
    seeds, steps, dt = bay.seeds(300), 24, 900.0
    seeds = seeds[np.argsort(bay.floor(*seeds[:, :2].T))[:80]]
    seeds[:, 2] = 0.0
    out = _run(bay.folder, seeds, "oil", steps=steps, dt=dt, modules={"oil": oil}, data=more)
    t = np.arange(steps + 1) * dt
    J, z, status = bay.stretch(out["lon"], out["lat"], t), out["z"], out["status"]
    bed = J * bay.floor(out["lon"], out["lat"]) - BED_GAP
    at = [a[:, :-1] for a in (out["lon"], out["lat"], z)]
    _, _, rho_w, nu = oil_ref.water_state(bay.sample("temp", *at, t[:-1]), bay.sample("salt", *at, t[:-1]),
                                          at[2], "eos80", 0.0)
    before = np.column_stack([np.full(80, SURFACED), status[:, :-1]])
    fresh = (before == SURFACED) & (status == ALIVE)
    pid, step = np.mgrid[:80, :steps]
    _, depth = oil_ref.entrain_draw(7, 0, pid, step, 1.0, 6.0, 0.0, bed[:, 1:])
    assert (fresh & (bed[:, 1:] < 6.9)).sum() > 10 and (fresh & (bed[:, 1:] > 11.1)).sum() > 50
    np.testing.assert_allclose(z[:, 1:][fresh], depth[fresh], rtol=1e-9)
    old = (before == ALIVE) & (status == ALIVE)
    rise = oil_ref.w_rise_tkalich(np.column_stack([np.zeros(80), out["oil_d"][:, :-1]]), 890.0, rho_w, nu)
    want = np.minimum(at[2] * J[:, 1:] / J[:, :-1], bed[:, 1:]) + rise * dt
    same = (np.diff(np.stack(bay.cells(out["lon"], out["lat"]))) == 0).all(axis=0)
    back = (before == ALIVE) & (status == SURFACED)
    assert (old & same).sum() > 100 and back.sum() > 20
    np.testing.assert_allclose(z[:, 1:][old & same], want[old & same], rtol=1e-8)
    assert (want[back] <= 1e-9).all() and not z[:, 1:][status == SURFACED].any()


ICE = {"mode": "two_state", "stream": "ice", "z_entrain": 20.0, "H_entrain": 45.0, "z_release": 18.0}


BERG = {**{n: {"source": "seed_column", "column": k} for n, k in (
    ("length_m", 7), ("width_m", 8), ("thickness_m", 9))},
    "current": "draft_mean", "decay": False, "atmos_stream": "atmos",
    "lock": False}


@pytest.fixture(scope="module")
def ice(bay):
    """Ice that goes east at 0.05 m/s for four hours, then melts: the section ``data``."""
    wet, n = bay.g.wet, 4
    side = np.where(wet & np.roll(wet, 1, axis=1), 0.05, 0.0)
    conc = np.where(wet, np.array([0.9, 0.9, 0.02, 0.02])[:, None, None], 0.0)
    time = np.datetime64("2020-01-01", "ns") + np.arange(n) * np.timedelta64(2, "h")
    xr.Dataset({"siu": (("time", "y", "x"), np.repeat(side[None], n, 0), {"units": "m s-1"}),
                "siv": (("time", "y", "x"), np.zeros((n, *wet.shape)), {"units": "m s-1"}),
                "siconc": (("time", "y", "x"), conc, {"units": "1"})},
               coords={"time": time}).to_netcdf(bay.folder / "ice.nc")
    return {"aux_streams": {"ice": sd.stream(bay.folder / "ice.nc", {
        "u": "siu", "v": "siv", "conc": "siconc"}, reader="slope")}}


def test_into_the_ice_and_out_of_it(bay, ice):
    """Water that lies less than 20 m deep at the end of a step, over a floor of no more than 45 m
    at rest, freezes in while there is ice, goes with the ice and comes back at 18 m or at the bed
    of that moment.
    Mutant: the release at the bed at rest."""
    out, t, J, bed = _track(bay, "frozen", {"sea_ice": ICE}, data=ice)
    x, z, status = out["lon"] * 111120.0, out["z"], out["status"]
    conc = np.interp(t, np.arange(4) * 2 * HOUR, [0.9, 0.9, 0.02, 0.02])
    frozen, depth, shallow = np.zeros(60, bool), z[:, 0], bay.floor(out["lon"], out["lat"]) <= 45.0
    entries, at_bed = 0, 0
    off = np.isin((x / M).astype(int), range(2, 9)).all(axis=1)      # not in the cells at a wall
    for k in range(1, len(t)):
        np.testing.assert_allclose((x[:, k] - x[:, k - 1])[off], np.where(frozen, 60.0, 0.0)[off], atol=1e-4)
        depth = np.where(frozen, 0.0, np.minimum(depth * J[:, k] / J[:, k - 1], bed[:, k]))
        enters = ~frozen & (conc[k] >= 0.4) & (depth <= 20.0) & shallow[:, k]
        leaves = frozen & (conc[k] < 0.15)
        depth = np.where(enters, 0.0, np.where(leaves, np.minimum(18.0, bed[:, k]), depth))
        frozen = (frozen | enters) & ~leaves
        entries, at_bed = entries + enters.sum(), at_bed + (leaves & (bed[:, k] < 18.0)).sum()
        np.testing.assert_array_equal(status[:, k - 1], np.where(frozen, SURFACED, ALIVE))
        np.testing.assert_allclose(z[:, k], depth, rtol=1e-9, atol=1e-12)
    assert entries > 15 and at_bed > 5 and (~shallow[:, 0] & (z[:, 0] < 20.0)).any()


@pytest.mark.parametrize("modules, words", [
    ({"sea_ice": {k: v for k, v in ICE.items() if k != "z_entrain"}},
     ["z_entrain", "the layers follow the bottom", "valid: a depth in m"]),
    ({"iceberg": BERG}, ["iceberg", "follow the bottom", "mean"])],
    ids=["null", "iceberg"])
def test_what_stays_refused(bay, ice, modules, words):
    """In ``kelp info`` and before a run writes anything."""
    seeds = np.column_stack([bay.seeds(3), np.zeros((3, 3)), np.tile([200.0, 150.0, 100.0], (3, 1))])
    streams = {**_forced(bay, "no", (6.0, 0.0), (0.0, 0.06, 2.0, 6.0))["aux_streams"], **ice["aux_streams"]}
    data = {"aux_streams": {n: s for n, s in streams.items() if n in str(modules)}}
    path = _path(bay.folder, seeds, "no", steps=2, dt=600.0, modules=modules, data=data)
    with refusal(ValueError) as stopped:
        kelp("run", path)
    told = kelp("info", path)
    assert told.code != 0
    for text in (str(stopped.value), told.out + told.err):
        text = " ".join(text.split())
        assert all(word in text for word in words), text
    assert not path.with_suffix(".nc").exists()


# ---------------------------------------------------------------------------
# a field of A_z
# ---------------------------------------------------------------------------

#: A_z (m2/s) at the interfaces of 10 layers: two mixed layers and a thermocline between them
MIXING = np.array([0.0, 0.03, 0.05, 0.02, 1e-3, 1e-5, 1e-3, 0.02, 0.05, 0.02, 0.0])
SLOPE = np.broadcast_to(np.linspace(20.0, 60.0, 8), (4, 8))


def _basin(folder, field):
    """Still water over a slope under a tide, the same everywhere, with ``field`` as A_z."""
    g = grid(SLOPE, K=10)
    zero = np.zeros((5,) + g.h_u.shape)
    write(folder, g, zero, zero, stretch=TIDE[:, None, None] * np.ones(g.wet.shape), seconds=EVERY,
          akt=np.where(g.wet, field, 0.0) * np.ones((5, 1, 1, 1)))
    return g


def _evenly(g, n, seed=6):
    """``n`` seeds, evenly in the volume of the water; the column of each, 0 to 7."""
    rng = np.random.default_rng(seed)
    j, i = divmod(rng.choice(32, n, p=(SLOPE / SLOPE.sum()).ravel()), 8)
    lat0 = -D * g.wet.shape[0] / 2
    return np.column_stack([(1 + i + rng.random(n)) * D, lat0 + (1 + j + rng.random(n)) * D,
                            rng.random(n) * SLOPE[0, i]]), i


def _kick(**more):
    return {"numerics": {"diffusion": {"enabled": True, "scheme": "uniform", "seed": 1, "kh_zonal": 0.0,
                                       "kh_meridional": 0.0, "az_enabled": True, "var_az": "akt", **more}}}


def _uneven(depth_over_column):
    """How far the tenths of the column are from a tenth of the particles, in standard errors."""
    n = depth_over_column.size
    share = np.histogram(depth_over_column, bins=10, range=(0, 1))[0] / n
    return np.abs(share - 0.1).max() / np.sqrt(0.09 / n)


def test_the_kick_reads_the_axis_of_its_own_column():
    """The kick on the axes of all cells gives every particle the bytes it gets on the axis of its
    cell alone.  Mutant: the axis of cell 0."""
    rng = np.random.default_rng(2)
    mesh, _ = mesh_of(grid(rng.uniform(8.0, 90.0, (3, 5)), K=10))
    axis, floor = mesh.sides.az_columns
    n_wet, P = mesh.sides.n_wet, 600
    assert axis.shape == (11, mesh.n_elements) and (np.ptp(axis[:, :n_wet], axis=1)[1:] > 0.1).all()
    field = np.zeros(axis.shape)
    field[:, :n_wet] = MIXING[:, None] * rng.uniform(0.5, 2.0, n_wet)
    cell = rng.integers(0, n_wet, P).astype(np.int32)
    J = rng.uniform(0.5, 1.4, P)
    bed = J * floor[cell] - BED_GAP
    z = rng.random(P) * bed

    def kick(levels, on):
        out = np.full(P, np.nan)
        _loop_az_kick_sub_steps(z, on, bed, 0.0, cell, True, field, 0.0, np.ascontiguousarray(levels), 300.0,
                                4, np.uint64(3), np.uint64(0), np.uint64(1), out, np.uint64(0), J)
        return out
    got = kick(axis, np.ones(P, bool))
    for c in range(n_wet):
        np.testing.assert_array_equal(got[cell == c], kick(axis[:, c], cell == c)[cell == c])
    assert (got != z).mean() > 0.9 and (got >= 0.0).all() and (got <= bed).all()


@pytest.mark.parametrize("with_module", [False, True], ids=["kick", "column"])
def test_an_interface_without_mixing_holds(tmp_path, with_module):
    """Where A_z is 0 nothing passes: what starts at one depth in the upper five layers of its cell is
    soon even in them and never below, whatever the depth of the water and the tide.
    Mutants: the axis of cell 0; with a module, the axis at rest without the stretch."""
    g = _basin(tmp_path, np.where(np.arange(11) == 5, 0.0, MIXING)[:, None, None])
    seeds, column = _evenly(g, 4000)
    top = np.cumsum(g.cell_h, axis=0)[4, 1, 1 + np.arange(8)][column]
    seeds[:, 2] = 0.3 * top
    module = {"modules": {"buoyancy": {"w_sink": {"source": "constant", "value": 0.0}, **STAY}}}
    out = _run(tmp_path, seeds, steps=60, dt=600.0, **_kick(), **(module if with_module else {}))
    part = out["z"] / (np.interp(np.arange(61) * 600.0, np.arange(5) * EVERY, TIDE) * top[:, None])
    assert (part >= 0.0).all() and (part <= 1.0).all()
    assert _uneven(part[:, 4]) > 10.0 and _uneven(part[:, -1]) < 4.0


def test_a_mixed_slope_stays_mixed(tmp_path):
    """Kicks to the side and up and down, A_z from 1e-5 to 0.05 m2/s, another in every column: every
    column keeps its share of the volume and every tenth of it a tenth of the particles, none leaves
    through the surface or the bed.  The control, the same walk without the drift of the scheme,
    empties the mixed layers.  Mutant: every proposal taken, without the drift."""
    n, steps, dt = 30000, 60, 600.0
    factor = np.pad(np.linspace(0.5, 2.0, 32).reshape(4, 8), ((1, 2), (1, 2)))
    g = _basin(tmp_path, MIXING[:, None, None] * factor)
    seeds, column = _evenly(g, n)
    out = _run(tmp_path, seeds, steps=steps, dt=dt, **_kick(kh_zonal=20.0, kh_meridional=20.0))
    J = np.interp(np.arange(steps + 1) * dt, np.arange(5) * EVERY, TIDE)
    end = (out["lon"] / D).astype(int) - 1
    part = out["z"] / (J * SLOPE[0, end])
    assert (out["status"] == ALIVE).all() and (part >= 0.0).all() and (part < 1.0).all()
    assert (end[:, -1] != column).mean() > 0.2
    want = SLOPE[0] / SLOPE[0].sum()
    np.testing.assert_array_less(np.abs(np.bincount(end[:, -1], minlength=8) / n - want),
                                 4.5 * np.sqrt(want / n))
    assert _uneven(part[:, -1]) < 4.5

    rng, z, i = np.random.default_rng(4), seeds[:, 2].copy(), column
    axis = np.cumsum(np.pad(g.cell_h[:, 1, 1:9], ((1, 0), (0, 0))), axis=0)
    scale = factor[1 + ((seeds[:, 1] / D + g.wet.shape[0] / 2).astype(int) - 1), 1 + i]
    for k in range(steps * 2):
        a = np.empty(n)
        for c in range(8):
            a[i == c] = np.interp(z[i == c], axis[:, c], MIXING)
        z = np.abs(z + np.sqrt(2.0 * a * scale * 0.5 * dt) / J[k // 2] * rng.standard_normal(n))
        z = np.where(z > SLOPE[0, i], 2.0 * SLOPE[0, i] - z, z)
    assert _uneven(z / SLOPE[0, i]) > 20.0
