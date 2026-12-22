"""Diel migration with light from a field, attenuation from chlorophyll and the diagnostic
``dvm_phase`` (``kelp.modules.dvm``).

The kernels are checked against the isolume rule of Richards et al. (1996, Eqs. 8-10)
with the surface light ``I0 = f_par·swr`` (``light.source: swr``) or the surface PAR
(``par0``) and the attenuation ``k = k_w + a_chl·max(Chl, 0)`` (``k_w`` where Chl is
missing): the attenuation for Chl = 2, 0, -1, NaN and +inf is 0.10, 0.04, 0.04, 0.04 and
0.04 1/m, and no light (``swr = 0``) at ``k = 0.1`` places the isolume of ``i_pref``
at ``ln(1e-12)/0.1 = -276.310211`` m, above the surface, so the band clips to ``[0, 0]``.

The runs are configured 3-D z-level runs on the synthetic FESOM2 case of
``tests/_column_runs`` (nodes on a 5 x 5 grid around (5, 5), levels 0, 10, 25, 50,
100 m, a 90 m bed, hourly records; the ocean's ``w`` set to zero, no vertical
diffusion), with auxiliary streams written here: ``cf_latlon`` files on a 0.5-degree grid
whose fields are a function of time plus a plane in longitude and latitude, so their
bilinear value at a point is known without the sampler, and a FESOM2 node file of
chlorophyll on the run's mesh.  The expected depths are formed by the test's own
arithmetic: the band from the light at the step start and the step-start position, the
capped swimming velocity summed over the run's sub-steps.  Only synthetic data written
into ``tmp_path``.  Each test names in its docstring the mutant of the source that turns
it red.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import io
import math
import sys
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.api import ops
from kelp.modules import dvm
from tests import _column_runs as cr

#: the epoch and calendar of the z-level case (tests/_gen_golden_stores._cf_time)
EPOCH = "seconds since 2001-01-31 00:00:00"
CALENDAR = "proleptic_gregorian"
H = 3600.0
BED = 90.0
#: the plane of the latitude-longitude fields: value(t) + A_LON·lon + A_LAT·lat
A_LON, A_LAT = 3.0, -2.0
#: the hourly means of the light field (W m-2), a morning: night, dawn, day
SWR_HOURS = (0.0, 0.0, 40.0, 160.0, 380.0, 520.0, 610.0, 640.0, 600.0, 500.0)
SEEDS = [(4.6, 4.8, 20.0), (5.2, 5.1, 30.0), (4.9, 5.3, 45.0), (5.4, 4.7, 10.0)]


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(monkeypatch):
    """No ``KELP_GENERATED_DIR``: each run writes its drivers into its own folder."""
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _grid():
    return np.arange(2.0, 8.01, 0.5), np.arange(2.0, 8.01, 0.5)


def _latlon_file(path: Path, var: str, stamps, values, *, units="W m-2", depth=None):
    """A ``cf_latlon`` file of ``var``: ``values[k] + A_LON·lon + A_LAT·lat`` at the time
    ``stamps[k]`` (s since the epoch); with ``depth`` a 3-D field whose level ``j`` adds
    ``1000·j`` (so the top level is the 2-D plane)."""
    lon, lat = _grid()
    t = np.asarray(stamps, dtype=np.float64)
    plane = A_LON * lon[None, None, :] + A_LAT * lat[None, :, None]
    vals = np.asarray(values, dtype=np.float64)[:, None, None] + plane
    coords = {"time": ("time", t, {"units": EPOCH, "calendar": CALENDAR}),
              "lat": ("lat", lat, {"units": "degrees_north"}),
              "lon": ("lon", lon, {"units": "degrees_east"})}
    if depth is None:
        data = (("time", "lat", "lon"), vals, {"units": units})
    else:
        levels = np.asarray(depth, dtype=np.float64)
        vals3 = vals[:, None, :, :] + 1000.0 * np.arange(levels.size)[None, :, None, None]
        data = (("time", "depth", "lat", "lon"), vals3, {"units": units})
        coords["depth"] = ("depth", levels, {"units": "m", "positive": "down"})
    xr.Dataset({var: data}, coords=coords).to_netcdf(path)
    return str(path)


def _hourly_light(path: Path, var="avg_snswrf", values=SWR_HOURS, **kw):
    """Hourly means stamped at the END of their hour: the stamp ``k·H`` closes the mean of
    the hour ``[(k-1)·H, k·H]``, whose centre is ``(k - 0.5)·H``."""
    stamps = np.arange(len(values), dtype=np.float64) * H
    return _latlon_file(path, var, stamps, values, **kw)


def _light_at(t, lon, lat, values=SWR_HOURS):
    """The light field at the run-clock time ``t`` and ``(lon, lat)``: the hourly means
    placed at the centres of their hours, linear in time between them."""
    centres = np.arange(len(values), dtype=np.float64) * H - 0.5 * H
    return (np.interp(np.asarray(t, dtype=np.float64), centres, np.asarray(values, float))
            + A_LON * np.asarray(lon) + A_LAT * np.asarray(lat))


def _seed_file(path: Path, rows) -> Path:
    path.write_text("".join(" ".join(repr(float(x)) for x in row) + "\n" for row in rows))
    return path


def _case(tmp: Path, *, modules_cfg, streams, n_steps=6, dt=600.0, n_time=10, seeds=SEEDS,
          integrator="euler", output="out.nc"):
    """The YAML of a 3-D z-level run in ``tmp`` with the ``aux_streams`` ``streams``, the
    ocean's ``w`` zero and no vertical diffusion."""
    tmp.mkdir(parents=True, exist_ok=True)
    mesh, data = cr.zlevel_case(tmp, n_time=n_time)
    ds = xr.load_dataset(data)
    ds["w"] = ds["w"] * 0.0
    data.unlink()
    ds.to_netcdf(data)
    cfg = cr.config(tmp, mesh, data, seeds=_seed_file(tmp / "seeds.dat", seeds),
                    integrator=integrator, modules=modules_cfg, n_steps=n_steps,
                    numerics={"dt": float(dt)}, output=output)
    doc = yaml.safe_load(cfg.read_text())
    doc["data"]["aux_streams"] = streams
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    return cfg


def _run(cfg: Path):
    """Run ``cfg``; the trajectory arrays and the global attributes."""
    import netCDF4
    from kelp.writers import load_trajectories
    with redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = cr.run(cfg)
    with netCDF4.Dataset(str(out["traj"])) as ds:
        attrs = {k: ds.getncattr(k) for k in ds.ncattrs()}
    return load_trajectories(str(out["traj"])), attrs


def _info(cfg: Path, capsys):
    from kelp.cli.main import main
    capsys.readouterr()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rc = main(["info", str(cfg)])
    out = capsys.readouterr()
    return rc, out.out, out.err


def _start_values(traj, name, seeds):
    """The step-start value of ``name`` of every record: the previous record's, the seed for
    record 0."""
    rec = np.asarray(traj[name], dtype=np.float64)
    col = {"lon": 0, "lat": 1, "z": 2}[name]
    first = np.array([row[col] for row in seeds], dtype=np.float64)
    return np.concatenate([first[:, None], rec[:, :-1]], axis=1)


GAMMA = 1.0 - 2.0 ** -51


def _swim(z, zt, zb, w_down, w_up, n_sub, dt_sub):
    """The depth after ``n_sub`` sub-steps of the capped band velocity (the test's own
    arithmetic in the order of the module docstring)."""
    for _ in range(n_sub):
        w = (min(max(GAMMA * (zt - z) / dt_sub, 0.0), w_down)
             + min(max(GAMMA * (zb - z) / dt_sub, -w_up), 0.0))
        z = z + w * dt_sub
    return z


def _band(i0, i_pref, k, delta=0.0, z_min=0.0, z_max=math.inf, z_top=0.0, z_bot=BED):
    zs = math.log(max(i0, 1e-12 * i_pref) / i_pref) / k
    zt = min(max(min(max(zs - delta, z_min), z_max), z_top), z_bot)
    zb = min(max(min(max(zs + delta, z_min), z_max), z_top), z_bot)
    return zt, zb


def _expected_depths(traj, seeds, n_sub, dt_sub, *, i0_of, k_of, w, i_pref, **band):
    """The depth of every record: from the step-start depth, ``n_sub`` sub-steps towards the
    band of ``i0_of(t, lon, lat)`` (the surface light at the step start and the step-start
    position) and ``k_of(t, lon, lat, z)``."""
    lon0 = _start_values(traj, "lon", seeds)
    lat0 = _start_values(traj, "lat", seeds)
    n_p, n_rec = lon0.shape
    want = np.empty((n_p, n_rec))
    for p in range(n_p):
        z = float(seeds[p][2])
        for g in range(n_rec):
            t = g * n_sub * dt_sub
            zt, zb = _band(float(i0_of(t, lon0[p, g], lat0[p, g])), i_pref,
                           float(k_of(t, lon0[p, g], lat0[p, g], z)), **band)
            z = _swim(z, zt, zb, w, w, n_sub, dt_sub)
            want[p, g] = z
    return want


def _isolume(light, attenuation=None, **kw):
    out = {"rule": "isolume", "w_down": 0.02, "w_up": 0.02, "i_pref": 1.0, "light": light,
           "dt_switch": 600.0}
    if attenuation is not None:
        out["attenuation"] = attenuation
    out.update(kw)
    return {"dvm": out}


# ---------------------------------------------------------------------------
# 1-3. the kernels
# ---------------------------------------------------------------------------

def test_chl_attenuation_f5():
    """The attenuation from chlorophyll for Chl = 2, 0, -1, NaN, +inf mg m-3 (valid 1, 1, 1,
    0, 0) at ``k_w = 0.04``, ``a_chl = 0.03``: 0.10, 0.04, 0.04, 0.04, 0.04 1/m.

    Mutants: ``max(Chl, 0)`` dropped -> red (0.01 at Chl = -1); the ``k_w`` fallback dropped
    -> red (NaN and inf)."""
    chl = (2.0, 0.0, -1.0, float("nan"), float("inf"))
    ok = (1.0, 1.0, 1.0, 0.0, 0.0)
    got = [dvm.chl_attenuation(c, o, 0.04, 0.03) for c, o in zip(chl, ok)]
    np.testing.assert_allclose(got, [0.10, 0.04, 0.04, 0.04, 0.04], rtol=0, atol=1e-15)
    # the value the driver passes for a missing sample (0, ok 0) gives the same
    assert dvm.chl_attenuation(0.0, 0.0, 0.04, 0.03) == 0.04


def _z_star(fn, *args):
    """``z*`` read from a field kernel through its swimming velocity: from ``z_refl = 0`` with
    ``dt_sub = 1`` s, unbounded speeds and column, the velocity is ``GAMMA·z*``."""
    return fn(*args) / GAMMA


def test_zero_light_floor():
    """``swr = 0`` (night) at ``k = 0.1`` 1/m: the floor ``1e-12·i_pref`` places ``z* =
    ln(1e-12)/0.1 = -276.310211`` m (to 1e-6), and on a column from the surface the band is
    ``[0, 0]`` (a particle at 10 m rises at ``w_up``).

    Mutant: the floor dropped -> red (the logarithm of 0 raises)."""
    big, lo = 1e9, -1e9
    zs = _z_star(dvm.w_isolume_field, 0.0, 1.0, lo, big, 0.0, 1.0, big, big, 1e-3, 0.43,
                 0.1, 0.0, lo, big)
    assert abs(zs - (-276.310211)) <= 1e-6, zs
    zs = _z_star(dvm.w_isolume_field_chl, 0.0, 1.0, lo, big, 0.0, 1.0, 2.0, 1.0, big, big,
                 1e-3, 0.43, 0.04, 0.03, 0.0, lo, big)
    assert abs(zs - (-276.310211)) <= 1e-6, zs
    w = dvm.w_isolume_field(10.0, 60.0, 0.0, 300.0, 0.0, 1.0, 0.01, 0.01, 1e-3, 0.43, 0.1,
                            0.0, 0.0, sys.float_info.max)
    assert w == -0.01
    assert dvm.w_isolume_field(0.0, 60.0, 0.0, 300.0, 0.0, 1.0, 0.01, 0.01, 1e-3, 0.43, 0.1,
                               0.0, 0.0, sys.float_info.max) == 0.0


def test_f_par_applied():
    """``swr = 100`` W m-2 with ``f_par = 0.43``: the band is around ``ln(43/i_pref)/k``
    (the test's own logarithm), for the field kernels with constant and chlorophyll
    attenuation; a missing light sample (``light_ok = 0``) gives no swimming.

    Mutant: ``f_par`` not applied -> red (``ln(100/i_pref)/k``)."""
    big, lo = 1e9, -1e9
    i_pref, k = 1e-3, 0.05
    want = math.log(43.0 / i_pref) / k
    zs = _z_star(dvm.w_isolume_field, 0.0, 1.0, lo, big, 100.0, 1.0, big, big, i_pref, 0.43,
                 k, 0.0, lo, big)
    assert abs(zs - want) <= 1e-9 * want, (zs, want)
    # Chl = 1/3 mg m-3: k = 0.04 + 0.03/3 = 0.05
    zs = _z_star(dvm.w_isolume_field_chl, 0.0, 1.0, lo, big, 100.0, 1.0, 1.0 / 3.0, 1.0, big,
                 big, i_pref, 0.43, 0.04, 0.03, 0.0, lo, big)
    assert abs(zs - want) <= 1e-9 * want, (zs, want)
    assert dvm.w_isolume_field(5.0, 60.0, 0.0, 300.0, 100.0, 0.0, 0.01, 0.01, i_pref, 0.43,
                               k, 0.0, 0.0, big) == 0.0
    assert dvm.w_isolume_field_chl(5.0, 60.0, 0.0, 300.0, 100.0, 0.0, 1.0, 1.0, 0.01, 0.01,
                                   i_pref, 0.43, 0.04, 0.03, 0.0, 0.0, big) == 0.0


def test_isolume_solar_chl_kernel():
    """The solar source with the attenuation from chlorophyll: the band is around ``z* =
    ln(i_zen·tau(sin h)/i_pref)/k`` with Richards' ``tau(s) = i_s + 0.5·(1 - i_s)·(1 + s +
    sqrt(eps + s²) - sqrt(eps + 1))`` (written out here; ``sin h`` from the solar elevation
    of the v1 rules) and ``k = 0.10`` 1/m at Chl = 2 mg m-3, ``0.04`` at Chl = 0 and where
    the sample is missing (``chl_ok = 0``), as in the reference rows of the attenuation.

    Mutant: the kernel passing ``k_w`` in place of the chlorophyll ``k`` -> red (Chl = 2)."""
    big, lo = 1e9, -1e9
    i_pref, i_zen, i_s, eps = 1e-3, 1000.0, 1e-6, 1e-3
    for lon, lat, n in ((5.0, 5.0, 396.0), (-30.0, 65.0, 3407.1), (150.0, -60.0, 0.6)):
        s = float(dvm.sin_solar_elevation(n, lon, lat))
        assert s > 0.05, (lon, lat, n, s)
        tau = i_s + 0.5 * (1.0 - i_s) * (1.0 + s + math.sqrt(eps + s * s)
                                         - math.sqrt(eps + 1.0))
        for chl, ok, k in ((2.0, 1.0, 0.10), (0.0, 1.0, 0.04), (2.0, 0.0, 0.04)):
            want = math.log(i_zen * tau / i_pref) / k
            zs = _z_star(dvm.w_isolume_solar_chl, 0.0, 1.0, lo, big, lon, lat, n, chl, ok,
                         big, big, i_pref, i_zen, i_s, eps, 0.04, 0.03, 0.0, lo, big)
            assert abs(zs - want) <= 1e-9 * abs(want), (lon, lat, n, chl, ok, zs, want)


# ---------------------------------------------------------------------------
# 4. the held cue of an hourly light field
# ---------------------------------------------------------------------------

def _swr_stream(tmp: Path, **kw):
    return {"reader": "cf_latlon", "path": _hourly_light(tmp / "swr.nc", **kw),
            "variables": {"swr": {"name": "avg_snswrf", "units": "W m-2"}},
            "time_stamp": "end", "time_window": "1 h"}


def test_held_cue_hourly_swr(tmp_path):
    """An hourly diel ``swr`` stream (means stamped at the end of their hour, ``time_window:
    1 h``) and ``dt = 600`` s: at every step the band is the isolume of ``i_pref = 1`` W m-2
    under ``I0 = 0.43·swr``, ``swr`` the stream at the step start (the hourly means at the
    centres of their hours, linear between them) and at the step-start position, ``k_c =
    0.04``; the depth of every record is that band reached by the run's sub-steps of the
    capped velocity from the step-start depth (to 1e-9 m).  In the first hours the field is
    only the plane ``3·lon - 2·lat`` (4.1 to 6.8 W m-2 at the seeds, the hourly means 0), so
    the band lies near 14-27 m; the day light then takes the particles deeper.

    Mutants: the light at the step end -> red; ``f_par`` not applied -> red."""
    cfg = _case(tmp_path, modules_cfg=_isolume({"source": "swr", "stream": "atmos",
                                                "units": "W m-2"}),
                streams={"atmos": _swr_stream(tmp_path)}, n_steps=12, dt=600.0)
    traj, attrs = _run(cfg)
    n_sub = int(attrs["column_n_sub"])
    dt_sub = float(attrs["column_dt_sub_s"])
    assert n_sub * dt_sub == 600.0
    want = _expected_depths(traj, SEEDS, n_sub, dt_sub, i0_of=lambda t, x, y:
                            0.43 * _light_at(t, x, y), k_of=lambda t, x, y, z: 0.04,
                            w=0.02, i_pref=1.0)
    z = np.asarray(traj["z"], dtype=np.float64)
    np.testing.assert_allclose(z, want, rtol=0, atol=1e-9)
    # the cue changes over the run: shallow in the night and dawn hours, deep by day
    assert (z[:, -1] - z[:, 1]).min() > 30.0, z
    assert attrs["dvm_light_source"] == "swr" and attrs["dvm_attenuation"] == "constant"
    assert "dvm_calendar_mapping" not in attrs


# ---------------------------------------------------------------------------
# 5. surface PAR from the top level of a 3-D field
# ---------------------------------------------------------------------------

def test_par0_top_level(tmp_path):
    """``light.source: par0`` from a 3-D PAR ``cf_latlon`` field on the depths 0.5, 5 and 50 m
    (level ``j`` adds ``1000·j`` µmol m-2 s-1): ``I0`` is the value of level 0 (``f_light =
    1``), the band the isolume of ``i_pref`` in ``light.units``; a 2-D PAR field is read as it
    is and gives the same depths.

    Mutant: ``level: top`` taking the last level -> red (``I0`` 2000 µmol m-2 s-1 larger)."""
    light = {"source": "par0", "stream": "atmos", "units": "umol m-2 s-1"}
    depths = {}
    for case, depth in (("3d", (0.5, 5.0, 50.0)), ("2d", None)):
        path = _hourly_light(tmp_path / f"par_{case}.nc", var="PAR", units="umol m-2 s-1",
                             depth=depth)
        cfg = _case(tmp_path / case, modules_cfg=_isolume(light, i_pref=2.0),
                    streams={"atmos": {"reader": "cf_latlon", "path": path,
                                       "variables": {"par": "PAR"}, "time_stamp": "end",
                                       "time_window": "1 h"}},
                    n_steps=6, dt=600.0)
        traj, attrs = _run(cfg)
        n_sub, dt_sub = int(attrs["column_n_sub"]), float(attrs["column_dt_sub_s"])
        want = _expected_depths(traj, SEEDS, n_sub, dt_sub,
                                i0_of=lambda t, x, y: _light_at(t, x, y),
                                k_of=lambda t, x, y, z: 0.04, w=0.02, i_pref=2.0)
        z = np.asarray(traj["z"], dtype=np.float64)
        np.testing.assert_allclose(z, want, rtol=0, atol=1e-9)
        depths[case] = z
        assert attrs["dvm_light_variable"] == "PAR"
        assert attrs["dvm_light_units"] == "umol m-2 s-1" and "dvm_f_par" not in attrs
    np.testing.assert_array_equal(depths["3d"], depths["2d"])


# ---------------------------------------------------------------------------
# 6. chlorophyll: a 2-D field and a 3-D field on the run's mesh
# ---------------------------------------------------------------------------

LEVELS = (0.0, 10.0, 25.0, 50.0, 100.0)


def _chl_mesh_file(path: Path, n_nodes: int, n_rec: int) -> str:
    """A FESOM2 node file on the run's mesh: ``PhyChl = 0.5 + 0.02·z`` and ``DiaChl = 0.25 +
    0.01·z`` at the mid-depth ``z`` of each layer of ``nz1``, the same at every node and
    hour, so their sum is ``0.75 + 0.03·z`` at any depth between the mid-depths."""
    mids = 0.5 * (np.asarray(LEVELS[:-1]) + np.asarray(LEVELS[1:]))
    ones = np.ones((n_rec, mids.size, n_nodes))
    phy = ones * (0.5 + 0.02 * mids)[None, :, None]
    dia = ones * (0.25 + 0.01 * mids)[None, :, None]
    xr.Dataset({"PhyChl": (("time", "nz1", "nod2"), phy, {"units": "mg m-3"}),
                "DiaChl": (("time", "nz1", "nod2"), dia, {"units": "mg m-3"})},
               coords={"time": ("time", np.arange(n_rec, dtype=np.float64) * H,
                                {"units": EPOCH, "calendar": CALENDAR})}).to_netcdf(path)
    return str(path)


def test_chl_2d_and_3d(tmp_path, capsys):
    """``attenuation.kind: chl`` with ``k = 0.04 + 0.03·Chl``:

    - a 2-D ``cf_latlon`` Chl (the plane ``3·lon - 2·lat`` mg m-3) is used at every depth:
      ``kelp info`` prints ``chl: 2-D field, used at every depth``; the band is formed with
      the Chl at the step-start position;
    - a 3-D Chl on the run's FESOM2 mesh, the sum of ``PhyChl`` and ``DiaChl`` (``0.75 +
      0.03·z``), is taken at the particle's step-start depth (the band limits keep the
      particles between the layers' mid-depths 5 and 37.5 m); no 2-D line;

    the global attributes hold ``dvm_chl_variable = "PhyChl + DiaChl"``, ``dvm_chl_stream =
    "ocean"``, ``dvm_light_variable = "avg_snswrf"`` and the settings; ``kelp info`` prints
    the DVM line with the streams, the variables and the units.

    Mutants: the 2-D line printed for a 3-D field -> red; the variable names read from the
    role names -> red (``chl``, ``swr``); the 3-D Chl at the surface -> red."""
    from kelp.readers import get_reader
    light = {"source": "swr", "stream": "atmos", "units": "W m-2"}
    att = {"kind": "chl", "stream": "ocean"}
    i_pref, w = 20.0, 0.02
    line = ("  modules.dvm:       light swr from stream atmos (avg_snswrf, W m-2); attenuation "
            "chl from stream ocean ({names}, mg m-3)")

    # the 2-D field
    chl2 = _latlon_file(tmp_path / "chl2.nc", "CHL", np.arange(12) * H, np.zeros(12),
                        units="mg m-3")
    cfg = _case(tmp_path / "2d", modules_cfg=_isolume(light, att, i_pref=i_pref),
                streams={"atmos": _swr_stream(tmp_path),
                         "ocean": {"reader": "cf_latlon", "path": chl2,
                                   "variables": {"chl": "CHL"}, "time_averaging": "instant"}})
    rc, out, err = _info(cfg, capsys)
    assert rc == 0, err
    lines = out.splitlines()
    assert line.format(names="CHL") in lines, out
    assert "  modules.dvm:       chl: 2-D field, used at every depth" in lines, out
    traj, attrs = _run(cfg)
    n_sub, dt_sub = int(attrs["column_n_sub"]), float(attrs["column_dt_sub_s"])
    want = _expected_depths(traj, SEEDS, n_sub, dt_sub,
                            i0_of=lambda t, x, y: 0.43 * _light_at(t, x, y),
                            k_of=lambda t, x, y, z: 0.04 + 0.03 * (A_LON * x + A_LAT * y),
                            w=w, i_pref=i_pref)
    np.testing.assert_allclose(np.asarray(traj["z"], dtype=np.float64), want, rtol=0,
                               atol=1e-9)
    assert attrs["dvm_chl_variable"] == "CHL" and attrs["dvm_chl_stream"] == "ocean"

    # the 3-D field on the run's mesh
    sub = tmp_path / "3d"
    cfg = _case(sub, modules_cfg=_isolume(light, att, i_pref=i_pref, z_min=6.0, z_max=36.0),
                streams={"atmos": _swr_stream(tmp_path)})
    from types import SimpleNamespace
    doc = yaml.safe_load(cfg.read_text())
    n_nodes = get_reader("fesom2").load_mesh(SimpleNamespace(**doc["mesh"])).n_nodes
    doc["data"]["aux_streams"]["ocean"] = {
        "reader": "fesom2", "path": _chl_mesh_file(sub / "bgc.nc", n_nodes, 12),
        "variables": {"chl": ["PhyChl", "DiaChl"]}, "time_averaging": "instant"}
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    rc, out, err = _info(cfg, capsys)
    assert rc == 0, err
    lines = out.splitlines()
    assert line.format(names="PhyChl + DiaChl") in lines, out
    assert not [s for s in lines if "2-D field" in s], out
    traj, attrs = _run(cfg)
    n_sub, dt_sub = int(attrs["column_n_sub"]), float(attrs["column_dt_sub_s"])
    want = _expected_depths(traj, SEEDS, n_sub, dt_sub,
                            i0_of=lambda t, x, y: 0.43 * _light_at(t, x, y),
                            k_of=lambda t, x, y, z: 0.04 + 0.03 * (0.75 + 0.03 * z),
                            w=w, i_pref=i_pref, z_min=6.0, z_max=36.0)
    z = np.asarray(traj["z"], dtype=np.float64)
    np.testing.assert_allclose(z, want, rtol=0, atol=1e-9)
    assert z.min() >= 5.0 and z.max() <= 37.5, z
    mine = {k: v for k, v in attrs.items() if k.startswith("dvm_")}
    assert mine == {"dvm_rule": "isolume", "dvm_n_sub": n_sub, "dvm_light_source": "swr",
                    "dvm_attenuation": "chl", "dvm_light_stream": "atmos",
                    "dvm_light_variable": "avg_snswrf", "dvm_light_units": "W m-2",
                    "dvm_f_par": 0.43, "dvm_chl_stream": "ocean",
                    "dvm_chl_variable": "PhyChl + DiaChl", "dvm_k_w": 0.04,
                    "dvm_a_chl": 0.03}, mine


def _uniform_latlon(path: Path, var: str, value: float, n_rec: int, units: str) -> str:
    """A ``cf_latlon`` file of ``var`` equal to ``value`` everywhere, hourly records."""
    lon, lat = _grid()
    data = np.full((n_rec, lat.size, lon.size), value, dtype=np.float64)
    xr.Dataset({var: (("time", "lat", "lon"), data, {"units": units})},
               coords={"time": ("time", np.arange(n_rec, dtype=np.float64) * H,
                                {"units": EPOCH, "calendar": CALENDAR}),
                       "lat": ("lat", lat, {"units": "degrees_north"}),
                       "lon": ("lon", lon, {"units": "degrees_east"})}).to_netcdf(path)
    return str(path)


def test_solar_light_with_chl(tmp_path, capsys):
    """``light.source: solar`` with ``attenuation.kind: chl`` over the sunrise of 31 January
    2001 near (5 E, 5 N), 16 steps of 1800 s: a uniform Chl of 2 mg m-3 gives the depths of
    the solar run with the constant ``k_c = 0.04 + 0.03·2`` (0.10 1/m in the reference rows),
    a missing Chl (NaN) those of ``k_c = 0.04`` (to 1e-9 m); the two differ by tens of
    metres.  The run has the calendar mapping of the solar time and the chlorophyll stream's
    attributes, no light stream; ``kelp info`` prints the attenuation line and the 2-D note.

    Mutant: the kernel passing ``k_w`` in place of the chlorophyll ``k`` -> red."""
    base = dict(i_pref=1.0, dt_switch=600.0)
    solar = {"source": "solar", "i_zen": 1000.0}
    att = {"kind": "chl", "stream": "ocean"}
    depths = {}
    for case, chl, k_c in (("chl2", 2.0, 0.04 + 0.03 * 2.0), ("nan", float("nan"), 0.04)):
        sub = tmp_path / case
        path = _uniform_latlon(tmp_path / f"chl_{case}.nc", "CHL", chl, 12, "mg m-3")
        cfg = _case(sub / "chl", modules_cfg=_isolume(solar, att, **base),
                    streams={"ocean": {"reader": "cf_latlon", "path": path,
                                       "variables": {"chl": "CHL"},
                                       "time_averaging": "instant"}},
                    n_steps=16, dt=1800.0)
        rc, out, err = _info(cfg, capsys)
        assert rc == 0, err
        lines = out.splitlines()
        assert ("  modules.dvm:       attenuation chl from stream ocean (CHL, mg m-3)"
                in lines), out
        assert "  modules.dvm:       chl: 2-D field, used at every depth" in lines, out
        traj, attrs = _run(cfg)
        ref_cfg = _case(sub / "constant", modules_cfg=_isolume(
            solar, {"kind": "constant", "k_c": k_c}, **base), streams=None, n_steps=16,
            dt=1800.0)
        doc = yaml.safe_load(ref_cfg.read_text())
        doc["data"].pop("aux_streams")
        ref_cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
        ref, ref_attrs = _run(ref_cfg)
        z = np.asarray(traj["z"], dtype=np.float64)
        np.testing.assert_allclose(z, np.asarray(ref["z"], dtype=np.float64), rtol=0,
                                   atol=1e-9)
        depths[case] = z
        mine = {k: v for k, v in attrs.items() if k.startswith("dvm_")}
        assert mine == {"dvm_rule": "isolume", "dvm_n_sub": int(attrs["column_n_sub"]),
                        "dvm_light_source": "solar", "dvm_attenuation": "chl",
                        "dvm_calendar_mapping": "exact", "dvm_chl_stream": "ocean",
                        "dvm_chl_variable": "CHL", "dvm_k_w": 0.04, "dvm_a_chl": 0.03}, mine
        assert ref_attrs["dvm_calendar_mapping"] == "exact"
    assert np.abs(depths["chl2"] - depths["nan"]).max() > 10.0, depths


# ---------------------------------------------------------------------------
# 7. units and parse refusals
# ---------------------------------------------------------------------------

_SWR = {"source": "swr", "stream": "atmos", "units": "W m-2"}
_PAR0 = {"source": "par0", "stream": "atmos", "units": "umol m-2 s-1"}
_CHL = {"kind": "chl", "stream": "bgc"}
_SWITCH = {"rule": "solar_switch", "w_down": 0.01, "day_band": [100.0, 150.0],
           "night_band": [0.0, 30.0]}
_PARSE_REFUSALS = [
    ("swr_in_umol", _isolume({**_SWR, "units": "umol m-2 s-1"}),
     "light.units: 'umol m-2 s-1': swr is in W m-2, so i_pref must be in W m-2; there is no "
     "conversion"),
    ("units_missing", _isolume({"source": "swr", "stream": "atmos"}),
     "light.units is required with light.source swr; valid: W m-2, umol m-2 s-1 (the units "
     "of i_pref and of the light)"),
    ("units_unknown", _isolume({**_PAR0, "units": "lux"}),
     "light.units: 'lux'; valid: W m-2, umol m-2 s-1 (the units of i_pref and of the light)"),
    ("f_par_0.6", _isolume({**_SWR, "f_par": 0.6}),
     "light.f_par: 0.6; valid: a finite number in [0.4, 0.5]"),
    ("f_par_with_par0", _isolume({**_PAR0, "f_par": 0.43}),
     "light: unknown key f_par; valid: source, stream, units"),
    ("i_zen_with_swr", _isolume({**_SWR, "i_zen": 1.0}),
     "light: unknown key i_zen; valid: source, stream, units, f_par"),
    ("k_c_with_chl", _isolume(_SWR, {**_CHL, "k_c": 0.04}),
     "attenuation: unknown key k_c; valid: kind, stream, k_w, a_chl"),
    ("k_w_0", _isolume(_SWR, {**_CHL, "k_w": 0}),
     "attenuation.k_w: 0.0; valid: a finite number of 1/m > 0"),
    ("a_chl_negative", _isolume(_SWR, {**_CHL, "a_chl": -1}),
     "attenuation.a_chl: -1.0; valid: a finite number of m2 per mg Chl >= 0"),
    ("stream_not_a_name", _isolume({**_SWR, "stream": 3}),
     "light.stream: 3; valid: the name of an entry of data.aux_streams"),
    ("write_phase_isolume", _isolume(_SWR, write_phase=True),
     "write_phase: true is a diagnostic of rule solar_switch (its day/night test), not of rule "
     "isolume; valid: write_phase: false, or rule: solar_switch"),
    ("write_phase_not_bool", {"dvm": {**_SWITCH, "write_phase": 1}},
     "write_phase: 1; valid: true or false"),
]


@pytest.mark.parametrize("name, modules, message", _PARSE_REFUSALS,
                         ids=[r[0] for r in _PARSE_REFUSALS])
def test_units_and_parse_refusals(name, modules, message, tmp_path):
    """Each refusal of the new keys from the configured entry (``load_config``, ``kelp info``
    and ``kelp run`` raise it), naming the key and the valid values: ``swr`` with ``light.units:
    umol m-2 s-1`` (no conversion), ``f_par`` outside ``[0.4, 0.5]`` or with ``par0``,
    ``i_zen`` with ``swr``, ``k_c`` with ``chl``, ``k_w <= 0``, ``a_chl < 0``, ``write_phase:
    true`` with ``isolume``.

    Mutant per row: the check dropped -> red (accepted, or refused later with another
    message)."""
    from tests.test_dvm_module import _refused
    for text in _refused(tmp_path, modules):
        assert text == f"modules.dvm: {message}", text


def test_stream_refusals(tmp_path, capsys):
    """A light stream that the configuration does not have is refused with the module's
    requirement (``load_config``, ``kelp info``, ``kelp run``); ``par0`` in ``umol m-2 s-1``
    on a stream whose PAR is in W m-2 is refused before any output by ``kelp info`` (exit 1)
    and ``run_tracking`` (KELP converts no units).

    Mutant: the ``par0`` requirement without ``units`` -> red (the run starts)."""
    from tests.test_dvm_module import _refused
    req = ("FieldRequirement(stream='atmos', var='swr', role='passive_step', evaluator=None, "
           "params=None, north=None, level=None, units='W m-2', max_interval_s=10800.0, "
           "warn_interval_s=3600.0, source_var=None)")
    (tmp_path / "missing").mkdir()
    for text in _refused(tmp_path / "missing", _isolume(_SWR)):
        assert text == (f"modules.dvm: field requirement {req} requires data.aux_streams.atmos, "
                        "which the configuration does not have"), text

    path = _hourly_light(tmp_path / "par.nc", var="PAR", units="W m-2")
    cfg = _case(tmp_path / "run", modules_cfg=_isolume(_PAR0),
                streams={"atmos": {"reader": "cf_latlon", "path": path,
                                   "variables": {"par": "PAR"}, "time_stamp": "end",
                                   "time_window": "1 h"}})
    want = ("data.aux_streams.atmos: variables.par: PAR is in 'W m-2' (its units attribute, the "
            "class W m-2); the module needs umol m-2 s-1, and KELP converts no units")
    rc, out, err = _info(cfg, capsys)
    assert rc == 1 and want in err, (out, err)
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    before = sorted(p.name for p in (tmp_path / "run").iterdir())
    with pytest.raises(ValueError, match="KELP converts no units"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_tracking(load_config(str(cfg)))
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == before


def test_par0_cadence_and_chl_units(tmp_path, capsys):
    """The light records may be at most 3 h apart, a warning above 1 h, for ``par0`` as for
    ``swr``: a 6-hourly PAR stream is refused by ``kelp info`` (exit 1, the 10800 s limit),
    a 2-hourly one is accepted with the warning of the 3600 s the sources resolve, an hourly
    one without it; a chlorophyll field in W m-2 is refused (KELP converts no units).

    Mutants: the ``par0`` requirement without ``max_interval_s`` and ``warn_interval_s``
    -> red; the ``chl`` requirement without ``units`` -> red."""
    light = {"source": "par0", "stream": "atmos", "units": "umol m-2 s-1"}
    results = {}
    for case, hours in (("6h", 6), ("2h", 2), ("1h", 1)):
        stamps = np.arange(6, dtype=np.float64) * hours * H
        path = _latlon_file(tmp_path / f"par_{case}.nc", "PAR", stamps,
                            np.linspace(0.0, 500.0, 6), units="umol m-2 s-1")
        cfg = _case(tmp_path / case, modules_cfg=_isolume(light, i_pref=2.0),
                    streams={"atmos": {"reader": "cf_latlon", "path": path,
                                       "variables": {"par": "PAR"}, "time_stamp": "end",
                                       "time_window": f"{hours} h"}})
        results[case] = _info(cfg, capsys)
    rc, out, err = results["6h"]
    assert rc == 1, (out, err)
    assert "role par: the interval between records" in err, err
    assert "longer than the module's limit of 10800 s" in err, err
    rc, out, err = results["2h"]
    assert rc == 0, err
    assert "longer than the 3600 s the module's sources resolve" in out + err, (out, err)
    rc, out, err = results["1h"]
    assert rc == 0, err
    assert "the module's sources resolve" not in out + err, (out, err)

    chl = _latlon_file(tmp_path / "chl_wm2.nc", "CHL", np.arange(12) * H, np.zeros(12),
                       units="W m-2")
    cfg = _case(tmp_path / "chl", modules_cfg=_isolume(_SWR, {"kind": "chl", "stream": "ocean"},
                                                       i_pref=20.0),
                streams={"atmos": _swr_stream(tmp_path),
                         "ocean": {"reader": "cf_latlon", "path": chl,
                                   "variables": {"chl": "CHL"}, "time_averaging": "instant"}})
    rc, out, err = _info(cfg, capsys)
    want = ("data.aux_streams.ocean: variables.chl: CHL is in 'W m-2' (its units attribute, the "
            "class W m-2); the module needs mg m-3, and KELP converts no units")
    assert rc == 1 and want in err, (out, err)


# ---------------------------------------------------------------------------
# 8. the outer-step warning of a held light
# ---------------------------------------------------------------------------

def _switch_lines(out):
    return [s for s in out.splitlines() if "'switch timing'" in s]


def test_outer_step_warning(tmp_path, capsys):
    """With ``swr``, ``dt = 1200`` s and ``dt_switch = 600`` s, ``kelp info`` prints exactly
    one switch-timing warning: the light is held over the outer step, so more sub-steps do
    not help, and the switch guard sets no sub-steps (``dt_switch = 100`` leaves ``N_sub``
    at the layer term's 5); the ``solar`` source keeps the sub-step guard (``dt_switch =
    100`` gives ``N_sub = 12``) and draws no such warning.

    Mutants: the sub-step guard kept for a field light -> red (``N_sub 12``); the outer guard
    dropped -> red (no warning)."""
    streams = {"atmos": _swr_stream(tmp_path)}
    solar = {"source": "solar", "i_zen": 1000.0}
    for case, light, dt_switch, n_sub, warned in (("swr600", _SWR, 600.0, 5, True),
                                                   ("swr100", _SWR, 100.0, 5, True),
                                                   ("solar600", solar, 600.0, 5, False),
                                                   ("solar100", solar, 100.0, 12, False)):
        cfg = _case(tmp_path / case, modules_cfg=_isolume(light, dt_switch=dt_switch),
                    streams=streams if light is _SWR else {}, dt=1200.0, n_steps=2)
        if light is not _SWR:
            doc = yaml.safe_load(cfg.read_text())
            doc["data"].pop("aux_streams")
            cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
        rc, out, err = _info(cfg, capsys)
        assert rc == 0, err
        assert (f"  Column step:       N_sub {n_sub}, dt_sub {1200.0 / n_sub:g} s, 1 vertical "
                "velocity term") in out.splitlines(), (case, out)
        lines = _switch_lines(out)
        if warned:
            assert lines == [
                f"  warning: modules.dvm: the outer-step guard 'switch timing' (dt_switch = "
                f"{dt_switch:g} s; the light field is held over the step) needs |dt| <= "
                f"{dt_switch:g} s; the run's dt is 1200 s; dt = {dt_switch:g} s satisfies it "
                "(more sub-steps do not)"], (case, out)
        else:
            assert lines == [], (case, out)


# ---------------------------------------------------------------------------
# 9. dvm_phase
# ---------------------------------------------------------------------------

def _days_since_j2000(t):
    """``JD - 2451545.0`` of the run-clock time ``t`` (s since the epoch), by datetime."""
    base = (_dt.datetime(2001, 1, 31) - _dt.datetime(2000, 1, 1, 12)).total_seconds()
    return (base + np.asarray(t, dtype=np.float64)) / 86400.0


def test_dvm_phase_matches_switch_day_test(tmp_path):
    """``write_phase: true`` on ``solar_switch`` (``h_c = 0``) over the sunrise of 31
    January 2001 near (5 E, 5 N), 16 steps of 1800 s: each record (the step end
    ``t_(g+1)``) holds ``sin_solar_elevation(n_j2000(t_g), lon_g, lat_g) > sin h_c`` at the
    start of step ``g`` (0 night, 1 day; both occur), as ``uint8`` with ``_FillValue`` 255
    and the flags ``0 night``, ``1 day``; the positions are bit-identical to the run without
    ``write_phase``; the attribute ``dvm_phase_written = 1``.  At the boundary the phase is
    night: ``sin h`` equal to ``sin h_c`` gives 0.

    The property is never checkpointed (``restart=False``): the run's restart holds no
    ``dvm_phase``.

    Mutants: ``>=`` in the day test -> red (the boundary); the phase at the step end -> red
    (the record of the sunrise step); ``restart=True`` -> red."""
    import netCDF4
    seeds = SEEDS
    switch = {**_SWITCH, "w_down": 0.005, "day_band": [50.0, 60.0], "night_band": [5.0, 10.0]}
    runs = {}
    for case, settings in (("phase", {**switch, "write_phase": True}), ("plain", switch)):
        cfg = _case(tmp_path / case, modules_cfg={"dvm": settings}, streams=None, n_steps=16,
                    dt=1800.0, n_time=10)
        doc = yaml.safe_load(cfg.read_text())
        doc["data"].pop("aux_streams")
        cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
        runs[case] = _run(cfg)
    traj, attrs = runs["phase"]
    plain, plain_attrs = runs["plain"]
    for name in ("lon", "lat", "z", "status"):
        np.testing.assert_array_equal(np.asarray(traj[name]), np.asarray(plain[name]))
    phase = np.asarray(traj["dvm_phase"])
    assert phase.dtype == np.uint8
    lon0 = _start_values(traj, "lon", seeds)
    lat0 = _start_values(traj, "lat", seeds)
    n_rec = phase.shape[1]
    t0 = np.arange(n_rec, dtype=np.float64) * 1800.0
    want = np.zeros(phase.shape, dtype=np.uint8)
    for p in range(phase.shape[0]):
        for g in range(n_rec):
            s = dvm.sin_solar_elevation(float(_days_since_j2000(t0[g])), lon0[p, g], lat0[p, g])
            want[p, g] = 1 if s > 0.0 else 0
    np.testing.assert_array_equal(phase, want)
    assert set(np.unique(phase)) == {0, 1}
    assert attrs["dvm_phase_written"] == 1 and "dvm_phase_written" not in plain_attrs
    # a diagnostic, never checkpointed: restart=False, and the run's restart has no dvm_phase
    (spec,) = dvm.DielMigration.parse_config({**switch, "write_phase": True}).properties()
    assert spec.name == "dvm_phase" and spec.restart is False and spec.to_write is True
    restarts = sorted((tmp_path / "phase").glob("*_restart.nc"))
    assert len(restarts) == 1, restarts
    with netCDF4.Dataset(str(restarts[0])) as ds:
        names = list(ds.variables) + [v for g in ds.groups.values() for v in g.variables]
    assert not [v for v in names if "dvm_phase" in v], names
    with netCDF4.Dataset(str(tmp_path / "phase" / "out.nc")) as ds:
        var = ds.variables["dvm_phase"]
        assert int(var.getncattr("_FillValue")) == 255
        assert list(var.getncattr("flag_values")) == [0, 1]
        assert var.getncattr("flag_meanings") == "night day"
    # the boundary: the sun exactly at h_c is night
    for lon, lat, n in ((5.0, 5.0, 396.25), (-30.0, 65.0, 3407.5), (150.0, -60.0, 0.0)):
        s = dvm.sin_solar_elevation(n, lon, lat)
        assert dvm.dvm_phase_of(lon, lat, n, s) == 0.0
        assert dvm.dvm_phase_of(lon, lat, n, s - 1e-12) == 1.0


# ---------------------------------------------------------------------------
# 10. the v1 configurations
# ---------------------------------------------------------------------------

#: the library versions the fingerprints below were computed with, the JIT on (a fingerprint
#: hashes the versions, and the walk of the code differs without the JIT)
V1_VERSIONS = ("3.13.13 | packaged by conda-forge | (main, Apr  8 2026, 02:00:33) [GCC 14.3.0]",
               "0.65.1", "0.47.0", "2.4.6")
_SOLAR_SHA = "7379614bd0e1cbdee4fd8d4e2958023b0ab45cefce64197b1ce557bb33e44816"
_ISOLUME_SHA = "4ca998512ff34731a6bf1999818776bb12c02eea35da9f247210e0ce7803785f"
_FIXED_SHA = "4c356e09eaf79a52612f14d74876639db68b51df95a40a4ca14a2726eef8b39a"
#: name -> (configuration, canonical config, run constants, column-driver text sha256,
#: fingerprint, attributes at N_sub 15 and calendar mapping "labels"), as the module gave them
#: before the light from a field existed
V1_CASES = {
    "solar_switch": (
        {"rule": "solar_switch", "w_down": 0.01, "day_band": [100.0, 150.0],
         "night_band": [0.0, 30.0]},
        {"rule": "solar_switch", "w_down": 0.01, "w_up": 0.01, "day_band": [100.0, 150.0],
         "night_band": [0.0, 30.0], "h_c": 0.0, "dt_switch": 600.0},
        {"w_down": 0.01, "w_up": 0.01, "day_t": 100.0, "day_b": 150.0, "night_t": 0.0,
         "night_b": 30.0, "sin_h_c": 0.0},
        _SOLAR_SHA, "0ecba363a46bff38bcab9a83a493977a",
        {"dvm_rule": "solar_switch", "dvm_n_sub": 15, "dvm_h_c_deg": 0.0,
         "dvm_calendar_mapping": "labels"}),
    "solar_switch_reverse": (
        {"rule": "solar_switch", "w_down": 0.01, "w_up": 0.005, "day_band": [0.0, 20.0],
         "night_band": [50.0, 80.0], "h_c": -12, "dt_switch": 100.0, "write_phase": False},
        {"rule": "solar_switch", "w_down": 0.01, "w_up": 0.005, "day_band": [0.0, 20.0],
         "night_band": [50.0, 80.0], "h_c": -12.0, "dt_switch": 100.0},
        {"w_down": 0.01, "w_up": 0.005, "day_t": 0.0, "day_b": 20.0, "night_t": 50.0,
         "night_b": 80.0, "sin_h_c": math.sin(-12.0 * dvm.D2R)},
        _SOLAR_SHA, "0ecba363a46bff38bcab9a83a493977a",
        {"dvm_rule": "solar_switch", "dvm_n_sub": 15, "dvm_h_c_deg": -12.0,
         "dvm_calendar_mapping": "labels"}),
    "isolume": (
        {"rule": "isolume", "w_down": 0.01, "i_pref": 5.0e-3,
         "light": {"source": "solar", "i_zen": 1.0}},
        {"rule": "isolume", "w_down": 0.01, "w_up": 0.01, "i_pref": 0.005,
         "light": {"source": "solar", "i_zen": 1.0, "i_s": 1e-06, "epsilon": 0.001},
         "attenuation": {"kind": "constant", "k_c": 0.04}, "deadband": 0.0, "z_min": 0.0,
         "z_max": None, "dt_switch": 600.0},
        {"w_down": 0.01, "w_up": 0.01, "i_pref": 0.005, "i_zen": 1.0, "i_s": 1e-06,
         "eps": 0.001, "k_c": 0.04, "deadband": 0.0, "z_min": 0.0,
         "z_max": sys.float_info.max},
        _ISOLUME_SHA, "10dce7c2ee27c52d8cc6c52c96b06f6f",
        {"dvm_rule": "isolume", "dvm_n_sub": 15, "dvm_light_source": "solar",
         "dvm_attenuation": "constant", "dvm_calendar_mapping": "labels"}),
    "isolume_full": (
        {"rule": "isolume", "w_down": 0.004, "i_pref": 1e-3,
         "light": {"source": "solar", "i_zen": 1500.0, "i_s": 0.0, "epsilon": 1e-4},
         "attenuation": {"kind": "constant", "k_c": 0.1}, "deadband": 2.0, "z_min": 10.0,
         "z_max": 400.0},
        {"rule": "isolume", "w_down": 0.004, "w_up": 0.004, "i_pref": 0.001,
         "light": {"source": "solar", "i_zen": 1500.0, "i_s": 0.0, "epsilon": 0.0001},
         "attenuation": {"kind": "constant", "k_c": 0.1}, "deadband": 2.0, "z_min": 10.0,
         "z_max": 400.0, "dt_switch": 600.0},
        {"w_down": 0.004, "w_up": 0.004, "i_pref": 0.001, "i_zen": 1500.0, "i_s": 0.0,
         "eps": 0.0001, "k_c": 0.1, "deadband": 2.0, "z_min": 10.0, "z_max": 400.0},
        _ISOLUME_SHA, "10dce7c2ee27c52d8cc6c52c96b06f6f",
        {"dvm_rule": "isolume", "dvm_n_sub": 15, "dvm_light_source": "solar",
         "dvm_attenuation": "constant", "dvm_calendar_mapping": "labels"}),
    "fixed_band": (
        {"rule": "fixed_band", "w_down": 0.01, "band": [50.0, 80.0]},
        {"rule": "fixed_band", "w_down": 0.01, "w_up": 0.01, "band": [50.0, 80.0]},
        {"w_down": 0.01, "w_up": 0.01, "band_t": 50.0, "band_b": 80.0},
        _FIXED_SHA, "1e7d23eee19860a2c1b5400b0c077446",
        {"dvm_rule": "fixed_band", "dvm_n_sub": 15}),
}


@pytest.mark.parametrize("name", sorted(V1_CASES))
def test_v1_configs_unchanged(name, monkeypatch):
    """Every rule's configuration without the new keys (and with ``write_phase: false``): the
    canonical config, the run constants, no property and no field requirement, the column
    driver's text (sha256) and, with the libraries the literals were computed with and the
    JIT on, its fingerprint (without the root ``rint``, which came later and which every
    fingerprint walks), and the attributes equal the module's before the light from a field existed.

    Mutants: ``write_phase: false`` written into the canonical config -> red; the solar
    isolume kernel's inputs given the chlorophyll inputs -> red (another driver text)."""
    import numba
    import llvmlite
    from kelp.api import Preflight, RunSubsteps
    from kelp.backends.numba.driver_gen import bind_kernel
    from kelp.backends.numba import ops_numba
    from kelp.engine.preflight import _render
    roots = tuple(fn for fn in ops_numba.fingerprint_roots()
                  if fn is not ops_numba._OVERLOADS["rint"])
    monkeypatch.setattr(ops_numba, "fingerprint_roots", lambda: roots)
    raw, canonical, constants, sha, fp, attributes = V1_CASES[name]
    m = dvm.DielMigration.parse_config(raw)
    assert m.canonical_config() == canonical
    assert m._constants() == constants
    assert m.properties() == () and m.required_fields() == ()
    kernels = tuple(bind_kernel(k, m.module_id) for k in m.kernels())
    assert [k.spec.hook for k in kernels] == ["vertical_velocity"]
    source, got_fp, _layout, _ = _render(kernels, "vertical_velocity", "column")
    assert hashlib.sha256(source.encode("utf-8")).hexdigest() == sha
    versions = (sys.version, numba.__version__, llvmlite.__version__, np.__version__)
    if versions == V1_VERSIONS and not numba.config.DISABLE_JIT:
        assert got_fp == fp
    consts = dict(constants)
    if m.rule != "fixed_band":
        consts["calendar_mapping"] = 1.0
    got = m.attributes(Preflight(constants=consts), RunSubsteps(n_sub=15, dt_sub=240.0))
    assert got == attributes and {k: type(v) for k, v in got.items()} == {
        k: type(v) for k, v in attributes.items()}


# ---------------------------------------------------------------------------
# 11. the rules of kernel code: every branch reached
# ---------------------------------------------------------------------------

_NEW_KERNELS = ("chl_attenuation", "w_isolume_field", "w_isolume_field_chl",
                "w_isolume_solar_chl", "dvm_phase_of")


def test_ast_enrolment(monkeypatch):
    """The new functions are kernel functions of an enrolled physics module and have a
    rule-3 table; over each table every ``ops.select`` of the function (and of the helpers it
    calls) takes both branches, ``I0`` falls below the floor ``1e-12·i_pref`` and a Chl
    below 0 occurs (the light and Chl valid and missing, day and night, ``h_c`` at both ends
    of its range and exactly at the sun's elevation).

    Mutant: a light or Chl row of the table removed -> red (a branch not reached)."""
    from tests import test_physics_ast as ast_rules
    assert "kelp.modules.dvm" in ast_rules.PHYSICS_MODULES
    names = {fn.__name__ for fn in dvm.KERNEL_FUNCTIONS}
    assert set(_NEW_KERNELS) <= names
    seen = {}
    floor_hits = []
    real_select, real_maximum = ops.select, ops.maximum

    def select(cond, a, b):
        frame = sys._getframe(1)
        seen.setdefault((frame.f_code.co_name, frame.f_lineno), set()).add(bool(cond))
        return real_select(cond, a, b)

    def maximum(a, b):
        frame = sys._getframe(1)
        if frame.f_code.co_name == "isolume_band" and a < b:
            floor_hits.append(a)
        return real_maximum(a, b)

    monkeypatch.setattr(ops, "select", select)
    monkeypatch.setattr(ops, "maximum", maximum)
    for name in _NEW_KERNELS:
        rows = ast_rules.RULE3_INPUTS[f"kelp.modules.dvm.{name}"]
        fn = getattr(dvm, name)
        seen.clear()
        floor_hits.clear()
        chl_seen = []
        for row in rows:
            fn(*row)
            if name != "dvm_phase_of" and "chl" in name:
                chl_seen.append(row[fn.__code__.co_varnames.index("chl")])
        assert seen, name
        for site, branches in seen.items():
            assert branches == {True, False}, (name, site, branches)
        if name in ("w_isolume_field", "w_isolume_field_chl"):
            assert floor_hits, name
        if chl_seen:
            assert min(chl_seen) < 0.0, name
