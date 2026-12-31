"""``modules.sea_ice`` with the ice of FVCOM files: cover and volume at the nodes, speed at the elements,
0 where the model has no ice.

The first test writes one ice field twice, as FVCOM and as FESOM2 write it: every variable of the output
must be the same, since the module on FESOM2 meshes has tests of its own.  The others work the answer out."""
from __future__ import annotations

import netCDF4
import numpy as np
import pytest
import xarray as xr

from kelp.core.particles import FailureReason, ParticleStatus
from tests import _surface_drift_synth as sd
from tests._fvcom_files import DT, M, SIGLEV, Case, write
from tests.test_sigma_modules import BED, FLAT, T0, U, V, _run, generated  # noqa: F401

ALIVE, SURFACED, RETIRED = (int(ParticleStatus[n]) for n in ("ALIVE", "SURFACED", "RETIRED"))
FROZEN_IN = int(FailureReason.FROZEN_IN)
ROLES = {"u": "uuice", "v": "vvice", "conc": "aice", "volume": "vice"}
N_T = 8


def _cover(x, t):
    """The edge of the ice goes 2 km east in 3 hours and 5 km back in the 4 after them."""
    h = t / DT
    edge = 0.045 + (0.006 * h if h <= 3 else 0.018 - 0.0115 * (h - 3))
    return 0.9 * np.clip((edge - x) / 0.02, 0.0, 1.0)


def _drift(t):
    return 0.25 + 0.02 * t / DT, -0.04


def _with_ice(case, cover=_cover, drift=_drift, thick=0.8):
    a = np.array([cover(case.lon, t) for t in case.t])
    ice = (a[:, case.tri] > 0.001).sum(2) >= 2
    u, v = np.array([drift(t) for t in case.t]).T[..., None]
    case.extra.update(aice=(("time", "node"), a), vice=(("time", "node"), thick * a),
                      uuice=(("time", "nele"), u * ice), vvice=(("time", "nele"), v * ice))
    return case


def _units(path):
    with netCDF4.Dataset(str(path), "a") as nc:
        for name, unit in {"aice": "", "vice": "m", "uuice": "meters s-1", "vvice": "meters s-1"}.items():
            nc[name].units = unit
    return path


@pytest.fixture(scope="module")
def twins(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ice")
    per = lambda values: lambda x, y, s, t: values[int(np.argmin(np.abs(0.5 * (SIGLEV[:-1] + SIGLEV[1:]) - s)))] + 0 * x
    case = _with_ice(Case(nx=14, bed=lambda x, y: FLAT + 0 * x, u=per(U), v=per(V), n_times=N_T))
    fvcom = _units(write(folder / "fvcom.nc", case))
    mesh = sd.fesom2_mesh(folder, lon0=0.0, lat0=0.0, nx=14, ny=7, step=0.01, z_levels=-SIGLEV * FLAT)
    lon, _, _ = sd.mesh_points(mesh)
    layers = lambda a: np.broadcast_to(np.asarray(a)[None, :, None], (N_T, 4, lon.size)).copy()
    time = sd._time(T0 + case.t)
    zero = np.zeros((N_T, lon.size))
    xr.Dataset({"unod": (("time", "nz1", "nod2"), layers(U)), "vnod": (("time", "nz1", "nod2"), layers(V)),
                "w": (("time", "nz", "nod2"), np.zeros((N_T, 5, lon.size))), "ssh": (("time", "nod2"), zero)},
               coords=time).to_netcdf(folder / "ocean.nc")
    a = np.array([_cover(lon, t) for t in case.t])
    u, v = np.array([_drift(t) for t in case.t]).T[..., None]
    # the nodes of a triangle with ice, of which one may have no cover: one column beyond the edge
    near = (a > 0.001) | np.array([_cover(lon - 0.01, t) > 0.001 for t in case.t])
    xr.Dataset({"a_ice": (("time", "nod2"), a, {"units": "1"}), "m_ice": (("time", "nod2"), 0.8 * a, {"units": "m"}),
                "uice": (("time", "nod2"), u * near, {"units": "m/s"}),
                "vice": (("time", "nod2"), v * near, {"units": "m/s"})},
               coords=time).to_netcdf(folder / "ice.nc")
    return {"folder": folder, "fvcom": (fvcom, fvcom, fvcom, ROLES),
            "fesom2": (mesh, folder / "ocean.nc", folder / "ice.nc",
                       {"u": "uice", "v": "vice", "conc": "a_ice", "volume": "m_ice"})}


def _seeds(n=24, depth=0.0):
    rng = np.random.default_rng(4)
    return np.column_stack([rng.uniform(0.015, 0.06, n), rng.uniform(0.025, 0.035, n), rng.uniform(0, 1, n) * depth])


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
@pytest.mark.parametrize("mode", ["pure", "two_state_2d", "two_state_3d"])
def test_the_answer_is_that_of_the_ice_at_the_nodes(twins, mode):
    """Mutants: every element in the mean of the speed; the volume taken for the thickness; the gate of the
    module closed for this mesh."""
    three_d, out = mode.endswith("3d"), {}
    for kind in ("fvcom", "fesom2"):
        mesh, ocean, ice, names = twins[kind]
        if mode == "pure":
            module = {"mode": "pure", "conc_var": names["conc"], "volume_var": names["volume"], "diagnostics": True}
            out[kind] = _run(twins["folder"], f"{mode}_{kind}", kind, mesh, ice, _seeds(), {"sea_ice": module},
                             steps=36, three_d=False, uv_interp="barycentric",
                             mode={"var_u": names["u"], "var_v": names["v"], "var_w": None, "var_eta": None})
            continue
        module = {"mode": "two_state", "stream": "ice", "A_in": 0.3, "A_out": 0.15, "counts": True,
                  "diagnostics": True, "thickness_source": "volume",
                  **({"z_entrain": 3.0, "z_release": 2.0} if three_d else {})}
        stream = {**sd.stream(ice, names), "reader": kind}
        out[kind] = _run(twins["folder"], f"{mode}_{kind}", kind, mesh, ocean, _seeds(depth=6.0 * three_d),
                         {"sea_ice": module}, steps=36, three_d=three_d, streams={"ice": stream}, z0b_min=0.0)
    a, b = out["fvcom"], out["fesom2"]
    np.testing.assert_array_equal(a["status"], b["status"])
    for name in sorted(set(b) - {"time", "trajectory", "status"}):
        scale = M if "lon" in name or "lat" in name else 1.0
        np.testing.assert_allclose(a[name] * scale, b[name] * scale, rtol=1e-6, atol=1e-4, err_msg=name)
    assert set(a) == set(b)
    if mode == "pure":
        assert np.unique((b["status"] == RETIRED).sum(1)).size > 5 and {ALIVE, RETIRED} == set(np.unique(b["status"]))
    else:
        assert b["ice_entries"].sum() >= 5 and b["ice_releases"].sum() >= 5
        assert {ALIVE, SURFACED} <= set(np.unique(b["status"]))


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
def test_into_the_ice_and_out_of_it_over_a_slope_with_a_tide(tmp_path):
    """No current, ice for the first 3 of 7 hours, and a surface that rises.  A particle above
    ``z_entrain`` freezes in, sits at the surface and goes with the ice; the ice gone, it is put 2 m
    deep and keeps from there its share of the water.  One below ``z_entrain`` stays in its layer.
    Mutants: the released particle keeps its depth; the depth of the entry as a share of the water."""
    cover = lambda x, t: 0 * x + (0.9 if t <= 3 * DT else 0.0)
    tide = lambda t: 0.4 * t / DT
    case = Case(bed=lambda x, y: BED(x), zeta=lambda x, y, t: tide(t) + 0 * x, u=lambda x, y, s, t: 0 * x, n_times=N_T)
    path = _units(write(tmp_path / "a.nc", _with_ice(case, cover, lambda t: (0.2, 0.0))))
    x0, z0 = np.array([0.02, 0.03]), np.array([1.5, 8.0])
    module = {"mode": "two_state", "stream": "ice", "A_in": 0.3, "A_out": 0.15, "z_entrain": 3.0, "z_release": 2.0,
              "counts": True}
    out = _run(tmp_path, "run", "fvcom", path, path, np.column_stack([x0, np.full(2, 0.03), z0]), {"sea_ice": module},
               steps=42, streams={"ice": {**sd.stream(path, ROLES), "reader": "fvcom"}}, z0b_min=0.0)
    t = 600.0 * np.arange(1, 43)
    frozen = out["status"][0] == SURFACED
    assert out["ice_entries"].tolist() == [1, 0] and out["ice_releases"].tolist() == [1, 0]
    assert (out["z"][0, frozen] == 0).all() and frozen.sum() > 10
    first, last = np.flatnonzero(frozen)[[0, -1]]
    way = (out["lon"][0, last] - out["lon"][0, first]) * M * np.cos(np.deg2rad(0.03))
    # from the last record with ice to the first without, the speed falls to 0 with the cover
    after = t[last] - 3 * DT
    np.testing.assert_allclose(way, 0.2 * (t[last] - t[first] - after ** 2 / (2 * DT)), rtol=1e-4)
    free = np.arange(last + 1, 42)
    depth = BED(out["lon"][0, free]) + tide(t[free])
    np.testing.assert_allclose(out["z"][0, free], 2.0 * depth / depth[0], atol=2e-3)
    assert np.ptp(out["z"][0, free]) > 0.05
    np.testing.assert_allclose(out["z"][1], 8.0 * (BED(0.03) + tide(t)) / BED(0.03), atol=2e-3)


def test_the_speed_of_the_ice_needs_its_cover(tmp_path):
    """The run's own velocity is that of the ice, and the files hold no ``aice``."""
    path = _units(write(tmp_path / "a.nc", _with_ice(Case(n_times=N_T))))
    bare = tmp_path / "b.nc"
    with xr.open_dataset(path, decode_times=False, drop_variables=["siglay", "siglev"]) as ds:
        ds.drop_vars("aice").to_netcdf(bare)
    with pytest.raises(ValueError, match="aice"):
        _run(tmp_path, "run", "fvcom", path, bare, _seeds(), {"sea_ice": {"mode": "pure", "conc_var": "aice"}},
             three_d=False, uv_interp="barycentric", mode={"var_u": "uuice", "var_v": "vvice"})
