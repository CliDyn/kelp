"""Pure sea ice on real output: the native CORE2 FESOM2 ice drift against its
HEALPix z7 remap (the pattern of ``tests/test_healpix_native_twin.py``).

Data (the file names as the native and the twin directories name them):

- ``KELP_TEST_NATIVE_DATA``: the native CORE2 output directory with
  ``fesom.mesh.diag.nc`` and the daily ``uice.fesom.2005.nc``,
  ``vice.fesom.2005.nc``, ``a_ice.fesom.2005.nc`` (node fields, 365 daily
  means of 2005, end-stamped, the concentration a fraction under a ``%``
  attribute);
- ``KELP_TEST_DATA``: the HEALPix twin directory with the z7 ice stores
  ``uice.fesom.2005.hpz7.nc``, ``vice.fesom.2005.hpz7.nc``,
  ``a_ice.fesom.2005.hpz7.nc`` (one variable each) and the ocean twin store
  of 2005 at z7 (``uo``, ``vo``), whose finite surface velocity is the wet
  mask (``mesh.wet_mask_vars: [uo, vo]``).

Unset or incomplete: every data test is skipped (``@slow``).  The one test
of the edge-excuse helper needs no data and runs in the default suite.

**Runs.** Seeds on a 50 km lattice of a polar Lambert azimuthal equal-area
projection on the sphere (radius 6 371 228 m, closed-form inverse) north of
70 N, kept where the native concentration at the particle (the masked
interpolation's concentration on the native mesh at the first record) is at
least 0.5 and the point lies in an element of both meshes.  Both runs: 30
daily RK2 steps from the first record, ``data.time_averaging: mean``,
``numerics.temporal_interp: true``, ``mesh.rotation: fesom2``,
``modules.sea_ice`` with its defaults (``conc_min`` 0.15).

**Checks.** (1) The decoded time axes of the three ice stores equal the
native files' axis exactly, and so do the two runs' output time axes. (2)
The particles ``ALIVE`` after 30 days are the same in both runs, except
those whose neighbourhood on the native mesh straddles the ice edge: the
element containing the native final position and every element sharing a
vertex with it hold a vertex with native ``a_ice >= conc_min`` and a vertex
with ``a_ice < conc_min`` at the last record the run reaches (record 30).
(3) The median great-circle separation (sphere of 111 120 m per degree) of
the particles ``ALIVE`` in both runs stays below 1.5 times its first
measurement (:data:`FIRST_SEPARATION_KM`).

**Reader check** (deterministic): over the 31 daily records of March 2005
as the FESOM2 reader returns them (``var_u: uice``, ``var_v: vice``, the
concentration a fraction) and the pooled (record, node) pairs with
``a_ice >= 0.15``: median speed ``hypot(uice, vice)`` 5.05 cm/s north of
80 N, 1.83 cm/s in 70-80 N, 7.30 cm/s in the Southern Hemisphere (each
within 0.01); 4.0 % exact zeros north of 80 N and 35.4 % of the non-zero
pairs below 1 cm/s in 70-80 N (each within 0.1 percentage points).

**Honesty pass.** Each perturbation of the twin run makes at least one of
the checks (1)-(3) fail: the twin started one record later (a one-day time
offset), the twin without the concentration mask (no ``modules`` section),
the units forced to percent, ``vice`` with its sign flipped, ``uice`` and ``vice`` swapped (the last
two on the opened twin dataset).  A perturbed run that KELP refuses counts
as caught.  The honesty tests need the frozen separation bound.
"""
from __future__ import annotations

import io
import math
import os
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.core.geometry import METERS_PER_DEG_LAT
from kelp.core.particles import ParticleStatus

from tests import test_healpix_real_core2 as _healpix_twin_names

_NATIVE = os.environ.get("KELP_TEST_NATIVE_DATA", "")
_DATA = os.environ.get("KELP_TEST_DATA", "")
NATIVE_MESH = "fesom.mesh.diag.nc"
NATIVE_ICE = {"uice": "uice.fesom.2005.nc", "vice": "vice.fesom.2005.nc",
              "a_ice": "a_ice.fesom.2005.nc"}
TWIN_ICE = {"uice": "uice.fesom.2005.hpz7.nc", "vice": "vice.fesom.2005.hpz7.nc",
            "a_ice": "a_ice.fesom.2005.hpz7.nc"}
#: the ocean twin store of 2005 at z7: the file name the HEALPix twin tests use
TWIN_OCEAN = Path(_healpix_twin_names._Z7).name


def _have_data() -> bool:
    if not (_NATIVE and _DATA):
        return False
    native = [NATIVE_MESH, *NATIVE_ICE.values()]
    twin = [TWIN_OCEAN, *TWIN_ICE.values()]
    return (all((Path(_NATIVE) / f).exists() for f in native)
            and all((Path(_DATA) / f).exists() for f in twin))


#: the marks of every test that reads the data
data_gate = pytest.mark.skipif(
    not _have_data(),
    reason="native CORE2 ice output and its z7 HEALPix ice twin not available "
           "(set KELP_TEST_NATIVE_DATA and KELP_TEST_DATA)")

N_STEPS = 30
DT = 86400.0
CONC_MIN = 0.15
#: the lattice: spacing and the radius of the projection sphere (m)
SPACING_M = 50000.0
R_LAEA = 6371228.0
#: the first measurement of the median paired separation after 30 days (km),
#: written with its date and commit by the first run with data; None: not yet
FIRST_SEPARATION_KM = 0.3148  # measured 2026-12-21: median 0.31478 km over 3441 particles alive in both runs
#: the reader check: (median cm/s, its tolerance) per region; shares in %
MEDIAN_CM_S = {"north_of_80": 5.05, "band_70_80": 1.83, "south": 7.30}
MEDIAN_TOL = 0.01
ZEROS_NORTH_PCT, SLOW_BAND_PCT, SHARE_TOL = 4.0, 35.4, 0.1

ALIVE = int(ParticleStatus.ALIVE)
OUTSIDE = int(ParticleStatus.OUTSIDE)


# ---------------------------------------------------------------------------
# the edge excuse (no data)
# ---------------------------------------------------------------------------

def _straddles_edge(mesh, a_ice_nodes, elem, conc_min) -> bool:
    """Whether the ``conc_min`` contour of the node field ``a_ice_nodes``
    crosses the neighbourhood of element ``elem``: the element and every
    element sharing a vertex with it hold, between them, a vertex with
    ``a_ice >= conc_min`` and a vertex with ``a_ice < conc_min`` (non-finite
    values take no side).  ``elem < 0`` (no containing element): False."""
    elem = int(elem)
    if elem < 0:
        return False
    a = np.asarray(a_ice_nodes, dtype=np.float64)
    elem_nodes = np.asarray(mesh.elem_nodes)
    n2e = np.asarray(mesh.node_to_elems)
    n2e_count = np.asarray(mesh.node_to_elems_count)
    elems = {elem}
    for v in elem_nodes[elem]:
        if v < 0:
            continue
        elems.update(int(e) for e in n2e[v, :n2e_count[v]] if e >= 0)
    verts = {int(v) for e in elems for v in elem_nodes[e] if v >= 0}
    vals = a[sorted(verts)]
    vals = vals[np.isfinite(vals)]
    return bool((vals >= conc_min).any() and (vals < conc_min).any())


def test_straddles_edge_helper():
    """On a 5 x 5 node lon/lat patch (1 degree, two triangles per cell) with
    the centre cell's lower triangle as the element: a neighbourhood with
    one vertex at 0.1 (a vertex of an element sharing only a vertex with the
    element) and the rest at 0.9 straddles the edge; the same 0.1 at a node
    outside the neighbourhood does not; a neighbourhood wholly below (0.1)
    or wholly above (0.9) does not, a vertex exactly at ``conc_min`` counts
    as ice; NaN takes no side; no element (-1) excuses nothing.

    Mutants: only the element's own vertices -> red (the shared-vertex
    neighbour's 0.1 is missed); ``> conc_min`` for ice -> red (0.15 and 0.1
    no longer straddle)."""
    from tests._sea_ice_meshes import lonlat_mesh
    mesh = lonlat_mesh(0.0, 4.0, 0.0, 4.0, 1.0)
    lon, lat = np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat)

    def node(x, y):
        return int(np.flatnonzero((lon == x) & (lat == y))[0])

    # the element (1,1)-(2,1)-(2,2): the lower triangle of the cell [1, 2] x [1, 2]
    centre = {node(1.0, 1.0), node(2.0, 1.0), node(2.0, 2.0)}
    elem = next(e for e in range(mesh.n_elements)
                if set(int(v) for v in mesh.elem_nodes[e][:3]) == centre)
    # its neighbourhood: every element touching (1,1), (2,1) or (2,2)
    inside = node(3.0, 3.0)        # a vertex of an element sharing (2, 2) only
    outside = node(4.0, 4.0)       # touches no element of the neighbourhood
    a = np.full(mesh.n_nodes, 0.9)
    a[inside] = 0.1
    assert _straddles_edge(mesh, a, elem, CONC_MIN)
    a = np.full(mesh.n_nodes, 0.9)
    a[outside] = 0.1
    assert not _straddles_edge(mesh, a, elem, CONC_MIN)
    assert not _straddles_edge(mesh, np.full(mesh.n_nodes, 0.1), elem, CONC_MIN)
    assert not _straddles_edge(mesh, np.full(mesh.n_nodes, 0.9), elem, CONC_MIN)
    a = np.full(mesh.n_nodes, 0.1)
    a[node(2.0, 2.0)] = CONC_MIN
    assert _straddles_edge(mesh, a, elem, CONC_MIN)
    a = np.full(mesh.n_nodes, 0.9)
    a[node(1.0, 1.0)] = np.nan
    assert not _straddles_edge(mesh, a, elem, CONC_MIN)
    a = np.full(mesh.n_nodes, 0.9)
    a[inside] = 0.1
    assert not _straddles_edge(mesh, a, -1, CONC_MIN)


# ---------------------------------------------------------------------------
# configurations and runs
# ---------------------------------------------------------------------------

def _native_dir(base: Path) -> Path:
    """Links to ONLY the 2005 ice files and the mesh, so the yearly-layout
    glob stays cheap."""
    nd = base / "native2005"
    nd.mkdir(parents=True, exist_ok=True)
    for f in (NATIVE_MESH, *NATIVE_ICE.values()):
        dst = nd / f
        if not dst.exists():
            dst.symlink_to(Path(_NATIVE) / f)
    return nd


def _common(seeds: Path, out: Path) -> dict:
    return {
        "mode": {"Fdrift2D": True, "Fdrift3D": False, "var_u": "uice", "var_v": "vice",
                 "time_dir": 1.0, "track_failure_reason": True},
        "numerics": {"integrator": "rk2", "dt": DT, "uv_interp": "barycentric",
                     "temporal_interp": True},
        "time": {"start_time_idx": 0, "n_steps": N_STEPS},
        "modules": {"sea_ice": {"conc_var": "a_ice"}},
        "data": {"inicloud": str(seeds), "output_path": str(out), "time_averaging": "mean"},
    }


def _native_config(work: Path, seeds: Path) -> Path:
    nd = _native_dir(work.parent)
    doc = _common(seeds, work / "out.nc")
    doc["mesh"] = {"type": "fesom2", "meshpath": str(nd / NATIVE_MESH), "rotation": "fesom2"}
    doc["data"]["ncinput"] = str(nd)
    return _write(work, doc)


def _twin_config(work: Path, seeds: Path, *, start: int = 0, masked: bool = True) -> Path:
    d = Path(_DATA)
    doc = _common(seeds, work / "out.nc")
    doc["time"]["start_time_idx"] = int(start)
    doc["mesh"] = {"type": "healpix", "meshpath": str(d / TWIN_OCEAN),
                   "wet_mask_vars": ["uo", "vo"], "rotation": "fesom2"}
    doc["data"]["ncinput"] = str(d / TWIN_ICE["uice"])
    doc["data"]["ncinput_v"] = str(d / TWIN_ICE["vice"])
    if masked:
        doc["data"]["ncinput_scalars"] = [str(d / TWIN_ICE["a_ice"])]
    else:
        del doc["modules"]
    return _write(work, doc)


def _write(work: Path, doc: dict) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    path = work / "config.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return path


def _run(cfg: Path) -> dict:
    """Run a configuration; the output's ``time``, ``lon``, ``lat``,
    ``status`` (decoded, loaded)."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            run_tracking(load_config(str(cfg)))
    doc = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    with xr.open_dataset(doc["data"]["output_path"]) as ds:
        got = {k: np.asarray(ds[k].values)
               for k in ("time", "lon", "lat", "status", "release_lon", "release_lat")}
        # a run without the sea_ice module writes no ice_end_n: no particle ended by ice
        got["ice_end_n"] = (np.asarray(ds["ice_end_n"].values) if "ice_end_n" in ds
                            else np.full(got["status"].shape[0], -1, dtype=np.int32))
        return got


def _load(cfg: Path):
    """The configuration, its reader and its mesh as a run builds them."""
    import inspect

    from kelp.core.config import load_config
    from kelp.readers import get_reader
    config = load_config(str(cfg))
    reader = get_reader(config.mesh.type)
    if "mode_cfg" in inspect.signature(reader.load_mesh).parameters:
        mesh = reader.load_mesh(config.mesh, mode_cfg=config.mode)
    else:
        mesh = reader.load_mesh(config.mesh)
    return config, reader, mesh


def _open(config, reader, mesh):
    from kelp.readers import _open_run_dataset
    return _open_run_dataset(reader, mesh, config, False, extra_vars=("a_ice",))


def _to_mesh_frame(mesh, lon, lat):
    angles = getattr(mesh, "rotation_angles", None)
    if angles is None:
        return np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
    from kelp.core.rotation import euler_matrix, rotate_lonlat
    lr, br = rotate_lonlat(np.asarray(lon, dtype=np.float64),
                           np.asarray(lat, dtype=np.float64), euler_matrix(*angles))
    return np.asarray(lr, dtype=np.float64), np.asarray(br, dtype=np.float64)


def _geographic_lat(mesh):
    """The geographic latitude of every node of a (possibly rotated) mesh."""
    lon = np.asarray(mesh.nodes_lon, dtype=np.float64)
    lat = np.asarray(mesh.nodes_lat, dtype=np.float64)
    angles = getattr(mesh, "rotation_angles", None)
    if angles is None:
        return lat
    from kelp.core.rotation import euler_matrix, unrotate_lonlat
    return np.asarray(unrotate_lonlat(lon, lat, euler_matrix(*angles))[1], dtype=np.float64)


def _locate(mesh, lon, lat):
    """``(nearest node, containing element)`` of geographic points (-1:
    outside)."""
    from kelp.core.mesh import find_containing_elements, find_nearest_nodes
    lr, br = _to_mesh_frame(mesh, lon, lat)
    nn = np.asarray(find_nearest_nodes(mesh, lr, br))
    elem, _inside = find_containing_elements(mesh, lr, br, nn)
    return nn, np.asarray(elem)


def _lattice():
    """The 50 km polar lattice north of 70 N (geographic lon, lat)."""
    half = int(math.ceil(2.0 * R_LAEA * math.sin(math.radians(10.0)) / SPACING_M))
    ij = np.arange(-half, half + 1, dtype=np.float64) * SPACING_M
    x, y = np.meshgrid(ij, ij)
    x, y = x.ravel(), y.ravel()
    rho = np.hypot(x, y)
    keep = (rho > 0.0) & (rho <= 2.0 * R_LAEA * math.sin(math.radians(10.0)))
    x, y, rho = x[keep], y[keep], rho[keep]
    c = 2.0 * np.arcsin(rho / (2.0 * R_LAEA))
    lat = 90.0 - np.degrees(c)
    lon = np.degrees(np.arctan2(x, -y))
    return lon, lat


def _native_conc_at(config, reader, mesh, ds, lon, lat, k):
    """The concentration at geographic points on the native mesh at record
    ``k``, as the masked interpolation evaluates it (fraction, floor 0.01);
    0 where no element contains a point."""
    from kelp.core.particles import make_state
    from kelp.engine.primary_ice import post_eval
    from kelp.numerics.ice_drift import IceStepArgs
    nn, _elem = _locate(mesh, lon, lat)
    lr, br = _to_mesh_frame(mesh, lon, lat)
    state = make_state(lr, br).replace(nearest_node=np.asarray(nn, dtype=np.int32))
    vel = reader.read_velocities(ds, int(k), mesh, config.mode, sample_vars=["a_ice"])
    ice = IceStepArgs.make(lr.size, "a_ice", 0.01, 1.0, False)
    got = post_eval(state, mesh, vel, None, None, DT, 1.0, ice, np.ones(lr.size, dtype=bool))
    return got["ice_conc"]


def _a_ice_nodes(config, reader, mesh, ds, k):
    vel = reader.read_velocities(ds, int(k), mesh, config.mode, sample_vars=["a_ice"])
    return np.asarray(vel.scalars["a_ice"], dtype=np.float64)


def _last_finite(arr):
    """The last finite value of each row of ``(trajectory, record)``."""
    out = np.full(arr.shape[0], np.nan)
    for p in range(arr.shape[0]):
        ok = np.flatnonzero(np.isfinite(arr[p]))
        if ok.size:
            out[p] = arr[p, ok[-1]]
    return out


def _separation_km(lon_a, lat_a, lon_b, lat_b):
    """Great-circle distance on the sphere of 111 120 m per degree (km)."""
    r_km = METERS_PER_DEG_LAT * 180.0 / math.pi / 1000.0
    p1, p2 = np.radians(lat_a), np.radians(lat_b)
    dl = np.radians(lon_b - lon_a)
    h = np.sin((p2 - p1) / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r_km * np.arcsin(np.minimum(1.0, np.sqrt(h)))


@pytest.fixture(scope="module")
def core2(tmp_path_factory):
    """The seeds, the native run, the twin run and what the checks need."""
    base = tmp_path_factory.mktemp("sea_ice_core2")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KELP_GENERATED_DIR", str(base / "kelp_generated"))
        seeds = base / "seeds.dat"
        seeds.write_text("0.0 80.0\n")
        nat_cfg = _native_config(base / "native", seeds)
        twin_cfg = _twin_config(base / "twin", seeds)
        n_config, n_reader, n_mesh = _load(nat_cfg)
        t_config, t_reader, t_mesh = _load(twin_cfg)
        lon, lat = _lattice()
        _nn, e_nat = _locate(n_mesh, lon, lat)
        _nn, e_twin = _locate(t_mesh, lon, lat)
        wet = (e_nat >= 0) & (e_twin >= 0)
        lon, lat = lon[wet], lat[wet]
        ds = _open(n_config, n_reader, n_mesh)
        try:
            conc = _native_conc_at(n_config, n_reader, n_mesh, ds, lon, lat, 0)
            a_rec = [_a_ice_nodes(n_config, n_reader, n_mesh, ds, k) for k in range(N_STEPS + 1)]
            a_last = a_rec[N_STEPS]
        finally:
            ds.close()
        keep = conc >= 0.5
        lon, lat = lon[keep], lat[keep]
        assert lon.size > 100, f"only {lon.size} seeds"
        seeds.write_text("".join(f"{float(x)!r} {float(y)!r}\n" for x, y in zip(lon, lat)))
        native = _run(nat_cfg)
        twin = _run(twin_cfg)
        raw = n_reader.open_dataset(str(_native_dir(base)), mode_cfg=n_config.mode,
                                    extra_vars=("a_ice",))
        try:
            native_axis = np.asarray(raw["time"].values)
        finally:
            raw.close()
    return {"base": base, "seeds": seeds, "native": native, "twin": twin,
            "native_axis": native_axis, "native_mesh": n_mesh, "a_last": a_last,
            "a_rec": a_rec}


def _checks(c: dict, twin: dict, twin_axes=None, bound_km=None) -> dict:
    """The three checks of the twin run ``twin`` against the native run;
    ``bound_km`` None leaves the separation check out (True)."""
    native = c["native"]
    if twin_axes is None:
        twin_axes = []
        for f in TWIN_ICE.values():
            with xr.open_dataset(Path(_DATA) / f) as d:
                twin_axes.append(np.asarray(d["time"].values))
    axes = (all(np.array_equal(t, c["native_axis"]) for t in twin_axes)
            and np.array_equal(native["time"], twin["time"]))
    alive_n = native["status"][:, -1] == ALIVE
    alive_t = twin["status"][:, -1] == ALIVE
    # a particle that left either mesh (OUTSIDE) is no ice result: the HEALPix
    # dual mesh has its own coastline, so tracks along a coast end there in one
    # run and not in the other; those are counted, not compared
    outside = (native["status"][:, -1] == OUTSIDE) | (twin["status"][:, -1] == OUTSIDE)
    differ = np.flatnonzero((alive_n != alive_t) & ~outside)
    # each difference is checked at the record where one of the two runs ended
    # the particle (its ice_end_n), at the native position of that record:
    # a particle retired on day 24 is judged by the ice edge of day 24
    excused = True
    for p in differ:
        ends = [int(r["ice_end_n"][p]) for r in (native, twin) if int(r["ice_end_n"][p]) >= 0]
        k = min(min(ends) if ends else N_STEPS, N_STEPS)
        # output column j holds boundary j + 1; boundary 0 is the release position
        if k > 0:
            lon_p = _last_finite(native["lon"][p:p + 1, :k])
            lat_p = _last_finite(native["lat"][p:p + 1, :k])
        else:
            lon_p = native["release_lon"][p:p + 1]
            lat_p = native["release_lat"][p:p + 1]
        _nn, elem = _locate(c["native_mesh"], lon_p, lat_p)
        if not _straddles_edge(c["native_mesh"], c["a_rec"][k], elem[0], CONC_MIN):
            excused = False
    both = alive_n & alive_t
    sep = _separation_km(native["lon"][both, -1], native["lat"][both, -1],
                         twin["lon"][both, -1], twin["lat"][both, -1])
    median = float(np.median(sep)) if sep.size else float("inf")
    separation = True if bound_km is None else bool(median < bound_km)
    # the ice end happens in both runs: each retires by ice end at least a quarter
    # as many particles as the other (measured 2026-12-21: native 28, twin 16)
    ends_n = int((native["ice_end_n"] >= 0).sum())
    ends_t = int((twin["ice_end_n"] >= 0).sum())
    ends_ok = 4 * min(ends_n, ends_t) >= max(ends_n, ends_t)
    return {"axes": bool(axes), "alive": bool(excused and ends_ok), "separation": separation,
            "median_km": median, "n_both": int(both.sum()), "n_differ": int(differ.size),
            "n_outside": int(outside.sum()), "ice_ends": (ends_n, ends_t)}


# ---------------------------------------------------------------------------
# the checks
# ---------------------------------------------------------------------------

@pytest.mark.slow
@data_gate
def test_time_axes_equal(core2):
    """(1) The three ice stores' decoded time axes equal the native files'
    axis exactly (365 daily stamps of 2005), and the two runs' output time
    axes are equal."""
    for f in TWIN_ICE.values():
        with xr.open_dataset(Path(_DATA) / f) as d:
            assert np.array_equal(np.asarray(d["time"].values), core2["native_axis"]), f
    assert core2["native_axis"].size == 365
    assert np.array_equal(core2["native"]["time"], core2["twin"]["time"])



@pytest.mark.slow
@data_gate
def test_alive_sets_paired(core2):
    """(2) The particles ``ALIVE`` after 30 days are the same in both runs,
    except those whose native neighbourhood straddles the ice edge at the
    last record; particles that left either mesh (its own coastline) are
    counted, not compared."""
    got = _checks(core2, core2["twin"])
    assert got["alive"], got


@pytest.mark.slow
@data_gate
def test_median_separation_bounded(core2):
    """(3) The median separation after 30 days of the particles ``ALIVE`` in
    both runs stays below 1.5 times its first measurement."""
    got = _checks(core2, core2["twin"])
    assert got["n_both"] > 0, got
    if FIRST_SEPARATION_KM is None:
        pytest.fail(f"no frozen bound yet: the measured median separation is "
                    f"{got['median_km']:.3f} km over {got['n_both']} particles; write it "
                    "into FIRST_SEPARATION_KM with its date and commit")
    assert got["median_km"] < 1.5 * FIRST_SEPARATION_KM, got


@pytest.mark.slow
@data_gate
def test_reader_check_march(tmp_path):
    """The reader check: March 2005 through the FESOM2 reader, the pooled
    (record, node) pairs with ``a_ice >= 0.15``: the medians of the ice
    speed in the three regions and the two shares (module docstring).  The
    mesh is loaded as the runs load it (``mesh.rotation: fesom2``); the
    regions use the geographic node latitudes, and the speed does not depend
    on the frame."""
    import pandas as pd
    seeds = tmp_path / "seeds.dat"
    seeds.write_text("0.0 80.0\n")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))
        cfg = _native_config(tmp_path / "native", seeds)
        config, reader, mesh = _load(cfg)
        ds = reader.open_dataset(config.data.ncinput, mode_cfg=config.mode,
                                 extra_vars=("a_ice",))
        try:
            times = pd.DatetimeIndex(np.asarray(ds["time"].values))
            march = np.flatnonzero(times.month == 3)
            assert march.size == 31, times[march]
            lat = _geographic_lat(mesh)
            speeds = {"north_of_80": [], "band_70_80": [], "south": []}
            a_max = 0.0
            for k in march:
                vel = reader.read_velocities(ds, int(k), mesh, config.mode,
                                             sample_vars=["a_ice"])
                a = np.asarray(vel.scalars["a_ice"], dtype=np.float64)
                a_max = max(a_max, float(np.nanmax(a)))
                s = np.hypot(np.asarray(vel.u, dtype=np.float64),
                             np.asarray(vel.v, dtype=np.float64)) * 100.0
                ice = a >= 0.15
                speeds["north_of_80"].append(s[ice & (lat >= 80.0)])
                speeds["band_70_80"].append(s[ice & (lat >= 70.0) & (lat < 80.0)])
                speeds["south"].append(s[ice & (lat < 0.0)])
        finally:
            ds.close()
    assert a_max <= 1.01, a_max                       # the concentration is a fraction
    pooled = {k: np.concatenate(v) for k, v in speeds.items()}
    for region, want in MEDIAN_CM_S.items():
        got = float(np.median(pooled[region]))
        assert abs(got - want) <= MEDIAN_TOL + 1e-9, (region, got)
    north = pooled["north_of_80"]
    zeros = 100.0 * float((north == 0.0).sum()) / north.size
    assert abs(zeros - ZEROS_NORTH_PCT) <= SHARE_TOL + 1e-9, zeros
    band = pooled["band_70_80"]
    moving = band[band > 0.0]
    slow = 100.0 * float((moving < 1.0).sum()) / moving.size
    assert abs(slow - SLOW_BAND_PCT) <= SHARE_TOL + 1e-9, slow


# ---------------------------------------------------------------------------
# the honesty pass
# ---------------------------------------------------------------------------

def _perturbed_open(kind):
    """A wrapper of the run's dataset open that perturbs the opened ice
    velocity: ``vice`` negated or ``uice`` and ``vice`` swapped."""
    from kelp import tracking
    orig = tracking._open_run_dataset

    def wrapped(*args, **kwargs):
        ds = orig(*args, **kwargs)
        assert "uice" in ds and "vice" in ds, sorted(ds.data_vars)
        with xr.set_options(keep_attrs=True):
            if kind == "vice_flipped":
                return ds.assign(vice=-ds["vice"])
            return ds.assign(uice=ds["vice"].copy(), vice=ds["uice"].copy())
    return wrapped


# no "wet mask from uice" perturbation: on the twin store the ice velocity is
# finite on every ocean pixel, so that mask equals the uo/vo one and the run is
# unchanged (measured 2026-12-21: identical median and counts)
PERTURBATIONS = ("one_day_offset", "mask_off", "percent_forced",
                 "vice_flipped", "uice_vice_swapped")


@pytest.mark.slow
@data_gate
@pytest.mark.parametrize("kind", PERTURBATIONS)
def test_honesty_each_perturbation_fails_a_check(core2, kind):
    """Each perturbation of the twin run makes at least one check fail (a
    refusal of the perturbed run counts as caught)."""
    if FIRST_SEPARATION_KM is None:
        pytest.skip("the separation bound is not frozen yet (FIRST_SEPARATION_KM)")
    from kelp import tracking
    from kelp.engine import primary_ice
    work = core2["base"] / f"honesty_{kind}"
    kw = {}
    if kind == "one_day_offset":
        kw["start"] = 1
    elif kind == "mask_off":
        kw["masked"] = False
    cfg = _twin_config(work, core2["seeds"], **kw)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KELP_GENERATED_DIR", str(work / "kelp_generated"))
        if kind == "percent_forced":
            mp.setattr(primary_ice, "decide_units",
                       lambda *a, **k: (0.01, "percent (forced)", None))
        if kind in ("vice_flipped", "uice_vice_swapped"):
            mp.setattr(tracking, "_open_run_dataset", _perturbed_open(kind))
        try:
            twin = _run(cfg)
        except ValueError as exc:            # the perturbed run refused: caught before output
            assert str(exc), kind
            return
    got = _checks(core2, twin, bound_km=1.5 * FIRST_SEPARATION_KM)
    assert not (got["axes"] and got["alive"] and got["separation"]), (kind, got)

