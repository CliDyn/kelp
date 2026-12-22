"""Vector frames of auxiliary streams: every module receives its vectors in
the tracking frame.

A stream vector is a pair of roles holding the geographic east and north
components.  Without ``mesh.rotation`` nothing is rotated.  With it:

- a **mesh stream** (``fesom2``, ``healpix``: node fields of the run's mesh)
  is rotated once per record at load, node by node, with the factors the
  reader computed from the nodes' GEOGRAPHIC coordinates
  (``mesh._vec_rot_factors["node"]``: ``u' = c·u − s·v``, ``v' = s·u +
  c·v``), exactly as the reader rotates the run's own node velocities;
- a **latitude-longitude stream** is rotated in the sampler: the sample
  position (tracking frame) is un-rotated, both components are sampled
  there, and the vector is rotated into the tracking frame at that
  geographic position (``core/rotation.py:rotate_vectors``).

The trajectory cases use the FESOM2 Euler angles (50, 15, −90), a uniform
geographic wind (7, 3) m/s, a windage coefficient 0.03 (no ocean current),
30 RK4 steps of 120 s from (0 E, 45 N), (30 W, 65 N), (150 E, 60 S) and
(100 E, 10 N): the run's own RK4 step in the rotated frame (``rk4_step``
with the wind as a ``velocity_add`` term of the conformance module
``tests/_stage_probe.py``, so the generic RK driver samples and rotates the
wind at every stage position), mapped back, ends within 1e-3 m of an
integration of the same velocity in geographic coordinates (no rotation
anywhere), each particle moving 823.058 m; a missing or a double rotation
misses by 137 to 244 m.  The geographic reference is the test's own RK4
stepper (degrees, 111 120 m per degree of latitude, the longitude metric
``max(cos(lat)·111 120, 1)``), the arithmetic of the run's RK4 step.

Only synthetic files in ``tmp_path``.  New names are imported inside the
tests, so each test is collected on a source without them.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import AuxStreamConfig, AuxVariable, MeshConfig, ModeConfig
from kelp.core.rotation import (FESOM2_ANGLES, euler_matrix, rotate_lonlat,
                                rotate_vectors, unrotate_lonlat)
from tests._bitwise import numpy_uses_libm

#: the four start points (geographic lon, lat)
STARTS = [(0.0, 45.0), (-30.0, 65.0), (150.0, -60.0), (100.0, 10.0)]
WIND = (7.0, 3.0)
ALPHA = 0.03
DT = 120.0
N_STEPS = 30
#: the displacement of every particle after 30 steps (m)
DISPLACEMENT_M = 823.058
#: chord radius of the distance check (m)
R_CHORD = 6371000.0
M_PER_DEG = 111120.0


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


# ---------------------------------------------------------------------------
# the test's own RK4 stepper and distance
# ---------------------------------------------------------------------------

def _rk4(lon, lat, velocity, dt=DT, n=N_STEPS):
    """``n`` RK4 steps of ``d(lon, lat)/dt = (u / max(cos(lat)·M, 1), v /
    M)`` in degrees; ``velocity(lon, lat)`` returns ``(u, v)`` in m/s."""
    lon = np.asarray(lon, dtype=np.float64).copy()
    lat = np.asarray(lat, dtype=np.float64).copy()

    def deriv(lo, la):
        u, v = velocity(lo, la)
        z0 = np.maximum(np.cos(la * math.pi / 180.0) * M_PER_DEG, 1.0)
        return u / z0, v / M_PER_DEG

    for _ in range(n):
        a1, b1 = deriv(lon, lat)
        a2, b2 = deriv(lon + 0.5 * dt * a1, lat + 0.5 * dt * b1)
        a3, b3 = deriv(lon + 0.5 * dt * a2, lat + 0.5 * dt * b2)
        a4, b4 = deriv(lon + dt * a3, lat + dt * b3)
        lon = lon + dt * (a1 + 2.0 * a2 + 2.0 * a3 + a4) / 6.0
        lat = lat + dt * (b1 + 2.0 * b2 + 2.0 * b3 + b4) / 6.0
    return lon, lat


def _chord_m(lon1, lat1, lon2, lat2):
    """Chord distance (m) between points on a sphere of radius 6 371 km."""
    def xyz(lo, la):
        lo = np.deg2rad(np.asarray(lo, dtype=np.float64))
        la = np.deg2rad(np.asarray(la, dtype=np.float64))
        return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    return R_CHORD * np.linalg.norm(xyz(lon1, lat1) - xyz(lon2, lat2), axis=-1)


def _same(a, b, atol):
    """Bit for bit where NumPy takes ``sin`` and ``cos`` from the C library, as the
    compiled loops do; elsewhere (AVX-512) within ``atol``."""
    if numpy_uses_libm():
        return np.array_equal(_bits(a), _bits(b))
    return np.allclose(a, b, rtol=0.0, atol=atol, equal_nan=True)


def _same_positions(a, b):
    """:func:`_same` for ``(lon, lat)`` pairs: 0.2 m elsewhere (the arcsine at a pole)."""
    if numpy_uses_libm():
        return all(np.array_equal(_bits(x), _bits(y)) for x, y in zip(a, b))
    return bool((_chord_m(*a, *b) < 0.2).all())


def _geographic_reference():
    """End points of the geographic integration (no rotation anywhere)."""
    lon0 = np.array([p[0] for p in STARTS])
    lat0 = np.array([p[1] for p in STARTS])
    u = ALPHA * WIND[0]
    v = ALPHA * WIND[1]
    end = _rk4(lon0, lat0, lambda lo, la: (np.full_like(lo, u), np.full_like(lo, v)))
    return lon0, lat0, end


def _bits(a):
    return np.asarray(a, dtype=np.float64).view(np.uint64)


# ---------------------------------------------------------------------------
# files and streams
# ---------------------------------------------------------------------------

def _latlon_wind_file(path, *, north=None, n_records=2, records=None):
    """A global 1-degree CF file: ``u10`` = 7, ``v10`` = 3 (or ``north``,
    ``(181, 360)``; or ``records``, one uniform ``(u10, v10)`` per record) on
    ``lat = −90 … 90``, ``lon = 0 … 359``, hourly."""
    lat = np.arange(-90.0, 90.5, 1.0)
    lon = np.arange(0.0, 360.0, 1.0)
    shape = (n_records, lat.size, lon.size)
    vn = np.full(shape, WIND[1]) if north is None else np.broadcast_to(north, shape).copy()
    ve = np.full(shape, WIND[0])
    for k, (e, n) in enumerate(records or ()):
        ve[k], vn[k] = e, n
    ds = xr.Dataset(
        {"u10": (("time", "lat", "lon"), ve, {"units": "m s-1"}),
         "v10": (("time", "lat", "lon"), vn, {"units": "m s-1"})},
        coords={"time": ("time", np.arange(n_records, dtype=np.float64),
                         {"units": "hours since 2005-01-01 00:00:00", "calendar": "standard"}),
                "lat": ("lat", lat, {"units": "degrees_north", "standard_name": "latitude"}),
                "lon": ("lon", lon, {"units": "degrees_east", "standard_name": "longitude"})})
    ds.to_netcdf(path)
    return path


def _spec(reader, path, roles, **kw):
    variables = tuple(AuxVariable(role=r, names=(n,)) for r, n in roles.items())
    kw.setdefault("time_averaging", "instant")
    return AuxStreamConfig(name="atmos", reader=reader, path=(str(path),),
                           variables=variables, **kw)


def _latlon_records(path):
    """Records 0 and 1 of the wind file and its grid, through the reader."""
    from kelp.readers.cf_latlon import CfLatLonReader
    spec = _spec("cf_latlon", path, {"u10": "u10", "v10": "v10"})
    mode = ModeConfig()
    ds = CfLatLonReader.open_stream(spec, None, mode, vector_roles=("u10", "v10"))
    grid = CfLatLonReader.stream_grid(ds, spec, None, mode)
    names = {"u10": ("u10",), "v10": ("v10",)}
    rec_a = CfLatLonReader.read_stream_record(ds, 0, grid, names, None, mode)
    rec_b = CfLatLonReader.read_stream_record(ds, 1, grid, names, None, mode)
    return grid, rec_a, rec_b


def _fesom2_patch_mesh(tmp_path, lon_c, lat_c, *, rotation="fesom2", half=0.06, step=0.02,
                       tag="m"):
    """A FESOM2 mesh of a lon/lat patch around ``(lon_c, lat_c)``, loaded by
    the reader (rotated with ``rotation``)."""
    from kelp.readers.fesom2 import Fesom2Reader
    from tests._sea_ice_meshes import lonlat_mesh
    from tests._sea_ice_synth import write_fesom2_mesh
    patch = lonlat_mesh(lon_c - half, lon_c + half, lat_c - half, lat_c + half, step)
    path = write_fesom2_mesh(tmp_path / f"mesh_{tag}", patch)
    return Fesom2Reader.load_mesh(MeshConfig(type="fesom2", meshpath=str(path),
                                             rotation=rotation))


def _node_file(path, fields, *, n_records=2):
    """A FESOM2 file of node fields ``{name: (N,) values}`` on ``(time, nod2)``,
    daily records."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = next(iter(fields.values())).shape[0]
    ds = xr.Dataset(
        {nm: (("time", "nod2"), np.broadcast_to(np.asarray(a, dtype=np.float64)[None, :],
                                                (n_records, n)).copy())
         for nm, a in fields.items()},
        coords={"time": ("time", np.arange(n_records, dtype=np.float64) * 86400.0,
                         {"units": "seconds since 2005-01-01 00:00:00",
                          "calendar": "standard"})})
    ds.to_netcdf(p)
    return p


def _fesom2_stream_record(spec, mesh, mode, roles, index=0):
    from kelp.readers.fesom2 import Fesom2Reader
    ds = Fesom2Reader.open_stream(spec, mesh, mode, vector_roles=tuple(roles))
    grid = Fesom2Reader.stream_grid(ds, spec, mesh, mode)
    rec = Fesom2Reader.read_stream_record(ds, index, grid, {r: (r,) for r in roles}, None, mode)
    return grid, rec


def _driver_run(mesh, lon, lat, source, folder):
    """``N_STEPS`` RK4 steps of ``rk4_step`` from the tracking-frame point
    ``(lon, lat)`` over a zero ocean (node layout, barycentric) with the wind
    of ``source`` (an ``ActiveSource``) as the ``velocity_add`` term
    ``ALPHA·wind`` of ``stage_probe``: the end point (tracking frame)."""
    import kelp.numerics.integrators as integ
    from kelp.backends.numba.driver_gen import bind_kernel
    from kelp.backends.numba.hook_drivers import AddDriver, layout_of
    from kelp.core.io import VelocityField
    from kelp.core.mesh import find_nearest_nodes
    from kelp.core.particles import make_state
    from kelp.engine.velocity_terms import VelocityTerms
    from tests._stage_probe import StageProbe
    probe = StageProbe.parse_config({"stream": source.stream, "alpha": ALPHA})
    (spec,) = probe.kernels()
    kernel = bind_kernel(spec, probe.module_id)
    layout = layout_of((kernel,), "velocity_add")
    consts = probe.preflight(None).constants
    values = np.array([float(consts[k.split(":", 1)[1]]) for k in layout.constants])
    driver = AddDriver((kernel,), layout, folder=folder)
    n = mesh.n_nodes
    zero = VelocityField(u=np.zeros(n), v=np.zeros(n), eta=np.zeros(n), uv_layout="node")
    lon = np.atleast_1d(np.asarray(lon, dtype=np.float64))
    lat = np.atleast_1d(np.asarray(lat, dtype=np.float64))
    st = make_state(lon, lat)
    st = st.replace(nearest_node=find_nearest_nodes(mesh, lon, lat),
                    failure_reason=np.zeros(lon.size, dtype=np.int8))
    angles = None if mesh.rotation_angles is None else tuple(mesh.rotation_angles)
    for k in range(N_STEPS):
        t = k * DT
        terms = VelocityTerms(adds=(driver,), active=(source,), constants=(values,),
                              t_start=t, c=(0.0, 0.5, 0.5, 1.0), angles=angles)
        st = integ.rk4_step(st, zero, mesh, DT, 1.0, 0, uv_interp="barycentric",
                            vel_next=zero, dt_to_next=(N_STEPS - k) * DT, terms=terms)
    assert (st.status == 1).all(), st.status
    return st.lon, st.lat


# ---------------------------------------------------------------------------
# rotated frame: latitude-longitude stream (rotation in the sampler)
# ---------------------------------------------------------------------------

def test_rotated_frame_uniform_wind_latlon(tmp_path):
    """The wind on a global 1-degree ``cf_latlon`` grid (two records, sampled
    at ``alpha = 0.25``: the records sit 1e11 s apart, so the 1-hour run moves
    the weight by 4e-8), the particles in the frame of the FESOM2 angles,
    each on a 0.02-degree FESOM2 patch around its start: at every RK4 stage
    the generic RK driver un-rotates the stage position, samples there and
    rotates the vector at that position; the end points, mapped back, lie
    within 1e-3 m of the geographic integration, and every particle moves
    823.058 m.

    Mutants: rotation skipped (geographic components returned) -> red (137 to
    244 m off); rotation applied twice -> red (the same misses); the vector
    rotated at the tracking-frame coordinates read as geographic -> red."""
    from kelp.engine.velocity_terms import ActiveSource
    # two different records whose blend at alpha = 0.25 is the wind (7, 3):
    # a sampler that drops the second record or the weight misses
    records = [(6.0, 4.0), (10.0, 0.0)]
    assert np.allclose(0.75 * np.array(records[0]) + 0.25 * np.array(records[1]), WIND)
    grid, rec_a, rec_b = _latlon_records(_latlon_wind_file(tmp_path / "wind.nc",
                                                           records=records))
    span = 1e11
    source = ActiveSource(stream="atmos", grid=grid, times=np.array([-0.25 * span, 0.75 * span]),
                          records=(rec_a, rec_b), band=1e-5, fields=((90, "u10", "v10"),))
    R = euler_matrix(*FESOM2_ANGLES)
    lon0, lat0, (g_lon, g_lat) = _geographic_reference()
    r_lon, r_lat = rotate_lonlat(lon0, lat0, R)
    e_lon = np.empty_like(r_lon)
    e_lat = np.empty_like(r_lat)
    for k, (lon_s, lat_s) in enumerate(STARTS):
        mesh = _fesom2_patch_mesh(tmp_path, lon_s, lat_s, tag=f"m{k}")
        assert tuple(mesh.rotation_angles) == FESOM2_ANGLES
        lo, la = _driver_run(mesh, r_lon[k], r_lat[k], source, tmp_path / "kelp_generated")
        e_lon[k], e_lat[k] = lo[0], la[0]
    m_lon, m_lat = unrotate_lonlat(e_lon, e_lat, R)
    miss = _chord_m(g_lon, g_lat, m_lon, m_lat)
    assert miss.max() < 1e-3, miss
    disp = _chord_m(lon0, lat0, g_lon, g_lat)
    assert np.abs(disp - DISPLACEMENT_M).max() < 1e-3, disp


# ---------------------------------------------------------------------------
# rotated frame: FESOM2 node stream (rotation at load)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("start", STARTS, ids=[f"{lo:g}_{la:g}" for lo, la in STARTS])
def test_rotated_frame_uniform_wind_mesh_stream(tmp_path, start):
    """The wind as a FESOM2 node stream (``u10`` = 7, ``v10`` = 3 at every
    node of a 0.02-degree patch around the start point) on the mesh loaded
    with ``rotation: fesom2``: each record is rotated once at load with the
    nodes' factors, then sampled at the tracking-frame stage positions by the
    run's scalar sampler inside the generic RK driver's ``rk4_step``; the end
    point, mapped back, lies within 1e-3 m of the geographic integration.

    Mutants: no rotation at load -> red (137 to 244 m off); the factors taken
    at the tracking-frame node coordinates read as geographic -> red; the
    element factors used for node values -> red (shape mismatch)."""
    from kelp.engine.velocity_terms import ActiveSource
    from kelp.numerics.stream_sampling import rotate_record_vectors
    lon_s, lat_s = start
    mesh = _fesom2_patch_mesh(tmp_path, lon_s, lat_s)
    assert tuple(mesh.rotation_angles) == FESOM2_ANGLES
    n = mesh.n_nodes
    path = _node_file(tmp_path / "wind.nc", {"u10": np.full(n, WIND[0]),
                                             "v10": np.full(n, WIND[1])})
    mode = ModeConfig()
    spec = _spec("fesom2", path, {"u10": "u10", "v10": "v10"})
    grid, raw = _fesom2_stream_record(spec, mesh, mode, ("u10", "v10"))
    rec = rotate_record_vectors(raw, grid, (("u10", "v10"),))
    source = ActiveSource(stream="atmos", grid=grid, times=np.array([-1e6, 1e6]),
                          records=(rec, rec), band=1e-5, fields=((90, "u10", "v10"),))
    R = euler_matrix(*FESOM2_ANGLES)
    lon0, lat0, (g_lon, g_lat) = _geographic_reference()
    k = STARTS.index(start)
    r_lon, r_lat = rotate_lonlat(lon0[k:k + 1], lat0[k:k + 1], R)
    e_lon, e_lat = _driver_run(mesh, r_lon, r_lat, source, tmp_path / "kelp_generated")
    m_lon, m_lat = unrotate_lonlat(e_lon, e_lat, R)
    miss = _chord_m(g_lon[k:k + 1], g_lat[k:k + 1], m_lon, m_lat)
    assert miss.max() < 1e-3, miss


# ---------------------------------------------------------------------------
# mesh streams rotate exactly as the run's own velocities
# ---------------------------------------------------------------------------

def test_fesom2_stream_vectors_equal_primary_node_velocities(tmp_path):
    """One FESOM2 node file with ``unod``, ``vnod`` (random geographic
    components) read twice on a mesh rotated with the FESOM2 angles: as the
    run's velocity (``read_velocities``) and as a stream vector rotated at
    load.  The two are equal bit for bit, and they match
    ``rotate_vectors`` at the nodes' geographic coordinates to 1e-14 m/s.

    Mutants: no rotation -> red (not equal); north factor sign flipped ->
    red; element factors -> red (shape mismatch)."""
    from kelp.numerics.stream_sampling import rotate_record_vectors
    from kelp.readers.fesom2 import Fesom2Reader
    mesh = _fesom2_patch_mesh(tmp_path, 10.0, 40.0, half=1.0, step=0.25)
    geo = _fesom2_patch_mesh(tmp_path, 10.0, 40.0, half=1.0, step=0.25, rotation=None,
                             tag="geo")
    n = mesh.n_nodes
    rng = np.random.default_rng(7)
    u_geo = rng.uniform(-1.0, 1.0, n)
    v_geo = rng.uniform(-1.0, 1.0, n)
    path = _node_file(tmp_path / "uv.nc", {"unod": u_geo, "vnod": v_geo, "ssh": np.zeros(n)})
    mode = ModeConfig(Fdrift2D=True, Fdrift3D=False, var_u="unod", var_v="vnod")
    ds = Fesom2Reader.open_dataset(str(path), mode_cfg=mode)
    vel = Fesom2Reader.read_velocities(ds, 0, mesh, mode)
    spec = _spec("fesom2", path, {"unod": "unod", "vnod": "vnod"})
    grid, raw = _fesom2_stream_record(spec, mesh, ModeConfig(), ("unod", "vnod"))
    rec = rotate_record_vectors(raw, grid, (("unod", "vnod"),))
    assert np.array_equal(_bits(rec["unod"]), _bits(vel.u))
    assert np.array_equal(_bits(rec["vnod"]), _bits(vel.v))
    R = euler_matrix(*FESOM2_ANGLES)
    eu, ev = rotate_vectors(u_geo, v_geo, geo.nodes_lon, geo.nodes_lat, R)
    assert np.abs(rec["unod"] - eu).max() < 1e-14
    assert np.abs(rec["vnod"] - ev).max() < 1e-14
    assert np.abs(rec["unod"] - u_geo).max() > 0.05      # the rotation is not trivial here


def test_healpix_stream_vectors_equal_primary_velocities(tmp_path):
    """The HEALPix ocean store of the dual-mesh cases (nside 16, 105 ocean
    pixels) with random ``uo``, ``vo`` on the ocean, the mesh loaded with
    ``rotation: fesom2``: the stream vector rotated at load equals the run's
    own rotated velocity bit for bit.

    Mutants: no rotation -> red; the components swapped in the pair -> red."""
    from kelp.numerics.stream_sampling import rotate_record_vectors
    from kelp.readers.healpix import HealpixReader
    from tests._sea_ice_synth import NPIX, OCEAN_PIX, write_healpix_store
    rng = np.random.default_rng(11)
    uo = np.full(NPIX, np.nan)
    vo = np.full(NPIX, np.nan)
    uo[OCEAN_PIX] = rng.uniform(-1.0, 1.0, OCEAN_PIX.size)
    vo[OCEAN_PIX] = rng.uniform(-1.0, 1.0, OCEAN_PIX.size)
    ssh = np.where(np.isfinite(uo), 0.0, np.nan)
    store = write_healpix_store(tmp_path / "ocean.nc", {"uo": uo, "vo": vo, "ssh": ssh})
    mode = ModeConfig(Fdrift2D=True, Fdrift3D=False)
    mesh = HealpixReader.load_mesh(MeshConfig(type="healpix", meshpath=str(store),
                                              rotation="fesom2"), mode_cfg=mode)
    assert tuple(mesh.rotation_angles) == FESOM2_ANGLES
    ds = HealpixReader.open_dataset(str(store), mode_cfg=mode)
    vel = HealpixReader.read_velocities(ds, 0, mesh, mode)
    spec = _spec("healpix", store, {"uo": "uo", "vo": "vo"})
    sds = HealpixReader.open_stream(spec, mesh, mode, vector_roles=("uo", "vo"))
    grid = HealpixReader.stream_grid(sds, spec, mesh, mode)
    raw = HealpixReader.read_stream_record(sds, 0, grid, {"uo": ("uo",), "vo": ("vo",)},
                                           None, mode)
    rec = rotate_record_vectors(raw, grid, (("uo", "vo"),))
    assert np.isfinite(rec["uo"]).all()
    assert np.array_equal(_bits(rec["uo"]), _bits(vel.u))
    assert np.array_equal(_bits(rec["vo"]), _bits(vel.v))
    assert np.abs(rec["uo"] - raw["uo"]).max() > 0.05


def test_layer_records_rotate_node_by_node(tmp_path):
    """A ``(K − 1, N)`` layer record of a vector (``K − 1 = 3``): every layer
    is rotated with the nodes' factors, bit for bit the reader's own
    expression ``c·u − s·v``, ``s·u + c·v`` (broadcast over the layers); a
    record without the pair's roles in ``pairs`` and every other key pass
    through as the same arrays.

    Mutant: the factors applied along the layer axis -> red (shape or
    values)."""
    from kelp.numerics.stream_sampling import rotate_record_vectors
    from kelp.readers.streams import MeshGrid
    mesh = _fesom2_patch_mesh(tmp_path, 10.0, 40.0, half=0.5, step=0.25)
    n = mesh.n_nodes
    rng = np.random.default_rng(3)
    u = rng.uniform(-1.0, 1.0, (3, n))
    v = rng.uniform(-1.0, 1.0, (3, n))
    t = rng.uniform(0.0, 20.0, (3, n))
    grid = MeshGrid(kind="fesom2", layouts={}, n_nodes=n, mesh=mesh)
    rec = rotate_record_vectors({"ue": u, "vn": v, "temp": t}, grid, (("ue", "vn"),))
    c, s = mesh._vec_rot_factors["node"]
    for k in range(3):
        assert np.array_equal(_bits(rec["ue"][k]), _bits(c * u[k] - s * v[k]))
        assert np.array_equal(_bits(rec["vn"][k]), _bits(s * u[k] + c * v[k]))
    assert rec["temp"] is t
    assert rec["ue"].shape == (3, n) and rec["ue"].dtype == np.float64


def test_pair_listed_twice_rotated_once(tmp_path):
    """Two modules reading the same stream vector list the pair twice: it is
    rotated once.  A role paired with two different north roles is refused.

    Mutant: the pairs not deduplicated -> red (rotated twice)."""
    from kelp.numerics.stream_sampling import rotate_record_vectors
    from kelp.readers.streams import MeshGrid
    mesh = _fesom2_patch_mesh(tmp_path, 10.0, 40.0, half=0.5, step=0.25)
    n = mesh.n_nodes
    u = np.full(n, 7.0)
    v = np.full(n, 3.0)
    grid = MeshGrid(kind="fesom2", layouts={}, n_nodes=n, mesh=mesh)
    once = rotate_record_vectors({"u10": u, "v10": v}, grid, (("u10", "v10"),))
    twice = rotate_record_vectors({"u10": u, "v10": v}, grid, (("u10", "v10"), ("u10", "v10")))
    assert np.array_equal(_bits(once["u10"]), _bits(twice["u10"]))
    assert np.array_equal(_bits(once["v10"]), _bits(twice["v10"]))
    with pytest.raises(ValueError, match="u10"):
        rotate_record_vectors({"u10": u, "v10": v, "w10": v}, grid,
                              (("u10", "v10"), ("u10", "w10")))


# ---------------------------------------------------------------------------
# no rotation: pass-through
# ---------------------------------------------------------------------------

def test_no_rotation_passthrough(tmp_path):
    """Without ``mesh.rotation`` a FESOM2 stream record comes back as the
    same arrays, bit-identical to the read; a latitude-longitude record is
    never rotated at load (it is rotated in the sampler), whatever the run's
    mesh; ``sample_latlon_vector`` without angles equals ``sample_latlon`` of
    the two components bit for bit.

    Mutant: a rotation applied without angles -> red."""
    from kelp.numerics.stream_sampling import (rotate_record_vectors, sample_latlon,
                                               sample_latlon_vector)
    mesh = _fesom2_patch_mesh(tmp_path, 10.0, 40.0, half=0.5, step=0.25, rotation=None)
    assert mesh.rotation_angles is None
    n = mesh.n_nodes
    rng = np.random.default_rng(5)
    path = _node_file(tmp_path / "wind.nc", {"u10": rng.uniform(-9, 9, n),
                                             "v10": rng.uniform(-9, 9, n)})
    spec = _spec("fesom2", path, {"u10": "u10", "v10": "v10"})
    grid, raw = _fesom2_stream_record(spec, mesh, ModeConfig(), ("u10", "v10"))
    kept = {k: a.copy() for k, a in raw.items()}
    rec = rotate_record_vectors(raw, grid, (("u10", "v10"),))
    assert rec["u10"] is raw["u10"] and rec["v10"] is raw["v10"]
    assert np.array_equal(_bits(rec["u10"]), _bits(kept["u10"]))
    assert np.array_equal(_bits(rec["v10"]), _bits(kept["v10"]))

    lat = np.arange(-90.0, 90.5, 1.0)
    north = rng.uniform(-9, 9, (lat.size, 360))
    lgrid, rec_a, rec_b = _latlon_records(_latlon_wind_file(tmp_path / "ll.nc", north=north))
    same = rotate_record_vectors(rec_a, lgrid, (("u10", "v10"),))
    assert same["u10"] is rec_a["u10"] and same["v10"] is rec_a["v10"]
    lon = rng.uniform(-180.0, 180.0, 64)
    la = rng.uniform(-80.0, 80.0, 64)
    for b, alpha in ((None, 0.0), (rec_b, 0.375)):
        u, v, ok = sample_latlon_vector(rec_a["u10"], rec_a["v10"],
                                        None if b is None else b["u10"],
                                        None if b is None else b["v10"],
                                        alpha, lgrid, lon, la, None)
        (eu, ev), eok = sample_latlon([rec_a["u10"], rec_a["v10"]],
                                      None if b is None else [b["u10"], b["v10"]],
                                      alpha, lgrid, lon, la)
        assert np.array_equal(_bits(u), _bits(eu)) and np.array_equal(_bits(v), _bits(ev))
        assert np.array_equal(ok, eok) and ok.all()
        assert np.abs(v - north[0, 0]).max() > 0.0      # a varying field was sampled


# ---------------------------------------------------------------------------
# validity of a vector sample
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("angles", [None, FESOM2_ANGLES], ids=["geographic", "rotated"])
def test_vector_ok_needs_both(tmp_path, angles):
    """A NaN in the north component only, at the grid node (10 E, 40 N): a
    point whose cell holds it has ``ok = 0`` and ``u = v = 0`` (positive
    zeros); a point two cells away has ``ok = 1`` and the rotated (or plain)
    wind, ``|(u, v)| = |(7, 3)|`` to 1e-12; a NaN position has no value.

    Mutant: ``ok`` from the east component alone -> red (``ok = 1`` and the
    north value 0 at the NaN cell)."""
    from kelp.numerics.stream_sampling import sample_latlon_vector
    north = np.full((181, 360), WIND[1])
    north[90 + 40, 10] = np.nan
    grid, rec_a, rec_b = _latlon_records(_latlon_wind_file(tmp_path / "w.nc", north=north))
    g_lon = np.array([10.4, 13.5, np.nan])
    g_lat = np.array([40.6, 42.5, 40.0])
    if angles is None:
        lon, lat = g_lon, g_lat
    else:
        lon, lat = rotate_lonlat(g_lon, g_lat, euler_matrix(*angles))
        lon[2] = np.nan
    for b, alpha in ((None, 0.0), (rec_b, 0.5)):
        u, v, ok = sample_latlon_vector(rec_a["u10"], rec_a["v10"],
                                        None if b is None else b["u10"],
                                        None if b is None else b["v10"],
                                        alpha, grid, lon, lat, angles)
        assert ok.tolist() == [0, 1, 0]
        assert _bits(u[[0, 2]]).tolist() == [0, 0] and _bits(v[[0, 2]]).tolist() == [0, 0]
        assert abs(math.hypot(u[1], v[1]) - math.hypot(*WIND)) < 1e-12
        if angles is None:
            assert abs(u[1] - WIND[0]) < 1e-12 and abs(v[1] - WIND[1]) < 1e-12
        else:
            assert abs(u[1] - WIND[0]) > 0.1      # rotated: not the geographic components
    # the NaN in the second record only: no value there either
    good = np.full((181, 360), WIND[1])
    _g, rec_ok, _r = _latlon_records(_latlon_wind_file(tmp_path / "w2.nc", north=good))
    u, v, ok = sample_latlon_vector(rec_ok["u10"], rec_ok["v10"], rec_b["u10"], rec_b["v10"],
                                    0.5, grid, lon, lat, angles)
    assert ok.tolist() == [0, 1, 0]
    # one component of the second record alone is refused
    with pytest.raises(ValueError, match="both be given"):
        sample_latlon_vector(rec_a["u10"], rec_a["v10"], rec_b["u10"], None,
                             0.5, grid, lon, lat, angles)


# ---------------------------------------------------------------------------
# the compiled rotation of the stage samplers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("angles", [FESOM2_ANGLES, (10.0, 33.0, 70.0), (0.0, 0.0, 0.0)],
                         ids=["fesom2", "other", "identity"])
def test_compiled_rotation_equals_numpy(angles):
    """``unrotate_points`` and ``rotate_vectors_points`` (the parallel loops of
    the stage samplers) equal ``unrotate_lonlat`` and ``rotate_vectors`` bit for
    bit on 200 000 random points (with the poles, +-180 degrees and signed zeros)
    and on slices of 2, 3 and 777 points; ``ok = 0`` gives +0.0 components.

    Mutants: ``math.sin`` / ``math.cos`` in place of the unmerged C library
    calls -> red (LLVM merges them into ``sincos``, a last-bit change on
    glibc); a plain product chain in place of the fused one -> red; the
    rotated basis summed right to left -> red."""
    from kelp.numerics.stream_sampling import rotate_vectors_points, unrotate_points
    rng = np.random.default_rng(3)
    n = 200_000
    lon = rng.uniform(-540.0, 540.0, n)
    lat = rng.uniform(-90.0, 90.0, n)
    lon[:10] = [0.0, -0.0, 180.0, -180.0, 360.0, 90.0, -90.0, 1e-12, 179.99999999999997, 45.0]
    lat[:10] = [90.0, -90.0, 0.0, -0.0, 89.99999999, -89.99999999, 45.0, 1e-300, 60.0, 30.0]
    u = rng.normal(0.0, 10.0, n)
    v = rng.normal(0.0, 10.0, n)
    u[10], v[10], u[11], v[11] = 0.0, -0.0, -0.0, 0.0
    R = euler_matrix(*angles)
    g_lon, g_lat = unrotate_lonlat(lon, lat, R)
    c_lon, c_lat = unrotate_points(lon, lat, R)
    assert _same_positions((c_lon, c_lat), (g_lon, g_lat))
    ok = np.ones(n, dtype=np.uint8)
    ok[12] = 0
    eu, ev = rotate_vectors(u, v, g_lon, g_lat, R)
    cu, cv = rotate_vectors_points(u, v, g_lon, g_lat, R, ok)
    keep = ok == 1
    if not numpy_uses_libm():                  # at a pole the direction east is the last bit's
        keep[:10] = False
    assert _same(cu[keep], eu[keep], 1e-9) and _same(cv[keep], ev[keep], 1e-9)
    assert _bits(cu[ok == 0]).tolist() == [0] and _bits(cv[ok == 0]).tolist() == [0]
    for m in (2, 3, 777):
        for s in range(0, 6000, m):
            sl = slice(s, s + m)
            a = unrotate_lonlat(lon[sl], lat[sl], R)
            b = unrotate_points(lon[sl].copy(), lat[sl].copy(), R)
            assert _same_positions(a, b)


# ---------------------------------------------------------------------------
# the compiled stage passes of the velocity terms
# ---------------------------------------------------------------------------

def _stage_grid(periodic):
    """A 1-degree grid (global and periodic, or a regional box) and two records of
    east, north and a scalar, with NaN corners in each record."""
    from kelp.readers.streams import LatLonGrid
    if periodic:
        lon, lat = np.arange(0.0, 360.0, 1.0), np.arange(-80.0, 80.5, 1.0)
    else:
        lon, lat = np.arange(-40.0, 30.5, 1.0), np.arange(-20.0, 60.5, 1.0)
    grid = LatLonGrid(lon=lon, lat=lat, periodic=periodic, flip_lat=False, flip_lon=False,
                      drop_last_lon=False, nlon=lon.size, nlat=lat.size, vertical=None)
    rng = np.random.default_rng(8)
    recs = []
    for k in range(2):
        rec = {name: rng.normal(0.0, 6.0, (lat.size, lon.size)) for name in ("u", "v", "s")}
        for name in rec:
            bad = rng.random((lat.size, lon.size)) < 0.01
            rec[name][bad] = np.nan
        recs.append(rec)
    return grid, recs


def _stage_points(grid, R, n=60_000):
    """Tracking-frame stage positions: most inside the grid's geographic area, some
    outside it, on its edges and NaN."""
    rng = np.random.default_rng(9)
    g_lon = rng.uniform(grid.lon[0] - 5.0, grid.lon[-1] + 5.0, n)
    g_lat = rng.uniform(grid.lat[0] - 3.0, grid.lat[-1] + 3.0, n)
    g_lon[:4] = [grid.lon[0], grid.lon[-1], grid.lon[3], np.nan]
    g_lat[:4] = [grid.lat[0], grid.lat[-1], grid.lat[-1], 10.0]
    if R is None:
        return g_lon, g_lat
    lon, lat = rotate_lonlat(g_lon, g_lat, R)
    lon[3] = np.nan
    return lon, lat


@pytest.mark.parametrize("periodic", [True, False], ids=["global", "regional"])
@pytest.mark.parametrize("angles", [None, FESOM2_ANGLES], ids=["geographic", "rotated"])
def test_compiled_stage_samplers_equal_numpy(angles, periodic):
    """``sample_latlon_stage`` and ``sample_latlon_vector_stage`` (one parallel pass
    over the stage slots) equal the gathered NumPy form the velocity terms used:
    the selected slots' positions un-rotated by ``unrotate_lonlat``, sampled by
    ``sample_latlon`` (a vector: both components, then ``rotate_vectors``, 0 where
    ``ok`` is 0), scattered into zeros; bit for bit on 60 000 points, with one
    record and two, NaN corners, points off the grid, on its edges and NaN, and
    unselected slots (0.0, ``ok`` 0.0).

    Mutants (each red): the unselected slots sampled; the blend written
    ``va + alpha·(vb − va)``; the vector not rotated; ``ok`` from the east
    component alone."""
    from kelp.numerics.stream_sampling import (sample_latlon, sample_latlon_stage,
                                               sample_latlon_vector_stage)
    grid, (ra, rb) = _stage_grid(periodic)
    R = None if angles is None else np.ascontiguousarray(euler_matrix(*angles))
    lon, lat = _stage_points(grid, R)
    n = lon.size
    # the first points lie on the edges of the grid: in or out by the last bit
    inner = slice(0 if numpy_uses_libm() else 4, None)
    sel = np.random.default_rng(10).random(n) < 0.8
    idx = np.nonzero(sel)[0]
    g_lon, g_lat = (lon[idx], lat[idx]) if R is None else unrotate_lonlat(lon[idx], lat[idx], R)
    R_arg = np.zeros((3, 3)) if R is None else R
    for two, alpha in ((False, 0.0), (True, 0.3)):
        fb = (lambda k: rb[k]) if two else (lambda k: ra[k])
        # scalar
        (ref,), ok_ref = sample_latlon([ra["s"]], [rb["s"]] if two else None, alpha, grid,
                                       g_lon, g_lat)
        val, ok = sample_latlon_stage(ra["s"], fb("s"), two, alpha, grid.lon, grid.lat,
                                      periodic, lon, lat, sel, R_arg, R is not None)
        full, okf = np.zeros(n), np.zeros(n)
        full[idx], okf[idx] = ref, ok_ref.astype(np.float64)
        assert _same(val[inner], full[inner], 1e-9) and np.array_equal(ok[inner], okf[inner])
        assert 0 < okf.sum() < idx.size
        # vector
        (ue, vn), ok_ref = sample_latlon([ra["u"], ra["v"]],
                                         [rb["u"], rb["v"]] if two else None, alpha, grid,
                                         g_lon, g_lat)
        if R is not None:
            ue, vn = rotate_vectors(ue, vn, g_lon, g_lat, R)
            ue = np.where(ok_ref == 1, ue, 0.0)
            vn = np.where(ok_ref == 1, vn, 0.0)
        u, v, ok = sample_latlon_vector_stage(ra["u"], ra["v"], fb("u"), fb("v"), two, alpha,
                                              grid.lon, grid.lat, periodic, lon, lat, sel,
                                              R_arg, R is not None)
        fu, fv, okf = np.zeros(n), np.zeros(n), np.zeros(n)
        fu[idx], fv[idx], okf[idx] = ue, vn, ok_ref.astype(np.float64)
        assert _same(u[inner], fu[inner], 1e-9) and _same(v[inner], fv[inner], 1e-9)
        assert np.array_equal(ok[inner], okf[inner])
        assert 0 < okf.sum() < idx.size


@pytest.mark.parametrize("dtype", [np.bool_, np.uint8], ids=["bool", "uint8"])
def test_compiled_stage_passes_equal_numpy(dtype):
    """``stage_inputs`` and ``stage_guard`` (the parallel passes of ``stage_terms``)
    equal its NumPy expressions bit for bit: ``sel = mask & ok``, ``age = age0 +
    c·dt`` (or ``c·dt`` without ages), ``u_base = time_dir·U``; ``np.where(S == 0,
    U, U + S)`` with ``S`` = +0.0, −0.0, NaN or a value on ``U`` = ±0.0 among
    others, and ``ok`` cleared where ``fail != 0`` in ``ok``'s own dtype; for
    bool and uint8 flags, both directions.

    Mutants (each red): the guard ``U + S`` everywhere (−0.0 + 0.0); ``sel`` from
    ``mask`` alone; the age without ``age0``; ``ok_eff`` as uint8 for a bool
    ``ok``."""
    from kelp.numerics.stream_sampling import stage_guard, stage_inputs
    rng = np.random.default_rng(12)
    n = 70_001
    mask = (rng.random(n) < 0.7).astype(dtype)
    ok = (rng.random(n) < 0.9).astype(dtype)
    U = rng.normal(0.0, 1.0, n)
    V = rng.normal(0.0, 1.0, n)
    U[:6] = [0.0, -0.0, 0.0, -0.0, 1.5, -2.0]
    V[:6] = [-0.0, 0.0, 3.0, -0.0, 0.0, -0.0]
    age0 = rng.uniform(0.0, 1e7, n)
    add = 0.5 * 21600.0
    for time_dir in (1.0, -1.0):
        for has in (True, False):
            sel, age, ub, vb = stage_inputs(mask, ok, age0 if has else U, has, add, U, V,
                                            time_dir)
            assert sel.dtype == np.bool_
            assert np.array_equal(sel, np.asarray(mask, dtype=bool) & np.asarray(ok, dtype=bool))
            ref_age = age0 + add if has else np.full(n, add)
            assert np.array_equal(_bits(age), _bits(ref_age))
            assert np.array_equal(_bits(ub), _bits(time_dir * U))
            assert np.array_equal(_bits(vb), _bits(time_dir * V))
    S_u = np.where(rng.random(n) < 0.5, 0.0, rng.normal(0.0, 1e-3, n))
    S_v = np.where(rng.random(n) < 0.5, -0.0, rng.normal(0.0, 1e-3, n))
    S_u[:6] = [0.0, 0.0, -0.0, -0.0, np.nan, 1e-3]
    S_v[:6] = [0.0, -0.0, np.nan, 0.0, 2e-3, -0.0]
    fail = (rng.random(n) < 0.05).astype(np.uint8)
    Ue, Ve, oke = stage_guard(U, V, ok, S_u, S_v, fail, np.zeros(1, dtype=ok.dtype)[0])
    assert np.array_equal(_bits(Ue), _bits(np.where(S_u == 0, U, U + S_u)))
    assert np.array_equal(_bits(Ve), _bits(np.where(S_v == 0, V, V + S_v)))
    ref_ok = np.where(fail != 0, np.zeros(1, dtype=ok.dtype), ok)
    assert oke.dtype == ref_ok.dtype and np.array_equal(oke, ref_ok)
