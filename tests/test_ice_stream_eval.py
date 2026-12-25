"""The ice on an auxiliary stream (``masked_uv`` / ``conc_at`` on a mesh stream) and the
thickness of a pure-ice run.

The masked stencil of the ice velocity: a node is valid where its concentration ``A``, ``u``
and ``v`` are finite and ``A * scale >= floor`` (inclusive); the raw barycentric (or
Wachspress) weights are clamped at zero and renormalised over the valid nodes; without a
valid node the velocity is zero and the stencil is all-masked.  The concentration and the
thickness (``conc_at``) are combined over every finite node, zeros included.  On a stream,
per vertex, the records of the sample time are blended first (``(1 - a)·x_a + a·x_b`` for the
velocity, ``x_a + a·(x_b - x_a)`` for the concentration and the thickness), then masked.  A
volume per area becomes a thickness by ``m / max(A, 0.001)``.

Synthetic data only, in ``tmp_path``: a FESOM2 lon/lat patch on the equator with hourly
records (the ocean of ``tests/test_velocity_add.py``) and an ice stream file beside it; the
pure-ice FESOM2 and HEALPix stores of ``tests/_sea_ice_synth.py``; the HEALPix stream stores
of ``tests/test_aux_streams_mesh.py``.  The test modules are in
``tests/_module_stream_ice.py``.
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

from kelp.core.mesh import build_boundary_info, find_nearest_nodes
from kelp.engine import registry
from tests._module_stream_ice import PrimaryThick, StreamIce
from tests.test_velocity_add import H, ORIGIN, _case, _info, _mesh, _out, _run

NO_JIT = os.environ.get("NUMBA_DISABLE_JIT", "0") == "1"


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


@pytest.fixture
def mods(monkeypatch):
    """A registry holding only the two test modules of this file."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(StreamIce)
    registry.register_module(PrimaryThick)
    return monkeypatch


@pytest.fixture
def fresh_warnings(monkeypatch):
    import kelp.readers.healpix as hpx
    monkeypatch.setattr(hpx, "_WARNED", set())


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _ice_file(path, n_rec, *, conc, u=0.1, v=0.0, thick=None, units=None, t0=0):
    """A FESOM2 stream file of ``u``, ``v``, ``a_ice`` (and ``m_ice``) on the nodes of
    :func:`_mesh`, ``n_rec`` hourly records from ``t0`` hours; each value a number, an
    ``(N,)`` array or ``fn(k)`` of the record ``k`` (counted from ``t0``)."""
    n = _mesh().n_nodes

    def rows(val):
        out = np.empty((n_rec, n))
        for k in range(n_rec):
            out[k] = val(t0 + k) if callable(val) else val
        return out

    fields = {"u": (("time", "nod2"), rows(u)), "v": (("time", "nod2"), rows(v)),
              "a_ice": (("time", "nod2"), rows(conc), {} if units is None else {"units": units})}
    if thick is not None:
        fields["m_ice"] = (("time", "nod2"), rows(thick))
    xr.Dataset(fields, coords={"time": ("time", (t0 + np.arange(n_rec, dtype=np.float64)) * H,
                                        {"units": ORIGIN, "calendar": "standard"})}
               ).to_netcdf(path)
    return Path(path)


def _ice_stream(path, *, thick=False):
    variables = {"u": "u", "v": "v", "a_ice": "a_ice"}
    if thick:
        variables["m_ice"] = "m_ice"
    return {"ice": {"reader": "fesom2", "path": path, "time_averaging": "instant",
                    "variables": variables}}


def _west(scale=1.0):
    """The concentration 0.9 west of longitude 0 and 0 east of it (times ``scale``)."""
    return np.where(np.asarray(_mesh().nodes_lon) < 0.0, 0.9 * scale, 0.0)


#: one seed in the ice (west) and one in open water (east), on the equator patch
SEEDS = ((-0.6, 0.1), (0.6, 0.1))


def _stream_case(tmp, *, n_ice=6, conc=None, thick=None, units=None, module=None, **kw):
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    ice = _ice_file(tmp / "ice.nc", n_ice, conc=_west() if conc is None else conc,
                    thick=thick, units=units)
    settings = dict(module or {})
    if thick is not None:
        settings.setdefault("thick_var", "m_ice")
    kw.setdefault("seeds", SEEDS)
    return _case(tmp, u0=0.05, modules={"stream_ice": settings},
                 streams=_ice_stream(str(ice), thick=thick is not None), **kw)


def _core_args(mesh):
    return (mesh.node_to_elems, mesh.node_to_elems_count, mesh.elem_nodes, mesh.nodes_lon,
            mesh.nodes_lat)


def _points(mesh, n, seed):
    """``n`` points inside the patch of :func:`_mesh` (away from its edge)."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-2.7, 2.7, n), rng.uniform(-1.7, 1.7, n)


def _bary(mesh, lon, lat):
    """The containing triangle of ``(lon, lat)`` and its barycentric weights in lon/lat
    (equal to the metric ones: an affine map keeps them)."""
    for e in range(mesh.elem_nodes.shape[0]):
        a, b, c = (int(x) for x in mesh.elem_nodes[e, :3])
        x = mesh.nodes_lon[[a, b, c]]
        y = mesh.nodes_lat[[a, b, c]]
        det = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        l1 = ((y[1] - y[2]) * (lon - x[2]) + (x[2] - x[1]) * (lat - y[2])) / det
        l2 = ((y[2] - y[0]) * (lon - x[2]) + (x[0] - x[2]) * (lat - y[2])) / det
        lam = np.array([l1, l2, 1.0 - l1 - l2])
        if lam.min() >= -1e-12:
            return np.array([a, b, c]), lam
    raise AssertionError("no containing triangle")


def _at(mesh, lon, lat, T, U, V, A, s, *, Hm=None, volume=False, scale=1.0, floor=0.15,
        band=1.0, time_dir=1.0):
    from kelp.numerics.ice_drift import _stream_masked_at
    nn = int(find_nearest_nodes(mesh, np.array([lon]), np.array([lat]))[0])
    return _stream_masked_at(lon, lat, nn, float(s), time_dir, *_core_args(mesh),
                             np.asarray(T, dtype=np.float64), U, V, A,
                             A if Hm is None else Hm, Hm is not None, volume,
                             scale, floor, band, float(mesh.r_earth))


# ---------------------------------------------------------------------------
# 1. the record rule
# ---------------------------------------------------------------------------

def test_stream_bracket_equals_python():
    """``_stream_bracket`` (compiled) gives the records and fraction of
    ``engine.streams.stream_records`` at every record instant, at ``T[k] ± band`` and just
    past it, and at 10^4 random times (outside the coverage: ``(-1, -1, 0)`` where the Python
    rule raises).  Red on the old source: no ``_stream_bracket``.
    Mutant: ``<`` for ``<=`` at the band -> red at the band edges."""
    from kelp.engine.streams import stream_records
    from kelp.numerics.ice_drift import _stream_bracket
    T = np.array([0.0, 3600.0, 5400.0, 9000.0, 9001.5, 20000.0])
    band = 0.75
    rng = np.random.default_rng(3)
    times = [T[0] - 2 * band, T[-1] + 2 * band]
    for t in T:
        times += [t, t - band, t + band, np.nextafter(t - band, -np.inf),
                  np.nextafter(t + band, np.inf)]
    times += list(rng.uniform(T[0] - 3 * band, T[-1] + 3 * band, 10_000))
    for s in times:
        got = _stream_bracket(float(s), T, band)
        try:
            want = stream_records(float(s), T, band)
        except ValueError:
            want = (-1, -1, 0.0)
        assert (int(got[0]), int(got[1]), float(got[2])) == (int(want[0]), int(want[1]),
                                                             float(want[2])), s


# ---------------------------------------------------------------------------
# 2. the stencil on a stream equals the primary stencil
# ---------------------------------------------------------------------------

def test_stream_stencil_equals_primary_stencil():
    """On one record pair at a fraction ``a`` (the sample time between two records),
    ``_stream_masked_at`` equals ``_masked_bary_elem`` fed the same two records as ``a`` and
    ``t`` with ``alpha0 = 0`` in the element, ``U``, ``V``, ``A_p`` and the flags, bit for
    bit, at 10^3 points; the concentrations straddle the floor and hold NaN (land) and
    non-finite velocities.  Forward and backward (``time_dir`` -1: the velocity
    reversed), on the triangles of the patch and on a grid of quads (the HEALPix dual
    mesh's elements, Wachspress weights), where the thickness also equals
    ``_masked_bary_thick``'s.  Red on the old source: no ``_stream_masked_at``.  Mutant
    ``time_dir`` fixed at 1.0 in ``_stream_masked_at`` -> red (the backward velocity)."""
    from kelp.numerics.ice_drift import _masked_bary_elem, _masked_bary_thick
    from tests._sea_ice_meshes import quad_mesh
    nx, ny = 7, 5
    qlon, qlat = np.meshgrid(np.linspace(-3.0, 3.0, nx), np.linspace(-2.0, 2.0, ny))
    quads = [[j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i]
             for j in range(ny - 1) for i in range(nx - 1)]
    for mesh in (_mesh(), quad_mesh(qlon.ravel(), qlat.ravel(), quads)):
        N = mesh.n_nodes
        rng = np.random.default_rng(11)
        U = rng.normal(0.0, 0.2, (2, N))
        V = rng.normal(0.0, 0.2, (2, N))
        A = rng.uniform(0.0, 0.4, (2, N))
        Hm = rng.uniform(0.5, 2.0, (2, N))
        A[:, ::13] = np.nan
        U[0, ::17] = np.nan
        Hm[1, ::7] = np.nan
        if mesh.elem_nodes.shape[1] == 4:
            A[:, quads[0]] = 0.05      # one quad below the floor at every vertex
        T = np.array([0.0, H])
        lons, lats = _points(mesh, 1000, 5)
        s_all = rng.uniform(0.02, 0.98, lons.size) * H
        for time_dir in (1.0, -1.0):
            flags = set()
            for lon, lat, s in zip(lons, lats, s_all):
                a = (s - T[0]) / (T[1] - T[0])
                got = _at(mesh, lon, lat, T, U, V, A, s, floor=0.15, time_dir=time_dir)
                nn = int(find_nearest_nodes(mesh, np.array([lon]), np.array([lat]))[0])
                want = _masked_bary_elem(lon, lat, nn, time_dir, 0.0, a, *_core_args(mesh),
                                         U[0], V[0], U[0], V[0], U[1], V[1], A[0], A[0], A[1],
                                         1.0, 0.15, float(mesh.r_earth))
                assert tuple(got[:7]) == tuple(want), (mesh.name, time_dir, lon, lat, s)
                flags.add((bool(got[4]), bool(got[6])))
                if mesh.elem_nodes.shape[1] == 4:
                    got = _at(mesh, lon, lat, T, U, V, A, s, Hm=Hm, floor=0.15,
                              time_dir=time_dir)
                    want = _masked_bary_thick(lon, lat, nn, time_dir, 0.0, a,
                                              *_core_args(mesh), U[0], V[0], U[0], V[0],
                                              U[1], V[1], A[0], A[0], A[1], Hm[0], Hm[0],
                                              Hm[1], False, 1.0, 0.15, float(mesh.r_earth))
                    assert tuple(got) == tuple(want), (time_dir, lon, lat, s)
            assert (True, True) in flags and (False, True) in flags, mesh.name


# ---------------------------------------------------------------------------
# 3, 4. the blend in time per vertex, then the mask
# ---------------------------------------------------------------------------

def test_per_vertex_blend():
    """A vertex whose concentration crosses the floor inside the interval (0.0 -> 0.02,
    floor 0.01, at ``a = 0.75``: blended 0.015) is valid: the velocity is the weighted mean
    over all three vertices with the plane barycentric weights (to 1e-12), not the blend of
    the two record samples (the vertex masked at the first record).  Red on the old source:
    no ``_stream_masked_at``.  Mutant "sample then blend" -> red."""
    mesh = _mesh()
    N = mesh.n_nodes
    lon, lat = 0.13, 0.21
    tri, lam = _bary(mesh, lon, lat)
    u = np.zeros(N)
    u[tri] = (0.3, -0.2, 0.5)
    U = np.stack([u, u])
    V = np.zeros((2, N))
    A = np.full((2, N), 0.5)
    A[0, tri[0]] = 0.0
    A[1, tri[0]] = 0.02
    T = np.array([0.0, H])
    got = _at(mesh, lon, lat, T, U, V, A, 0.75 * H, floor=0.01)
    assert got[3] and not got[4]
    want = float(np.dot(lam, u[tri]))
    assert abs(got[1] - want) <= 1e-12
    # sample then blend: the vertex is masked in the first record's sample
    first = float(np.dot(lam[1:], u[tri[1:]]) / lam[1:].sum())
    blended = 0.25 * first + 0.75 * want
    assert abs(got[1] - blended) > 1e-3


def test_concentration_blend_exact_for_equal_records():
    """Two equal records 0.01 at every node, at the floor 0.01: every vertex is valid at
    each of 1000 fractions in (0, 1) (the blend ``x_a + a·(x_b − x_a)`` is exact; the form
    ``(1 − a)·x_a + a·x_b`` rounds below the floor at some fractions).  Red on the old
    source: no ``_stream_masked_at``."""
    mesh = _mesh()
    N = mesh.n_nodes
    U = np.full((2, N), 0.1)
    V = np.zeros((2, N))
    A = np.full((2, N), 0.01)
    T = np.array([0.0, H])
    lam_form = 0
    for a in np.linspace(0.0005, 0.9995, 1000):
        got = _at(mesh, 0.13, 0.21, T, U, V, A, a * H, floor=0.01)
        assert got[3] and not got[4], a
        assert abs(got[1] - 0.1) <= 1e-15
        if (1.0 - a) * 0.01 + a * 0.01 < 0.01:
            lam_form += 1
    assert lam_form > 0      # the other form would mask at these fractions


# ---------------------------------------------------------------------------
# 5. a volume per area becomes a thickness
# ---------------------------------------------------------------------------

def test_volume_to_thickness():
    """A uniform thickness ``h = 1.7`` given as a volume ``m = h·A`` (``A`` linear in
    longitude, all nodes above the floor): ``h_p == h`` within 1e-12, ``h_ok``; given as a
    thickness the value itself.  ``A = 0.0005`` everywhere (below the floor, still a valid
    concentration): divided by 0.001, so ``h_p = 0.5·h``.  ``A`` NaN at every node:
    ``h_ok`` false (``A_ok`` false) although ``m`` is finite; as a thickness ``h_ok`` holds.
    ``m`` NaN at one vertex: combined over the finite ones.  Red on the old source: no
    ``_stream_masked_at``."""
    mesh = _mesh()
    N = mesh.n_nodes
    lon0 = np.asarray(mesh.nodes_lon)
    h = 1.7
    A1 = 0.5 + 0.1 * lon0
    U = np.full((2, N), 0.1)
    V = np.zeros((2, N))
    T = np.array([0.0, H])
    lons, lats = _points(mesh, 50, 9)
    for lon, lat in zip(lons, lats):
        A = np.stack([A1, A1])
        got = _at(mesh, lon, lat, T, U, V, A, 0.4 * H, Hm=h * A, volume=True)
        assert got[6] and got[8] and abs(got[7] - h) <= 1e-12
        got = _at(mesh, lon, lat, T, U, V, A, 0.4 * H, Hm=np.full((2, N), h), volume=False)
        assert got[8] and abs(got[7] - h) <= 1e-12
    small = np.full((2, N), 0.0005)
    got = _at(mesh, 0.13, 0.21, T, U, V, small, 0.4 * H, Hm=h * small, volume=True)
    assert got[4] and got[6] and got[8]
    assert abs(got[7] - 0.5 * h) <= 1e-12
    nan = np.full((2, N), np.nan)
    got = _at(mesh, 0.13, 0.21, T, U, V, nan, 0.4 * H, Hm=np.full((2, N), h), volume=True)
    assert not got[6] and not got[8] and got[7] == 0.0
    got = _at(mesh, 0.13, 0.21, T, U, V, nan, 0.4 * H, Hm=np.full((2, N), h), volume=False)
    assert got[8] and abs(got[7] - h) <= 1e-12
    tri, lam = _bary(mesh, 0.13, 0.21)
    Hm = np.full((2, N), 2.0)
    Hm[:, tri[0]] = np.nan
    Hm[:, tri[1]] = 1.0
    got = _at(mesh, 0.13, 0.21, T, U, V, np.full((2, N), 0.9), 0.4 * H, Hm=Hm, volume=False)
    want = (lam[1] * 1.0 + lam[2] * 2.0) / (lam[1] + lam[2])
    assert got[8] and abs(got[7] - want) <= 1e-12


# ---------------------------------------------------------------------------
# 6. the end-of-step flag and the primary post evaluation
# ---------------------------------------------------------------------------

def test_end_all_masked_flag():
    """At the step end: every node below the floor -> ``ice_end_all_masked = 1`` (and a
    zero velocity); one valid vertex -> 0; on the stream (``ice_post_eval_stream``) and on
    the primary (``ice_post_eval`` with the eight arguments of the flag and the thickness
    appended).  Its four-output form gives the same concentration, flag, speed and coastal
    flag bit for bit.  Red on the old source: no stream kernel, and ``ice_post_eval``
    takes no appended arguments."""
    from kelp.numerics.ice_drift import ice_post_eval, ice_post_eval_stream
    mesh = _mesh()
    build_boundary_info(mesh)
    N = mesh.n_nodes
    rng = np.random.default_rng(2)
    lons, lats = _points(mesh, 40, 1)
    P = lons.size
    nn = find_nearest_nodes(mesh, lons, lats).astype(np.int32)
    run = np.ones(P, dtype=np.uint8)
    u = rng.normal(0.0, 0.2, N)
    v = rng.normal(0.0, 0.2, N)
    low = np.full(N, 0.05)
    tri, _lam = _bary(mesh, lons[0], lats[0])
    one = low.copy()
    one[tri[0]] = 0.5

    def outs():
        return ([np.zeros(P), np.zeros(P, np.uint8), np.zeros(P), np.zeros(P, np.uint8),
                 np.zeros(P, np.uint8), np.zeros(P), np.zeros(P, np.uint8)])

    for A, end0 in ((low, 1), (one, 0)):
        o = outs()
        T = np.array([0.0, H])
        ice_post_eval_stream(P, lons, lats, nn, run, H, *_core_args(mesh), T,
                             np.stack([u, u]), np.stack([v, v]), np.stack([A, A]),
                             np.stack([A, A]), False, False, 1.0, 0.15, 1.0, 1.0,
                             float(mesh.r_earth), mesh._elem_is_coastal, *o)
        assert o[4][0] == end0
        if end0:
            assert np.all(o[4] == 1) and np.all(o[2] == 0.0)
        p = outs()
        ice_post_eval(P, lons, lats, nn, run, *_core_args(mesh), u, v, u, v, u, v, A, A, A,
                      0.5, 1.0, 1.0, 0.15, 1.0, float(mesh.r_earth), mesh._elem_is_coastal,
                      *p[:4], A, A, A, False, False, *p[4:])
        assert p[4][0] == end0
        old = [np.zeros(P), np.zeros(P, np.uint8), np.zeros(P), np.zeros(P, np.uint8)]
        ice_post_eval(P, lons, lats, nn, run, *_core_args(mesh), u, v, u, v, u, v, A, A, A,
                      0.5, 1.0, 1.0, 0.15, 1.0, float(mesh.r_earth), mesh._elem_is_coastal,
                      *old)
        for x, y in zip(old, p[:4]):
            assert np.array_equal(x, y)
        # the stream evaluation on equal records equals the primary one
        for x, y in zip(o, p):
            assert np.array_equal(x, y)


# ---------------------------------------------------------------------------
# 7, 8, 8b, 8c. a stream ice run: resolution, units, attributes
# ---------------------------------------------------------------------------

def test_stream_resolves_now(tmp_path, mods):
    """A module with a ``masked_uv`` and a ``conc_at`` requirement on a FESOM2 stream is
    accepted: ``kelp info`` exits 0 and prints the stream's four roles; the run writes the
    end-of-step ice inputs: for the seed in the ice ``s_conc`` the concentration of the
    record at each step END (``0.9·(0.5 + 0.1·k)`` at record ``k``, hourly steps: ``k = n +
    1`` after step ``n``) and ``s_thick`` (a volume ``m = 2·A``) 2.0; for the seed in open
    water ``s_endm = 1`` and ``s_conc = 0``.  Red on the old source: refused ("evaluated by
    the core's ice lock and post evaluation, which arrive in a later version").  Mutant:
    the evaluation at the step start -> red (``k = n``)."""
    conc = lambda k: _west() * (0.5 + 0.1 * k)   # noqa: E731
    cfg = _stream_case(tmp_path, conc=conc, thick=lambda k: 2.0 * conc(k),
                       module={"volume": True})
    rc, out, err = _info(cfg)
    assert rc == 0, err
    assert "a_ice <- a_ice" in out and "m_ice <- m_ice" in out
    _run(cfg)
    d = _out(tmp_path / "out.nc")
    want = 0.9 * (0.5 + 0.1 * (np.arange(4) + 1))
    assert np.allclose(d["s_conc"].values[0], want, rtol=0, atol=1e-12), d["s_conc"].values
    assert np.allclose(d["s_thick"].values[0], 2.0, rtol=0, atol=1e-12)
    assert np.all(d["s_thick_ok"].values[0] == 1.0)
    assert np.all(d["s_endm"].values[0] == 0.0)
    assert np.all(d["s_endm"].values[1] == 1.0)
    assert np.all(d["s_conc"].values[1] == 0.0) and np.all(d["s_conc_ok"].values[1] == 1.0)


def test_stream_percent_equals_fraction(tmp_path, mods):
    """The same stream in percent and in fraction: the plans' ``scale`` are 0.01 and 1.0,
    the ice inputs written by the run equal (to 1e-15), the attributes
    ``ice_conc_units_decision`` begin ``percent`` / ``fraction``, and
    ``StreamFieldInfo.ice_units`` names them; a ``units: "1"`` attribute on percent values
    gives the warning of a primary pure-ice run (in ``kelp info``).  Red on the old source: the stream is refused."""
    vals = {}
    for kind, scale, units in (("percent", 100.0, "%"), ("fraction", 1.0, None)):
        cfg = _stream_case(tmp_path / kind, conc=_west(scale), units=units)
        _run(cfg)
        d = _out(tmp_path / kind / "out.nc")
        vals[kind] = d["s_conc"].values
        assert d.attrs["ice_conc_units_decision"].startswith(f"{kind} (max ")
        assert ("ice_conc_units_attribute" in d.attrs) == (units is not None)
    assert np.allclose(vals["percent"], vals["fraction"], rtol=0, atol=1e-15)
    assert np.allclose(vals["fraction"][0], 0.9, rtol=0, atol=1e-15)
    cfg = _stream_case(tmp_path / "wrong", conc=_west(100.0), units="1")
    rc, out, err = _info(cfg)
    assert rc == 0, err
    assert ("the units attribute '1' of a_ice disagrees with the values; using percent (max "
            "90.0 at record 0 of ") in out + err


def _plan_units(cfg_path):
    """``kelp info`` of ``cfg_path`` and the stream plans it resolves."""
    import kelp.engine.streams as streams
    captured = {}
    real_resolve = streams.resolve_streams

    def resolve(*args, **kwargs):
        plans = real_resolve(*args, **kwargs)
        captured["plans"] = plans
        return plans

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(streams, "resolve_streams", resolve)
        rc, out, err = _info(cfg_path)
    return rc, out, err, captured


def test_stream_units_per_file_and_realizations(tmp_path, mods):
    """The units are decided per file of the stream, over the records of every realization:

    - two files (6 + 6 hourly records), percent (max 90) in the first, fraction (max 0.9) in
      the second; a run reading records 4 .. 6 (both files) is refused naming the second
      file ("the concentration units change between the files"); a run reading records
      0 .. 2 is accepted (percent: the first file's scan ends at its own end).
      Mutant "first file only" -> red (the first run accepted);
    - two realizations (``num_runs: 2``, ``run_interval: 7``) reading records 0 .. 2 and
      7 .. 9: refused like the run over both files (mutant "realization 0 only" -> red);
    - ``kelp info`` without a step count scans every record of both files: refused alike;
    - a second file without ice (``none``) is accepted: percent, ``file_counts == (6, 6)``;
    - a first file without ice is refused (the rule of a primary pure-ice run: the first file must decide).

    Red on the old source: the stream is refused by the module resolution."""
    from kelp.engine.streams import stream_field_infos as streams_infos
    d = tmp_path / "data"
    d.mkdir()
    f1 = _ice_file(d / "ice_a.nc", 6, conc=_west(100.0))
    f2 = _ice_file(d / "ice_b.nc", 6, conc=_west(1.0), t0=6)
    streams = _ice_stream([str(f1), str(f2)])
    both = _case(tmp_path / "both", u0=0.05, seeds=SEEDS, streams=streams,
                 modules={"stream_ice": {}}, time={"start_time_idx": 4, "n_steps": 2},
                 n_rec=14)
    rc, out, err = _info(both)
    assert rc == 1
    assert "data.aux_streams.ice: variables.a_ice: " in err
    assert f"the concentration units change between the files: {f2} decides fraction" in err
    first = _case(tmp_path / "first", u0=0.05, seeds=SEEDS, streams=streams,
                  modules={"stream_ice": {}}, time={"start_time_idx": 0, "n_steps": 2},
                  n_rec=14)
    rc, out, err = _info(first)
    assert rc == 0, err
    two = _case(tmp_path / "two", u0=0.05, seeds=SEEDS, streams=streams,
                modules={"stream_ice": {}},
                time={"start_time_idx": 0, "n_steps": 2, "num_runs": 2, "run_interval": 7},
                n_rec=14)
    rc, out, err = _info(two)
    assert rc == 1
    assert f"the concentration units change between the files: {f2} decides fraction" in err
    nosteps = _case(tmp_path / "nosteps", u0=0.05, seeds=SEEDS, streams=streams,
                    modules={"stream_ice": {}}, n_rec=14,
                    time={"start_time_idx": 0, "n_steps": None})
    rc, out, err = _info(nosteps)
    assert rc == 1, out
    assert f"the concentration units change between the files: {f2} decides fraction" in err
    # a second file without ice: accepted, percent; the per-file record counts
    f3 = _ice_file(d / "ice_c.nc", 6, conc=0.0, t0=6)
    ok = _case(tmp_path / "ok", u0=0.05, seeds=SEEDS, streams=_ice_stream([str(f1), str(f3)]),
               modules={"stream_ice": {}}, time={"start_time_idx": 4, "n_steps": 2}, n_rec=14)
    rc, out, err, cap = _plan_units(ok)
    assert rc == 0, err
    plan = cap["plans"]["ice"]
    assert plan.ice.scale == 0.01 and plan.ice.units_word == "percent"
    # the decision names the file by its base name (the refusals above: the full path)
    assert plan.ice.units_text == f"percent (max 90.0 at record 4 of {f1.name})"
    from kelp.readers.streams import source_vars
    assert {sv.name: sv.file_counts for sv in source_vars(plan.ds)}["a_ice"] == (6, 6)
    infos = streams_infos(cap["plans"])
    assert infos[("ice", "a_ice")].ice_units == "percent"
    assert infos[("ice", "u")].ice_units is None
    # a first file without ice: refused
    bad = _case(tmp_path / "bad", u0=0.05, seeds=SEEDS, streams=_ice_stream([str(f3)]),
                modules={"stream_ice": {}}, time={"start_time_idx": 6, "n_steps": 2},
                n_rec=14)
    rc, out, err = _info(bad)
    assert rc == 1
    assert f"{f3} has no record with ice" in err


def test_stream_units_attributes(tmp_path, mods):
    """The trajectory store of a stream ice run carries ``ice_conc_units_decision`` and,
    with a ``units`` attribute on the concentration variable, ``ice_conc_units_attribute``
    (its text); without one the second is absent; a run whose stream holds no ``masked_uv``
    requirement writes neither.  Red on the old source: the stream is refused (and neither
    attribute exists).  Mutant: the two attributes written for every stream -> red (the
    plain stream's store)."""
    cfg = _stream_case(tmp_path / "a", conc=_west(100.0), units="percent")
    _run(cfg)
    d = _out(tmp_path / "a" / "out.nc")
    # the file named by its base name, as in the aux_stream_<name> attributes
    assert d.attrs["ice_conc_units_decision"] == "percent (max 90.0 at record 0 of ice.nc)"
    assert d.attrs["ice_conc_units_attribute"] == "percent"
    cfg = _stream_case(tmp_path / "b")
    _run(cfg)
    d = _out(tmp_path / "b" / "out.nc")
    assert d.attrs["ice_conc_units_decision"] == "fraction (max 0.9 at record 0 of ice.nc)"
    assert "ice_conc_units_attribute" not in d.attrs
    # no masked_uv on the stream: a plain passive field read by an update_state kernel
    from tests._module_stream_ice import PlainIce
    registry.register_module(PlainIce)
    ice = _ice_file(tmp_path / "c_ice.nc", 6, conc=_west(), units="1")
    cfg = _case(tmp_path / "c", u0=0.05, seeds=SEEDS, streams=_ice_stream(str(ice)),
                modules={"plain_ice": {}})
    rc, out, err = _info(cfg)
    assert rc == 0, err
    _run(cfg)
    d = _out(tmp_path / "c" / "out.nc")
    assert "p_conc" in d.variables
    assert "ice_conc_units_decision" not in d.attrs
    assert "ice_conc_units_attribute" not in d.attrs


# ---------------------------------------------------------------------------
# 9. the HEALPix stream reads: open water and the 5 % guard
# ---------------------------------------------------------------------------

def test_healpix_stream_open_water(tmp_path, fresh_warnings):
    """A HEALPix ice stream read with ``open_water_ok`` and the guard:

    - a record whose concentration is NaN everywhere is read (one warning per stream and
      role, the record named), not refused;
    - 6 % non-finite ``u`` over the pixels with ``A·scale >= floor`` is refused at that
      record's read naming ``data.aux_streams.<stream>`` and the record; 4 % is read with
      one warning; NaN ``u`` where ``A = 0`` is not counted (even at 100 % of them);
    - the guard needs u, v and the concentration in one read.

    Red on the old source: ``read_stream_record`` takes neither keyword (TypeError)."""
    from kelp.readers.healpix import HealpixReader
    from tests.test_aux_streams_mesh import _hp_mesh, _hp_store, _mode2d, _open_hp, _spec
    from tests._sea_ice_synth import NPIX
    mesh = _hp_mesh(tmp_path)
    pix = np.asarray(mesh._healpix_node_pix)
    n = pix.size
    A = np.full((4, NPIX), np.nan)
    A[:, pix] = 0.0
    ice_nodes = pix[: 50]
    A[:, ice_nodes] = 0.9
    A[0] = np.nan                                  # record 0: no finite concentration
    u = np.full((4, NPIX), np.nan)
    u[:, pix] = 0.1
    u[:, pix[50:]] = np.nan                        # NaN u where A = 0: not counted
    u[2, ice_nodes[:3]] = np.nan                   # 3 of 50 = 6 %: refused
    u[3, ice_nodes[:2]] = np.nan                   # 2 of 50 = 4 %: warned
    v = np.where(np.isfinite(u), 0.0, np.nan)
    v[:, pix[50:]] = 0.0
    store = _hp_store(tmp_path / "ice.nc", {"u": u, "v": v, "a_ice": A}, n_records=4)
    ds, grid = _open_hp(_spec("ice", "healpix", store, {"u": "u", "v": "v", "a_ice": "a_ice"}),
                        mesh, _mode2d())
    names = {"u": ["u"], "v": ["v"], "a_ice": ["a_ice"]}
    kw = dict(open_water_ok=("u", "v", "a_ice"), ice_guard=("a_ice", "u", "v", 1.0, 0.15))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        rec = HealpixReader.read_stream_record(ds, 0, grid, names, None, _mode2d(), **kw)
        HealpixReader.read_stream_record(ds, 0, grid, names, None, _mode2d(), **kw)
    texts = [str(x.message) for x in w]
    assert sum("'a_ice' has no finite value at record 0" in t for t in texts) == 1, texts
    assert not np.isfinite(rec["a_ice"]).any()
    rec = HealpixReader.read_stream_record(ds, 1, grid, names, None, _mode2d(), **kw)
    assert np.isnan(rec["u"]).sum() == n - 50
    with pytest.raises(ValueError) as exc:
        HealpixReader.read_stream_record(ds, 2, grid, names, None, _mode2d(), **kw)
    assert str(exc.value) == (
        "healpix reader: data.aux_streams.ice: 6.0% of the ice-covered nodes carry non-finite "
        "u/v at record 2 — this is not coastal mask drift; check the store, variable names "
        "and level selection.  (Counted over the 50 nodes with a_ice at or above the floor.)")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        HealpixReader.read_stream_record(ds, 3, grid, names, None, _mode2d(), **kw)
        HealpixReader.read_stream_record(ds, 3, grid, names, None, _mode2d(), **kw)
    texts = [str(x.message) for x in w]
    assert sum("2 ice-covered node(s) carry non-finite u/v at record 3" in t
               for t in texts) == 1, texts
    with pytest.raises(ValueError, match="the ice guard needs 'a_ice', 'u' and 'v' in one read"):
        HealpixReader.read_stream_record(ds, 1, grid, {"u": ["u"], "v": ["v"]}, None,
                                         _mode2d(), **kw)
    # FESOM2 takes the keywords too (its rules: tests/test_fesom2_missing_ice.py)
    from kelp.readers.fesom2 import Fesom2Reader
    import inspect
    sig = inspect.signature(Fesom2Reader.read_stream_record)
    assert "open_water_ok" in sig.parameters and "ice_guard" in sig.parameters


def test_stream_cache_passes_ice_keywords(tmp_path, mods):
    """The run's stream cache reads the ice stream with ``open_water_ok = (u, v, a_ice,
    m_ice)`` and the guard ``(a_ice, u, v, scale, floor)`` on the read holding the three;
    another stream of the run is read without them.  Red on the old source: the stream is
    refused (no read)."""
    from kelp.readers.fesom2 import Fesom2Reader
    calls = []
    real = Fesom2Reader.read_stream_record

    def spy(ds, index, grid, names, level, mode, **kw):
        calls.append((tuple(sorted(names)), kw))
        return real(ds, index, grid, names, level, mode, **kw)

    mods.setattr(Fesom2Reader, "read_stream_record", staticmethod(spy))
    cfg = _stream_case(tmp_path, conc=_west(100.0), thick=1.0)
    _run(cfg)
    reads = [kw for names, kw in calls if "a_ice" in names and "u" in names]
    assert reads
    for kw in reads:
        assert kw == {"open_water_ok": ("u", "v", "a_ice", "m_ice"),
                      "ice_guard": ("a_ice", "u", "v", 0.01, 0.15)}


# ---------------------------------------------------------------------------
# 10. the step end is planned on the ice stream
# ---------------------------------------------------------------------------

def test_t_end_planned_refused_before_output(tmp_path, mods):
    """An Euler run of 4 hourly steps whose last step end (4 h) lies past the ice stream's
    last record (3 h) but inside the ocean's records is refused by the stream coverage check
    before any output (no trajectory store); with one more ice record it runs.  Red on the
    old source: the stream is refused by the module resolution, not by the coverage."""
    cfg = _stream_case(tmp_path / "short", n_ice=4, numerics={"integrator": "euler"})
    with pytest.raises(ValueError, match="data.aux_streams.ice: the stream ice does not cover "
                                         "the run"):
        _run(cfg)
    assert not (tmp_path / "short" / "out.nc").exists()
    cfg = _stream_case(tmp_path / "long", n_ice=5, numerics={"integrator": "euler"})
    _run(cfg)
    assert (tmp_path / "long" / "out.nc").exists()


# ---------------------------------------------------------------------------
# 11. the thickness of a pure-ice run
# ---------------------------------------------------------------------------

def _pure_fesom2(tmp, h_value, *, volume=False, statistics=None):
    from tests._sea_ice_meshes import lonlat_mesh
    from tests._sea_ice_synth import fesom2_ice_case, sea_ice_yaml, write_fesom2_yearly
    mesh = lonlat_mesh(0.0, 2.0, 70.0, 72.0, 0.5)
    case = fesom2_ice_case(tmp, mesh)
    write_fesom2_yearly(case.data_dir, "h_ice", {2005: 3, 2006: 3}, h_value,
                        n_nodes=mesh.n_nodes)
    return sea_ice_yaml(tmp, mesh={"type": "fesom2", "meshpath": str(case.mesh_path)},
                        data={"ncinput": str(case.data_dir), "inicloud": str(case.seeds)},
                        modules={"primary_thick": {"volume": volume}},
                        **({"statistics": statistics} if statistics else {}))


#: a statistics section that reads the thickness ``h_ice`` (and only that)
_THICK_STATS = {
    "grids": {"ll": {"lonlat": {"lon": [0.0, 2.0, 0.5], "lat": [70.0, 72.0, 0.5]}}},
    "variables": ["h_ice"],
    "quantities": {"h_ice": {"quantum": 0.001, "max": 10.0}},
    "items": [{"name": "thick", "type": "sums", "grid": "ll", "by": ["cell"],
               "quantities": ["h_ice"]}],
}


def _pure_healpix(tmp, h_value):
    from tests._sea_ice_synth import healpix_ice_set, healpix_ice_seeds, pixel_field, \
        sea_ice_yaml, write_healpix_store, write_seeds
    st = healpix_ice_set(tmp)
    # NaN outside the ice; record 2 (the end of the second step) NaN everywhere
    nan = np.full(pixel_field({}).shape, np.nan)
    hp = write_healpix_store(Path(tmp) / "h_ice.nc",
                             {"h_ice": lambda k: nan if k == 2
                              else pixel_field({"ice": h_value}, land=np.nan)})
    seeds = write_seeds(Path(tmp) / "seeds.dat", healpix_ice_seeds())
    return sea_ice_yaml(tmp, mesh={"type": "healpix", "meshpath": str(st.ocean),
                                   "wet_mask_vars": ["uo", "vo"]},
                        data={"ncinput": str(st.uice), "ncinput_v": str(st.vice),
                              "ncinput_scalars": [str(st.a_ice), str(hp)],
                              "inicloud": str(seeds)},
                        modules={"primary_thick": {}})


def test_pure_thickness_plumbing(tmp_path, mods, fresh_warnings):
    """A pure-ice run with a ``conc_at`` thickness on the primary stream: ``ice_thick0`` and
    ``ice_thick`` reach the kernel (1.5 as a thickness; a volume ``1.35 = 1.5 · 0.9``
    divided by the concentration 0.9 gives 1.5, to the float32 rounding of the files) on
    FESOM2 yearly files and on HEALPix (a thickness record NaN everywhere is open water,
    read without a refusal: ``ice_thick`` 0, not valid, at that step end); the variable is
    opened with the dataset (``kelp info`` exits 0 and names it among the HEALPix store
    variables), kept in the per-step payload (not dropped as a statistics-only read: the
    ``stats`` case lists it in ``statistics.variables`` only), and enters the shared-fields
    tag as ``ice_thick`` only when set.  Red on the old source: the thickness is not opened
    or read (the run fails at the step) and the kernel inputs are missing.  Mutants: the
    thickness left in the statistics-only set -> red (``stats``); the thickness dropped
    from ``kelp info``'s opened variables -> red (exit 1, the variable not in the
    dataset)."""
    import json
    import kelp.tracking as tracking
    from kelp.core.config import load_config
    for name, cfg, want, tol in (
            ("thick", _pure_fesom2(tmp_path / "f1", 1.5), 1.5, 1e-12),
            ("stats", _pure_fesom2(tmp_path / "f4", 1.5, statistics=_THICK_STATS), 1.5,
             1e-12),
            ("volume", _pure_fesom2(tmp_path / "f2", 1.35, volume=True),
             float(np.float32(1.35)) / float(np.float32(0.9)), 1e-12),
            ("healpix", _pure_healpix(tmp_path / "h", 1.5), 1.5, 1e-12)):
        rc, out, err = _info(cfg)
        assert rc == 0, (name, err)
        if name == "healpix":
            assert "h_ice" in out, out
        _run(cfg)
        d = _out(Path(cfg).parent / "out.nc")
        if name == "stats":
            assert "h_ice" not in d.variables
        assert np.allclose(d["s_thick0"].values, want, rtol=0, atol=tol), name
        assert np.all(d["s_thick0_ok"].values == 1.0), name
        if name == "healpix":
            # the end of the second step is the open-water record of the thickness
            assert np.allclose(d["s_thick"].values, [[want, 0.0]], rtol=0, atol=tol)
            assert np.array_equal(d["s_thick_ok"].values, [[1.0, 0.0]])
        else:
            assert np.allclose(d["s_thick"].values, want, rtol=0, atol=tol), name
            assert np.all(d["s_thick_ok"].values == 1.0), name
    # the shared-fields tag: ice_thick only with the thickness
    idents = []
    real_dumps = json.dumps

    def spy(obj, *a, **kw):
        if isinstance(obj, dict) and "generation" in obj:
            idents.append(obj)
        return real_dumps(obj, *a, **kw)

    mods.setattr(json, "dumps", spy)
    config = load_config(str(_pure_fesom2(tmp_path / "f3", 1.5)))
    config.numerics.shared_fields_generation = "g"
    tag0 = tracking._shared_fields_tag(config, ("primary_thick", "a_ice", 0.01))
    assert "ice_thick" not in idents[-1]
    tag1 = tracking._shared_fields_tag(config, ("primary_thick", "a_ice", 0.01), "h_ice")
    assert idents[-1]["ice_thick"] == "h_ice" and tag1 != tag0


def _pure_fesom2_single(tmp, thick, *, volume=False):
    """A pure-ice run on one FESOM2 file of ``uice``, ``vice``, ``a_ice`` and, by
    ``thick``: ``"none"`` no thickness variable, ``"elem"`` ``h_ice`` on the elements,
    ``"node"`` ``h_ice`` 1.5 on the nodes."""
    from tests._sea_ice_meshes import lonlat_mesh
    from tests._sea_ice_synth import daily_stamps, fesom2_ice_case, sea_ice_yaml
    tmp = Path(tmp)
    mesh = lonlat_mesh(0.0, 2.0, 70.0, 72.0, 0.5)
    case = fesom2_ice_case(tmp, mesh, names=())
    n, e, k = mesh.n_nodes, mesh.elem_nodes.shape[0], 3
    fields = {"uice": (("time", "nod2"), np.full((k, n), 0.1, np.float32)),
              "vice": (("time", "nod2"), np.zeros((k, n), np.float32)),
              "a_ice": (("time", "nod2"), np.full((k, n), 0.9, np.float32))}
    if thick == "elem":
        fields["h_ice"] = (("time", "elem"), np.full((k, e), 1.5, np.float32))
    elif thick == "node":
        fields["h_ice"] = (("time", "nod2"), np.full((k, n), 1.5, np.float32))
    path = tmp / "ice.nc"
    xr.Dataset(fields, coords={"time": ("time", daily_stamps(k),
                                        {"units": "seconds since 2005-01-01 00:00:00",
                                         "calendar": "standard"})}).to_netcdf(path)
    return sea_ice_yaml(tmp, mesh={"type": "fesom2", "meshpath": str(case.mesh_path)},
                        data={"ncinput": str(path), "inicloud": str(case.seeds)},
                        modules={"primary_thick": {"volume": volume}})


def test_pure_thickness_refused_before_output(tmp_path, mods):
    """A pure-ice run on one FESOM2 file whose ``conc_at`` thickness (or volume) variable
    is missing, or not a node field, is refused by ``kelp info`` (exit 1, the variable
    named) and by ``run_tracking`` before any output (no trajectory store); with the
    variable on the nodes both pass.  Red on the old source: ``kelp info`` exits 0 and
    ``run_tracking`` writes ``out.nc`` before the step-0 read fails."""
    for name, thick, volume in (("missing", "none", False), ("missing_volume", "none", True),
                                ("element", "elem", False)):
        cfg = _pure_fesom2_single(tmp_path / name, thick, volume=volume)
        rc, out, err = _info(cfg)
        assert rc == 1, (name, out, err)
        assert "modules.primary_thick:" in err and "'h_ice'" in err, (name, err)
        with pytest.raises(ValueError, match=r"modules\.primary_thick: .*'h_ice'"):
            _run(cfg)
        assert not (Path(cfg).parent / "out.nc").exists(), name
    cfg = _pure_fesom2_single(tmp_path / "node", "node")
    rc, out, err = _info(cfg)
    assert rc == 0, err
    _run(cfg)
    d = _out(Path(cfg).parent / "out.nc")
    assert np.allclose(d["s_thick0"].values, 1.5, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# 12. a conc_at field is not a Stage-2 passive field
# ---------------------------------------------------------------------------

def test_conc_at_not_sampled_as_passive(tmp_path, mods):
    """A stream with a ``masked_uv`` and a ``conc_at`` requirement and no plain field: its
    plan holds no step-start sample time (``passive`` false in the stream cache) and the
    Stage-2 sampler sees neither role; beside a plain ``passive_step`` field on the same
    stream the sampler returns that role only.  Red on the old source: the stream is
    refused; mutant "no evaluator filter" in the stream cache -> red (``passive`` true);
    mutant "no evaluator filter" in ``sample_passive`` -> red (the ``conc_at`` role
    sampled)."""
    import kelp.tracking as tracking
    seen = []
    real_init = tracking._StreamCache.__init__

    def init(self, plan, *a, **kw):
        real_init(self, plan, *a, **kw)
        seen.append(bool(self._passive))

    mods.setattr(tracking._StreamCache, "__init__", init)
    import kelp.engine.velocity_terms as vt
    sampled = []
    real_sample = vt.sample_passive

    def sample(*a, **kw):
        sampled.append(1)
        return real_sample(*a, **kw)

    mods.setattr(vt, "sample_passive", sample)
    cfg = _stream_case(tmp_path / "a", thick=1.0)
    _run(cfg)
    assert seen == [False]
    assert sampled == []
    # beside a plain passive_step field on the same stream: only that role is sampled
    from tests._module_stream_ice import PlainIce
    registry.register_module(PlainIce)
    keys = []

    def sample_keys(*a, **kw):
        got = real_sample(*a, **kw)
        keys.append(set(got))
        return got

    mods.setattr(vt, "sample_passive", sample_keys)
    seen.clear()
    tmp = tmp_path / "b"
    tmp.mkdir()
    ice = _ice_file(tmp / "ice.nc", 6, conc=_west(), thick=1.0)
    cfg = _case(tmp, u0=0.05, seeds=SEEDS, streams=_ice_stream(str(ice), thick=True),
                modules={"stream_ice": {"thick_var": "m_ice"}, "plain_ice": {}})
    _run(cfg)
    assert seen == [True]
    assert keys and all(k == {("ice", 83, "a_ice")} for k in keys), keys


def test_thickness_missing_from_field_named_as_thickness():
    """A field pair without the ``conc_at`` variable: the thickness pick of the ice step
    refuses it as "the ice thickness", not as the concentration (the direct-API guard
    behind the preflight probe).  Red on the old source: the message says
    "concentration"."""
    from kelp.core.io import VelocityField
    from kelp.numerics.ice_drift import _thick_fields
    n = 4
    f = VelocityField(u=np.zeros(n), v=np.zeros(n), eta=np.zeros(n), uv_layout="node",
                      scalars={"a_ice": np.ones(n)})
    for discrete in (False, True):
        with pytest.raises(ValueError, match="the ice thickness 'h_ice' is not among"):
            _thick_fields(f, f, "h_ice", discrete=discrete, start=False)


# ---------------------------------------------------------------------------
# 13. the driver tables
# ---------------------------------------------------------------------------

def test_ice_inputs_in_driver_tables():
    """``engine/column.py:_ICE`` and the ``post_step`` array inputs of the generated drivers
    list the five new names (``ice_end_all_masked``, ``ice_thick``, ``ice_thick_ok``,
    ``ice_thick0``, ``ice_thick0_ok``) after the old ones, in order.  Red on the old source:
    the names are missing (a kernel reading ``ice_thick`` gets no array)."""
    from kelp.backends.numba import hook_drivers
    from kelp.engine import column
    new = ("ice_end_all_masked", "ice_thick", "ice_thick_ok", "ice_thick0", "ice_thick0_ok")
    assert column._ICE == ("ice_conc", "ice_conc_ok", "ice_conc0", "ice_conc0_ok", "ice_speed",
                           "ice_all_masked", "ice_outside", "coastal") + new
    post = hook_drivers._ARRAY_INPUTS[hook_drivers._POST]
    assert post[-11:] == new + ("u_start", "v_start", "eta_nn", "held", "slid", "depth_map_ok")
    for name in new:
        assert name in post
