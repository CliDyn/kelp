"""The integrator dispatch: which runner each step takes, the family names of
``_fused_choice``, and the stage and final hooks of the unfused functions.

``test_dispatch_matches_runners`` wraps the runners the step functions call
and records, per step, the one the step function called; the expected
sequence of every cell is the literal table ``EXPECTED_RUNNERS`` below,
written from the step functions' conditions (not from ``_fused_choice``).
Then, separately, ``_fused_choice`` called with each step's own arguments
must name the family of the runner that ran (the literal ``FAMILY_OF``).

The hook tests call ``_euler_step_unfused``, ``_rk2_step_unfused`` and
``_rk4_step_unfused`` directly: with both hooks ``None`` the result is the
call without them, bit for bit; a recording hook sees every stage at the
integrator's own stage position and mask; a hook's velocity enters the
displacement; a final hook holds particles at their start.
"""
from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest
import xarray as xr

import kelp.numerics.integrators as integ
import kelp.numerics.side_velocity as side_mod
from kelp.core.config import ModeConfig, NumericsConfig
from kelp.core.geometry import DEG2RAD, METERS_PER_DEG_LAT
from kelp.core.io import LazyLerpField, VelocityField
from kelp.core.mesh import (Mesh, build_node_to_elems, build_search,
                            find_containing_elements, find_nearest_nodes,
                            set_grid_hash_cell)
from kelp.core.particles import FailureReason, ParticleStatus, make_state
from kelp.numerics.diffusion import DiffusionStepArgs
from kelp.readers import extract_time_info, get_reader
from kelp.tracking import run_single_realization

Z_LEVELS = np.array([0.0, 10.0, 25.0, 50.0, 100.0, 200.0])
K = Z_LEVELS.size
SPAN = 0.15
NX = 7


# ---------------------------------------------------------------------------
# Synthetic meshes, fields and states
# ---------------------------------------------------------------------------

def _mesh(*, centre=(0.0, 0.0), metadata=None, cell=None):
    """A flat 7 x 7 node patch of +-0.15 deg around ``centre``, two
    triangles per cell, bottom 200 m, z-levels ``Z_LEVELS`` (used by the
    3-D fields only)."""
    xs = np.linspace(centre[0] - SPAN, centre[0] + SPAN, NX)
    ys = np.linspace(centre[1] - SPAN, centre[1] + SPAN, NX)
    gx, gy = np.meshgrid(xs, ys)
    lon = gx.ravel().astype(np.float64)
    lat = gy.ravel().astype(np.float64)
    n_nodes = lon.size
    elems = []
    for j in range(NX - 1):
        for i in range(NX - 1):
            n0 = j * NX + i
            elems.append([n0, n0 + 1, n0 + NX])
            elems.append([n0 + 1, n0 + NX + 1, n0 + NX])
    elem_nodes = np.array(elems, dtype=np.int32)
    lon_c = np.array([lon[e].mean() for e in elem_nodes])
    lat_c = np.array([lat[e].mean() for e in elem_nodes])
    n2e, n2e_count = build_node_to_elems(n_nodes, elem_nodes)
    mesh = Mesh(name="dispatch", nodes_lon=lon, nodes_lat=lat,
                depth=np.full(n_nodes, 200.0),
                elem_nodes=elem_nodes,
                elem_center_lon=lon_c, elem_center_lat=lat_c,
                node_to_elems=n2e, node_to_elems_count=n2e_count,
                sigma=Z_LEVELS.copy(), vertical_coord="zlevel",
                metadata=dict(metadata or {}))
    build_search(mesh)
    if cell is not None:
        set_grid_hash_cell(mesh, cell)
    return mesh


def _rng_field(mesh, seed, *, layout="element", three_d=False,
               uv_vertical="layer", kh=False, scale=0.1):
    rng = np.random.default_rng(seed)
    n = mesh.n_elements if layout == "element" else mesh.n_nodes
    N = mesh.n_nodes
    if three_d:
        rows = K if uv_vertical == "level" else K - 1
        u = scale * rng.uniform(0.2, 1.0, (rows, n))
        v = scale * rng.uniform(-0.5, 0.5, (rows, n))
        w = 1e-4 * rng.standard_normal((K, N))
    else:
        u = scale * rng.uniform(0.2, 1.0, n)
        v = scale * rng.uniform(-0.5, 0.5, n)
        w = None
    extra = {}
    if kh:
        extra = dict(kh_zonal=np.full(N, 5.0), kh_meridional=np.full(N, 5.0),
                     kh_layout="node")
    return VelocityField(u=u, v=v, eta=np.zeros(N), w=w, uv_layout=layout,
                         uv_vertical=uv_vertical, **extra)


def _state(mesh, *, three_d=False, walk=False, centre=(0.0, 0.0)):
    lon = centre[0] + np.array([-0.06, 0.0, 0.05, -0.02, 0.07, 0.03])
    lat = centre[1] + np.array([0.04, -0.05, 0.01, 0.06, -0.07, 0.0])
    z = np.array([5.0, 30.0, 70.0, 120.0, 15.0, 180.0]) if three_d else None
    st = make_state(lon, lat, z)
    nn = find_nearest_nodes(mesh, lon, lat)
    st = st.replace(nearest_node=nn,
                    failure_reason=np.zeros(lon.size, dtype=np.int8))
    if walk:
        e, ok = find_containing_elements(mesh, lon, lat, nn)
        assert ok.all()
        st = st.replace(elem=e.astype(np.int32))
    return st


# ---------------------------------------------------------------------------
# The spy
# ---------------------------------------------------------------------------

SPIED = (
    "_run_fused_2d", "_run_fused_euler_2d_pair", "_run_fused_euler_3d",
    "_run_fused_2d_tinterp", "_run_fused_2d_bary_tinterp",
    "_run_fused_rk2_3d_bary_tinterp", "_run_fused_2d_pchip",
    "_run_fused_rk2_3d_bary_pchip", "_apply_combined_em_step",
    "_euler_step_unfused", "_rk2_step_unfused", "_rk4_step_unfused",
)


class _Spy:
    """Records the outermost spied runner of every step (a runner that calls
    another spied function, e.g. the exact unfused rerun of a fused 3-D
    runner, is recorded once, as itself) and each step function call's
    arguments."""

    def __init__(self, monkeypatch):
        self.runners = []
        self.calls = []
        self._depth = 0
        for name in SPIED:
            monkeypatch.setattr(integ, name, self._wrap(name, getattr(integ, name)))
        monkeypatch.setattr(side_mod, "side_step_3d",
                            self._wrap("side_step_3d", side_mod.side_step_3d))
        for key in ("euler", "rk2", "rk4"):
            monkeypatch.setitem(integ.INTEGRATORS, key,
                                self._step(key, integ.INTEGRATORS[key]))

    def _wrap(self, name, fn):
        def spy(*args, **kwargs):
            if self._depth == 0:
                self.runners.append(name)
            self._depth += 1
            try:
                return fn(*args, **kwargs)
            finally:
                self._depth -= 1
        return spy

    def _step(self, integrator, fn):
        def step(state, vel, mesh, dt, time_dir, layer=0, **kwargs):
            self.calls.append((integrator, state, vel, mesh, dict(kwargs)))
            n_before = len(self.runners)
            out = fn(state, vel, mesh, dt, time_dir, layer, **kwargs)
            assert len(self.runners) == n_before + 1, (
                "one runner per step", self.runners[n_before:])
            return out
        return step


# ---------------------------------------------------------------------------
# The cells: per cell, the runner of each step, from the step functions'
# conditions (euler_step, rk2_step, rk4_step).
# ---------------------------------------------------------------------------

EXPECTED_RUNNERS = {
    # element-layout leastsq, exact anchor
    "euler_2d_ls_steady": ("_run_fused_2d",) * 3,
    "euler_2d_ls_lazy": ("_run_fused_euler_2d_pair",) * 3,
    "rk2_2d_ls_steady": ("_run_fused_2d",) * 3,
    "rk2_2d_ls_tinterp": ("_run_fused_2d_tinterp",) * 3,
    "rk4_2d_ls_steady": ("_run_fused_2d",) * 3,
    "rk4_2d_ls_tinterp": ("_run_fused_2d_tinterp",) * 3,
    # configured: hourly records, dt = 1800 s; a step that starts on a
    # record gets the plain record field, one between records a lazy pair
    "euler_2d_ls_configured_alternating": (
        "_run_fused_2d", "_run_fused_euler_2d_pair",
        "_run_fused_2d", "_run_fused_euler_2d_pair"),
    "rk4_2d_ls_configured": ("_run_fused_2d_tinterp",) * 6,
    # node-layout barycentric, time-interpolated
    "rk2_2d_bary_tinterp": ("_run_fused_2d_bary_tinterp",) * 3,
    "rk4_2d_bary_tinterp": ("_run_fused_2d_bary_tinterp",) * 3,
    "rk2_3d_bary_tinterp": ("_run_fused_rk2_3d_bary_tinterp",) * 3,
    "rk2_3d_bary_level_tinterp": ("_run_fused_rk2_3d_bary_tinterp",) * 3,
    "rk2_3d_bary_pchip": ("_run_fused_rk2_3d_bary_pchip",) * 3,
    # a lazy field at alpha = 0 leaves the fused 3-D RK2 kernel
    "rk2_3d_bary_lazy_alpha0": ("_rk2_step_unfused",) * 3,
    "euler_edge_leastsq": ("_euler_step_unfused",) * 3,
    "rk2_edge_leastsq": ("_rk2_step_unfused",) * 3,
    "euler_leastsq_no_exact_anchor": ("_euler_step_unfused",) * 3,
    "rk4_leastsq_no_exact_anchor": ("_rk4_step_unfused",) * 3,
    "euler_2d_bary": ("_euler_step_unfused",) * 3,
    "rk4_bary_walk": ("_rk4_step_unfused",) * 3,
    "rk2_bary_element_layout": ("_rk2_step_unfused",) * 3,
    "rk2_2d_bary_steady": ("_rk2_step_unfused",) * 3,
    "rk4_3d_leastsq": ("_rk4_step_unfused",) * 3,
    "euler_3d_leastsq_w_nearest": ("_run_fused_euler_3d",) * 3,
    "euler_3d_leastsq_w_leastsq": ("_run_fused_euler_3d",) * 3,
    "euler_3d_leastsq_w_barycentric": ("_euler_step_unfused",) * 3,
    "euler_3d_layer_linear": ("_run_fused_euler_3d",) * 3,
    "rk4_2d_pchip": ("_run_fused_2d_pchip",) * 3,
    "rk2_2d_pchip": ("_run_fused_2d_pchip",) * 3,
    "euler_combined_em": ("_apply_combined_em_step",) * 3,
}

# (integrator, runner, uv_vertical of the step's field) -> family
FAMILY_OF = {
    ("euler", "_run_fused_2d", "layer"): "euler_2d_ls",
    ("euler", "_run_fused_euler_2d_pair", "layer"): "euler_2d_ls_pair",
    ("euler", "_run_fused_euler_3d", "layer"): "euler_3d",
    ("euler", "_run_fused_euler_3d", "layer_linear"): "euler_3d_dl",
    ("euler", "_apply_combined_em_step", "layer"): "euler_combined_em",
    ("euler", "_euler_step_unfused", "layer"): "unfused",
    ("rk2", "_run_fused_2d", "layer"): "rk2_2d_ls",
    ("rk2", "_run_fused_2d_tinterp", "layer"): "rk2_2d_ls_tinterp",
    ("rk2", "_run_fused_2d_pchip", "layer"): "pchip_rk2_2d",
    ("rk2", "_run_fused_2d_bary_tinterp", "layer"): "rk2_2d_bary_tinterp",
    ("rk2", "_run_fused_rk2_3d_bary_tinterp", "layer"): "rk2_3d_bary_tinterp",
    ("rk2", "_run_fused_rk2_3d_bary_tinterp", "level"):
        "rk2_3d_bary_tinterp_dl",
    ("rk2", "_run_fused_rk2_3d_bary_pchip", "layer"): "pchip_rk2_3d_bary",
    ("rk2", "_rk2_step_unfused", "layer"): "unfused",
    ("rk4", "_run_fused_2d", "layer"): "rk4_2d_ls",
    ("rk4", "_run_fused_2d_tinterp", "layer"): "rk4_2d_ls_tinterp",
    ("rk4", "_run_fused_2d_pchip", "layer"): "pchip_rk4_2d",
    ("rk4", "_run_fused_2d_bary_tinterp", "layer"): "rk4_2d_bary_tinterp",
    ("rk4", "_rk4_step_unfused", "layer"): "unfused",
}

DT = 600.0


def _direct(integrator, state, vel, mesh, n=3, *, dt=DT, time_dir=1.0,
            per_step=None, **kwargs):
    """``n`` steps through ``integ.INTEGRATORS[integrator]`` (the spied step),
    the result of each fed to the next; ``per_step(k)`` gives extra keyword
    arguments of step ``k``."""
    for k in range(n):
        kw = dict(kwargs)
        if per_step is not None:
            kw.update(per_step(k))
        state = integ.INTEGRATORS[integrator](state, vel, mesh, dt, time_dir,
                                              0, **kw)
    return state


def _pchip(mesh, *, layout="element", three_d=False):
    snaps = [_rng_field(mesh, s, layout=layout, three_d=three_d)
             for s in (11, 12, 13, 14)]
    times = [0.0, 3600.0, 7200.0, 10800.0]
    return snaps, times


def _fesomc_store(tmp_path, n_time=5, dt_seconds=3600.0):
    """A FESOM-C file (element u/v, uniform 0.3 / 0.1 m/s scaled by record)
    on a 3 x 3 node patch around (5, 5)."""
    import pandas as pd
    xs = np.array([4.0, 5.0, 6.0])
    gx, gy = np.meshgrid(xs, xs)
    lon = gx.ravel().astype(np.float64)
    lat = gy.ravel().astype(np.float64)
    elems = []
    for j in range(2):
        for i in range(2):
            n0 = j * 3 + i
            elems.append([n0 + 1, n0 + 2, n0 + 4, n0 + 1])
            elems.append([n0 + 2, n0 + 5, n0 + 4, n0 + 2])
    nv = np.array(elems, dtype=np.int32)
    e0 = nv[:, :3] - 1
    u2d = np.array([[0.3 * (1.0 + 0.1 * t)] * len(elems)
                    for t in range(n_time)])
    v2d = np.full((n_time, len(elems)), 0.1)
    ds = xr.Dataset({
        "lon": (["node"], lon), "lat": (["node"], lat),
        "depth": (["node"], np.full(9, 10.0)),
        "nv": (["nele", "four"], nv),
        "lon_elem": (["nele"], np.array([lon[e].mean() for e in e0])),
        "lat_elem": (["nele"], np.array([lat[e].mean() for e in e0])),
        "sigma_lev": (["sigma"], np.array([0.0, 0.5, 1.0])),
        "u2d": (["time", "nele"], u2d), "v2d": (["time", "nele"], v2d),
        "eta": (["time", "node"], np.zeros((n_time, 9))),
    }, coords={"time": pd.date_range("2020-01-01", periods=n_time,
                                     freq=f"{int(dt_seconds)}s")})
    path = tmp_path / "fesomc_dispatch.nc"
    ds.to_netcdf(path)
    return path


def _configured(tmp_path, integrator, dt, n_steps):
    path = _fesomc_store(tmp_path)
    reader = get_reader("fesomc")
    mesh = reader.load_mesh(type("", (), {"meshpath": str(path)})())
    ds = reader.open_dataset(str(path))
    try:
        file_times, file_dt = extract_time_info(ds)
        run_single_realization(
            mesh, ds, reader,
            make_state(np.array([4.9, 5.2]), np.array([5.1, 4.8])),
            ModeConfig(Fdrift2D=True, Fdrift3D=False, time_dir=1.0),
            NumericsConfig(dt=dt, integrator=integrator, output_freq=1),
            start_time_idx=0, n_steps=n_steps, temporal_interp=True,
            file_times=file_times, file_dt=file_dt)
    finally:
        ds.close()


def _run_cell(cell, tmp_path):
    """Step one cell of the matrix through the spied step functions."""
    m = _mesh()
    if cell == "euler_2d_ls_steady":
        _direct("euler", _state(m), _rng_field(m, 1), m)
    elif cell == "euler_2d_ls_lazy":
        a, b = _rng_field(m, 1), _rng_field(m, 2)
        _direct("euler", _state(m), LazyLerpField(a, b, 0.4), m,
                vel_next=b, dt_to_next=2160.0)
    elif cell in ("rk2_2d_ls_steady", "rk4_2d_ls_steady"):
        _direct(cell[:3], _state(m), _rng_field(m, 1), m)
    elif cell in ("rk2_2d_ls_tinterp", "rk4_2d_ls_tinterp"):
        a, b = _rng_field(m, 1), _rng_field(m, 2)
        _direct(cell[:3], _state(m), LazyLerpField(a, b, 1.0 / 3.0), m,
                vel_next=b, dt_to_next=2400.0)
    elif cell == "euler_2d_ls_configured_alternating":
        _configured(tmp_path, "euler", 1800.0, 4)
    elif cell == "rk4_2d_ls_configured":
        _configured(tmp_path, "rk4", 1200.0, 6)
    elif cell in ("rk2_2d_bary_tinterp", "rk4_2d_bary_tinterp"):
        assert integ._bary_fused_anchor_exact(m)
        a = _rng_field(m, 1, layout="node")
        b = _rng_field(m, 2, layout="node")
        _direct(cell[:3], _state(m), LazyLerpField(a, b, 0.25), m,
                uv_interp="barycentric", vel_next=b, dt_to_next=1800.0)
    elif cell in ("rk2_3d_bary_tinterp", "rk2_3d_bary_level_tinterp"):
        pl = "level" if "level" in cell else "layer"
        a = _rng_field(m, 1, layout="node", three_d=True, uv_vertical=pl)
        b = _rng_field(m, 2, layout="node", three_d=True, uv_vertical=pl)
        _direct("rk2", _state(m, three_d=True), a, m,
                uv_interp="barycentric", w_interp="nearest",
                vel_next=b, dt_to_next=3600.0)
    elif cell == "rk2_3d_bary_pchip":
        snaps, times = _pchip(m, layout="node", three_d=True)
        _direct("rk2", _state(m, three_d=True), snaps[1], m,
                uv_interp="barycentric", w_interp="barycentric",
                per_step=lambda k: dict(
                    recon=(snaps, times, 3600.0 + k * DT, 1.0)))
    elif cell == "rk2_3d_bary_lazy_alpha0":
        a = _rng_field(m, 1, layout="node", three_d=True)
        b = _rng_field(m, 2, layout="node", three_d=True)
        _direct("rk2", _state(m, three_d=True), LazyLerpField(a, b, 0.0), m,
                uv_interp="barycentric", w_interp="nearest",
                vel_next=b, dt_to_next=3600.0)
    elif cell in ("euler_edge_leastsq", "rk2_edge_leastsq"):
        _direct(cell.split("_")[0], _state(m), _rng_field(m, 1), m,
                uv_interp="edge_leastsq")
    elif cell in ("euler_leastsq_no_exact_anchor",
                  "rk4_leastsq_no_exact_anchor"):
        # a pixel-geometry mesh whose grid hash (cell pinned at 0.01 deg)
        # has empty 3x3 windows: no density certificate, no exact search
        m = _mesh(metadata={"healpix_geometry": "pixel"}, cell=0.01)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            assert not integ._leastsq_fused_anchor_exact(m)
            _direct(cell.split("_")[0], _state(m), _rng_field(m, 1), m)
    elif cell == "euler_2d_bary":
        _direct("euler", _state(m), _rng_field(m, 1, layout="node"), m,
                uv_interp="barycentric")
    elif cell == "rk4_bary_walk":
        a = _rng_field(m, 1, layout="node")
        b = _rng_field(m, 2, layout="node")
        _direct("rk4", _state(m, walk=True), a, m, uv_interp="barycentric",
                vel_next=b, dt_to_next=3600.0)
    elif cell == "rk2_bary_element_layout":
        a, b = _rng_field(m, 1), _rng_field(m, 2)
        _direct("rk2", _state(m), a, m, uv_interp="barycentric",
                vel_next=b, dt_to_next=3600.0)
    elif cell == "rk2_2d_bary_steady":
        _direct("rk2", _state(m), _rng_field(m, 1, layout="node"), m,
                uv_interp="barycentric")
    elif cell == "rk4_3d_leastsq":
        _direct("rk4", _state(m, three_d=True), _rng_field(m, 1, three_d=True),
                m, w_interp="nearest")
    elif cell.startswith("euler_3d_leastsq_w_"):
        _direct("euler", _state(m, three_d=True),
                _rng_field(m, 1, three_d=True), m,
                w_interp=cell.rsplit("_", 1)[1])
    elif cell == "euler_3d_layer_linear":
        # element bottoms of a depth-linear element field: every layer wet
        m.metadata["uv_data_last_elem"] = np.full(m.n_elements, K - 2,
                                                  dtype=np.int32)
        m.metadata["elem_bed"] = np.full(m.n_elements, 200.0)
        _direct("euler", _state(m, three_d=True),
                _rng_field(m, 1, three_d=True, uv_vertical="layer_linear"),
                m, w_interp="nearest")
    elif cell in ("rk4_2d_pchip", "rk2_2d_pchip"):
        snaps, times = _pchip(m)
        _direct(cell[:3], _state(m), snaps[1], m,
                per_step=lambda k: dict(
                    recon=(snaps, times, 3600.0 + k * DT, 1.0)))
    elif cell == "euler_combined_em":
        _direct("euler", _state(m), _rng_field(m, 1, kh=True), m,
                per_step=lambda k: dict(diffusion=DiffusionStepArgs(
                    scheme="em", kh_x=0.0, kh_y=0.0, seed=7, real_id=0,
                    step_i=k, composition="combined", dres_m=500.0)))
    else:                                       # pragma: no cover
        raise KeyError(cell)


@pytest.mark.parametrize("cell", sorted(EXPECTED_RUNNERS))
def test_dispatch_matches_runners(cell, tmp_path, monkeypatch):
    """Each cell's steps call the runners of ``EXPECTED_RUNNERS`` in order,
    and ``_fused_choice`` on each step's own arguments names the family of
    the runner that ran.

    Mutant: ``_fused_choice`` sends element-layout leastsq to ``"unfused"``
    -> red (the literal runner table of the fused leastsq cells).  Mutant:
    the family cached from a run's first step -> red (the alternating
    configured cell repeats ``_run_fused_2d``)."""
    spy = _Spy(monkeypatch)
    _run_cell(cell, tmp_path)
    assert tuple(spy.runners) == EXPECTED_RUNNERS[cell]
    assert len(spy.calls) == len(spy.runners)
    for runner, (integrator, state, vel, mesh, kwargs) in zip(spy.runners,
                                                              spy.calls):
        kw = {k: v for k, v in kwargs.items() if k not in ("vel_next", "ice")}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            family = integ._fused_choice(state, vel, kwargs.get("vel_next"),
                                         mesh, integrator, **kw)
        placement = getattr(vel, "uv_vertical", "layer")
        assert family == FAMILY_OF[(integrator, runner, placement)], (
            cell, runner)


def test_family_sets():
    """The ten families with a twin, the two whose step with terms is the unfused
    one and the refused ones are disjoint and together with ``"unfused"`` and
    ``"side_3d"``, which take the terms as a stage hook, cover every family the
    dispatch names."""
    twins = set(integ.FUSED_TWIN_FAMILIES)
    refused = set(integ.REFUSED_FAMILIES)
    linear = set(integ.UNFUSED_WITH_TERMS)
    assert len(integ.FUSED_TWIN_FAMILIES) == 10
    assert twins == {
        "euler_2d_ls", "euler_2d_ls_pair", "euler_3d", "rk2_2d_ls",
        "rk2_2d_ls_tinterp", "rk2_2d_bary_tinterp", "rk2_3d_bary_tinterp",
        "rk4_2d_ls", "rk4_2d_ls_tinterp", "rk4_2d_bary_tinterp"}
    assert not twins & refused and not linear & (twins | refused)
    assert set(FAMILY_OF.values()) <= twins | linear | refused | {"unfused"}
    assert linear == {"euler_3d_dl", "rk2_3d_bary_tinterp_dl"}
    assert {"euler_combined_em",
            "pchip_rk2_2d", "pchip_rk4_2d", "pchip_rk2_3d_bary",
            "pchip_rk2_3d_bary_dl"} == refused


def test_fused_choice_side_and_unknown():
    """A 3-D field with ``uv_layout="side"`` is the ``side_3d`` family for
    every integrator, a 2-D one is not; an unknown integrator name is refused,
    also with a 3-D field on sides (the name is checked before any family)."""
    m = _mesh()
    st = _state(m, three_d=True)
    vel = dataclasses.replace(_rng_field(m, 1, three_d=True), uv_layout="side")
    flat = dataclasses.replace(vel, u=vel.u[0], v=vel.v[0], w=None)
    for name in ("euler", "rk2", "rk4"):
        kw = dict(uv_interp="side")
        assert integ._fused_choice(st, vel, None, m, name, **kw) == "side_3d"
        assert integ._fused_choice(st, flat, None, m, name, **kw) == "unfused"
    with pytest.raises(ValueError, match="rk45"):
        integ._fused_choice(st, vel, None, m, "rk45")
    with pytest.raises(ValueError, match="rk45"):
        integ._fused_choice(st, vel, None, m, "rk45", uv_interp="side")


# ---------------------------------------------------------------------------
# Stage and final hooks of the unfused functions
# ---------------------------------------------------------------------------

UNFUSED = {"euler": "_euler_step_unfused", "rk2": "_rk2_step_unfused",
           "rk4": "_rk4_step_unfused"}
STAGES = {"euler": (0,), "rk2": (0, 1), "rk4": (0, 1, 2, 3)}
FIELDS = ("lon", "lat", "z", "u", "v", "w", "status", "failure_reason",
          "nearest_node", "elem")


def _bits(a):
    if a is None:
        return None
    a = np.asarray(a)
    return a.view(np.uint64) if a.dtype == np.float64 else a


def _assert_same(a, b, fields=FIELDS, idx=slice(None)):
    for name in fields:
        x, y = getattr(a, name), getattr(b, name)
        assert (x is None) == (y is None), name
        if x is not None:
            assert np.array_equal(_bits(x)[idx], _bits(y)[idx]), name


def _hook_case(kind, mesh):
    """(state, vel, kwargs, is3d) of one unfused case; the state carries an
    edge particle that steps out of the domain (east edge, u > 0)."""
    if kind == "2d_leastsq":
        st, vel, kw, is3d = _state(mesh), _rng_field(mesh, 3, scale=1.0), {}, False
    elif kind == "2d_bary_walk":
        a = _rng_field(mesh, 3, layout="node", scale=1.0)
        b = _rng_field(mesh, 4, layout="node", scale=1.0)
        st, vel, is3d = _state(mesh, walk=True), a, False
        kw = dict(uv_interp="barycentric", vel_next=b, dt_to_next=3600.0)
    elif kind == "2d_edge_leastsq":
        st, vel, is3d = _state(mesh), _rng_field(mesh, 3, scale=1.0), False
        kw = dict(uv_interp="edge_leastsq")
    elif kind == "3d_leastsq":
        st, vel, is3d = (_state(mesh, three_d=True),
                         _rng_field(mesh, 3, three_d=True, scale=1.0), True)
        kw = dict(w_interp="nearest")
    else:                                       # pragma: no cover
        raise KeyError(kind)
    # particle 4 sits next to the east edge: it leaves the patch forward
    # (u >= 0.2 m/s: >= 600 m = 0.0054 deg in BIG_DT), at a stage
    # (INTERPOLATION_FAILED) or on arrival (OUT_OF_BOUNDS); edge_leastsq's
    # wall ghosts turn the flow there, and it stays inside
    lon = st.lon.copy()
    lon[4] = SPAN - 0.001
    nn = find_nearest_nodes(mesh, lon, st.lat)
    st = st.replace(lon=lon, nearest_node=nn)
    if st.elem is not None:
        e, ok = find_containing_elements(mesh, lon, st.lat, nn)
        assert ok.all()
        st = st.replace(elem=e.astype(np.int32))
    return st, vel, kw, is3d


HOOK_CASES = ("2d_leastsq", "2d_bary_walk", "2d_edge_leastsq", "3d_leastsq")
BIG_DT = 3000.0       # u in [0.2, 1] m/s: 600 to 3000 m, the edge particle leaves


@pytest.mark.parametrize("integrator", sorted(UNFUSED))
@pytest.mark.parametrize("kind", HOOK_CASES)
@pytest.mark.parametrize("time_dir", [1.0, -1.0])
def test_stage_hook_identity_none(integrator, kind, time_dir):
    """``stage_hook=None, final_hook=None`` is the call without the keywords:
    every field equal as ``uint64`` views, both directions (the edge particle
    leaves the patch forward: the failure branches included).  Red on a
    source whose unfused functions take no hook keywords (``TypeError``);
    that ``None`` keeps today's arithmetic is pinned by the golden and fused
    parity suites, which call these functions without the keywords."""
    m = _mesh()
    st, vel, kw, is3d = _hook_case(kind, m)
    fn = getattr(integ, UNFUSED[integrator])
    ref = fn(st, vel, m, BIG_DT, time_dir, 0, is3d, **kw)
    got = fn(st, vel, m, BIG_DT, time_dir, 0, is3d, stage_hook=None,
             final_hook=None, **kw)
    _assert_same(got, ref)
    if time_dir > 0 and kind != "2d_edge_leastsq":
        assert ref.status[4] == ParticleStatus.OUTSIDE


def _z0(lat):
    return np.cos(lat * DEG2RAD) * METERS_PER_DEG_LAT


def _wrap(lon):
    return (lon + 180.0) % 360.0 - 180.0


@pytest.mark.parametrize("integrator", sorted(UNFUSED))
@pytest.mark.parametrize("kind", HOOK_CASES)
def test_stage_hook_called_at_every_stage(integrator, kind):
    """A recording hook that returns its inputs is called once per stage
    (Euler ``k = 0``; RK2 ``0, 1``; RK4 ``0 .. 3``), at the stage positions
    (stage 0 the start; RK2 stage 1 the midpoint ``x + dt/2 * U_0``; RK4
    stages 1, 2 at ``x + dt/2 * U_{k-1}``, stage 3 at ``x + dt * U_2``,
    each with the longitude metric at the latitude of the stage where
    ``U_{k-1}`` was evaluated), with the stage masks (``alive``; then ``alive & ok_0``;
    RK4 ``mask_{k-1} & ok_{k-1}``), and the step is bit-identical to the
    step without the hook.

    Mutant: the hook skipped at RK2 stage 1 -> red (``k = (0,)``)."""
    m = _mesh()
    st, vel, kw, is3d = _hook_case(kind, m)
    fn = getattr(integ, UNFUSED[integrator])
    seen = []

    def hook(k, lon_k, lat_k, z_k, U, V, ok, mask_k):
        seen.append((k, lon_k.copy(), lat_k.copy(), np.array(z_k, copy=True),
                     U.copy(), V.copy(), ok.copy(), mask_k.copy()))
        return U, V, ok

    dt = 300.0
    ref = fn(st, vel, m, dt, 1.0, 0, is3d, **kw)
    got = fn(st, vel, m, dt, 1.0, 0, is3d, stage_hook=hook, **kw)
    _assert_same(got, ref)
    assert tuple(s[0] for s in seen) == STAGES[integrator]

    alive = st.alive_mask
    k0 = seen[0]
    assert np.array_equal(k0[1], st.lon) and np.array_equal(k0[2], st.lat)
    assert np.array_equal(k0[3], st.z)
    assert np.array_equal(k0[7], alive)
    mask = alive
    for k in range(1, len(seen)):
        prev = seen[k - 1]
        mask = mask & prev[6]
        frac = 1.0 if (integrator == "rk4" and k == 3) else 0.5
        lat_k = np.clip(st.lat + frac * dt * prev[5] / METERS_PER_DEG_LAT,
                        -90.0, 90.0)
        lon_k = _wrap(st.lon + frac * dt * prev[4] / _z0(prev[2]))
        sel = mask
        np.testing.assert_allclose(seen[k][1][sel], lon_k[sel], rtol=0,
                                   atol=1e-12)
        np.testing.assert_allclose(seen[k][2][sel], lat_k[sel], rtol=0,
                                   atol=1e-12)
        assert np.array_equal(seen[k][7], mask), k
    if integrator == "rk2":
        # the midpoint uses the start latitude's metric; a non-trivial move
        assert np.any(seen[1][1][seen[1][7]] != st.lon[seen[1][7]])


@pytest.mark.parametrize("integrator", sorted(UNFUSED))
@pytest.mark.parametrize("time_dir", [1.0, -1.0])
def test_stage_hook_effect_enters_displacement(integrator, time_dir):
    """On a zero field at the equator a hook adding ``+1e-3 m/s`` to the stage
    velocity ``U`` (already signed by ``time_dir``) on ``mask_k & ok`` moves
    every particle east by ``dlon * 111120 * cos(0) = 1e-3 * dt`` metres per
    step, in both directions, for Euler, RK2 and RK4: to ``1e-8`` m after
    three steps (the positions sit on the grid of ``wrap_lon``, 2.8e-14 deg
    = 3.1e-9 m per rounding); the written ``u`` is exactly the hook's
    stage-0 value ``1e-3`` (``-0.0 + 1e-3`` backward).

    Mutant: the hook output dropped at RK4 stages 1-3 -> red (``1/6`` of
    the displacement)."""
    m = _mesh()
    lon0 = np.array([-0.05, 0.0, 0.04])
    st = make_state(lon0, np.zeros(3))
    st = st.replace(nearest_node=find_nearest_nodes(m, lon0, np.zeros(3)),
                    failure_reason=np.zeros(3, dtype=np.int8))
    zero = VelocityField(u=np.zeros(m.n_elements), v=np.zeros(m.n_elements),
                         eta=np.zeros(m.n_nodes))
    fn = getattr(integ, UNFUSED[integrator])

    def hook(k, lon_k, lat_k, z_k, U, V, ok, mask_k):
        sel = mask_k & ok
        return np.where(sel, U + 1e-3, U), V, ok

    dt = 500.0
    s = st
    for step in range(3):
        s = fn(s, zero, m, dt, time_dir, 0, False, stage_hook=hook)
        moved = (s.lon - lon0) * METERS_PER_DEG_LAT * np.cos(0.0)
        np.testing.assert_allclose(moved, 1e-3 * dt * (step + 1),
                                   rtol=0, atol=1e-8)
        assert np.all(s.lat == 0.0)
        assert np.all(s.status == ParticleStatus.ALIVE)
        assert np.all(s.u == 1e-3)


@pytest.mark.parametrize("integrator,fail_at",
                         [(i, k) for i in sorted(UNFUSED) for k in STAGES[i]])
def test_stage_hook_clearing_ok_fails_the_particle(integrator, fail_at):
    """A hook that clears ``ok`` of particle 1 at any one stage turns it
    ``OUTSIDE`` with ``INTERPOLATION_FAILED`` at its start position, and the
    stages after that one see it masked out (``mask_k[1]`` false); the other
    particles step as without the hook.  Every stage of every integrator:
    the ``ok`` a hook returns enters the verdict at each of them."""
    m = _mesh()
    st, vel, kw, is3d = _hook_case("2d_leastsq", m)
    fn = getattr(integ, UNFUSED[integrator])
    masks = {}

    def hook(k, lon_k, lat_k, z_k, U, V, ok, mask_k):
        masks[k] = np.asarray(mask_k, dtype=bool).copy()
        if k == fail_at:
            ok = ok.copy()
            ok[1] = False
        return U, V, ok

    ref = fn(st, vel, m, 300.0, 1.0, 0, is3d, **kw)
    got = fn(st, vel, m, 300.0, 1.0, 0, is3d, stage_hook=hook, **kw)
    assert sorted(masks) == list(STAGES[integrator])
    assert ref.status[1] == ParticleStatus.ALIVE
    assert got.status[1] == ParticleStatus.OUTSIDE
    assert got.failure_reason[1] == FailureReason.INTERPOLATION_FAILED
    assert got.lon[1] == st.lon[1] and got.lat[1] == st.lat[1]
    for k in STAGES[integrator]:
        assert masks[k][1] == (k <= fail_at), k
    others = np.arange(st.n_particles) != 1
    _assert_same(got, ref, idx=others)


@pytest.mark.parametrize("integrator", sorted(UNFUSED))
@pytest.mark.parametrize("kind", HOOK_CASES)
def test_final_hook_reverts_and_skips_arrival(integrator, kind):
    """A final hook holding particles 0 and 4 (4 leaves the patch without the
    hook, except on edge_leastsq): both keep their start ``lon, lat,
    nearest_node, elem`` (and ``z`` in 3-D), stay ``ALIVE`` with reason 0
    (no ``OUT_OF_BOUNDS``, and a stage failure of a held particle is not
    applied); every other particle is as without the hook.  The hook is
    called once, with the displaced (not yet checked) positions and the
    stage failures ``alive & ~ok`` (those the step without the hook marks
    ``INTERPOLATION_FAILED``).

    Particle 0 enters as a particle released this step does, with
    ``nearest_node = -1`` (and, with the edge walk, the element next to its
    own): held, it leaves with the step-start anchor, the nearest node of
    its start position (and the element containing it), never the incoming
    value.  In 3-D it starts above the surface (``z < 0``): held, its depth
    is the incoming one, not clamped into the column.

    Mutants: the hold applied after the arrival check -> red (particle 4
    ``OUTSIDE``); a held stage failure applied -> red (``OUTSIDE``); the
    incoming ``nearest_node`` or ``elem`` kept -> red (particle 0's
    anchor); the held particles clamped -> red in 3-D (particle 0's ``z``)."""
    m = _mesh()
    st, vel, kw, is3d = _hook_case(kind, m)
    nn_start = find_nearest_nodes(m, st.lon, st.lat)
    nn_in = st.nearest_node.copy()
    nn_in[0] = -1
    st = st.replace(nearest_node=nn_in)
    elem_start = None
    if st.elem is not None:
        elem_start = find_containing_elements(m, st.lon, st.lat,
                                              nn_start)[0].astype(np.int32)
        e_in = st.elem.copy()
        e_in[0] = (e_in[0] + 1) % m.n_elements
        assert e_in[0] != elem_start[0]
        st = st.replace(elem=e_in)
    if is3d:
        z_in = st.z.copy()
        z_in[0] = -3.0
        st = st.replace(z=z_in)
    fn = getattr(integ, UNFUSED[integrator])
    hold = np.zeros(st.n_particles, dtype=bool)
    hold[[0, 4]] = True
    calls = []

    def final(lon_new, lat_new, z_new, any_failed):
        calls.append((lon_new.copy(), lat_new.copy(), any_failed.copy()))
        return hold

    ref = fn(st, vel, m, BIG_DT, 1.0, 0, is3d, **kw)
    got = fn(st, vel, m, BIG_DT, 1.0, 0, is3d, final_hook=final, **kw)
    assert len(calls) == 1
    lon_seen, lat_seen, failed_seen = calls[0]
    if kind != "2d_edge_leastsq":
        assert ref.status[4] == ParticleStatus.OUTSIDE
        if ref.failure_reason[4] == FailureReason.OUT_OF_BOUNDS:
            assert lon_seen[4] > SPAN             # displaced, unchecked
    assert np.array_equal(
        failed_seen, ref.failure_reason == FailureReason.INTERPOLATION_FAILED)
    for i in (0, 4):
        assert got.lon[i] == st.lon[i] and got.lat[i] == st.lat[i]
        assert got.nearest_node[i] == nn_start[i]
        assert got.status[i] == ParticleStatus.ALIVE
        assert got.failure_reason[i] == 0
        if st.elem is not None:
            assert got.elem[i] == elem_start[i]
        if is3d:
            assert got.z[i] == st.z[i]
    others = ~hold
    _assert_same(got, ref, idx=others)
