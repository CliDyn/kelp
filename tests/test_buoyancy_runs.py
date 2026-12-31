"""Configured runs of the buoyancy module on synthetic one-column cases.

Every run here goes through the configured entry (``run_tracking`` on a YAML
config, or ``kelp run --resume``) on a flat column with no flow (the FESOM2
z-level case of ``tests/_column_mesh.py``, or the FESOM-C sigma file of
``tests/test_fesomc_w_contract.py``), so a particle's depth changes only in the
vertical column step: settling or rising with its own ``w_sink``, the ``A_z``
kick, and the outcomes at the sea surface and the bed.

* Forward then backward with ``A_z`` off: a particle that never met a boundary
  returns to its start; one held at a boundary ends ``|w_sink|·T`` from it.
* A sigma column whose surface moves: a SETTLED particle stays on the bed of
  the current column, an ALIVE one at ``w_sink = 0`` keeps its sigma
  coordinate, a SURFACED one stays at 0.
* Reduced versions of the statistical validation cases (well-mixed condition,
  Visser 1997; closed column, Sundby 1983; fish eggs and microplastics, Nordam
  et al. 2023; Visser's mixed layer; a sigma column): the run completes with the
  declared statuses and reasons, and every depth equals an independent
  plain-Python replay of the column step (``tests/_column_reference.py``).
* The reasons ``SURFACE_HIT`` / ``BOTTOM_HIT`` with the default
  ``mode.track_failure_reason``, and the statistics ``budget`` and end record
  of SETTLED and RETIRED particles.
* Two shards merged and a run cut by ``--stop-every`` equal the uncut run.
* A backward run is refused with an absorbing outcome and runs with
  ``clamp_alive`` at both boundaries.

Only synthetic data written into ``tmp_path``; ``KELP_GENERATED_DIR`` is unset,
so each run writes its drivers beside its output.  Each test names in its
docstring the mutant of the source that turns it red.
"""
from __future__ import annotations

import copy
import math
import statistics
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

from kelp.core.config import load_config
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason as R
from kelp.modules import buoyancy as bu
from tests import _column_mesh as cm
from tests import _column_reference as ref

REPO = Path(__file__).resolve().parents[1]
ALIVE, SURFACED, SETTLED, RETIRED = int(S.ALIVE), int(S.SURFACED), int(S.SETTLED), int(S.RETIRED)
SURFACE_HIT, BOTTOM_HIT = int(R.SURFACE_HIT), int(R.BOTTOM_HIT)
CLAMP = ("clamp_alive", "clamp_alive")


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(monkeypatch):
    """No ``KELP_GENERATED_DIR``: each run writes its drivers into its own folder."""
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)


def _modules(w_sink, surface="clamp_alive", bed="clamp_alive", **settings) -> dict:
    return {"buoyancy": {"w_sink": dict(w_sink), "surface_outcome": surface,
                         "bed_outcome": bed, **settings}}


def _run(cfg: Path) -> list:
    """Run ``cfg`` through ``run_tracking``; the texts of the warnings it gave."""
    from kelp.tracking import run_tracking
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_tracking(load_config(str(cfg)))
    return [str(w.message) for w in caught]


def _traj(path: Path) -> dict:
    """The records ``(particle, record)`` of a trajectory store (record ``g`` is the state
    after step ``g``), its release depths and global attributes."""
    import xarray as xr
    with xr.open_dataset(str(path), decode_times=False) as ds:
        out = {k: np.asarray(ds[k].values) for k in ("lon", "lat", "z", "status", "release_z")}
        out["reason"] = (np.asarray(ds["failure_reason"].values)
                         if "failure_reason" in ds else None)
        out["time"] = np.asarray(ds["time"].values)
        out["attrs"] = dict(ds.attrs)
    return out


def _seed_text(rows) -> str:
    """Seed rows written with ``repr`` of each float64 (exact round trip)."""
    return "".join(" ".join(repr(float(x)) for x in row) + "\n" for row in rows)


# ---------------------------------------------------------------------------
# 1. forward, then backward from the float64 end state (A_z off)
# ---------------------------------------------------------------------------

H_FB, N_FB, DT_FB, STEPS_FB = 50.0, 10_000, 600.0, 48


def test_forward_backward_returns_to_the_start(tmp_path):
    """A 50 m z-level column, ``A_z`` off, ``clamp_alive`` at both boundaries;
    10 000 particles at ``z0 = (i + 1/2)·50/10 000`` m, even ``i`` sinking at
    1 mm/s, odd ``i`` rising at 0.5 mm/s (seed column 7); 48 steps of 600 s
    forward, then 48 backward (``mode.time_dir: -1``) from a seed file written
    with ``repr`` of the forward store's last float64 record.  The 5680
    particles that never met a boundary (2120 sinkers starting above 21.2 m,
    3560 risers below 14.4 m) return to ``z0`` within 1e-9 m; the others end
    28.8 m above the bed (21.2 m) or 14.4 m below the surface; every particle
    stays ALIVE and no reason is tracked.

    Mutants: ``w_term`` without ``time_dir`` -> red (the backward leg settles
    and rises on, nothing returns); the bed clamp ``z = zb`` dropped (``z =
    z_next``) -> red (the sinkers end below the bed)."""
    i = np.arange(N_FB)
    z0 = (i + 0.5) * H_FB / N_FB
    w = np.where(i % 2 == 0, 1.0e-3, -5.0e-4)
    sink = w > 0.0
    mesh, data = cm.column_files(tmp_path / "data", np.arange(0.0, H_FB + 1.0, 10.0), n_time=9)
    modules = _modules({"source": "seed_column", "column": 7})
    forward = cm.column_config(tmp_path / "forward", mesh, data, cm.seed_rows(z0, columns=[w]),
                               dt=DT_FB, n_steps=STEPS_FB, modules=modules,
                               numerics={"output_float32": False})
    _run(forward)
    tf = _traj(tmp_path / "forward" / "out.nc")
    assert tf["z"].dtype == np.float64 and tf["z"].shape == (N_FB, STEPS_FB)
    assert int(tf["attrs"].get("output_float32", 0)) == 0
    assert (tf["status"] == ALIVE).all() and tf["reason"] is None
    z_end = tf["z"][:, -1]
    # the forward leg: 28.8 m down or 14.4 m up, held at the bed or the surface
    free_sink, free_rise = sink & (z0 < 21.2), ~sink & (z0 > 14.4)
    np.testing.assert_allclose(z_end[free_sink], z0[free_sink] + 28.8, rtol=0, atol=1e-9)
    np.testing.assert_allclose(z_end[free_rise], z0[free_rise] - 14.4, rtol=0, atol=1e-9)
    assert (z_end[sink & ~free_sink] == np.nextafter(H_FB, 0.0)).all()
    assert (z_end[~sink & ~free_rise] == 0.0).all()

    rows = [(lon, lat, z, 0.0, 1.0, 0.0, ws) for lon, lat, z, ws in
            zip(tf["lon"][:, -1], tf["lat"][:, -1], z_end, w)]
    (tmp_path / "backward").mkdir()
    seeds = tmp_path / "backward" / "seeds.dat"
    seeds.write_text(_seed_text(rows))
    backward = cm.column_config(tmp_path / "backward", mesh, data, seeds, dt=DT_FB,
                                n_steps=STEPS_FB, modules=modules, mode={"time_dir": -1.0},
                                time_={"start_time_idx": 8}, numerics={"output_float32": False})
    _run(backward)
    tb = _traj(tmp_path / "backward" / "out.nc")
    assert float(tb["attrs"]["time_dir"]) == -1.0
    assert tb["time"][0] > tb["time"][-1]
    np.testing.assert_array_equal(tb["release_z"], z_end)
    assert (tb["status"] == ALIVE).all() and tb["reason"] is None
    z_back = tb["z"][:, -1]

    free = free_sink | free_rise
    assert (int(free.sum()), int(free_sink.sum()), int(free_rise.sum())) == (5680, 2120, 3560)
    returned = np.abs(z_back - z0) <= 1e-9
    assert np.array_equal(returned, free), int(returned.sum())
    np.testing.assert_allclose(z_back[sink & ~free], 21.2, rtol=0, atol=1e-9)
    np.testing.assert_allclose(z_back[~sink & ~free], 14.4, rtol=0, atol=1e-9)


# ---------------------------------------------------------------------------
# 2. a sigma column whose surface moves
# ---------------------------------------------------------------------------

#: the surface elevation of each record over a 20 m bed (the first two equal:
#: the particles reach their states in the first step)
ETA_SIGMA = [1.5, 1.5, 0.0, -1.0, -19.8, 2.0]


def _sigma_file(path: Path, eta_series, *, record_dt: float = 600.0, depth: float = 20.0):
    """A FESOM-C file of a flat sigma column (uniform sigma, no flow) with the surface
    elevation ``eta_series`` at every node; ``(path, number of nodes)``."""
    from tests.test_fesomc_w_contract import SIG_U, _grid, _write
    lon_n = _grid()[0]
    n_time = len(eta_series)
    eta = np.repeat(np.asarray(eta_series, dtype=np.float64)[:, None], lon_n.size, axis=1)
    _write(path, np.arange(n_time) * record_dt, eta,
           np.zeros((n_time, SIG_U.size, lon_n.size)), sig=SIG_U, depth=depth)
    return path


def _sigma_config(workdir: Path, data: Path, seeds, *, dt: float, n_steps: int, modules,
                  diffusion=None) -> Path:
    from tests._gen_golden_stores import _yaml3d
    numerics = {"dt": float(dt), "integrator": "euler", "w_interp": "leastsq",
                "temporal_interp": True}
    if diffusion is not None:
        numerics["diffusion"] = diffusion
    return _yaml3d(Path(workdir), mesh={"type": "fesomc", "meshpath": str(data)}, data=data,
                   seeds=seeds, mode={}, numerics=numerics,
                   time_={"start_time_idx": 0, "n_steps": int(n_steps)}, modules=modules,
                   output="out.nc")


def test_sigma_column_follows_the_surface(tmp_path):
    """A 20 m FESOM-C sigma column with no flow whose surface elevation is
    1.5, 0, -1, -19.8 and 2 m at the ends of five steps; seed column 7 gives a
    sinker (1 mm/s, ``to_settled``), a particle at rest (``w_sink = 0``) at
    ``s = 0.4`` and a riser (-1 mm/s, ``to_surfaced``).  The SETTLED particle
    lies on the bed of the current column ``max(H, Dmin) - z0b_min``: 21.4,
    19.9, 18.9, 0.4, 21.9 m; the ALIVE one keeps its sigma coordinate: 8.6,
    8.0, 7.6, 0.2, 8.8 m; the SURFACED one stays at 0; all to 1e-12 m, with the
    reasons ``BOTTOM_HIT`` and ``SURFACE_HIT`` of the default mode.

    Mutants: the re-bed of SETTLED particles skipped -> red (the settled
    particle stays at 21.4 m); ``z0b_min`` left out of the sigma bed -> red
    (21.5 m)."""
    data = _sigma_file(tmp_path / "fesomc.nc", ETA_SIGMA)
    seeds = [(4.9, 0.1, 21.0, 0.0, 1.0, 0.0, 1.0e-3), (5.1, -0.1, 8.6, 0.0, 1.0, 0.0, 0.0),
             (5.0, 0.0, 0.3, 0.0, 1.0, 0.0, -1.0e-3)]
    modules = _modules({"source": "seed_column", "column": 7}, "to_surfaced", "to_settled")
    cfg = _sigma_config(tmp_path / "run", data, seeds, dt=600.0, n_steps=len(ETA_SIGMA) - 1,
                        modules=modules)
    _run(cfg)
    t = _traj(tmp_path / "run" / "out.nc")
    np.testing.assert_allclose(t["z"][0], [21.4, 19.9, 18.9, 0.4, 21.9], rtol=0, atol=1e-12)
    np.testing.assert_allclose(t["z"][1], [8.6, 8.0, 7.6, 0.2, 8.8], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(t["z"][2], 0.0)
    assert t["status"].tolist() == [[SETTLED] * 5, [ALIVE] * 5, [SURFACED] * 5]
    assert t["reason"].tolist() == [[BOTTOM_HIT] * 5, [0] * 5, [SURFACE_HIT] * 5]


# ---------------------------------------------------------------------------
# 3. reduced versions of the statistical validation cases
# ---------------------------------------------------------------------------

#: Nordam et al. (2023) Eq. 17, A_z(d) = beta·(z0 + d)·exp(-(gamma·(z0 + d))**delta)
NORDAM = (0.00636, 0.088, 1.54, 1.3)


def _nordam(d):
    beta, gamma, delta, z0 = NORDAM
    x = z0 + np.asarray(d, dtype=np.float64)
    return beta * x * np.exp(-(gamma * x) ** delta)


def _visser(d):
    """Visser (1997) Fig. 5: ``K0 + K1·d·exp(-alpha·d)``."""
    d = np.asarray(d, dtype=np.float64)
    return 1.0e-3 + 6.0e-3 * d * np.exp(-0.5 * d)


def _stratified_normal(n: int, mean: float, sd: float, *, within: float = math.inf):
    """``n`` values of a normal (truncated at ``±within`` sd) by the inverse CDF of
    stratified uniform draws."""
    dist = statistics.NormalDist(mean, sd)
    lo = dist.cdf(mean - within * sd) if math.isfinite(within) else 0.0
    hi = dist.cdf(mean + within * sd) if math.isfinite(within) else 1.0
    return np.array([dist.inv_cdf(lo + (hi - lo) * (k + 0.5) / n) for k in range(n)])


def _uniform(n: int, a: float, b: float):
    return a + (b - a) * (np.arange(n) + 0.5) / n


P_SMOKE = 300
SEED_SMOKE = 5
#: Each reduced case: the column, ``A_z`` (a profile on the interfaces or a constant),
#: ``w_sink`` (the source and its values per particle), the start depths, ``dt``, the steps,
#: the outcomes, the direction and the sub-step cap of the ``A_z`` kick.
SMOKE = {
    "well_mixed": dict(levels=np.arange(0.0, 10.25, 0.5), av=_visser, w=("constant", 0.0),
                       z0=_uniform(P_SMOKE, 0.0, 10.0), dt=5.0, steps=6),
    "well_mixed_substeps": dict(levels=np.arange(0.0, 10.25, 0.5), av=_visser,
                                w=("constant", 0.0), z0=_uniform(P_SMOKE, 0.0, 10.0), dt=30.0,
                                steps=3, dt_sub_max=5.0),
    "closed_column": dict(levels=np.arange(0.0, 10.5, 1.0), az=1.0e-3, w=("constant", 2.0e-4),
                          z0=_uniform(P_SMOKE, 0.0, 10.0), dt=60.0, steps=6),
    "closed_column_backward": dict(levels=np.arange(0.0, 10.5, 1.0), az=1.0e-3,
                                   w=("constant", 2.0e-4), z0=_uniform(P_SMOKE, 0.0, 10.0),
                                   dt=60.0, steps=6, time_dir=-1.0),
    "fish_eggs": dict(levels=np.arange(0.0, 50.5, 1.0), av=_nordam,
                      w=("seed_column", _stratified_normal(P_SMOKE, -0.96e-3, 0.38e-3,
                                                           within=2.0)),
                      z0=_stratified_normal(P_SMOKE, 20.0, 4.0), dt=10.0, steps=6),
    "microplastics": dict(levels=np.arange(0.0, 50.5, 1.0), av=_nordam,
                          w=("normal", 5.0e-4, 1.0e-3),
                          z0=np.concatenate([_stratified_normal(P_SMOKE // 2, 20.0, 4.0),
                                             _uniform(P_SMOKE - P_SMOKE // 2, 49.0, 50.0)]),
                          dt=10.0, steps=6, bed="to_settled"),
    "visser_mixed_layer": dict(levels=np.arange(0.0, 60.25, 0.5), av=_visser,
                               w=("constant", 1.0e-3), z0=_uniform(P_SMOKE, 8.0, 10.0),
                               dt=10.0, steps=6),
    "visser_uniform": dict(levels=np.arange(0.0, 60.25, 0.5), az=2.0e-3,
                           w=("constant", 1.0e-3), z0=_uniform(P_SMOKE, 8.0, 10.0), dt=10.0,
                           steps=6),
}


def _w_section_and_values(w, n: int, seed: int):
    """``(the w_sink section, each particle's w_sink, the seed-file columns or None)``."""
    if w[0] == "constant":
        return {"source": "constant", "value": w[1]}, np.full(n, w[1]), None
    if w[0] == "seed_column":
        return {"source": "seed_column", "column": 7}, np.asarray(w[1]), [w[1]]
    mean, sd = w[1], w[2]
    with np.errstate(over="ignore"):      # the hash's uint64 wrap, in Python without the JIT
        values = np.array([bu.init_w_normal(mean, sd, seed, 0, i, 0, bu.MODULE_ID)
                           for i in range(n)])
    return {"source": "normal", "mean": mean, "sd": sd}, values, None


def _replay(t: dict, *, w, time_dir: float, dt: float, n_sub: int, seed: int, z_top: float,
            z_bot: float, outcomes, kick: bool, az_field=None, az_const: float = 0.0,
            levels=None, depth: float = 0.0):
    """Every record of ``t`` replayed by the plain-Python column step: ``(z, status,
    reason)`` per particle and record (no flow, so only the column step moves ``z``)."""
    n_p, n_g = t["z"].shape
    top, bed = ref.TOP[outcomes[0]], ref.BED[outcomes[1]]
    z = np.array(t["release_z"], dtype=np.float64)
    status = np.full(n_p, ALIVE, dtype=np.int64)
    reason = np.zeros(n_p, dtype=np.int64)
    zs, sts, rss = [], [], []
    for g in range(n_g):
        alive = status == ALIVE
        with np.errstate(over="ignore"):  # the hash's uint64 wrap, in Python without the JIT
            z, st, rs = ref.column_step(
                alive=alive, z=z, z_bot=np.full(n_p, z_bot), nn=np.zeros(n_p, dtype=np.int64),
                pid_offset=0, seed=seed, real_id=0, g=g, n_sub=n_sub, dt_sub=abs(dt) / n_sub,
                kick=kick, zlevel=levels is not None, has_field=az_field is not None,
                az_field=az_field, az_const=az_const, z_levels=levels,
                z_top=z_top, top=top, bed=bed,
                w_of=lambda i, k, z_refl, zb: w[i] * time_dir)
        status = np.where(st != 0, st, status)
        reason = np.where(rs != 0, rs, reason)
        zs.append(z.copy())
        sts.append(status.copy())
        rss.append(reason.copy())
    return np.array(zs).T, np.array(sts).T, np.array(rss).T


def _assert_declared(t: dict, outcomes, z_bot: float):
    """Only the statuses and reasons the outcomes declare; with ``clamp_alive`` at both
    boundaries every particle stays ALIVE and no reason is tracked (the default mode); an
    absorbed particle stays on its boundary with its reason."""
    if outcomes == CLAMP:
        assert (t["status"] == ALIVE).all()
        assert t["reason"] is None
        return
    assert t["reason"] is not None
    codes = {ALIVE: 0}
    if outcomes[0] != "clamp_alive":
        codes[ref.TOP[outcomes[0]][0]] = SURFACE_HIT
    if outcomes[1] != "clamp_alive":
        codes[ref.BED[outcomes[1]][0]] = BOTTOM_HIT
    assert set(np.unique(t["status"]).tolist()) <= set(codes)
    for code, why in codes.items():
        assert (t["reason"][t["status"] == code] == why).all(), code
    held = t["status"] != ALIVE
    assert (held[:, :-1] <= held[:, 1:]).all()                # absorbed for good
    on_top = np.isin(t["status"], [ref.TOP[o][0] for o in ("to_surfaced", "to_retired")
                                   if o == outcomes[0]])
    on_bed = np.isin(t["status"], [ref.BED[o][0] for o in ("to_settled", "to_retired")
                                   if o == outcomes[1]])
    assert (t["z"][on_top] == 0.0).all() and (t["z"][on_bed] == np.nextafter(z_bot, 0.0)).all()


@pytest.mark.parametrize("case", list(SMOKE))
def test_reduced_validation_cases(case, tmp_path):
    """Each statistical validation case in a few hundred particles and a few
    steps (the well-mixed condition with and without sub-steps, Visser 1997;
    the closed column forward and backward, Sundby 1983; fish eggs and
    microplastics, Nordam et al. 2023 with their Eq. 17 ``A_z``; Visser's
    mixed layer with both profiles): the configured run completes, the
    statuses and reasons are the declared ones (SETTLED with ``BOTTOM_HIT`` at
    the bed for the microplastics, which then hold their positive ``w_sink``;
    only ALIVE and no tracked reason with ``clamp_alive`` at both boundaries),
    the ``column_n_sub`` attribute is the run's (6 with ``az_dt_sub_max: 5``
    at ``dt = 30 s``), and every depth equals the plain-Python replay of the
    column step to 1e-12 m.

    Mutants: ``w_term`` without ``time_dir`` -> red
    (``closed_column_backward``); the bed status taken from the surface's
    (``out_status[i] = top_status`` at the bed) -> red (``microplastics``:
    ALIVE with ``BOTTOM_HIT``); ``N_sub`` without ``az_dt_sub_max`` -> red
    (``well_mixed_substeps``); no accept step in the kick -> red (the
    replay, every case with an ``A_z`` profile)."""
    c = SMOKE[case]
    levels = c["levels"]
    depth = float(levels[-1])
    outcomes = (c.get("surface", "clamp_alive"), c.get("bed", "clamp_alive"))
    time_dir = c.get("time_dir", 1.0)
    z0 = np.asarray(c["z0"], dtype=np.float64)
    assert ((z0 >= 0.0) & (z0 < depth)).all()
    section, w, columns = _w_section_and_values(c["w"], z0.size, SEED_SMOKE)
    diffusion = {"enabled": True, "az_enabled": True, "seed": SEED_SMOKE}
    if "av" in c:
        diffusion["var_az"] = "Av"
    else:
        diffusion["az_const"] = c["az"]
    if "dt_sub_max" in c:
        diffusion["az_dt_sub_max"] = c["dt_sub_max"]
    mesh, data = cm.column_files(tmp_path / "data", levels, n_time=2, av=c.get("av"))
    cfg = cm.column_config(tmp_path / "run", mesh, data, cm.seed_rows(z0, columns=columns),
                           dt=c["dt"], n_steps=c["steps"], diffusion=diffusion,
                           modules=_modules(section, *outcomes),
                           mode={"time_dir": time_dir},
                           time_={"start_time_idx": 1 if time_dir < 0 else 0},
                           numerics={"output_float32": False})
    _run(cfg)
    t = _traj(tmp_path / "run" / "out.nc")
    assert t["z"].shape == (z0.size, c["steps"])
    n_sub = int(math.ceil(c["dt"] / c["dt_sub_max"])) if "dt_sub_max" in c else 1
    assert int(t["attrs"]["column_n_sub"]) == n_sub == int(t["attrs"]["buoyancy_n_sub"])
    assert float(t["attrs"]["column_dt_sub_s"]) == c["dt"] / n_sub
    _assert_declared(t, outcomes, depth)

    az_field = np.asarray(c["av"](levels), dtype=np.float64)[:, None] if "av" in c else None
    z, status, reason = _replay(t, w=w, time_dir=time_dir, dt=c["dt"], n_sub=n_sub,
                                seed=SEED_SMOKE, z_top=0.0, z_bot=depth, outcomes=outcomes,
                                kick=True, az_field=az_field, az_const=c.get("az", 0.0),
                                levels=levels, depth=depth)
    np.testing.assert_allclose(t["z"], z, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(t["status"], status)
    if t["reason"] is not None:
        np.testing.assert_array_equal(t["reason"], reason)
    assert (np.abs(t["z"][:, -1] - z0) > 0.0).any()                 # the column step ran
    if outcomes[1] == "to_settled":
        settled = t["status"][:, -1] == SETTLED
        assert settled.any() and (~settled).any(), int(settled.sum())
        assert (w[settled] > 0.0).all()


def test_reduced_sigma_column(tmp_path):
    """The sigma column of the validation (FESOM-C, a 20 m bed under a steady
    surface 1.5 m high, ``A_z = 5e-3`` constant, ``w_sink = 1 mm/s``,
    ``clamp_alive`` at both boundaries) in 300 particles and six steps of 60 s:
    the run completes with every particle ALIVE and no tracked reason; the
    column is ``[0, 21.4]`` m (``H - z0b_min``, not the 21.5 m of ``H``): no
    particle goes deeper and some are held at its bed; every depth equals the
    plain-Python replay of the column step on that column to 1e-9 m (the sigma
    step rescales the depth of each particle with its column).

    Mutant: ``z0b_min`` left out of the sigma bed -> red (particles at
    21.5 m)."""
    data = _sigma_file(tmp_path / "fesomc.nc", [1.5, 1.5], record_dt=3600.0)
    bed = 21.4                                 # H - z0b_min = 21.5 - 0.1
    z0 = _uniform(P_SMOKE, 0.0, bed)
    lon = 4.6 + 0.8 * (np.arange(P_SMOKE) % 17) / 16.0
    lat = -0.4 + 0.8 * (np.arange(P_SMOKE) % 13) / 12.0
    seeds = [(a, b, z) for a, b, z in zip(lon, lat, z0)]
    seed = 9
    cfg = _sigma_config(tmp_path / "run", data, seeds, dt=60.0, n_steps=6,
                        modules=_modules({"source": "constant", "value": 1.0e-3}),
                        diffusion={"enabled": True, "az_enabled": True, "az_const": 5.0e-3,
                                   "seed": seed})
    _run(cfg)
    t = _traj(tmp_path / "run" / "out.nc")
    _assert_declared(t, CLAMP, bed)
    # held at the bed of the column, which the sigma step forms to within round-off
    assert abs(t["z"].max() - bed) <= 1e-12, t["z"].max()
    assert int(np.count_nonzero(t["z"] >= bed - 1e-12)) > 0
    z, _status, _reason = _replay(t, w=np.full(P_SMOKE, 1.0e-3), time_dir=1.0, dt=60.0,
                                  n_sub=1, seed=seed, z_top=0.0, z_bot=bed, outcomes=CLAMP,
                                  kick=True, az_const=5.0e-3)
    np.testing.assert_allclose(t["z"], z, rtol=0, atol=1e-9)


# ---------------------------------------------------------------------------
# 4. reasons with the default mode; budget and end record of SETTLED and RETIRED
# ---------------------------------------------------------------------------

#: (depth m, w_sink m/s): a riser surfacing in the first step, one in the fourth, one at rest,
#: a sinker reaching the bed in the first step, one in the fourth (600 s steps)
OUTCOME_SEEDS = [(0.5, -1.0e-3), (2.0, -1.0e-3), (25.0, 0.0), (49.5, 1.0e-3), (48.0, 1.0e-3)]
STATS_SECTION = {
    "windows": {"q": {"every_days": 1.0 / 24.0, "origin": "2001-01-31T00:00"}},
    "end_record": True,
    "items": [{"name": "bgt", "type": "budget", "window": "q", "by": ["window"]}],
}
#: the run of each outcome pair: the statuses of the five particles after each of six steps
OUTCOME_RUNS = {
    "surfaced_settled": (("to_surfaced", "to_settled"),
                         [[6] * 6, [1, 1, 1, 6, 6, 6], [1] * 6, [7] * 6, [1, 1, 1, 7, 7, 7]]),
    "clamp_retired": (("clamp_alive", "to_retired"),
                      [[1] * 6, [1] * 6, [1] * 6, [8] * 6, [1, 1, 1, 8, 8, 8]]),
}
NAMES = {1: "alive", 6: "surfaced", 7: "settled", 8: "retired"}


@pytest.mark.parametrize("run", list(OUTCOME_RUNS))
def test_reasons_budget_and_end_record(run, tmp_path):
    """Five particles on a 50 m column (seed column 7: two risers, one at
    rest, two sinkers; six steps of 600 s) with ``to_surfaced`` /
    ``to_settled`` and with ``clamp_alive`` / ``to_retired``, the default
    ``mode.track_failure_reason``: the statuses after each step are the listed
    ones, with ``SURFACE_HIT`` at the surface and ``BOTTOM_HIT`` at the bed
    (none while ALIVE, and a clamped particle stays ALIVE at 0 m); the
    statistics ``budget`` (by window) has the axis ``not_released alive beached
    outside`` plus the declared statuses and counts every step end of each
    particle under its status; the end record holds, for each SETTLED or
    RETIRED particle, the step end of the change, the code of its status's
    label, ``BOTTOM_HIT`` and the bed depth, and nothing for a SURFACED one.

    Mutants: the reasons of the two sides swapped in ``run_outcomes`` -> red;
    the bed status taken from the surface's in the column driver -> red (the
    sinkers stay ALIVE); the bed clamp dropped -> red (``end_z`` below the
    bed)."""
    from kelp.statistics.read import open_statistics
    outcomes, want = OUTCOME_RUNS[run]
    mesh, data = cm.column_files(tmp_path / "data", np.arange(0.0, 51.0, 5.0), n_time=2)
    z0 = [z for z, _w in OUTCOME_SEEDS]
    w = [ws for _z, ws in OUTCOME_SEEDS]
    cfg = cm.column_config(tmp_path / "run", mesh, data, cm.seed_rows(z0, columns=[w]),
                           dt=600.0, n_steps=6,
                           modules=_modules({"source": "seed_column", "column": 7}, *outcomes),
                           statistics=STATS_SECTION)
    _run(cfg)
    t = _traj(tmp_path / "run" / "out.nc")
    assert t["status"].tolist() == want
    st = t["status"]
    reasons = np.where(st == SURFACED, SURFACE_HIT,
                       np.where(np.isin(st, (SETTLED, RETIRED)), BOTTOM_HIT, 0))
    assert t["reason"] is not None
    np.testing.assert_array_equal(t["reason"], reasons)
    assert (t["z"][np.isin(st, (SETTLED, RETIRED))] == np.nextafter(50.0, 0.0)).all()
    assert (t["z"][st == SURFACED] == 0.0).all()
    if outcomes[0] == "clamp_alive":
        assert t["z"][0, 0] == 0.0 and t["z"][1, 3] == 0.0

    res = open_statistics(str(tmp_path / "run" / "out_stats.zarr"))
    b = res.items["bgt"]
    declared = [NAMES[c] for c in (SURFACED, SETTLED, RETIRED)
                if c in {ref.TOP[outcomes[0]][0], ref.BED[outcomes[1]][0]}]
    labels = [str(s) for s in b["status"].values]
    assert labels == ["not_released", "alive", "beached", "outside"] + declared
    count = np.asarray(b["count"].values)                     # (window, status)
    assert count.shape[1] == len(labels)
    for k, name in enumerate(labels):
        assert int(count[:, k].sum()) == sum(NAMES.get(int(c)) == name for c in st.ravel()), name
    np.testing.assert_array_equal(count.sum(axis=1),
                                  len(OUTCOME_SEEDS) * np.asarray(b["steps_in_window"].values))
    assert int(count.sum()) == st.size and int(b["outside"].values) == 0

    ends = list(res.attrs["end_status_codes"])
    assert ends == ["none", "beached", "outside"] + [n for n in declared if n != "surfaced"]
    s = res.table("_set")
    end_n, end_status = s["end_n"].values.tolist(), s["end_status"].values.tolist()
    for p in range(len(OUTCOME_SEEDS)):
        held = np.flatnonzero(np.isin(st[p], (SETTLED, RETIRED)))
        if held.size:
            assert end_n[p] == int(held[0]) + 1, p
            assert ends[end_status[p]] == NAMES[int(st[p, -1])], p
            assert int(s["end_reason"].values[p]) == BOTTOM_HIT
            assert float(s["end_z"].values[p]) == np.nextafter(50.0, 0.0)
        else:
            assert (end_n[p], end_status[p]) == (-1, 0), p


# ---------------------------------------------------------------------------
# 5. shards and a cut run: the microplastics case reduced
# ---------------------------------------------------------------------------

P_TIER = 400
STEPS_TIER = 20
SEED_TIER = 3
#: global attributes that differ between a merged store and the uncut run by design
SKIP_ATTRS = ("kelp_run_record", "sharded_from")


def _tier_case(tmp_path: Path):
    """``(mesh, data)`` of the 50 m column with Nordam's ``A_z`` on 1 m interfaces."""
    return cm.column_files(tmp_path / "data", np.arange(0.0, 50.5, 1.0), n_time=2, av=_nordam)


def _tier_config(workdir: Path, case, seeds) -> Path:
    """The microplastics case reduced: 400 particles, 20 steps of 10 s, ``w_sink`` from a
    normal source, ``clamp_alive`` / ``to_settled``, the ``A_z`` kick; Zarr output."""
    mesh, data = case
    return cm.column_config(workdir, mesh, data, seeds, dt=10.0, n_steps=STEPS_TIER,
                            diffusion={"enabled": True, "az_enabled": True, "var_az": "Av",
                                       "seed": SEED_TIER},
                            modules=_modules({"source": "normal", "mean": 5.0e-4, "sd": 1.0e-3},
                                             "clamp_alive", "to_settled"),
                            output="out.zarr")


def _tier_seeds():
    """Each half of the seed file covers 40-50 m, so both shards hold particles that settle."""
    k = np.arange(P_TIER) % (P_TIER // 2)
    return cm.seed_rows(40.0 + 10.0 * (k + 0.5) / (P_TIER // 2))


def _tier_whole(tmp_path: Path, case) -> dict:
    """The uncut run, with the checks that it holds what the comparisons need: particles
    settled before and after step 10, and particles still ALIVE."""
    from tests import _column_runs as cr
    paths = cr.run(_tier_config(tmp_path / "whole", case, _tier_seeds()))
    r = cr.restart_arrays(paths["restart"])
    with np.errstate(over="ignore"):      # the hash's uint64 wrap, in Python without the JIT
        want_w = np.array([bu.init_w_normal(5.0e-4, 1.0e-3, SEED_TIER, 0, i, 0, bu.MODULE_ID)
                           for i in range(P_TIER)])
    np.testing.assert_array_equal(r["extra_w_sink"], want_w)
    st = np.asarray(cr.traj_arrays(paths["traj"])["status"])
    settled_at_cut, settled_at_end = (st[:, 9] == SETTLED).sum(), (st[:, -1] == SETTLED).sum()
    assert 0 < settled_at_cut < settled_at_end, (settled_at_cut, settled_at_end)
    assert (st[:, -1] == ALIVE).any()
    return paths


def _store_attrs(path: Path) -> dict:
    import zarr
    return dict(zarr.open_group(str(path), mode="r").attrs)


def _module_attrs(attrs: dict) -> dict:
    return {k: v for k, v in attrs.items() if k.startswith(("column_", "buoyancy_"))}


def test_shards_equal_the_whole_run(tmp_path):
    """The reduced microplastics run split into two particle shards
    (``utils/split_seeds.py``), each run on its own and merged by
    ``utils/concat_trajectories.py``, equals the uncut run byte for byte
    (every array and attribute but the run record and the merge note); the
    shards hold different ``w_sink`` values (each the uncut run's values of
    its particles) and the same ``column_*`` and ``buoyancy_*`` attributes.

    Mutant: the init driver keyed without ``particle_offset`` (``InitStep.run``
    passes ``pid_offset=0``) -> red (the second shard draws the first shard's
    speeds)."""
    if str(REPO / "utils") not in sys.path:
        sys.path.insert(0, str(REPO / "utils"))
    import concat_trajectories
    import split_seeds
    from tests import _column_runs as cr
    from tests import _resume_helpers as rh
    case = _tier_case(tmp_path)
    whole = _tier_whole(tmp_path, case)
    whole_attrs = _module_attrs(_store_attrs(whole["traj"]))
    assert whole_attrs["buoyancy_w_sink_source"] == "normal"
    want_w = cr.restart_arrays(whole["restart"])["extra_w_sink"]

    shards = tmp_path / "shards"
    shards.mkdir()
    split_seeds.main([str(tmp_path / "whole" / "seeds.dat"), "--shards", "2",
                      "--outdir", str(shards)])
    files = sorted(shards.glob("seeds_shard*.dat"))
    assert len(files) == 2, files
    base = yaml.safe_load((tmp_path / "whole" / "config.yaml").read_text(encoding="utf-8"))
    parts, offset = [], 0
    for k, sfile in enumerate(files):
        sdir = tmp_path / f"shard_{k}"
        sdir.mkdir()
        doc = copy.deepcopy(base)
        doc["data"]["inicloud"] = str(sfile)
        doc["data"]["output_path"] = str(sdir / "out.zarr")
        scfg = sdir / "config.yaml"
        scfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        paths = cr.run(scfg)
        got_w = cr.restart_arrays(paths["restart"])["extra_w_sink"]
        np.testing.assert_array_equal(got_w, want_w[offset:offset + got_w.size],
                                      err_msg=f"shard {k}: w_sink")
        offset += got_w.size
        assert _module_attrs(_store_attrs(paths["traj"])) == whole_attrs, k
        st = np.asarray(cr.traj_arrays(paths["traj"])["status"])
        assert (st[:, -1] == SETTLED).any(), k
        parts.append(paths["traj"])
    assert offset == P_TIER
    merged = tmp_path / "merged.zarr"
    concat_trajectories.main([str(merged), *map(str, parts)])
    rh.assert_stores_bitwise(merged, whole["traj"], skip_attrs=SKIP_ATTRS, label="shards")


def test_stop_every_equals_the_uncut_run(tmp_path):
    """The reduced microplastics run cut by ``kelp run --resume --stop-every
    10`` (two legs; particles settle in both) equals the uncut run byte for
    byte: the trajectory store with its ``column_*`` and ``buoyancy_*``
    attributes, and the final restart with ``w_sink``.

    Mutant: the restart's property values not used by the resumed call
    (``_start_extras`` hands over zeros of their shape) -> red (``w_sink`` 0
    in the second leg: the trajectories part at the cut)."""
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    from tests import _column_runs as cr
    from tests import _resume_helpers as rh
    case = _tier_case(tmp_path)
    whole = _tier_whole(tmp_path, case)
    cfg = _tier_config(tmp_path / "legs", case, _tier_seeds())
    rcs = []
    for _ in range(4):
        rcs.append(main(["run", str(cfg), "--resume", "--stop-every", "10"]))
        if rcs[-1] != EXIT_BUDGET:
            break
    assert rcs == [EXIT_BUDGET, 0], rcs
    legs = rh._discover_outputs(tmp_path / "legs")
    rh.assert_stores_bitwise(legs[0], whole["traj"], skip_attrs=("kelp_run_record",),
                             label="stop-every.trajectory")
    assert _module_attrs(_store_attrs(legs[0])) == _module_attrs(_store_attrs(whole["traj"]))
    cr.assert_same(cr.restart_arrays(legs[2]), cr.restart_arrays(whole["restart"]),
                   "stop-every.restart")


# ---------------------------------------------------------------------------
# 6. backward runs from the configured entry
# ---------------------------------------------------------------------------

ABSORBING = [("to_surfaced", "clamp_alive"), ("clamp_alive", "to_settled"),
             ("clamp_alive", "to_retired"), ("to_surfaced", "to_settled")]


@pytest.mark.parametrize("surface, bed", ABSORBING + [CLAMP],
                         ids=[f"{s}-{b}" for s, b in ABSORBING + [CLAMP]])
def test_backward_run_needs_clamp_alive(surface, bed, tmp_path):
    """A backward run (``mode.time_dir: -1``) of the column case: with an
    absorbing outcome at either boundary ``load_config`` (which ``kelp run``
    and ``kelp info`` call first) refuses the YAML config, naming the side and
    the outcome, and nothing is written; with ``clamp_alive`` at both the run
    completes and each particle moves by ``-w_sink·|dt|`` per step (a sinker
    rises 1.8 m in three steps of 600 s, a riser sinks 1.8 m), ALIVE.

    Mutants: ``backward_policy`` REFUSE for every outcome pair -> red (the
    ``clamp_alive`` run refused); ``w_term`` without ``time_dir`` -> red (the
    sinker sinks)."""
    mesh, data = cm.column_files(tmp_path / "data", np.arange(0.0, 51.0, 5.0), n_time=2)
    cfg = cm.column_config(tmp_path / "run", mesh, data,
                           cm.seed_rows([25.0, 25.0], columns=[[1.0e-3, -1.0e-3]]), dt=600.0,
                           n_steps=3, mode={"time_dir": -1.0}, time_={"start_time_idx": 1},
                           modules=_modules({"source": "seed_column", "column": 7}, surface,
                                            bed))
    if (surface, bed) != CLAMP:
        side, outcome = ("surface", surface) if surface != "clamp_alive" else ("bottom", bed)
        with pytest.raises(ValueError) as exc:
            load_config(str(cfg))
        assert str(exc.value) == (f"modules.buoyancy: the {side} outcome {outcome} cannot run "
                                  "backward (an absorbing outcome is not time-reversible); "
                                  "valid: clamp_alive at both boundaries in a backward run")
        assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["config.yaml",
                                                                        "seeds.dat"]
        return
    _run(cfg)
    t = _traj(tmp_path / "run" / "out.nc")
    assert float(t["attrs"]["time_dir"]) == -1.0
    assert (t["status"] == ALIVE).all() and t["reason"] is None
    np.testing.assert_allclose(t["z"], [[24.4, 23.8, 23.2], [25.6, 26.2, 26.8]],
                               rtol=0, atol=1e-12)
