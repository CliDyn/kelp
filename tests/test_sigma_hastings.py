"""A diffusivity that varies from place to place on sigma layers: the kick of ``scheme: hastings1970`` in
3-D, the fields of ``em`` in 2-D, and ``var_kh_factor``, which turns a field of the model into one.

The layer of a particle comes from its depth in the water where it is, at both ends of a kick.  Each test
names the change of the source (mutant) that turns it red."""
from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from kelp.cli.main import main as kelp
from kelp.core.config import load_config
from kelp.numerics import varying_kh
from kelp.numerics.integrators import euler_step
from kelp.numerics.sigma_nodes import nominal_table
from kelp.readers import _open_run_dataset, get_reader, load_run_mesh
from kelp.resume import run_sections
from kelp.tracking import _shared_fields_tag
from tests import _surface_drift_synth as sd
from tests._fvcom_files import M, SIGLEV, Case, write, write_fesomc
from tests.test_hastings_even_water import _chi2
from tests.test_hastings_kick import ALIVE, _args, _node_mesh, _state, _still
from tests.test_sigma_modules import AREA, BED, T0, UNEVEN, _run, generated  # noqa: F401


def _sigma_mesh(xs, ys, depth, uneven=False):
    mesh = _node_mesh(xs, ys, 1.0 + SIGLEV, depth)
    mesh.vertical_coord = "sigma"
    if uneven:
        mesh.sigma_nodes, mesh.sigma = 1.0 + UNEVEN(mesh.depth), nominal_table(5)
    return mesh


@pytest.mark.parametrize("uneven", [False, True], ids=["one_table", "levels_per_node"])
def test_the_diffusivity_of_both_ends(monkeypatch, uneven):
    """``K`` is another number in every layer of every node.  It must be that of the nearest node and of the
    layer that holds the depth, worked out here: the bed and the levels are linear in x, and the surface at
    the end of the step stands 3 m higher than at its start.
    Mutants: the layer of the start taken at the end; the surface of the start of the step; the nominal table
    where the levels differ."""
    mesh = _sigma_mesh(np.arange(9) * 0.01, np.arange(7) * 0.01, lambda x, y: BED(x), uneven)
    n = mesh.nodes_lon.size
    kh = 100.0 * (1 + np.arange(4))[:, None] + np.arange(n)
    rng = np.random.default_rng(2)
    lon, lat = rng.uniform(0.02, 0.06, 400), rng.uniform(0.015, 0.045, 400)
    z = rng.uniform(0.0, 0.8, 400) * BED(lon)
    seen = {}
    accept = varying_kh._accept
    monkeypatch.setattr(varying_kh, "_accept",
                        lambda done, k0, k1, *rest: seen.update(k0=k0, k1=k1, done=done) or accept(done, k0, k1, *rest))
    start = _state(mesh, lon, lat, z)
    end = euler_step(start, _still(mesh, kh), mesh, 600.0, 1.0, w_interp="barycentric", z0b_min=0.0,
                     sigma_eta_start=np.zeros(n), sigma_eta_end=np.full(n, 3.0), diffusion=_args(mesh))
    z1 = z * (BED(lon) + 3.0) / BED(lon)            # the flow of the step lifts it with its layer

    def value(x, y):
        near = np.argmin((x[:, None] - mesh.nodes_lon) ** 2 + (y[:, None] - mesh.nodes_lat) ** 2, axis=1)
        share = z1 / (BED(x) + 3.0)
        levels = -UNEVEN(BED(x)) if uneven else np.repeat(-SIGLEV[:, None], x.size, 1)
        return kh[(levels[1:-1] <= share).sum(0), near]
    np.testing.assert_allclose(seen["k0"], value(lon, lat))
    moved = np.abs(end.lon - lon) > 1e-9
    assert 200 < moved.sum() < 400
    np.testing.assert_allclose(seen["k1"][moved], value(end.lon, end.lat)[moved])
    np.testing.assert_allclose(end.z, z1, atol=1e-9)


@pytest.mark.parametrize("uneven", [False, True], ids=["one_table", "levels_per_node"])
def test_even_water_stays_even(uneven):
    """A closed basin of 111 x 111 km whose bed falls from 60 to 300 m and rises again, ``K`` from 5 to 3000
    m2/s with noise from node to node.  60 kicks, with vertical mixing: the particles stay even by the volume
    of the water in blocks of columns and classes of depth.
    Mutants: every kick accepted; a kick below the bed put on the bed; ``K`` at the end from the layer of the
    start."""
    bed = lambda x: np.interp(x, [0.0, 0.5, 1.5, 2.0], [60.0, 60.0, 300.0, 120.0])
    mesh = _sigma_mesh(np.linspace(0, 2, 25), np.linspace(60, 61, 25), lambda x, y: bed(x))
    if uneven:
        h = mesh.depth
        mesh.sigma_nodes = 1.0 + UNEVEN(12.0 + 32.0 * (h - 60.0) / 240.0)
        mesh.sigma = nominal_table(5)
    rng = np.random.default_rng(3)
    kh = ((80 + 900 / (1 + np.exp(-(mesh.nodes_lon - 0.9) / 0.15))) * np.exp(rng.normal(0, 0.4, mesh.n_nodes))
          * np.array([2.0, 1.0, 0.5, 0.1])[:, None])
    s0, s1 = np.sin(np.deg2rad([60.0, 61.0]))
    n = 200_000
    x = rng.uniform(0, 2, 8 * n)
    x = x[rng.uniform(0, 300, x.size) < bed(x)][:n]
    lat = np.rad2deg(np.arcsin(rng.uniform(s0, s1, n)))
    inside = (lat > 60.0005) & (lat < 60.9995) & (x > 5e-4) & (x < 2 - 5e-4)
    start = _state(mesh, x[inside], lat[inside], (rng.uniform(0, 1, n) * bed(x))[inside])
    edges = np.array([0, 20, 40, 60, 100, 160, 300.0])
    gx = (np.arange(8000) + 0.5) / 4000
    volume = np.stack([np.bincount((gx * 8).astype(int), np.clip(bed(gx) - a, 0, b - a)) / 4
                       for a, b in zip(edges[:-1], edges[1:])]).repeat(4, axis=1)

    def count(state):
        i = np.clip((state.lon * 8).astype(int), 0, 15) * 4 + np.clip(
            ((np.sin(np.deg2rad(state.lat)) - s0) / (s1 - s0) * 4).astype(int), 0, 3)
        k = np.clip(np.searchsorted(edges, state.z, side="left") - 1, 0, edges.size - 2)
        return np.bincount(k * 64 + i, minlength=volume.size).reshape(volume.shape)
    step = lambda state, g: euler_step(state, _still(mesh, kh), mesh, 7200.0, 1.0, w_interp="barycentric",
                                       z0b_min=0.0, diffusion=_args(mesh, g, az_enabled=True, az_const=1e-2))
    state, done = start, 0
    for g in range(60):
        new = step(state, g)
        done += np.count_nonzero(np.abs(new.lon - state.lon) > 1e-9)
        state = new
    first, bound = _chi2(count(start), volume)
    last, _ = _chi2(count(state), volume)
    print(f"chi2/dof {first:.2f} -> {last:.2f}, bound {bound:.2f}, accepted {done / 60 / state.n_particles:.3f}")
    assert (state.status == ALIVE).all() and 0.5 < done / 60 / state.n_particles < 0.97
    assert first < bound and last < bound


def _still_files(folder, kh, kind="fvcom", name="viscofh", dims=("time", "siglay", "node"), **case):
    """Water at rest with one field of the model."""
    c = Case(u=lambda x, y, s, t: 0 * x, **case)
    shape = [{"time": c.t.size, "siglay": 4, "sigmam1": 4, "node": c.lon.size, "nele": len(c.tri)}[d] for d in dims]
    c.extra[name] = dims, np.broadcast_to(kh, shape).astype(float)
    return (write if kind == "fvcom" else write_fesomc)(folder / f"{kind}.nc", c)


def _kick(**kw):
    return {"diffusion": {"enabled": True, "scheme": "hastings1970", "seed": 5, **kw}}


SEEDS = np.column_stack([np.linspace(0.03, 0.05, 12), np.linspace(0.02, 0.04, 12), np.linspace(0.5, 15, 12)])


def _ways(out):
    x0, y0 = out["release_lon"][:, None], out["release_lat"][:, None]
    return (out["lon"] - x0) * M * np.cos(np.deg2rad(y0)), (out["lat"] - y0) * M


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("scheme", ["hastings1970", "em", "m1"])
def test_the_factor_makes_the_kicks_shorter(tmp_path, scheme):
    """``K`` is one number everywhere, so a kick is ``sqrt(2 K dt)`` times a random number: with the factor
    0.25 it is half as long.  The output and the record of the run name the factor.
    Mutants: the factor on the field of one scheme only; the factor taken twice; no attribute."""
    path = _still_files(tmp_path, 40.0, nx=17, ny=13)
    three_d = scheme == "hastings1970"
    seeds = SEEDS + [0.04, 0.03, 0.0]
    keys = {"var_kh": "viscofh"} if three_d else {
        "var_kh_zonal": "viscofh", "var_kh_meridional": "viscofh", "composition": "split_rk"}
    ways, text = [], []
    for tag, factor in (("one", 1.0), ("quarter", 0.25)):
        out = _run(tmp_path, tag, "fvcom", path, path, seeds if three_d else seeds[:, :2], {}, steps=4,
                   three_d=three_d, **_kick(scheme=scheme, var_kh_factor=factor, **keys))
        ways.append(np.stack(_ways(out)))
        config = load_config(str(tmp_path / f"{tag}.yaml"))
        config.numerics.shared_fields_generation = "one"          # a tag needs one; no job number stands in for it
        text.append((run_sections(config, skip={})["run"]["numerics"]["diffusion"]["var_kh_factor"],
                     _shared_fields_tag(config)))
        with xr.open_dataset(tmp_path / f"{tag}.nc", decode_times=False) as ds:
            assert ds.attrs["diffusion_var_kh_factor"] == factor
    assert np.abs(ways[0]).max() > 100.0
    np.testing.assert_allclose(ways[1], 0.5 * ways[0], atol=0.1)
    np.testing.assert_allclose(np.sqrt((ways[0][..., 0] ** 2).mean()), np.sqrt(2 * 40.0 * 600.0), rtol=0.4)
    assert [t[0] for t in text] == [1.0, 0.25] and text[0][1] != text[1][1]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_em_in_2d_is_that_of_the_other_reader(tmp_path):
    """The same water and the same ``K``, which grows to the east, as FVCOM and as FESOM-C files.
    Mutants: the field not opened for ``em``; the pair changed over."""
    out = {}
    lon = Case().lon
    for kind in ("fvcom", "fesomc"):
        c = Case(n_times=4)
        c.extra["Kx"] = ("time", "node"), np.tile(20.0 + 1500.0 * lon, (4, 1))
        c.extra["Ky"] = ("time", "node"), np.tile(60.0 - 500.0 * lon, (4, 1))
        path = (write if kind == "fvcom" else write_fesomc)(tmp_path / f"{kind}.nc", c)
        out[kind] = _run(tmp_path, f"run_{kind}", kind, path, path, SEEDS[:, :2], {}, steps=6, three_d=False,
                         mode={"sigma_layer": 0}, **_kick(
                             scheme="em", composition="split_rk", var_kh_zonal="Kx", var_kh_meridional="Ky"))
    for name in ("lon", "lat"):
        np.testing.assert_allclose(out["fvcom"][name] * M, out["fesomc"][name] * M, atol=1e-3)
    assert (out["fvcom"]["status"] == ALIVE).all()


@pytest.mark.parametrize("mode, want", [({"sigma_layer": 2}, 3.0), ({"sigma_mean": True}, 0.1 + 0.4 + 0.9 + 1.6)])
def test_the_layer_of_a_2d_run(tmp_path, mode, want):
    """``K`` is 1, 2, 3, 4 m2/s in the layers, which hold 0.1, 0.2, 0.3 and 0.4 of the water."""
    path = _still_files(tmp_path, np.arange(1.0, 5.0)[:, None], name="K")
    run = tmp_path / "run.yaml"
    run.write_text(f"""
mode: {{Fdrift2D: true, Fdrift3D: false, {', '.join(f'{k}: {str(v).lower()}' for k, v in mode.items())}}}
numerics: {{dt: 600.0, integrator: rk2, temporal_interp: true,
  diffusion: {{enabled: true, scheme: em, composition: split_rk, var_kh_zonal: K, var_kh_meridional: K}}}}
mesh: {{type: fvcom, meshpath: {path}}}
data: {{ncinput: {path}, inicloud: none.dat, output_path: out.nc, time_averaging: instant}}
time: {{start_time_idx: 0, n_steps: 2}}
""")
    config = load_config(str(run))
    reader = get_reader("fvcom")
    mesh = load_run_mesh(reader, config)
    with _open_run_dataset(reader, mesh, config) as ds:
        vel = reader.read_velocities(ds, 1, mesh, config.mode, diffusion=config.numerics.diffusion)
    assert vel.kh_layout == "node"
    np.testing.assert_allclose(vel.kh_zonal, want)
    np.testing.assert_allclose(vel.kh_meridional, want)


BOTH = {"var_kh_zonal": "viscofh", "var_kh_meridional": "viscofh", "scheme": "em", "composition": "split_rk"}


@pytest.mark.parametrize("three_d, keys, words", [
    (True, {"var_kh": "viscofh"}, ["viscofh", "var_kh_factor", "HORIZONTAL_MIXING_COEFFICIENT"]),
    (False, BOTH, ["viscofh", "var_kh_factor", "HORIZONTAL_MIXING_COEFFICIENT"]),
    (False, {**BOTH, "var_kh_zonal": "K"}, ["viscofh", "var_kh_factor"]),
    (False, {"scheme": "em", "composition": "split_rk"}, ["var_kh_zonal", "var_kh_meridional"]),
    (False, {"scheme": "uniform", "kh_zonal": 1.0, "kh_meridional": 1.0, "var_kh_zonal": "K"}, ["var_kh_zonal"]),
    (True, {"kh_zonal": 1.0, "kh_meridional": 1.0, "var_kh_factor": 0.2}, ["var_kh_factor", "field"]),
    (True, {"var_kh": "K", "var_kh_factor": 0.0}, ["var_kh_factor", "above 0"]),
    (True, {"var_kh": "K", "var_kh_factor": True}, ["var_kh_factor", "above 0"]),
    (True, {"var_kh": "on_elements"}, ["on_elements", "node"]),
], ids=["viscofh", "viscofh_2d", "viscofh_one", "no_names", "uniform", "no_field", "zero", "bool", "elements"])
def test_refused(tmp_path, capsys, three_d, keys, words):
    """``viscofh`` is no diffusivity until the coefficient of the model is in it.  ``kelp info`` and the run
    say the same.  Mutant: each refusal taken out."""
    c = Case()
    for name in ("viscofh", "K"):
        c.extra[name] = ("time", "siglay", "node"), np.full((4, 4, c.lon.size), 5.0)
    c.extra["on_elements"] = ("time", "siglay", "nele"), np.full((4, 4, len(c.tri)), 5.0)
    path = write(tmp_path / "a.nc", c)
    with pytest.raises((ValueError, NotImplementedError)) as why:
        _run(tmp_path, "run", "fvcom", path, path, SEEDS if three_d else SEEDS[:, :2], {}, three_d=three_d,
             **_kick(**keys))
    assert not (tmp_path / "run.nc").exists()
    capsys.readouterr()
    assert kelp(["info", str(tmp_path / "run.yaml")]) == 1
    said = capsys.readouterr()
    for text in (str(why.value), said.out + said.err):
        assert all(w in text for w in words), text


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
def test_water_above_the_datum_is_mixed(tmp_path):
    """A flat that lies 1 m above the datum under 3 m of water, as in a run with tides.  Mutant: a node with a
    bed above the datum taken for land."""
    path = _still_files(tmp_path, 20.0, name="K", bed=lambda x, y: -1.0 + 0 * x, zeta=lambda x, y, t: 4.0 + 0 * x)
    out = _run(tmp_path, "run", "fvcom", path, path, SEEDS * [1, 1, 0.1], {}, steps=3, z0b_min=0.0,
               **_kick(var_kh="K"))
    assert (np.abs(_ways(out)[0][:, 0]) > 0).all() and (out["status"] == ALIVE).all()


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
def test_the_kick_after_the_rule_of_the_coast(tmp_path):
    """With wind the horizontal kick and ``A_z`` are made after the look at the coast.  The wind is still, so
    the tracks are those without it, over a slope and under a surface that rises.
    Mutants: that kick without the surface of the end of the step; without ``Dmin``."""
    c = Case(bed=lambda x, y: 0.02 + 10.0 * x, zeta=lambda x, y, t: 0.5 * t / 3600.0 + 0 * x, n_times=4,
             u=lambda x, y, s, t: 0.02 + 0 * x)
    c.extra["K"] = ("time", "siglay", "node"), np.full((4, 4, c.lon.size), 3.0) * (1 + 20 * c.lon)
    path = write(tmp_path / "a.nc", c)
    sd.wind_file(tmp_path / "wind.nc", T0 + 10800.0 * np.arange(3), 0.0, 0.0, **AREA)
    seeds = np.column_stack([SEEDS[:, :2], np.linspace(0.0, 0.25, 12)])
    out = {}
    for tag, modules in (("bare", {}), ("blown", {"windage": {"stream": "atmos", "wind_factor": 0.02}})):
        out[tag] = _run(tmp_path, tag, "fvcom", path, path, seeds, modules, steps=15, dt=600.0, Dmin=0.05,
                        z0b_min=0.01, streams={"atmos": sd.stream(tmp_path / "wind.nc", sd.WIND_ROLES)} if modules else None,
                        **_kick(var_kh="K", az_enabled=True, az_const=1e-4))
    for name in ("lon", "lat", "z"):
        np.testing.assert_allclose(out["blown"][name], out["bare"][name], atol=1e-9, err_msg=name)
    assert (out["bare"]["status"] == ALIVE).all()


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
def test_no_kick_ends_on_a_dry_flat(tmp_path):
    """The bed of the nodes at 0.04 E and west of it is as high as the water or higher: the places nearest to them,
    west of 0.045 E, are dry.  Particles at the surface beside them never get there, and one that lies on the
    flat stays.
    Mutants: only the depth of the end looked at, which at the surface always fits; the start not looked at."""
    path = _still_files(tmp_path, 50.0, name="K", bed=lambda x, y: 100.0 * (x - 0.04))
    lon = np.r_[np.full(40, 0.047), np.full(5, 0.0445)]
    seeds = np.column_stack([lon, np.linspace(0.02, 0.04, 45), np.zeros(45)])
    out = _run(tmp_path, "run", "fvcom", path, path, seeds, {}, steps=17, Dmin=0.05, z0b_min=0.01, **_kick(var_kh="K"))
    assert out["lon"][:40].min() > 0.045 and np.ptp(out["lon"][:40, -1]) * M > 500.0
    np.testing.assert_allclose(out["lon"][40:], 0.0445, atol=1e-9)
