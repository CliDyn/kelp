"""FVCOM output whose sigma levels differ from node to node (``SIGMA_GENERALIZED``): whole runs.  The
conversions and the steps by themselves: ``tests/test_sigma_nodes.py``.  Files: ``tests/_fvcom_files.py``.

Each test names in its docstring the change of the source (mutant) that turns it red."""
from __future__ import annotations

import warnings

import netCDF4
import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.cli.main import main as kelp
from kelp.core.config import DiffusionConfig
from kelp.readers import get_reader, load_run_mesh
from kelp.readers.fvcom import _mesh
from kelp.statistics.config import parse_statistics
from tests import _column_runs as cr
from tests._fvcom_files import M, Case, write
from tests._gen_golden_stores import _yaml3d
from tests._info_refusal import refusal
from tests._node_levels import generalized
from tests.test_buoyancy_v3_runs import _buoyancy
from tests.test_fvcom_reader import _config, _run

FVCOM = get_reader("fvcom")
#: levels far from equal
UNEVEN = np.array([0.0, -0.02, -0.1, -0.5, -1.0])


@pytest.fixture(scope="module", autouse=True)
def _drivers(tmp_path_factory):
    """One folder of generated drivers for the module."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        yield


def _slope(x, y):
    return 100.0 + 2000.0 * x + 800.0 * y


def _case(**kw):
    """Water over a sloping bed under a surface that moves, with shear, a flow through the levels,
    a temperature, a salinity and a mixing that differs from layer to layer."""
    kw = dict(nx=11, ny=9, siglev=generalized, bed=_slope, zeta=lambda x, y, t: 2e-4 * t + 5.0 * x,
              u=lambda x, y, s, t: 0.25 * (1 + s) + 1e-6 * t + 0.5 * y, v=lambda x, y, s, t: 0.05 - 0.04 * s + x,
              omega=lambda x, y, s, t: 4e-3 * s * (1 + s) * (1 + 10 * x)) | kw
    case = Case(**kw)
    lay = 0.5 * (case.siglev[1:] + case.siglev[:-1])
    for name, dim, values in (("temp", "siglay", 15 + 10 * lay + 50 * case.lon), ("salt", "siglay", 34 - 2 * lay),
                              ("kh", "siglev", 1e-4 + 0.02 * np.abs(np.sin(9 * case.siglev)))):
        case.extra[name] = (("time", dim, "node"), np.repeat(values[None], 4, 0))
    return case


def _write(path, case):
    write(path, case)
    with netCDF4.Dataset(str(path), "a") as nc:
        nc["temp"].units, nc["salt"].units, nc["kh"].units = "degree_C", "1e-3", "m2 s-1"
    return path


def _counts(path):
    """What the buoyancy module counts for each particle."""
    with xr.open_dataset(path, decode_times=False) as ds:
        return {name: ds[name].values for name in ds.data_vars if name.startswith("buoyancy_n_")
                or name == "buoyancy_layer_cross_steps"}


def _seeds(n, bed=_slope, rng=7, lon=(0.03, 0.05), lat=(0.025, 0.045)):
    rng = np.random.default_rng(rng)
    x, y = rng.uniform(*lon, n), rng.uniform(*lat, n)
    return np.stack([x, y, rng.uniform(0.01, 0.95, n) * bed(x, y)], 1)


# ---------------------------------------------------------------------------
# one table written at every node
# ---------------------------------------------------------------------------

def _both(tmp_path, monkeypatch, bed=lambda x, y: 20.0 + 150 * x + 60 * y, statistics=None, **config):
    """The same run with the path of one table and with that of the nodes, compared."""
    path = _write(tmp_path / "a.nc", _case(bed=bed, siglev=UNEVEN))
    out = []
    for same in (_mesh.SAME_TABLE, -1.0):
        monkeypatch.setattr(_mesh, "SAME_TABLE", same)
        run = _config(path, tmp_path, seeds=_seeds(80, bed), out=f"o{len(out)}.nc", output_float32=False, **config)
        run.statistics = None if statistics is None else parse_statistics(statistics, tmp_path)
        assert (load_run_mesh(FVCOM, run).sigma_nodes is None) == (same > 0)
        out.append({**_run(run), **_counts(run.data.output_path)})
    one, nodes = out
    assert (np.abs(np.diff(one["z"], axis=1)).max(1) > 0.01).mean() > 0.9
    for name, value in one.items():
        value = np.asarray(value)
        if value.dtype.kind not in "fiub" or value.shape[:1] != (80,):
            continue
        limit = {"lon": 1e-9 / M, "lat": 1e-9 / M}.get(name, 1e-9) if value.dtype.kind == "f" else 0
        np.testing.assert_allclose(nodes[name], value, rtol=0, atol=limit, err_msg=name)
    return one


KH = dict(diffusion=DiffusionConfig(enabled=True, scheme="uniform", az_enabled=True, var_az="kh", seed=3))


@pytest.mark.parametrize("integrator, w_interp", [("rk2", "barycentric"), ("euler", "leastsq"), ("rk4", "idw"),
                                                  ("rk2", "nearest")])
def test_layers_mixing_and_a_scalar(tmp_path, monkeypatch, integrator, w_interp):
    """Mutants: the nominal axis for the mixing; ``temp`` at the nominal middles."""
    out = _both(tmp_path, monkeypatch, integrator=integrator, w_interp=w_interp,
                mode={"sample_vars": ["temp", "kh"]}, **KH)
    assert np.ptp(out["temp"]) > 1.0 and np.ptp(out["kh"]) > 1e-3


def test_u_linear_in_depth_and_backward(tmp_path, monkeypatch):
    """Mutant: the share of the levels, not that of the middles of the layers."""
    _both(tmp_path, monkeypatch, integrator="rk4", mode={"uv_vertical": "linear", "time_dir": -1.0})


def test_grains_that_settle_by_a_law_and_are_lifted(tmp_path, monkeypatch):
    """Mutant: the share of the lowest nominal layer."""
    grain = {"a": 2.0e-4, "b": 2.0e-4, "c": 2.0e-4, "rho_p": 2650.0}
    out = _both(tmp_path, monkeypatch, bed=lambda x, y: 6.0 + 30 * x, modules=_buoyancy(
        "stokes", grain, bed_outcome="to_settled",
        resuspend={"rate": 1.0, "height": 1.0, "critical_stress": 0.01, "roughness": 4.0e-4}), **KH)
    assert (out["status"] == 7).any() and out["buoyancy_n_lifts"].sum() > 10
    assert np.asarray(out["buoyancy_layer_cross_steps"]).sum() > 0


def test_records_joined_by_a_smooth_curve(tmp_path, monkeypatch):
    _both(tmp_path, monkeypatch, temporal_reconstruction="pchip", mode={"uv_vertical": "linear"})


def test_swimmers(tmp_path, monkeypatch):
    _both(tmp_path, monkeypatch,
          modules={"dvm": {"rule": "fixed_band", "band": [11.0, 12.0], "w_down": 0.004, "w_up": 0.004}})


def test_sums_of_u_in_the_statistics(tmp_path, monkeypatch):
    """Mutant: the layer of ``EndpointSampler`` taken at the depth in metres."""
    from kelp.statistics.read import open_statistics
    section = {"grids": {"g": {"lonlat": {"lon": [0.0, 0.1, 0.05], "lat": [0.0, 0.1, 0.05]}}},
               "items": [{"name": "m", "type": "sums", "by": ["cell"], "grid": "g", "quantities": ["u", "v"]}]}
    _both(tmp_path, monkeypatch, statistics=section)
    a, b = (open_statistics(str(tmp_path / f"o{i}_stats.zarr")).items["m"] for i in (0, 1))
    assert int(a["n"].sum()) > 500 and np.ptp(a["sum_u"].values) > 0
    for name in ("n", "sum_u", "sum_v"):
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)


def test_the_flow_sampler(tmp_path, monkeypatch):
    """Mutant: the layer taken at the depth in metres."""
    from kelp.statistics.velocity import FlowSampler
    path = _write(tmp_path / "a.nc", _case(siglev=UNEVEN))
    x, y, z = _seeds(200).T
    out = []
    for same in (_mesh.SAME_TABLE, -1.0):
        monkeypatch.setattr(_mesh, "SAME_TABLE", same)
        config = _config(path, tmp_path)
        config.time.start_date, config.time.start_time_idx = "2023-02-25T00:00:00", None
        with FlowSampler(config) as flow:
            out.append((*flow.velocity(x, y, z), flow.bed_depth(x, y)))
    assert np.ptp(out[0][0]) > 0.1
    for a, b in zip(*out):
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-9)


def test_one_table_does_not_touch_the_levels_of_the_nodes(tmp_path, monkeypatch):
    """A run with one table never enters the conversions, so its numbers are those it had.

    Mutant: ``Mesh.sigma_nodes`` set for every file."""
    from kelp.numerics import sigma_nodes

    def entered(*a, **k):
        raise AssertionError("the conversions of the nodes")
    for name in ("columns_at", "nominal", "carry", "layer"):
        monkeypatch.setattr(sigma_nodes, name, entered)
    path = _write(tmp_path / "a.nc", _case(siglev=UNEVEN))
    out = _run(_config(path, tmp_path, seeds=_seeds(20), mode={"sample_vars": ["temp", "kh"]}, **KH))
    assert np.isfinite(out["temp"]).all()


# ---------------------------------------------------------------------------
# levels that differ
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("time_dir", [1.0, -1.0])
def test_the_upper_levels_lie_flat(tmp_path, time_dir):
    """Without a flow through the levels a particle 14 m deep, where the layers are 5 m thick at every node, stays
    at 14 m while the bed falls from 160 to about 175 m.

    Mutant: the share kept (15 % deeper)."""
    still = _case(zeta=lambda x, y, t: 0 * x, omega=lambda x, y, s, t: 0 * x, u=lambda x, y, s, t: 0.08 + 0 * x,
                  v=lambda x, y, s, t: 0 * x)
    x0 = 0.03 if time_dir > 0 else 0.038
    out = _run(_config(_write(tmp_path / "a.nc", still), tmp_path, seeds=((x0, 0.03, 14.0),), n_steps=18,
                       integrator="rk4", mode={"time_dir": time_dir}, output_float32=False))
    assert abs(out["lon"][0, -1] - x0) * M == pytest.approx(860.0, abs=10.0)
    assert np.abs(out["z"] - 14.0).max() < 0.1


def test_a_level_in_a_tide(tmp_path):
    """The surface rises: a particle in the lowest layers keeps its height over the bed as a share of the
    column, not in metres of the start.

    Mutant: the end of the step with the height of its start."""
    tide = _case(zeta=lambda x, y, t: 5e-4 * t + 0 * x, omega=lambda x, y, s, t: 0 * x, u=lambda x, y, s, t: 0 * x,
                 v=lambda x, y, s, t: 0 * x)
    h = _slope(0.03, 0.03)
    out = _run(_config(_write(tmp_path / "a.nc", tide), tmp_path, seeds=((0.03, 0.03, 120.0),), n_steps=12,
                       output_float32=False))
    t = np.asarray(out["time"], float)
    t = np.linspace(600.0, 7200.0, 12) if t.size != 12 else t - t[0] + 600.0
    np.testing.assert_allclose(out["z"][0], 120.0 * (h + 5e-4 * t) / h, atol=1e-6)


def test_sinking_in_metres(tmp_path):
    """1 mm/s for an hour through flat upper levels: 3.6 m, while the bed falls.

    Mutant: the share kept."""
    still = _case(zeta=lambda x, y, t: 0 * x, omega=lambda x, y, s, t: 0 * x, u=lambda x, y, s, t: 0.2 + 0 * x,
                  v=lambda x, y, s, t: 0 * x)
    sinks = {"buoyancy": {"w_sink": {"source": "constant", "value": 1.0e-3}, "surface_outcome": "clamp_alive",
                          "bed_outcome": "clamp_alive"}}
    out = _run(_config(_write(tmp_path / "a.nc", still), tmp_path, seeds=((0.03, 0.03, 12.0),), n_steps=6,
                       modules=sinks, output_float32=False))
    assert out["z"][0, -1] == pytest.approx(15.6, abs=0.1)


def test_the_stress_of_the_true_lowest_layer(tmp_path):
    """The lowest layer is 5 m thick at every node, so its middle lies 2.5 m over the bed in 160 m of water, and
    not 4 m, as a twentieth of the water would say.  Grains with a critical stress 3 % below that of the
    logarithmic profile are lifted, those 3 % above are not.

    Mutants: the share of the lowest nominal layer; ``dz_min`` of the nominal table."""
    from tests.test_buoyancy_resuspend_sigma import _tau
    still = _case(zeta=lambda x, y, t: 0 * x, omega=lambda x, y, s, t: 0 * x, u=lambda x, y, s, t: 0.4 + 0 * x,
                  v=lambda x, y, s, t: 0 * x, bed=lambda x, y: 157.0 + 100.0 * x)
    path, lifted = _write(tmp_path / "a.nc", still), []
    for factor in (0.97, 1.03):
        module = {"buoyancy": {"w_sink": {"source": "constant", "value": 1.0e-2}, "surface_outcome": "clamp_alive",
                               "bed_outcome": "to_settled",
                               "resuspend": {"rate": 1.0, "height": 1.0, "roughness": 4.0e-4,
                                             "critical_stress": float(factor * _tau(0.4, 2.5))}}}
        config = _config(path, tmp_path, seeds=((0.03, 0.03, 159.0),), n_steps=6, modules=module)
        with pytest.warns(UserWarning, match="0.5·5 m"):        # the thinnest layer, which the step is measured by
            _run(config)
        lifted.append(int(_counts(config.data.output_path)["buoyancy_n_lifts"].max()))
    assert lifted[0] > 0 and lifted[1] == 0


def test_there_and_back(tmp_path):
    """Three hours with RK4 and back again: less than 1 cm from the start.

    Mutant: ``ratio`` of the backward run left out (1)."""
    path = _write(tmp_path / "a.nc", _case())
    seeds = _seeds(60)
    seeds[:, 2] = np.clip(seeds[:, 2], 3.0, None)
    # steps that end at a level: within a layer all is smooth
    kw = dict(integrator="rk4", output_float32=False, mode={"uv_vertical": "linear"})
    there = _run(_config(path, tmp_path, seeds=seeds, n_steps=180, dt=60.0, **kw))
    end = np.stack([there[n][:, -1] for n in ("lon", "lat", "z")], 1)
    kw["mode"]["time_dir"] = -1.0
    back = _run(_config(path, tmp_path, seeds=end, n_steps=180, dt=60.0, out="b.nc", **kw))
    assert np.hypot(end[:, 0] - seeds[:, 0], end[:, 1] - seeds[:, 1]).min() * M > 100.0
    for i, (name, metres) in enumerate((("lon", M), ("lat", M), ("z", 1.0))):
        assert np.abs(back[name][:, -1] - seeds[:, i]).max() * metres < 0.01, name


# ---------------------------------------------------------------------------
# the ways to run
# ---------------------------------------------------------------------------

def _yaml_run(folder, data, seeds, modules=None, time_=None, mode=None, **numerics):
    return _yaml3d(folder, mesh={"type": "fvcom", "meshpath": str(data), "r_earth": 6.371e6}, data=data, seeds=seeds,
                   output="out.nc", modules=modules, mode={"sample_vars": ["temp"], **(mode or {})},
                   numerics={"dt": 600.0, "integrator": "rk2", "w_interp": "barycentric", "temporal_interp": True,
                             "diffusion": {"enabled": True, "az_enabled": True, "var_az": "kh", "seed": 3},
                             **numerics},
                   time_={"start_time_idx": 0, "n_steps": 12, **(time_ or {})})


@pytest.fixture(scope="module")
def whole(tmp_path_factory):
    """``(data file, seeds, records, restart)`` of one uncut run."""
    folder = tmp_path_factory.mktemp("whole")
    data, seeds = _write(folder / "a.nc", _case()), _seeds(60)
    out = cr.run(_yaml_run(folder / "run", data, seeds))
    return data, seeds, cr.traj_arrays(out["traj"]), cr.restart_arrays(out["restart"])


@pytest.mark.chain
def test_a_cut_run(whole, tmp_path):
    """Cut after four steps and taken up again twice: the same bits."""
    from kelp.resume import EXIT_BUDGET
    from tests import _resume_helpers as rh
    data, seeds, want, end = whole
    cut = _yaml_run(tmp_path / "cut", data, seeds)
    assert [kelp(["run", str(cut), "--resume", "--stop-every", "4"]) for _ in range(3)] == [
        EXIT_BUDGET, EXIT_BUDGET, 0]
    traj, _, restart = rh._discover_outputs(cut.parent)
    cr.assert_same(cr.traj_arrays(traj), want, "cut")
    cr.assert_same(cr.restart_arrays(restart), end, "cut")


def test_a_part_of_the_particles(whole, tmp_path):
    """The second half on its own: the same bits."""
    data, seeds, want, _ = whole
    path = _yaml_run(tmp_path / "part", data, seeds[30:])
    doc = yaml.safe_load(path.read_text())
    doc["data"]["particle_offset"] = 30
    path.write_text(yaml.safe_dump(doc))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        part = cr.traj_arrays(cr.run(path)["traj"])
    cr.assert_same(part, {k: v[30:] for k, v in want.items()}, "part")


@pytest.mark.parametrize("more", [{"prefetch_background": True},
                                  {"shared_fields_dir": "shared", "shared_fields_generation": "one"}])
def test_records_read_ahead_or_shared(whole, tmp_path, more):
    data, seeds, want, _ = whole
    if "shared_fields_dir" in more:
        more = {**more, "shared_fields_dir": str(tmp_path / "shared")}
    got = cr.traj_arrays(cr.run(_yaml_run(tmp_path / "run", data, seeds, **more))["traj"])
    cr.assert_same(got, want, str(more))


# ---------------------------------------------------------------------------
# refusals and kelp info
# ---------------------------------------------------------------------------

def test_kelp_info(whole, tmp_path, capsys):
    assert kelp(["info", str(_yaml_run(tmp_path / "run", whole[0], whole[1]))]) == 0
    assert "21 interfaces (sigma, each node with levels of its own)" in capsys.readouterr().out


LIFT = {"buoyancy": {"w_sink": {"source": "constant", "value": 1.0e-3}, "surface_outcome": "clamp_alive",
                     "bed_outcome": "to_settled",
                     "resuspend": {"rate": 1e-2, "height": 1.0, "critical_stress": 0.1, "roughness": 4.0e-4}}}


def test_the_drag_that_kelp_info_names(whole, tmp_path, capsys):
    """The lowest layer has 5 m at every node, so the middle of it lies 2.5 m above the bed.

    Mutant: a twentieth of the median depth (4 m)."""
    assert kelp(["info", str(_yaml_run(tmp_path / "run", whole[0], whole[1], modules=LIFT))]) == 0
    assert "in the median node, where the middle of that layer is 2.5 m above the bed" in capsys.readouterr().out


def test_the_drag_in_water_shallower_than_dmin(whole, tmp_path, capsys):
    """A step takes the water as at least ``numerics.Dmin`` deep; the drag that is named does the same.

    Mutant: the depth of the node as it is (2.5 m)."""
    h = _case().h
    middle = np.median(2.5 * np.maximum(h, 300.0) / h)
    assert middle > 3.0
    assert kelp(["info", str(_yaml_run(tmp_path / "run", whole[0], whole[1], modules=LIFT, Dmin=300.0))]) == 0
    assert f"the middle of that layer is {middle:.3g} m above the bed" in capsys.readouterr().out


def test_the_drag_beside_dry_land(tmp_path, capsys):
    """Nodes above the sea, here more than half of them, have no part in the drag that is named.

    Mutant: the median over all nodes."""
    case = _case(bed=lambda x, y: np.where(x < 0.06, -2.0, _slope(x, y)),
                 siglev=lambda h: generalized(np.maximum(h, 100.0)))
    assert np.mean(case.h < 0) > 0.5
    path = _write(tmp_path / "a.nc", case)
    assert kelp(["info", str(_yaml_run(tmp_path / "run", path, _seeds(3, lon=(0.07, 0.09)), modules=LIFT))]) == 0
    assert "in the median node, where the middle of that layer is 2.5 m above the bed" in capsys.readouterr().out


def test_a_2d_run_needs_no_levels(whole, tmp_path):
    """It takes one layer by its number, so a cut of the levels is no matter for it.

    Mutant: the levels of the nodes read in 2-D too."""
    config = _config(whole[0], tmp_path, three_d=False, mode={"max_levels": 10})
    assert load_run_mesh(FVCOM, config).sigma_nodes is None


def test_the_mixing_in_the_column_step(whole, tmp_path):
    """A module that lets the particles drift takes the mixing into its column step: the same depths.

    Mutant: the column step given the nominal axis."""
    data, seeds, want, _ = whole
    still = {"buoyancy": {"w_sink": {"source": "constant", "value": 0.0}, "surface_outcome": "clamp_alive",
                          "bed_outcome": "clamp_alive"}}
    got = cr.traj_arrays(cr.run(_yaml_run(tmp_path / "run", data, seeds, modules=still))["traj"])
    np.testing.assert_allclose(got["z"], want["z"], rtol=0, atol=1e-4)      # single precision in the file


def _refused(config, capsys, message):
    """``kelp info`` and ``kelp run`` say the same, and there is no output."""
    assert kelp(["info", str(config)]) != 0
    assert message in capsys.readouterr().err
    with refusal() as said:
        kelp(["run", str(config)])
    assert message in str(said.value)
    assert not (config.parent / "out.nc").exists()


def test_a_cut_of_the_levels_is_refused(whole, tmp_path, capsys):
    """Mutant: the check left out."""
    _refused(_yaml_run(tmp_path / "run", whole[0], whole[1], mode={"max_levels": 10}), capsys,
             "differ from node to node, and there mode.max_levels: 10 (of 21) would end the fields at another depth "
             "at every node. Valid: remove mode.max_levels")
    all_of_them = _yaml_run(tmp_path / "all", whole[0], whole[1], mode={"max_levels": 21})
    assert kelp(["info", str(all_of_them)]) == 0


def test_a_node_out_of_order_is_refused(tmp_path, capsys):
    """Mutant: only the first node checked."""
    case = _case()
    case.siglev[5, 12] = case.siglev[4, 12]
    _refused(_yaml_run(tmp_path / "run", _write(tmp_path / "a.nc", case), _seeds(3)), capsys,
             "does not go from 0 at the surface down to -1 at the bed at node 13")


def test_a_node_that_misses_the_bed_is_refused(tmp_path, capsys):
    """A sum in single precision that misses -1 by 5e-6 is the bed; a level at -0.999 is not."""
    case = _case()
    case.siglev[-1, 12] = -1.0 + 5e-6
    mesh = load_run_mesh(FVCOM, _config(_write(tmp_path / "a.nc", case), tmp_path))
    assert np.all(mesh.sigma_nodes[-1] == 0.0) and np.all(mesh.sigma_nodes[0] == 1.0)
    assert mesh.sigma_nodes.flags.c_contiguous
    case.siglev[-1, 12] = -0.999
    _refused(_yaml_run(tmp_path / "run", _write(tmp_path / "b.nc", case), _seeds(3)), capsys, "at node 13")
