"""The bins and bytes of a ``face_transports`` item in ``kelp info`` and in the
run's summary.

The bins of the item are the elements of its listed face arrays together
(``outside`` and the weight twins are bytes, never bins); ``kelp info`` reads
the sizes of a lon-lat grid from its definition or from the lengths of a grid
file's coordinates, so the item's line needs no decoded input.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from kelp.core.config import AppConfig, DataConfig, MeshConfig, NumericsConfig, TimeConfig
from kelp.core.particles import make_state
from kelp.statistics.collection import build_statistics_set
from kelp.statistics.config import format_bytes, info_lines, parse_statistics
from tests import _stats_synth as synth

N_STEPS = 3


def _grid_file(path, lon, lat):
    """A grid file with 1-D ``lon`` / ``lat`` cell centres."""
    xr.Dataset(coords={"lon": ("lon", np.asarray(lon, dtype=np.float64)),
                       "lat": ("lat", np.asarray(lat, dtype=np.float64))}).to_netcdf(path)
    return str(path)


def _section(tmp_path):
    reg = _grid_file(tmp_path / "reg.nc", 0.5 + np.arange(4), 0.5 + np.arange(4))
    glob = _grid_file(tmp_path / "glob.nc", 1.0 + 2.0 * np.arange(180), -89.0 + 2.0 * np.arange(90))
    return {
        "grids": {"g1": {"lonlat": {"lon": [0, 360, 1], "lat": [-90, 90, 1]}},
                  "r": {"lonlat": {"file": reg}},
                  "gf": {"lonlat": {"file": glob}}},
        "depth_bins": {"z": [0.0, 50.0, 100.0, 200.0, 500.0]},
        "variables": ["thetao"],
        "items": [
            {"name": "flux", "type": "face_transports", "grid": "g1",
             "faces": ["east", "north", "down"], "vertical": {"depth_bins": "z"}},
            {"name": "sec", "type": "face_transports", "grid": "r", "faces": ["north"],
             "vertical": {"variable": "thetao", "edges": [9.0, 10.0, 11.0]}},
            {"name": "gfz", "type": "face_transports", "grid": "gf", "faces": ["east", "north"],
             "vertical": {"depth_bins": "z"}},
            {"name": "plain", "type": "face_transports", "grid": "gf", "faces": ["east"]},
        ],
    }


def _config_and_case(tmp_path):
    case = synth.case_3d(n_time=4, scalars=True)
    numerics = NumericsConfig(dt=float(case.file_dt), integrator="euler", uv_interp="barycentric",
                              w_interp="barycentric", temporal_interp=True)
    cfg = AppConfig(mode=case.mode, numerics=numerics, mesh=MeshConfig(type="fesom2"),
                    time=TimeConfig(start_time_idx=0, n_steps=N_STEPS),
                    data=DataConfig(output_path=str(tmp_path / "traj.nc")),
                    statistics=parse_statistics(_section(tmp_path), tmp_path))
    return cfg, case, numerics


# (bins, the per-family counts, bytes over every array) of the four items
WANT = {
    # 4 depth bins; east 4 x 180 x 360, north 4 x 181 x 360, down 5 x 180 x 360; outside 3
    "flux": (843840, "east 259200, north 260640, down 324000", 8 * (843840 + 3)),
    # 2 scalar bins; north 2 x 5 x 4; outside 1
    "sec": (40, None, 8 * (40 + 1)),
    # 4 depth bins at the crossing; east 4 x 90 x 180 (full turn), north 4 x 91 x 180; outside 2
    "gfz": (130320, "east 64800, north 65520", 8 * (130320 + 2)),
    # no vertical axis; east 90 x 180; outside 1
    "plain": (16200, None, 8 * (16200 + 1)),
}


def _bins_text(name):
    bins, parts, _nbytes = WANT[name]
    return f"{bins} bins" + (f" ({parts})" if parts else "")


def _bytes_text(nbytes):
    return format_bytes(nbytes) + (f" ({nbytes} B)" if nbytes >= 2 ** 10 else "")


def test_kelp_info_lines_of_face_transports_items(tmp_path):
    cfg, case, _numerics = _config_and_case(tmp_path)
    lines = info_lines(cfg, case.ds)
    desc = {
        "flux": "grid g1 180 x 360 (full turn), vertical 4 depth bins (walk), "
                "faces east north down",
        "sec": "grid r 4 x 4 (regional), vertical thetao 2 bins (at the crossing), faces north",
        "gfz": "grid gf 90 x 180 (full turn), vertical 4 depth bins (at the crossing), "
               "faces east north",
        "plain": "grid gf 90 x 180 (full turn), no vertical axis, faces east",
    }
    for name, d in desc.items():
        (line,) = [ln for ln in lines if ln.lstrip().startswith(f"item {name} ")]
        assert line == (f"    item {name} (face_transports, by []): {d}, {_bins_text(name)}, "
                        f"{_bytes_text(WANT[name][2])}"), line


def test_summary_prints_the_bins_of_kelp_info(tmp_path):
    cfg, case, numerics = _config_and_case(tmp_path)
    stats = build_statistics_set(cfg, case.mesh, case.ds, n_particles=2, planned_steps=N_STEPS,
                                 particle_offset=0)
    assert stats.item("flux").primary_array == ("east", "north", "down")
    init = make_state(np.array([5.0, 5.2]), np.array([5.0, 5.2]), np.array([20.0, 20.0]))
    stats.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=numerics, ds=case.ds,
                    sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                    n_time_total=4, on_exhausted="stop", temporal_interp=True,
                    dt=float(case.file_dt), direction=1, start_step_i=0, n_steps=N_STEPS,
                    particle_offset=0, realization_id=0)
    summary = stats.summary_lines()
    for name, (_bins, _parts, nbytes) in WANT.items():
        (line,) = [ln for ln in summary if ln.lstrip().startswith(f"{name} (face_transports")]
        assert line == (f"    {name} (face_transports, by []): {_bins_text(name)}, "
                        f"{format_bytes(nbytes)}"), line


def test_a_grid_near_the_full_turn_tolerance_is_classified_as_the_run_does(tmp_path):
    # stop - start = 359.9999997 is within 1e-9 * 360 of a full turn, but the run's last
    # edge, start + 360 steps = 359.9999995, is not: the run's grid is regional (361 east
    # edges), and kelp info must say so with the same bins and bytes
    case = synth.case_2d(n_time=4)
    numerics = NumericsConfig(dt=float(case.file_dt), integrator="euler", temporal_interp=True)
    section = {"grids": {"gx": {"lonlat": {"lon": [0.0, 359.9999997, 0.9999999986111111],
                                           "lat": [4.0, 6.0, 1.0]}}},
               "items": [{"name": "near", "type": "face_transports", "grid": "gx",
                          "faces": ["east", "north"]}]}
    cfg = AppConfig(mode=case.mode, numerics=numerics, mesh=MeshConfig(type="fesom2"),
                    time=TimeConfig(start_time_idx=0, n_steps=N_STEPS),
                    data=DataConfig(output_path=str(tmp_path / "traj.nc")),
                    statistics=parse_statistics(section, tmp_path))
    stats = build_statistics_set(cfg, case.mesh, case.ds, n_particles=1, planned_steps=N_STEPS,
                                 particle_offset=0)
    assert not stats.inputs.grids["gx"].full_turn
    nbytes = 8 * (1802 + 2)                       # east 2 x 361, north 3 x 360, outside 2
    (line,) = [ln for ln in info_lines(cfg, case.ds) if ln.lstrip().startswith("item near ")]
    assert line == ("    item near (face_transports, by []): grid gx 2 x 360 (regional), "
                    "no vertical axis, faces east north, 1802 bins (east 722, north 1080), "
                    f"{_bytes_text(nbytes)}"), line
    init = make_state(np.array([5.0]), np.array([5.0]))
    stats.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=numerics, ds=case.ds,
                    sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                    n_time_total=4, on_exhausted="stop", temporal_interp=True,
                    dt=float(case.file_dt), direction=1, start_step_i=0, n_steps=N_STEPS,
                    particle_offset=0, realization_id=0)
    (sline,) = [ln for ln in stats.summary_lines() if ln.lstrip().startswith("near (")]
    assert sline == ("    near (face_transports, by []): 1802 bins (east 722, north 1080), "
                     f"{format_bytes(nbytes)}"), sline


# ---------------------------------------------------------------------------
# Format-1 estimate and summary are unchanged
# ---------------------------------------------------------------------------

def test_format1_estimate_and_summary_unchanged(tmp_path):
    """The literal ``memory_estimate`` list and ``summary_lines`` of the golden
    format-1 section: no item scratch, no per-family bins, no first-hit state."""
    from kelp.statistics.config import memory_estimate
    from tests import _gen_statistics_golden as gen

    case, init, numerics = gen._case()
    parsed = parse_statistics(gen.SECTION, tmp_path)
    store = tmp_path / "golden_stats.zarr"
    stats = synth.stats_for(parsed, case, tmp_path, n_particles=init.n_particles,
                            planned_steps=gen.N_STEPS, numerics=numerics,
                            output_path=str(store), particle_weights=gen.WEIGHTS)
    stats.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=numerics,
                    ds=case.ds, sim_time_start=None, start_time_idx=0,
                    file_times=case.file_times, n_time_total=gen.N_TIME,
                    on_exhausted="stop", temporal_interp=True, dt=numerics.dt,
                    direction=1, start_step_i=0, n_steps=gen.N_STEPS,
                    particle_offset=0, realization_id=0)
    expected = [
        ("inputs", 3004),
        ("presence.count", 128000),
        ("presence.outside", 8),
        ("presence.weight", 128000),
        ("presence.outside_weight", 8),
        ("strips.count", 64),
        ("strips.outside", 8),
        ("lost.count", 1920),
        ("lost.outside", 8),
        ("sections.count", 32),
        ("sections.outside", 8),
        ("h40.count", 160),
        ("h40.outside", 8),
        ("at_age.count", 256),
        ("at_age.outside", 16),
        ("at_age.ended", 32),
        ("scratch", 1330),
        ("prev_state", 320),
        ("event buffers", 65000000),
        ("particle state", 1360),
        ("checkpoint copies", 259808),
        ("total", 65524350),
        ("write volume", 258528),
    ]
    assert stats.memory == expected
    direct = memory_estimate(
        parsed, n_particles=init.n_particles, shapes=stats.plan.shapes,
        n_generations=1, inputs_bytes=int(stats.inputs.nbytes),
        state_bytes={n: int(it.state_bytes_for(init.n_particles, three_d=True))
                     for n, it in stats._items.items()},
        row_bytes={"sections": 65}, rotated=False,
        scratch_bytes={n: int(it.scratch_bytes(init.n_particles))
                       for n, it in stats._items.items()},
        sampler_bytes=0, variable_bytes=0, set_state_bytes=0, class_bytes=0, pair_bytes=0)
    assert direct == expected
    got_summary = "\n".join(stats.summary_lines()).replace(str(store), "<store>") + "\n"
    assert got_summary == (gen.DATA / "summary.txt").read_text()


# ---------------------------------------------------------------------------
# Bins and bytes of a global one-degree grid
# ---------------------------------------------------------------------------

# 50 depth bins: 51 edges from the surface down to 500 m
DEPTH_50 = [10.0 * k for k in range(51)]
GLOBAL_1DEG = {"lonlat": {"lon": [-180, 180, 1], "lat": [-90, 90, 1]}}
# east 50 x 180 x 360, north 50 x 181 x 360, down 51 x 180 x 360
BINS_3 = 50 * 180 * 360 + 50 * 181 * 360 + 51 * 180 * 360
PARTS_3 = (f"east {50 * 180 * 360}, north {50 * 181 * 360}, down {51 * 180 * 360}")
BINS_N = 50 * 181 * 360


def _global_section(*, weighted: bool) -> dict:
    extra = {"weighted": True} if weighted else {}
    section = {
        "grids": {"g": dict(GLOBAL_1DEG)},
        "depth_bins": {"z50": list(DEPTH_50)},
        "items": [
            {"name": "flux", "type": "face_transports", "grid": "g",
             "faces": ["east", "north", "down"], "vertical": {"depth_bins": "z50"}, **extra},
            {"name": "nflux", "type": "face_transports", "grid": "g", "faces": ["north"],
             "vertical": {"depth_bins": "z50"}, **extra},
        ],
    }
    if weighted:
        section["weights"] = {"quantum": 1.0, "units": "m3 s-1"}
    return section


def test_face_transports_bins_and_bytes(tmp_path):
    assert BINS_3 == 9_802_800
    assert 8 * BINS_3 + 8 * 3 == 78_422_424
    assert 2 * 78_422_424 == 156_844_848
    case = synth.case_3d(n_time=4)
    numerics = NumericsConfig(dt=float(case.file_dt), integrator="euler", temporal_interp=True)
    init = make_state(np.array([5.0, 5.2]), np.array([5.0, 5.2]), np.array([20.0, 20.0]))
    for weighted in (False, True):
        tw = 2 if weighted else 1
        want = {"flux": (BINS_3, f" ({PARTS_3})", tw * (8 * BINS_3 + 8 * 3)),
                "nflux": (BINS_N, "", tw * (8 * BINS_N + 8))}
        if weighted:
            assert want["flux"][2] == 156_844_848
        else:
            assert want["flux"][2] == 78_422_424
        d = tmp_path / f"w{int(weighted)}"
        d.mkdir()
        section = _global_section(weighted=weighted)
        cfg = AppConfig(mode=case.mode, numerics=numerics, mesh=MeshConfig(type="fesom2"),
                        time=TimeConfig(start_time_idx=0, n_steps=N_STEPS),
                        data=DataConfig(output_path=str(d / "traj.nc")),
                        statistics=parse_statistics(section, d))
        info = info_lines(cfg, case.ds)
        kw = {"particle_weights": np.array([1.0, 2.0])} if weighted else {}
        stats = build_statistics_set(cfg, case.mesh, case.ds, n_particles=2,
                                     planned_steps=N_STEPS, particle_offset=0, **kw)
        stats.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=numerics,
                        ds=case.ds, sim_time_start=None, start_time_idx=0,
                        file_times=case.file_times, n_time_total=4, on_exhausted="stop",
                        temporal_interp=True, dt=float(case.file_dt), direction=1,
                        start_step_i=0, n_steps=N_STEPS, particle_offset=0, realization_id=0)
        mem = stats.memory
        summary = stats.summary_lines()
        for name, (bins, parts, nbytes) in want.items():
            assert sum(v for k, v in mem if k.startswith(f"{name}.")) == nbytes, (name, mem)
            (iline,) = [ln for ln in info if ln.lstrip().startswith(f"item {name} ")]
            assert iline.endswith(f", {bins} bins{parts}, {_bytes_text(nbytes)}"), iline
            (sline,) = [ln for ln in summary if ln.lstrip().startswith(f"{name} (")]
            assert sline == (f"    {name} (face_transports, by []): {bins} bins{parts}, "
                             f"{format_bytes(nbytes)}"), sline


# ---------------------------------------------------------------------------
# The first-hit state in the estimate
# ---------------------------------------------------------------------------

def test_first_hit_state_is_counted_with_its_copy(tmp_path):
    """P = 1000: ``first_of_set`` adds 21 000 B to ``particle state`` and the
    same once more to ``checkpoint copies`` (beside the dense ``first_hit``
    arrays of the snapshot); scratch is unchanged."""
    from tests.test_statistics_table_info import _preflight_set

    case = synth.case_2d(n_time=8)
    lines = [{"name": "m", "coords": [[5.0, 3.0], [5.0, 7.0]]},
             {"name": "n", "coords": [[5.1, 3.0], [5.1, 7.0]]}]
    mem = {}
    for key in (True, None):
        extra = {} if key is None else {"first_of_set": key}
        item = {"name": "x", "type": "crossings", "by": ["line"],
                "lines": {"inline": lines}, **extra}
        st = _preflight_set({"items": [item]}, case, tmp_path / f"p{key}", n_particles=1000)
        mem[key] = dict(st.memory)
    on, off = mem[True], mem[None]
    hit_arrays = on["x.first_hit"] + on["x.first_hit_outside"]
    assert hit_arrays == 8 * (2 + 1)
    assert on["particle state"] - off["particle state"] == 21_000
    assert on["checkpoint copies"] - off["checkpoint copies"] == 21_000 + hit_arrays
    assert on["scratch"] == off["scratch"]
    assert on["total"] - off["total"] == 2 * 21_000 + 2 * hit_arrays


# ---------------------------------------------------------------------------
# kelp info through the command line
# ---------------------------------------------------------------------------

def test_kelp_info_lines(tmp_path, capsys):
    """``kelp info`` prints the line of a ``face_transports`` item by
    ``window`` (an upper bound of the window keys: ``at most``), a regional
    grid from a file, and the tail of a ``crossings`` item with the first
    line reached."""
    from kelp.cli.main import main

    reg = _grid_file(tmp_path / "reg.nc", 2.5 + np.arange(6), 2.5 + np.arange(6))
    section = {
        "grids": {"g": dict(GLOBAL_1DEG), "r": {"lonlat": {"file": reg}}},
        "windows": {"day": {"every": "1D"}},
        "items": [
            {"name": "flux", "type": "face_transports", "grid": "g", "by": ["window"],
             "window": "day"},
            {"name": "sec", "type": "face_transports", "grid": "r", "faces": ["north"]},
            {"name": "x", "type": "crossings", "by": ["line"], "first_of_set": True,
             "lines": {"inline": [{"name": "m", "coords": [[5.0, 3.0], [5.0, 7.0]]}]}},
        ],
    }
    yml = synth.case_2d_yaml(tmp_path / "cfg", statistics=section, n_steps=48)
    capsys.readouterr()
    assert main(["info", str(yml)]) == 0
    out = capsys.readouterr().out.splitlines()
    # 48 hourly steps: at most ceil(2 days / 1 day) + 1 = 3 windows;
    # east 3 x 180 x 360, north 3 x 181 x 360; outside 2
    east, north = 3 * 180 * 360, 3 * 181 * 360
    nbytes = 8 * (east + north + 2)
    (flux,) = [ln for ln in out if ln.lstrip().startswith("item flux ")]
    assert flux == ("    item flux (face_transports, by [window]): grid g 180 x 360 (full turn), "
                    f"no vertical axis, faces east north, at most {east + north} bins "
                    f"(east {east}, north {north}), at most {_bytes_text(nbytes)}"), flux
    # a regional 6 x 6 grid from a file: north 7 x 6; outside 1
    (sec,) = [ln for ln in out if ln.lstrip().startswith("item sec ")]
    assert sec == ("    item sec (face_transports, by []): grid r 6 x 6 (regional), "
                   f"no vertical axis, faces north, 42 bins, {_bytes_text(8 * 43)}"), sec
    (x,) = [ln for ln in out if ln.lstrip().startswith("item x ")]
    assert x.endswith("; first line reached: 21 B per particle"), x
    assert x.count("first line reached") == 1, x


def test_kelp_info_does_not_import_the_run(tmp_path):
    """``kelp info`` on a section with a ``face_transports`` item and the first
    line reached imports neither the tracking loop, the sampler nor the
    velocity sampler of the seeding tool."""
    import os
    import subprocess
    import sys

    section = {
        "grids": {"g": dict(GLOBAL_1DEG)},
        "items": [
            {"name": "flux", "type": "face_transports", "grid": "g"},
            {"name": "x", "type": "crossings", "by": ["line"], "first_of_set": True,
             "lines": {"inline": [{"name": "m", "coords": [[5.0, 3.0], [5.0, 7.0]]}]}},
        ],
    }
    yml = synth.case_2d_yaml(tmp_path / "iso", statistics=section, n_steps=4)
    code = (
        "import sys\n"
        "from kelp.cli.main import main\n"
        f"rc = main(['info', {str(yml)!r}])\n"
        "assert rc == 0, f'rc={rc}'\n"
        "bad = [m for m in ('kelp.tracking', 'kelp.statistics.sampler', "
        "'kelp.statistics.velocity') if m in sys.modules]\n"
        "print(bad)\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert "item flux (face_transports" in proc.stdout, proc.stdout
    assert "first line reached" in proc.stdout, proc.stdout
    assert proc.stdout.strip().endswith("[]"), proc.stdout
