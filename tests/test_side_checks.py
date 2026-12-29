"""What a run with velocities on the cell sides refuses before any output
(``kelp.side_checks``): the same text from ``kelp run``, ``kelp info`` and
``FlowSampler``; and the reader's facts the core asks for instead of knowing the
model (``ReaderDeclaration``, ``check_run``, ``data.ncinput_u``)."""
import dataclasses
import os
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import kelp
from kelp import readers
from kelp.cli.main import main
from kelp.core.config import AppConfig, DataConfig, MeshConfig, load_config
from kelp.readers._declare import ReaderDeclaration, declaration
from kelp.tracking import run_tracking
from tests._info_refusal import refusal
from tests.test_nemo_cgrid3d import D, DZ, K, NX, NY, _write_case

SRC = Path(kelp.__file__).resolve().parents[1]
UNIFORM = {"enabled": True, "scheme": "uniform", "kh_zonal": 1.0, "kh_meridional": 1.0}
EM = {"enabled": True, "scheme": "em", "var_kh_zonal": "kh", "var_kh_meridional": "kh"}
HEAD = "velocities on the cell sides (a C-grid) do not support: "
DRY = ("beaching.use_eta and zone_depth (the water is not measured against a depth in these runs; cells "
       "that fall dry are told by beaching.dry_mask_var)")


def _beach(*criteria, **more):
    return {"beaching": {"enabled": True, **({"criteria": list(criteria)} if criteria else {}),
                         **more}}


def _criteria(*criteria):
    return (f"beaching.criteria {list(criteria)} (give on_failure, which strands a step that ends "
            "on land, alone or with coastal_element or stochastic; the criterion depth is "
            "for cells that fall dry and needs beaching.dry_mask_var, a variable of the cells above "
            "0.5 where they are dry)")


def _yaml(tmp_path, *, three_d=True, mode=None, data=None, case=None, partial_cells="shrunk",
          **numerics):
    """The configuration file of a small closed C-grid box of ``K`` layers."""
    u = np.full((K, NY, NX), 0.1)
    gt, mm = _write_case(tmp_path, np.full((NY, NX), K), np.full((NY, NX), DZ), u, 0.0 * u,
                         **(case or {}))
    (tmp_path / "seeds.dat").write_text(f"{1.5 * D} {2.5 * D} 5.0\n")
    doc = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d, **(mode or {})},
           "numerics": {"dt": 600.0, "integrator": "rk4", "temporal_interp": True, **numerics},
           "mesh": {"type": "nemo", "meshpath": mm, "nemo_grid": "cgrid",
                    "nemo_partial_cells": partial_cells},
           "data": {"ncinput": gt, "inicloud": str(tmp_path / "seeds.dat"),
                    "output_path": str(tmp_path / "out.nc"), "time_averaging": "instant",
                    **(data or {})},
           "time": {"start_date": "2020-01-01", "n_steps": 2}}
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


def _refusals(path, capsys):
    """The refusal of ``kelp run``, ``kelp info`` and ``FlowSampler``; no output is left."""
    from kelp.statistics import FlowSampler
    with refusal((ValueError, NotImplementedError)) as run:
        main(["run", str(path)])
    with pytest.raises((ValueError, NotImplementedError)) as sampler:
        FlowSampler(str(path))
    said = [str(run.value), str(sampler.value)]
    capsys.readouterr()
    assert main(["info", str(path)]) == 1
    said.append(capsys.readouterr().err.strip().splitlines()[-1].removeprefix("error: "))
    assert not (path.parent / "out.nc").exists()
    return said


EM_TEXT = "numerics.diffusion.scheme 'em' (valid: 'uniform')"


@pytest.mark.parametrize("three_d,change,text", [
    (False, {"integrator": "rk45"}, HEAD + "integrator rk45"),
    (False, {"temporal_reconstruction": "pchip"}, HEAD + "numerics.temporal_reconstruction"),
    (False, _beach(), HEAD + _criteria("depth")),
    (False, _beach("stochastic"), HEAD + _criteria("stochastic")),
    (True, _beach("on_failure", "depth"), HEAD + _criteria("on_failure", "depth")),
    (True, _beach("on_failure", use_eta=True), HEAD + DRY),
    (False, _beach("on_failure", "stochastic", zone_depth=20.0), HEAD + DRY),
    (False, {"integrator": "euler", "diffusion": EM}, HEAD + EM_TEXT),
    (False, {"diffusion": EM}, HEAD + EM_TEXT),
    (True, {"diffusion": EM}, HEAD + EM_TEXT[:-1] + ", 'hastings1970')"),
    (True, {"diffusion": {**UNIFORM, "kh_meridional": 2.5}},
     HEAD + "kh_zonal != kh_meridional in 3-D (1 and 2.5 m2/s; give both the same value)"),
    (True, {"diffusion": UNIFORM, "partial_cells": "porous"},
     HEAD + "diffusion in 3-D with the depth of partial cells on the full layer (cell_metres "
            "'porous')"),
    (True, {"mode": {"max_levels": K}}, HEAD + f"mode.max_levels {K} in 3-D (the step uses all "
                                               f"{K + 1} interfaces of the mesh; remove the key)"),
    (True, {"mode": {"max_levels": 2}, **_beach("on_failure", "depth", zone_depth=20.0)},
     HEAD + _criteria("on_failure", "depth") + ", " + DRY + ", mode.max_levels 2 in 3-D (the step "
            f"uses all {K + 1} interfaces of the mesh; remove the key)"),
    (False, {"diffusion": {**UNIFORM, "composition": "combined"}},
     "diffusion.composition='combined' on scheme='uniform' is not supported; uniform always "
     "uses 'split'."),
], ids=["rk45", "pchip", "beaching", "beaching-stochastic", "beaching-depth", "beaching-eta",
        "beaching-zone", "em-euler", "em-rk4", "em-3d", "unequal-3d",
        "porous-3d", "max_levels", "two", "combined"])
def test_run_info_and_sampler_refuse_alike(tmp_path, capsys, three_d, change, text):
    assert _refusals(_yaml(tmp_path, three_d=three_d, **change), capsys) == [text] * 3


@pytest.mark.parametrize("three_d,change", [
    (True, {"mode": {"max_levels": K + 1}}), (True, {"mode": {"max_levels": 99}}),
    (False, {"mode": {"max_levels": 2}}), (False, {"elem_search": "walk"}),
    (True, {"elem_search": "walk"}),
    (False, {"diffusion": UNIFORM}), (True, {"integrator": "euler"}), (True, {"integrator": "rk2"}),
    (True, {"diffusion": UNIFORM}),
    (True, {"diffusion": {**UNIFORM, "az_enabled": True, "az_const": 1e-3}}),
    (True, {"mode": {"uv_vertical": "linear"}}), (True, {"partial_cells": "porous"}),
    (False, {"diffusion": {**UNIFORM, "kh_zonal": 2.0}}),
    (False, _beach("on_failure", resuspension="auto")),
    (True, _beach("on_failure", "coastal_element", "stochastic"))],
    ids=["max_levels-all", "max_levels-more", "max_levels-2d", "walk-2d", "walk-3d", "uniform-2d",
         "euler", "rk2", "uniform-3d", "az-3d", "uv_vertical", "porous", "unequal-2d", "beaching-2d",
         "beaching-3d"])
def test_what_a_side_run_may_use(tmp_path, three_d, change):
    path = _yaml(tmp_path, three_d=three_d, **change)
    assert main(["info", str(path)]) == 0
    assert main(["run", str(path)]) == 0
    assert (tmp_path / "out.nc").exists()


def test_another_vertical_form_is_refused():
    """The list says what is allowed: a vertical form nobody has judged stops."""
    from kelp.side_checks import refuse_run
    cfg = AppConfig(mesh=MeshConfig(type="nemo", options={"nemo_grid": "cgrid"}))
    mesh = SimpleNamespace(sides=SimpleNamespace(vertical=None))
    refuse_run(cfg, None, mesh)
    mesh.sides.vertical = SimpleNamespace()
    with pytest.raises(NotImplementedError, match="vertical grid SimpleNamespace"):
        refuse_run(cfg, None, mesh)


def _drop(path, *names, **attrs):
    import xarray as xr
    with xr.open_dataset(path) as ds:
        new = ds.load().drop_vars(names).assign_attrs(attrs)
    os.remove(path)
    new.to_netcdf(path)


def test_a_mesh_the_reader_cannot_run_in_3d(tmp_path, capsys):
    """What only the reader knows (``check_run``), refused before any output with
    the text of its first read; a 2-D run on the same mesh file goes on."""
    path = _yaml(tmp_path)
    mm = tmp_path / "mesh_mask.nc"
    _drop(mm, "e3t_0", "e3u_0", "e3v_0", VertCoord="zps")
    said = _refusals(path, capsys)
    assert said == [f"mesh file {str(mm)!r}: the vertical grid has partial steps (zps) but the file "
                    "lacks e3t_0 / e3u_0 / e3v_0; full reference cells would misplace the floor and "
                    "the fluxes (use a mesh_mask / domain_cfg that carries them)"] * 3
    path.write_text(path.read_text().replace("Fdrift3D: true", "Fdrift3D: false"))
    assert main(["info", str(path)]) == main(["run", str(path)]) == 0


def test_a_2d_mesh_file_in_a_3d_run(tmp_path, capsys):
    said = _refusals(_yaml(tmp_path, case={"mesh2d": True}), capsys)
    assert said == ["mode.Fdrift3D with mesh.nemo_grid: cgrid needs a 3-D mesh_mask (3-D tmask, "
                    "e3t_1d, e1t, e2t)"] * 3


def test_a_mesh_without_a_vertical_grid_in_a_3d_run(tmp_path, capsys, monkeypatch):
    """Of a reader that says nothing about it itself (no ``check_run``)."""
    monkeypatch.delattr(readers.get_reader("nemo"), "check_run")
    said = _refusals(_yaml(tmp_path, case={"mesh2d": True}), capsys)
    assert said == ["mode.Fdrift3D: the mesh that the reader of mesh.type 'nemo' built has no "
                    "vertical grid (sides.vertical); set mode.Fdrift3D: false or give a mesh file "
                    "with the layers"] * 3


def test_a_3d_run_off_the_cgrid(tmp_path, capsys):
    """The reader is asked for every mesh, not only for one with ``sides``."""
    path = _yaml(tmp_path, uv_interp="barycentric")
    path.write_text(path.read_text().replace("nemo_grid: cgrid", "nemo_grid: tpoint"))
    assert _refusals(path, capsys) == ["the NEMO reader is 3-D only with mesh.nemo_grid: cgrid; set "
                                       "mode.Fdrift3D: false for the T-point path."] * 3


@pytest.mark.parametrize("three_d", [True, False])
def test_one_table_of_interfaces(tmp_path, capsys, monkeypatch, three_d):
    """The step reads ``sides.vertical.zw``, everything else ``mesh.sigma``: a 3-D run
    needs them equal; a 2-D run reads neither."""
    reader = readers.get_reader("nemo")
    load = reader.load_mesh

    def other(*args, **kwargs):
        mesh = load(*args, **kwargs)
        mesh.sigma = mesh.sigma * 1.5
        return mesh
    monkeypatch.setattr(reader, "load_mesh", staticmethod(other))
    path = _yaml(tmp_path, three_d=three_d)
    if three_d:
        assert _refusals(path, capsys) == [
            "mesh.type 'nemo': mesh.sigma differs from sides.vertical.nominal; both hold the depths "
            "of the layer interfaces"] * 3
    else:
        assert main(["info", str(path)]) == main(["run", str(path)]) == 0


@pytest.mark.parametrize("probe", [True, False])
def test_info_checks_the_layout(tmp_path, capsys, monkeypatch, probe):
    """Declaration, mesh and records disagree: the run's refusal in ``kelp info`` too."""
    if probe:
        monkeypatch.setattr(readers.get_reader("nemo"), "probe_uv_layout",
                            staticmethod(lambda ds, mode_cfg=None, mesh=None: "node"))
    else:
        monkeypatch.setitem(readers._DECLARATIONS, "nemo", dataclasses.replace(
            declaration("nemo"), velocity_layout=lambda options: None))
    said = _refusals(_yaml(tmp_path), capsys)
    assert len(set(said)) == 1 and "velocities on the cell sides" in said[0], said


def test_info_refuses_the_side_interpolator_without_sides(tmp_path, capsys):
    path = _yaml(tmp_path, three_d=False, uv_interp="side")
    path.write_text(path.read_text().replace("nemo_grid: cgrid", "nemo_grid: tpoint"))
    said = _refusals(path, capsys)
    assert len(set(said)) == 1 and said[0].startswith(
        "numerics.uv_interp 'side' and velocities on the cell sides go together"), said


def test_info_of_a_cgrid_run(tmp_path, capsys):
    """The layout line, and nothing of the tracking loop is loaded."""
    path = _yaml(tmp_path)
    assert main(["info", str(path)]) == 0
    line = "mesh layout: no fold; unjoined raster edges (open where wet): S, N, E, W"
    assert f"\n    {line}\n" in capsys.readouterr().out
    done = subprocess.run(
        [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(SRC)!r})\n"
         f"from kelp.cli.main import main\nassert main(['info', {str(path)!r}]) == 0\n"
         "print('LOADED', [m for m in ('kelp.tracking', 'kelp.numerics.integrators') "
         "if m in sys.modules])"], capture_output=True, text=True)
    assert done.stdout.endswith("LOADED []\n"), (done.stdout, done.stderr)


@pytest.mark.parametrize("three_d", [True, False])
@pytest.mark.parametrize("said", ["two tiles", None, "no method"])
def test_what_the_output_says_of_the_mesh(tmp_path, capsys, monkeypatch, said, three_d):
    """``mesh_layout`` when the reader gives a text, the same in ``kelp info``;
    ``partial_cells`` from the mesh of any reader, in 3-D."""
    import netCDF4
    reader = readers.get_reader("nemo")
    if said == "no method":
        monkeypatch.delattr(reader, "mesh_layout")
        said = None
    else:
        monkeypatch.setattr(reader, "mesh_layout", staticmethod(lambda mesh: said))
    path = _yaml(tmp_path, three_d=three_d)
    assert main(["info", str(path)]) == 0
    told = [ln for ln in capsys.readouterr().out.splitlines() if "mesh layout" in ln]
    assert told == ([f"    mesh layout: {said}"] if said else [])
    run_tracking(load_config(str(path)))
    with netCDF4.Dataset(tmp_path / "out.nc") as nc:
        assert getattr(nc, "mesh_layout", None) == said
        assert getattr(nc, "partial_cells", None) == ("shrunk" if three_d else None)


# -- the separate file of u ----------------------------------------------------------------------

def _open(reader, **data):
    cfg = AppConfig(mesh=MeshConfig(type="fesom2"), data=DataConfig(ncinput="d.nc", **data))
    return readers._open_run_dataset(reader, SimpleNamespace(sigma=np.empty(0), metadata=None), cfg)


@pytest.mark.parametrize("name", ["fesom2", "healpix", "fesomc", "fesom14"])
def test_a_reader_without_a_separate_u_file_refuses_the_key(name):
    with pytest.raises(ValueError, match="^data.ncinput_u: the reader of mesh.type 'fesom2' takes "
                                         "no separate file for u; valid: data.ncinput$"):
        _open(readers.get_reader(name), ncinput_u="u.nc")


def test_a_reader_with_a_separate_u_file_gets_it():
    """By what ``open_dataset`` takes, not by the name of the model."""
    got = {}

    class Reader:
        @staticmethod
        def open_dataset(path, v_path=None, w_path=None, mode_cfg=None, u_path=None):
            got.update(u_path=u_path)
    _open(Reader, ncinput_u="u.nc")
    assert got == {"u_path": "u.nc"}


# -- the clock ----------------------------------------------------------------------------------

def _clock_warnings(path):
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        run_tracking(load_config(str(path)))
    return [str(w.message) for w in told if "time_averaging" in str(w.message)]


@pytest.mark.parametrize("declared", [True, False])
def test_the_time_stamp_hint_of_the_reader(tmp_path, monkeypatch, declared):
    """The whole warning of a run without ``data.time_averaging``; a reader that
    declares no hint gets one that names no model."""
    path = _yaml(tmp_path, data={"time_averaging": None})
    hint = ("NEMO (XIOS) stamps a mean at the CENTRE of its averaging window, which needs no "
            "midpoint shift")
    end = " To say so explicitly, set data.time_stamp: centre and data.time_window."
    if not declared:
        monkeypatch.setitem(readers._DECLARATIONS, "nemo", dataclasses.replace(
            declaration("nemo"), time_stamp_hint=None))
        hint = "The reader does not say how the model stamps its records"
        end = (" If the stamps are not the END of the averaging window, set data.time_stamp and "
               "data.time_window instead.")
    assert _clock_warnings(path) == [
        f"data.time_averaging is not set. {hint} — assuming 'instant'. Please set "
        f"data.time_averaging explicitly to 'mean' or 'instant' in your config.{end}"]


@pytest.mark.parametrize("declared,want", [(None, "mean"), ("instant", "instant")])
def test_one_default_clock_for_run_and_statistics(tmp_path, monkeypatch, declared, want):
    """A run without ``data.time_averaging`` takes the reader's declared default, else the
    one of its mesh type; the trajectories and the statistics record hold the same."""
    import json

    import netCDF4

    from kelp.statistics import open_statistics
    from tests import _stats_synth as synth
    from tests.test_statistics_chain import SECTION
    path = synth.case_2d_yaml(tmp_path, ext=".nc", n_steps=4, statistics=SECTION)
    doc = yaml.safe_load(path.read_text())
    assert doc["mesh"]["type"] == "fesom2"
    del doc["data"]["time_averaging"], doc["time"]["start_date"]
    path.write_text(yaml.safe_dump(doc))
    if declared is not None:
        monkeypatch.setitem(readers._DECLARATIONS, "fesom2",
                            ReaderDeclaration(time_averaging_default=declared))
    assert readers.default_time_averaging("fesom2") == want
    with pytest.warns(UserWarning, match=f"assuming '{want}'"):
        run_tracking(load_config(str(path)))
    with netCDF4.Dataset(tmp_path / "out.nc") as nc:
        assert nc.time_averaging == want
    attrs = open_statistics(str(tmp_path / "out_stats.zarr")).attrs
    assert json.loads(attrs["compat"]["resolved"]["text"])["time_averaging"] == want
