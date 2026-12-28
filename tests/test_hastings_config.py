"""``numerics.diffusion.scheme: hastings1970`` with the field ``var_kh``: the keys, what is refused in
one text by ``kelp run`` and ``kelp info`` before any output, the line on the length of the kicks, the
run record and the metadata.

The runs use the z-level case of ``tests/_column_runs`` (25 nodes, 4 layers) with fields added to its
data file, and small ROMS and FESOM-C files.  Each test names the change of the source (mutant) that
turns it red.
"""
import json
import warnings

import netCDF4 as nc
import numpy as np
import pytest

from kelp.cli.main import main as kelp
from kelp.core.config import (DiffusionConfig, kh_field, kh_kick_runs, load_config,
                              resolve_composition)
from kelp.resume import run_sections
from kelp.statistics import FlowSampler
from kelp.tracking import _shared_fields_tag, run_tracking
from tests._info_refusal import refusal
from tests import _column_runs as cr

HASTINGS = {"enabled": True, "scheme": "hastings1970"}
FIELD = {**HASTINGS, "var_kh": "Kh"}
#: 25 nodes in lines of 0.5 degrees, layers 0, 10, 25, 50, 100 m, 90 m deep, 8 hourly records
N, LAYERS, NT = 25, 4, 8


def _values():
    """5 m2/s in the first layer, 40, 20 and 10 below; no two records alike."""
    return (np.array([5.0, 40.0, 20.0, 10.0])[None, :, None] * (1.0 + 0.1 * np.arange(NT))[:, None, None]
            * np.ones(N))


@pytest.fixture
def case(tmp_path):
    """``case(change=, **diffusion)``: a configuration; ``change(file)`` edits the open data file."""
    mesh, data = cr.zlevel_case(tmp_path / "files")
    with nc.Dataset(mesh, "a") as f:                     # triangles of 0.5 degrees
        f["elem_area"][:] = 0.5 * 55.56e3 ** 2 * np.cos(np.deg2rad(5.0))
    with nc.Dataset(data, "a") as f:
        f.createVariable("Kh", "f8", ("time", "nz1", "nod2"))[:] = _values()
        f.createVariable("Kh_bed", "f8", ("time", "nod2"))[:] = 30.0
        f.createVariable("Kh_w", "f8", ("time", "nz", "nod2"))[:] = 1.0
        f.createDimension("elem", 32)
        f.createVariable("Kh_elem", "f8", ("time", "nz1", "elem"))[:] = 1.0

    def write(change=None, *, integrator="rk2", numerics=None, name="run", more=None, **diffusion):
        if change is not None:
            with nc.Dataset(data, "a") as f:
                change(f)
        return cr.config(tmp_path / name, mesh, data, integrator=integrator, n_steps=3,
                         diffusion=diffusion, numerics={"dt": 600.0, **(numerics or {})}, **(more or {}))
    return write


def _refused(path, capsys, error=ValueError):
    """The text of the refusal, one in the run and in ``kelp info``; no output exists."""
    capsys.readouterr()
    assert kelp(["info", str(path)]) == 1
    said = capsys.readouterr().err
    with refusal(error) as err:
        kelp(["run", str(path)])
    assert f"error: {err.value}" in said
    assert {p.name for p in path.parent.iterdir()} == {"config.yaml", "seeds.dat"}
    return str(err.value)


# ---------------------------------------------------------------------------
# the keys
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("keys,text", [
    ({"enabled": False, "var_kh": "Kh"}, "var_kh requires enabled: true"),
    ({"enabled": True, "var_kh": "Kh"}, "var_kh goes with scheme: hastings1970, got scheme 'uniform'"),
    ({"enabled": True, "scheme": "em", "var_kh": "Kh"}, "which reads var_kh_zonal and var_kh_meridional"),
    ({**FIELD, "kh_zonal": 5.0}, "exclude each other"),
    ({**FIELD, "kh_meridional": 5.0}, "exclude each other"),
    ({**HASTINGS, "var_kh_zonal": "a"}, "var_kh_zonal: scheme 'hastings1970' does not read it; give one "
                                        "field, var_kh"),
    ({**FIELD, "var_kh_meridional": "a", "dres_m": 50.0}, "var_kh_meridional, dres_m: scheme "
                                                          "'hastings1970' does not read them"),
    ({**HASTINGS, "kh_zonal": 5.0, "kh_meridional": 4.0}, "must be equal, got 5 and 4"),
])
def test_keys_that_do_not_go_together(keys, text):
    """Mutant: any one of the refusals left out."""
    with pytest.raises(ValueError, match="numerics.diffusion.") as err:
        DiffusionConfig(**keys)
    assert text in str(err.value)


def test_which_runs_have_a_horizontal_kick():
    """A field is a kick though ``kh_zonal`` is 0.  Mutant: the numbers alone looked at."""
    number = {"kh_zonal": 5.0, "kh_meridional": 5.0}
    for keys, field, runs in ((FIELD, "Kh", True), ({**HASTINGS, **number}, None, True),
                              (HASTINGS, None, False), ({"enabled": True, **number}, None, True),
                              ({"enabled": True}, None, False), (number, None, False),
                              ({"enabled": True, "scheme": "em"}, None, True)):
        diffusion = DiffusionConfig(**keys)
        assert (kh_field(diffusion), kh_kick_runs(diffusion)) == (field, runs)


def test_the_composition_is_split():
    """Mutant: the scheme treated as ``em``, which gives ``combined`` with Euler."""
    for integrator in ("euler", "rk2", "rk4"):
        assert resolve_composition(DiffusionConfig(**FIELD), integrator) == "split"
        with pytest.raises(NotImplementedError, match="scheme='hastings1970' is not supported"):
            resolve_composition(DiffusionConfig(**FIELD, composition="split_rk"), integrator)


# ---------------------------------------------------------------------------
# what is refused by the run and by kelp info
# ---------------------------------------------------------------------------

def _set(name, value, where=np.s_[:]):
    def change(f):
        f[name][where] = value
    return change


@pytest.mark.parametrize("keys,change,text", [
    ({"var_kh": "Kx"}, None, "'Kx'"),
    ({"var_kh": "Kh_w"}, None, "'Kh_w' has its values at the 5 interfaces of the 4 layers"),
    ({"var_kh": "Kh_elem"}, None, "not node-based"),
    # records 0 and 1 are the ends of the first interval, 2 is not read by the first step
    ({"var_kh": "Kh"}, _set("Kh", np.nan, (0, 2, 7)), "'Kh' is nan in the water at node 7 (lon "),
    ({"var_kh": "Kh"}, _set("Kh", -1.0, (1, 0, 3)), "layer 1 from the top, record 1 ("),
    ({"var_kh": "Kh_bed"}, _set("Kh_bed", np.inf, (0, 3)), "'Kh_bed' is inf in the water at node 3"),
])
def test_a_field_that_cannot_be_used(case, capsys, keys, change, text):
    """Mutants: only the first record looked at -> red for record 1; the check after the writer."""
    said = _refused(case(change, **HASTINGS, **keys), capsys)
    assert said.startswith("numerics.diffusion.var_kh: ") and text in said
    if change is None and keys["var_kh"] != "Kx":
        assert "average a field that lies elsewhere there first" in said


@pytest.mark.parametrize("numerics,text", [
    ({"periodic_lon": [4.0, 6.0]}, "does not run with numerics.periodic_lon / periodic_lat"),
    ({"periodic_lat": [4.0, 6.0]}, "does not run with numerics.periodic_lon / periodic_lat"),
])
def test_periodic_windows_are_refused(case, capsys, numerics, text):
    assert text in _refused(case(numerics=numerics, **FIELD), capsys)


def test_a_composition_is_refused(case, capsys):
    text = _refused(case(composition="split_rk", **FIELD), capsys, NotImplementedError)
    assert "scheme='hastings1970'" in text


@pytest.mark.parametrize("scheme", ["em", "m1"])
def test_the_schemes_of_2d_name_the_way_in_3d(case, capsys, scheme):
    """Mutant: the text as it was."""
    text = _refused(case(enabled=True, scheme=scheme, composition="split_rk"), capsys)
    assert text.endswith("in 3-D use scheme: hastings1970 with var_kh")


def test_2d_is_refused(case, capsys):
    text = _refused(case(more={"mode": {"Fdrift2D": True, "Fdrift3D": False}}, **FIELD), capsys)
    assert text == ("numerics.diffusion.scheme 'hastings1970' runs in 3-D only (mode.Fdrift3D: true); in "
                    "2-D use em")


def test_sigma_layers_are_refused(tmp_path, capsys):
    from tests import _gen_golden_stores as g
    data = g._fesomc_file(tmp_path / "fesomc.nc")
    path = g._yaml3d(tmp_path / "run", mesh={"type": "fesomc", "meshpath": str(data)}, data=data,
                     seeds=[(5.0, 5.0, 1.0)], mode={}, time_={"start_time_idx": 0, "n_steps": 2},
                     numerics={"dt": 600.0, "uv_interp": "leastsq", "integrator": "rk2",
                               "temporal_interp": True, "diffusion": FIELD})
    assert "does not run on sigma layers (mesh.type fesomc) in this version" in _refused(path, capsys)


def test_a_sampler_of_the_flow_refuses_as_the_run_does(case):
    path = case(_set("Kh", np.nan, (0, 2, 7)), more={"time_": {"start_time_idx": 0, "n_steps": 3,
                                                               "start_date": "2001-01-31"}}, **FIELD)
    with pytest.raises(ValueError, match="is nan in the water at node 7"):
        FlowSampler(load_config(str(path)))


def test_values_in_dry_slots_are_ignored(case, capsys):
    """The floor lies at 90 m in the last layer; the slots of a node with a shallower floor below it
    may hold anything.  Mutant: every slot of the table looked at."""
    from kelp.readers import get_reader
    from kelp.readers._kh import kh_check, kh_columns
    config = load_config(str(case(**FIELD)))
    mesh = get_reader("fesom2").load_mesh(config.mesh)
    mesh.depth = np.where(np.arange(N) == 4, 24.0, mesh.depth)
    mesh.metadata.pop("node_last_layer", None)
    mesh.metadata["node_first_layer"] = np.where(np.arange(N) == 6, 1, 0)
    first, last = kh_columns(mesh)
    assert (first[6], last[4], last[5]) == (1, 1, 3)
    values = _values()[0]
    values[2:, 4], values[0, 6] = np.nan, -5.0
    check = kh_check("Kh", mesh, _NoTime)
    assert check(values, 0) == 40.0
    values[1, 4] = np.nan
    with pytest.raises(ValueError, match="node 4 .* layer 2 from the top, record 0; valid"):
        check(values, 0)


class _NoTime:
    coords = ()


# ---------------------------------------------------------------------------
# what a run says and records
# ---------------------------------------------------------------------------

def test_the_length_of_the_kicks(case, capsys):
    """The largest K of the records that the first step reads, 44 m2/s in the second one, beside the
    width of a column; most of the 25 nodes lie on the edge and hold half a square of 0.5 degrees.  Mutants: the first
    record alone; no root."""
    assert kelp(["info", str(case(**FIELD))]) == 0
    line, = [ln for ln in capsys.readouterr().out.splitlines() if "Horizontal kicks:" in ln]
    assert f"up to {np.sqrt(2 * 44.0 * 600.0):.4g} m along each axis" in line and "Kh = 44 m2/s" in line
    assert float(line.split("column ")[1].split()[0]) == pytest.approx(55.45e3 / np.sqrt(2.0), rel=1e-3)


def test_long_kicks_are_warned_of(case, capsys):
    """Mutant: the kick compared with the whole width -> no warning."""
    path = case(_set("Kh", 6e5), **FIELD)              # 27 km in a step, a column is some 50 km wide
    assert kelp(["info", str(path)]) == 0
    assert "warning: numerics.diffusion: the horizontal kicks" in capsys.readouterr().err
    path = case(_set("Kh", 1e5), **FIELD)
    assert kelp(["info", str(path)]) == 0
    assert "horizontal kicks (" not in capsys.readouterr().err


#: the block in the run record of every version before ``var_kh``
KEYS = {"enabled", "scheme", "kh_zonal", "kh_meridional", "var_kh_zonal", "var_kh_meridional", "dres_m",
        "seed", "composition", "kh_eval_position", "az_enabled", "az_const", "var_az"}


def test_the_run_record(case):
    """Without ``var_kh`` the record has the keys it had, so its text is the same; with it the record
    and the tag of the shared cache name the field.  Mutant: the key always written."""
    diffusion = {}
    for name, keys in (("old", {"enabled": True, "kh_zonal": 1.0, "kh_meridional": 1.0}),
                       ("new", FIELD), ("other", {**FIELD, "var_kh": "Kh_bed"})):
        config = load_config(str(case(name=name, numerics={"shared_fields_generation": "g"}, **keys)))
        section = run_sections(config, skip={})["run"]["numerics"]["diffusion"]
        diffusion[name] = section, _shared_fields_tag(config)
        json.dumps(section)
    assert set(diffusion["old"][0]) == KEYS
    assert set(diffusion["new"][0]) == KEYS | {"var_kh"} and diffusion["new"][0]["var_kh"] == "Kh"
    assert len({tag for _, tag in diffusion.values()}) == 3


def test_the_files_of_the_field_stay_in_the_group_key():
    """Two runs whose field comes from other files are no pair for groups.  Mutant:
    ``data.ncinput_scalars`` dropped as for a run that only samples."""
    from kelp.statistics.groups import trajectory_key
    from tests.test_statistics_groups import _record
    for keys, differ in ((FIELD, True), ({**HASTINGS, "kh_zonal": 1.0}, False)):
        a, b = (trajectory_key(_record("roms", files, **keys)) for files in ("a.nc", "b.nc"))
        assert (a != b) == differ


def test_nothing_in_the_way_of_an_old_configuration():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DiffusionConfig(enabled=True, kh_zonal=1.0, kh_meridional=2.0)


def test_the_summary_and_the_metadata(case, capsys):
    path = case(**FIELD)
    run_tracking(load_config(str(path)))
    said = capsys.readouterr().out
    assert "scheme=hastings1970, composition=split, seed=0, Kh=var 'Kh'" in said
    assert "Horizontal kicks:" in said
    with nc.Dataset(path.parent / "out.nc") as f:
        assert (f.diffusion_scheme, f.diffusion_var_kh) == ("hastings1970", "Kh")
