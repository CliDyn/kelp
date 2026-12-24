"""One check of the source of the vertical kick (``readers.check_az_source``).

The run, ``kelp info`` and ``FlowSampler`` make it right after the dataset is opened:
before any preflight, any output, and whatever ``numerics.dt`` is.
"""
import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.cli.main import main as cli_main
from kelp.core.config import (AppConfig, DataConfig, DiffusionConfig, MeshConfig, ModeConfig,
                              NumericsConfig, TimeConfig, load_config)
from kelp.engine import preflight, registry
from kelp.readers import _realization_starts, get_reader, run_clock_start, start_records
from kelp.tracking import run_tracking
from tests import _column_runs as cr
from tests._module_column import Sinker

FIELD = {"enabled": True, "az_enabled": True, "var_az": "Av"}
CONST = {"enabled": True, "az_enabled": True, "az_const": 1e-3}
NO_FIELD = ("diffusion.var_az is supported on the fesom2 reader only (v1); "
            "mesh.type='healpix' runs must use the constant az_const source")


@pytest.fixture
def sinker(monkeypatch):
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(Sinker)


def _change(path, **sections):
    """The configuration file with keys of its sections replaced (None: taken out)."""
    doc = yaml.safe_load(path.read_text())
    for name, keys in sections.items():
        section = {**doc.get(name, {}), **keys}
        doc[name] = {k: v for k, v in section.items() if v is not None}
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def _refused(path, out, capsys):
    """The text of ``kelp info`` and of the run, which must be one; no output exists."""
    assert cli_main(["info", str(path)]) == 1
    told = capsys.readouterr().err.strip().splitlines()[-1]
    with pytest.raises(ValueError) as err:
        run_tracking(load_config(str(path)))
    assert told == f"error: {err.value}"
    assert not out.exists()
    return str(err.value)


@pytest.mark.parametrize("modules", [None, {"sinker": {"w": 1e-3}}])
def test_info_refuses_a_field_without_dt(tmp_path, capsys, sinker, modules):
    """One record and no ``numerics.dt``: the step is unknown, the refusal the same."""
    pytest.importorskip("healpy")
    from tests.test_healpix_3d import _store_3d
    from tests.test_healpix_reader import LEVELS_M

    store = tmp_path / "hp.nc"
    with xr.open_dataset(_store_3d(tmp_path, name="three.nc")) as ds:
        ds.isel(time=[0]).to_netcdf(store)
    (tmp_path / "seeds.dat").write_text("0.0 0.0 10.0\n")
    doc = {"mode": {"Fdrift2D": False, "Fdrift3D": True},
           "mesh": {"type": "healpix", "meshpath": str(store), "levels": list(LEVELS_M)},
           "numerics": {"uv_interp": "barycentric", "diffusion": FIELD},
           "data": {"ncinput": str(store), "inicloud": str(tmp_path / "seeds.dat"),
                    "output_path": str(tmp_path / "out.nc"), "time_averaging": "instant"},
           "time": {"n_steps": 1}, **({"modules": modules} if modules else {})}
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(doc))
    assert _refused(path, tmp_path / "out.nc", capsys) == NO_FIELD


def test_info_refuses_the_kick_in_2d(tmp_path, capsys):
    text = ("diffusion.az_enabled requires 3-D tracking (mode.Fdrift3D: true): the vertical Az "
            "kick is meaningless in 2-D")
    mesh, data = cr.zlevel_case(tmp_path, n_time=3)
    path = cr.config(tmp_path, mesh, data, diffusion=CONST, n_steps=1, seeds=[(5.0, 5.0, 0.0)],
                     mode={"Fdrift2D": True, "Fdrift3D": False})
    assert _refused(path, tmp_path / "out.nc", capsys) == text


def test_info_refuses_the_kick_in_2d_on_cell_sides(tmp_path, capsys):
    from tests.test_nemo_cgrid import D, _faces, _grid, _write
    (flon, flat), _ = _grid(6, 6)
    grid_t, mask = _write(tmp_path, 6, 6, 0.0, np.ones((6, 6)),
                          *_faces(flon, flat, np.ones((6, 6)), vx=0.1, vy=0.0))
    (tmp_path / "seeds.dat").write_text(f"{2.5 * D} {2.5 * D}\n")
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump({
        "mode": {"Fdrift2D": True, "Fdrift3D": False},
        "mesh": {"type": "nemo", "meshpath": str(mask), "nemo_grid": "cgrid"},
        "numerics": {"dt": 3600.0, "diffusion": CONST},
        "data": {"ncinput": str(grid_t), "inicloud": str(tmp_path / "seeds.dat"),
                 "output_path": str(tmp_path / "out.nc"), "time_averaging": "instant"},
        "time": {"n_steps": 1}}))
    assert "requires 3-D tracking" in _refused(path, tmp_path / "out.nc", capsys)


# -- the starting records -----------------------------------------------------------------------

def _clock_records(config, ds):
    """The first record of every realization as the preflight of a run gets it."""
    times, start, sim, n_steps = run_clock_start(config, ds, dt=600.0)
    n = ds.sizes["time"]
    on = config.time.on_exhausted
    starts = _realization_starts(start, sim, num_runs=config.time.num_runs,
                                 run_interval=config.time.run_interval, file_times=times,
                                 n_time_total=n, on_exhausted=on, dt=600.0, cyc=None)
    return [preflight.preflight_clock(
        temporal_interp=config.numerics.temporal_interp, sim_time_start=t, start_idx=i,
        file_times=times, n_time_total=n, n_steps=n_steps, dt=600.0,
        time_dir=config.mode.time_dir, on_exhausted=on, cycle=None)[0] for i, t in starts]


@pytest.mark.parametrize("dt", [600.0, None])
@pytest.mark.parametrize("time_,time_dir,want", [
    (dict(start_time_idx=1, n_steps=2, num_runs=3, run_interval=1), 1.0, [1, 2, 3]),
    (dict(start_time_idx=1, n_steps=2, num_runs=3, run_interval=2, on_exhausted="cycle"), 1.0,
     [1, 3]),
    (dict(start_time_idx=1, n_steps=2, num_runs=3, run_interval=2), 1.0, [1, 3]),
    (dict(start_date="2000-01-02T12:00", duration_days=0.5, num_runs=2, run_interval=1), 1.0,
     [1, 2]),
    (dict(start_time_idx=0, end_time_idx=3), -1.0, [3]),
])
def test_the_start_records(dt, time_, time_dir, want):
    """One record per realization, as the preflight of the run finds them, with or without a
    step.  Mutant: the first realization alone -> red."""
    ds = xr.Dataset(coords={"time": np.datetime64("2000-01-01", "ns")
                            + np.arange(4) * np.timedelta64(1, "D")})
    config = AppConfig(mode=ModeConfig(time_dir=time_dir), time=TimeConfig(**time_),
                       data=DataConfig(time_averaging="instant"),
                       numerics=NumericsConfig(dt=dt, temporal_interp=True))
    assert start_records(config, ds) == want
    assert list(dict.fromkeys(_clock_records(config, ds))) == want


# -- the reader's hook --------------------------------------------------------------------------

class _Hook:
    """Stands for ``Fesom2Reader.check_var_az``: notes its calls, refuses record ``bad``."""

    def __init__(self, monkeypatch, bad=None):
        self.calls, self.bad = [], bad
        monkeypatch.setattr(get_reader("fesom2"), "check_var_az", staticmethod(self),
                            raising=False)

    def __call__(self, mesh, ds, var_az, records):
        assert mesh.n_nodes and var_az in ds
        self.calls.append((var_az, list(records)))
        if self.bad in records:
            raise ValueError(f"no value in record {self.bad}")


def _field_run(tmp_path, *, modules=None, diffusion=FIELD, with_av=True, **time_):
    mesh, data = cr.zlevel_case(tmp_path, n_time=4, with_av=with_av)
    return cr.config(tmp_path, mesh, data, diffusion=diffusion, n_steps=1, modules=modules,
                     time_=time_)


def test_the_hook_comes_before_everything(tmp_path, monkeypatch, capsys, sinker):
    """A starting record of a later realization the reader refuses stops the run, ``kelp info``
    and ``FlowSampler`` before the modules' preflight and before any output.
    Mutant: the check after the modules' preflight -> red."""
    from kelp.statistics import FlowSampler
    path = _field_run(tmp_path, modules={"sinker": {"w": 1e-3}}, num_runs=2, run_interval=1)
    hook = _Hook(monkeypatch, bad=1)
    built = []
    build = preflight.build_context
    monkeypatch.setattr(preflight, "build_context",
                        lambda *a, **kw: built.append(1) or build(*a, **kw))
    files = sorted(tmp_path.iterdir())
    assert _refused(path, tmp_path / "out.nc", capsys) == "no value in record 1"
    first = str(xr.open_dataset(tmp_path / "data.nc").time.values[0])[:19]
    with pytest.raises(ValueError, match="^no value in record 1$"):
        FlowSampler(str(_change(path, time={"start_date": first, "start_time_idx": None})))
    assert hook.calls == [("Av", [0, 1])] * 3
    assert built == [] and sorted(tmp_path.iterdir()) == files


def test_the_start_as_the_run_reads_the_time_axis(tmp_path, monkeypatch):
    """A start between two records needs the time interpolation, which the call of the run may
    switch on over its configuration."""
    path = _field_run(tmp_path)
    times = xr.open_dataset(tmp_path / "data.nc").time.values
    between = str(times[1] + (times[2] - times[1]) / 2)[:19]
    _change(path, time={"start_date": between, "start_time_idx": None},
            numerics={"temporal_interp": False, "dt": 1800.0})
    hook = _Hook(monkeypatch)
    config = load_config(str(path))
    run_tracking(config, temporal_interp=True)
    assert hook.calls == [("Av", [1])] and config.numerics.temporal_interp is False


@pytest.mark.parametrize("off", [{"az_enabled": False}, {"az_enabled": False, "enabled": False}])
def test_no_kick_reads_nothing(tmp_path, monkeypatch, off):
    """A field that is named but not used is not looked for, neither in the file nor by the
    reader."""
    path = _field_run(tmp_path, diffusion={**FIELD, **off}, with_av=False)
    hook = _Hook(monkeypatch)
    assert cli_main(["info", str(path)]) == 0
    run_tracking(load_config(str(path)))
    assert hook.calls == [] and (tmp_path / "out.nc").exists()


def test_a_field_that_is_not_there(tmp_path, monkeypatch, capsys):
    path = _field_run(tmp_path, with_av=False)
    hook = _Hook(monkeypatch)
    assert _refused(path, tmp_path / "out.nc", capsys).startswith(
        "diffusion.var_az='Av' not found in the dataset (variables: [")
    assert hook.calls == []


def test_a_field_on_the_mid_layers(tmp_path, capsys):
    path = _field_run(tmp_path)
    with xr.open_dataset(tmp_path / "data.nc") as ds:
        ds = ds.load()
    ds["Av"] = ds["Av"].isel(nz=slice(0, -1)).rename(nz="nz1")
    (tmp_path / "data.nc").unlink()
    ds.to_netcdf(tmp_path / "data.nc")
    assert _refused(path, tmp_path / "out.nc", capsys) == (
        "diffusion.var_az='Av' lives on the mid-layers — Az must be interface-based (dim nz, "
        "same layout as w)")
