"""Spatially varying horizontal diffusion (``numerics.diffusion.scheme`` em or
m1) is 2-D only: a configured 3-D run and ``kelp info`` refuse it before any
output exists, with one message naming the keys; the 3-D uniform scheme still
runs, and 2-D runs are unchanged.

The data are the synthetic z-level case of ``tests/_column_runs`` (a 5 x 5
node FESOM2 mesh in ``tmp_path``) with constant ``Kh_zonal`` /
``Kh_meridional`` fields added.
"""
from __future__ import annotations

from pathlib import Path

import netCDF4 as nc
import pytest

from kelp.cli.main import main
from kelp.core.config import DiffusionConfig, ModeConfig, load_config
from kelp.tracking import run_tracking
from tests import _column_runs as cr

#: the files a refused run leaves in its folder: the inputs only
_INPUTS = {"config.yaml", "seeds.dat"}
#: a statistics section, so a refused run could also have left a store
_STATISTICS = {"grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
               "items": [{"name": "c", "type": "counts", "grid": "g", "by": ["cell"]}]}


def _case(tmp_path: Path):
    mesh, data = cr.zlevel_case(tmp_path / "fixture")
    with nc.Dataset(data, "a") as f:
        for name in ("Kh_zonal", "Kh_meridional"):
            f.createVariable(name, "f8", ("time", "nod2"))[:] = 1.0
    return mesh, data


def _config(workdir: Path, mesh, data, integrator: str, diffusion: dict, **kw) -> Path:
    return cr.config(workdir, mesh, data, integrator=integrator, diffusion=diffusion,
                     n_steps=3, numerics={"dt": 600.0, "resume": "auto"}, **kw)


#: (integrator, composition) of every em / m1 run the resolution accepts
_ACCEPTED = [("euler", "combined"), ("rk2", "split_rk"), ("rk4", "split_rk")]


def _refused_case(tmp_path, scheme, integrator, composition):
    mesh, data = _case(tmp_path)
    diffusion = {"enabled": True, "scheme": scheme, "composition": composition}
    work = tmp_path / "run"
    return work, _config(work, mesh, data, integrator, diffusion, statistics=_STATISTICS)


def _check_message(msg, scheme, integrator, composition):
    assert msg.startswith(f"numerics.diffusion.scheme {scheme!r}"), msg
    for key in ("mode.Fdrift3D", "numerics.diffusion.composition", "scheme: uniform"):
        assert key in msg, key
    assert f"integrator {integrator!r}" in msg
    assert f"composition {composition!r}" in msg


@pytest.mark.parametrize("scheme", ["em", "m1"])
@pytest.mark.parametrize("integrator,composition", _ACCEPTED)
def test_3d_spatial_kh_refused_by_run_before_any_output(tmp_path, scheme, integrator,
                                                        composition):
    work, cfg = _refused_case(tmp_path, scheme, integrator, composition)
    with pytest.raises(ValueError) as exc:
        run_tracking(load_config(str(cfg)))
    _check_message(str(exc.value), scheme, integrator, composition)
    # nothing written: no trajectory, restart or statistics store
    assert {p.name for p in work.iterdir()} == _INPUTS


@pytest.mark.parametrize("scheme", ["em", "m1"])
@pytest.mark.parametrize("integrator,composition", _ACCEPTED)
def test_3d_spatial_kh_refused_by_info(tmp_path, capsys, scheme, integrator, composition):
    work, cfg = _refused_case(tmp_path, scheme, integrator, composition)
    capsys.readouterr()
    assert main(["info", str(cfg)]) == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err
    line = [ln for ln in err.splitlines() if ln.startswith("error: ")]
    assert len(line) == 1, err
    _check_message(line[0][len("error: "):], scheme, integrator, composition)
    assert {p.name for p in work.iterdir()} == _INPUTS


def test_3d_uniform_diffusion_still_runs(tmp_path, capsys):
    mesh, data = _case(tmp_path)
    diffusion = {"enabled": True, "scheme": "uniform", "kh_zonal": 1.0, "kh_meridional": 1.0,
                 "az_enabled": True, "az_const": 1e-4}
    cfg = _config(tmp_path / "run", mesh, data, "rk4", diffusion)
    assert main(["info", str(cfg)]) == 0
    run_tracking(load_config(str(cfg)))
    assert (tmp_path / "run" / "out.nc").exists()


def test_composition_refused_by_info_as_by_the_run(tmp_path, capsys):
    """``uniform`` with ``split_rk``: ``kelp info`` gives the run's refusal and exit code 1.

    Mutant: ``kelp info`` without the composition rules -> red (exit code 0)."""
    mesh, data = _case(tmp_path)
    work = tmp_path / "run"
    cfg = _config(work, mesh, data, "rk2", {"enabled": True, "scheme": "uniform",
                                            "kh_zonal": 1.0, "kh_meridional": 1.0,
                                            "composition": "split_rk"})
    with pytest.raises(NotImplementedError) as exc:
        run_tracking(load_config(str(cfg)))
    capsys.readouterr()
    assert main(["info", str(cfg)]) == 1
    assert f"error: {exc.value}" in capsys.readouterr().err
    assert {p.name for p in work.iterdir()} == _INPUTS


def test_helper_refuses_exactly_3d_spatial_kh():
    """The refusal is the set the 3-D integrator rejects: em / m1 in 3-D;
    never in 2-D, never with the uniform scheme or diffusion off."""
    from kelp.core.config import diffusion_3d_refusal
    three, two = ModeConfig(Fdrift2D=False, Fdrift3D=True), ModeConfig()
    for scheme in ("em", "m1"):
        d = DiffusionConfig(enabled=True, scheme=scheme, composition="split_rk")
        assert diffusion_3d_refusal(d, "rk4", three) is not None
        assert diffusion_3d_refusal(d, "rk4", two) is None
        off = DiffusionConfig(enabled=False, scheme=scheme)
        assert diffusion_3d_refusal(off, "euler", three) is None
    uniform = DiffusionConfig(enabled=True, scheme="uniform", kh_zonal=1.0, kh_meridional=1.0)
    for integrator in ("euler", "rk2", "rk4"):
        assert diffusion_3d_refusal(uniform, integrator, three) is None


def test_a_vertical_diffusivity_that_is_not_used_warns():
    """``az_const`` or ``var_az`` without ``az_enabled`` gives no mixing; one warning says so.
    Mutant: ``az_const`` alone looked at."""
    import warnings

    for keys, name in (({"az_const": 0.01}, "az_const = 0.01"), ({"var_az": "AKs"}, "var_az = AKs"),
                       ({"az_const": 0.01, "var_az": "AKs"}, "var_az = AKs")):
        with pytest.warns(UserWarning) as told:
            DiffusionConfig(enabled=True, **keys)
        text, = (str(w.message) for w in told)
        assert text.startswith(f"numerics.diffusion.{name} is not used: az_enabled is false")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DiffusionConfig(enabled=True, az_enabled=True, az_const=0.01)
        DiffusionConfig(enabled=True, kh_zonal=10.0, kh_meridional=10.0)
        DiffusionConfig(enabled=True, az_enabled=True, var_az="AKs")
        DiffusionConfig(az_const=0.01)                # the whole block is off
