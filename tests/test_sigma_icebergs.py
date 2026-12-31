"""Icebergs on sigma layers (``mesh.type: fvcom`` and ``fesomc``).

A berg of the draft ``D`` feels the mean of the water over ``D``.  On sigma layers these are the layers of
the column at the berg down to the share ``D / H`` of its water, ``H`` the depth of the bed and the
elevation there.  The first test writes one flow on sigma layers and on z-levels, which are the same over a
flat bed at rest; the others have a slope and a tide, and the answer is worked out here.
Each test names the change of the source (mutant) that turns it red."""
from __future__ import annotations

import numpy as np
import pytest

from kelp.cli.main import main as kelp
from tests import _iceberg_case as ic
from tests import _surface_drift_synth as sd
from tests._fvcom_files import DT, M, SIGLEV, Case, write, write_fesomc
from tests.test_sigma_modules import AREA, T0, U, _run, generated, twins  # noqa: F401  (fixtures)

#: bergs that neither melt nor follow the ice
STILL = {"decay": False, "lock": False, "boundaries_as_coast": True}
RATIO = ic.RATIO


def _wind(folder, u=0.0, v=0.0):
    sd.wind_file(folder / "calm.nc", T0 + 3 * DT * np.arange(6), u, v, **AREA)
    return {"atmos": sd.stream(folder / "calm.nc", sd.WIND_ROLES)}


def _mean(values, shares, part):
    """The mean of the layer ``values`` between the ``shares`` (0 at the surface) over ``[0, part]``."""
    top, low = shares[:-1], np.minimum(shares[1:], part)
    return float((np.maximum(low - top, 0.0) * values).sum() / part)


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
@pytest.mark.parametrize("berg", [
    {"slip_ref": "keel", "basal_level": "keel", "side_melt": "merino2016"},
    {"slip_ref": "current", "basal_law": "three_equation", "side_melt": "rackow2017"}],
    ids=["layer_at_the_keel", "three_equations"])
def test_the_bergs_of_z_levels(twins, tmp_path, berg):
    """Drafts from half a layer to nearly the whole depth, one berg on the bed: position, sizes and melt.
    Mutants: a berg aground sampled at the bed; the depth of the keel given as metres to the shares; the
    scalar taken in the layer of another depth."""
    folder = twins["folder"]
    waves = {"atmos": sd.stream(folder / "wind.nc", sd.WIND_ROLES)}
    sizes = [(0.040, 0.030, d / RATIO) for d in (2.0, 9.0, 23.0, 38.0, 44.0)]
    seeds = [ic.row(x, y, 90.0, 60.0, h) for x, y, h in sizes]
    module = {"iceberg": {**ic.SIZE_COLUMNS, "temp_var": "temp", "salt_var": "salt", "atmos_stream": "atmos",
                          "lock": False, "boundaries_as_coast": True, "mass_quantum_kg": 1.0, "capsize": False,
                          **berg}}
    got = {kind: _run(tmp_path, kind + "_out", kind, *twins[kind], seeds, module, streams=waves,
                      sample_interp="barycentric") for kind in ("fvcom", "fesom2")}
    a, b = got["fvcom"], got["fesom2"]
    assert (a["status"][:4] == ic.SURFACED).all() and (a["status"][4] == ic.SETTLED).all()
    assert (b["berg_melt_side"][:, -1] > 0).all() and np.ptp(b["berg_melt_basal"][:4, -1]) > 0
    np.testing.assert_array_equal(a["status"], b["status"])
    for name in ("lon", "lat"):
        np.testing.assert_allclose(a[name], b[name], rtol=0, atol=1e-9)
    for name in ("berg_length", "berg_width", "berg_thickness", "berg_draft"):
        np.testing.assert_allclose(a[name], b[name], rtol=1e-9)
    for name in ic.MELTS:
        np.testing.assert_allclose(a[name], b[name], rtol=0, atol=1)


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
@pytest.mark.parametrize("kind", ["fvcom", "fesomc", "levels_per_node"])
def test_the_mean_over_the_draft_on_a_slope(tmp_path, kind):
    """The bed falls to the east and the surface rises with time.  Every step moves a berg by the mean of its
    column at the start of the step: the water there is that of the place and the instant.
    Mutants: the water at rest; the water of the nearest node; the record in place of the instant; the
    first table for every place."""
    per_node = kind == "levels_per_node"
    bed = lambda x, y: 20.0 + 500.0 * x
    zeta = lambda x, y, t: 3.0 * t / DT + 0 * x
    # the lower levels stand higher where the water is deep
    table = lambda h: np.array([0 * h, -0.1 - 0.001 * h, -0.3 - 0.002 * h, -0.6 - 0.003 * h, 0 * h - 1.0])
    speeds = np.array([0.4, 0.2, 0.1, -0.1])
    case = Case(bed=bed, zeta=zeta, siglev=table if per_node else SIGLEV)
    case.u[:] = speeds[None, :, None]
    path = (write_fesomc if kind == "fesomc" else write)(tmp_path / "flow.nc", case)
    drafts = np.array([3.0, 9.0, 15.0, 19.0])
    x0 = np.array([0.021, 0.028, 0.033, 0.046])
    seeds = [ic.row(x, 0.0275, 600.0, 500.0, d / RATIO) for x, d in zip(x0, drafts)]
    module = {"iceberg": {**ic.SIZE_COLUMNS, "atmos_stream": "atmos", **STILL}}
    steps, dt = 15, 600.0
    out = _run(tmp_path, "out", "fesomc" if kind == "fesomc" else "fvcom", path, path, seeds, module, dt=dt, steps=steps,
               integrator="euler", streams=_wind(tmp_path))
    x = x0.copy()
    cos = np.cos(np.radians(0.0275))
    for n in range(steps):
        for i, d in enumerate(drafts):
            h = bed(x[i], 0.0)
            levels = table(np.array([h]))[:, 0] if per_node else SIGLEV
            x[i] += dt * _mean(speeds, -levels, d / (h + 3.0 * n * dt / DT)) / (M * cos)
        np.testing.assert_allclose(out["lon"][:, n], x, rtol=0, atol=2e-9, err_msg=f"step {n}")
    assert (np.abs(out["lon"][:, -1] - x0) * M > 100.0).all()


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
def test_a_berg_aground_under_a_tide(tmp_path):
    """A berg grounds when its draft is larger than the bed of the nearest node and the elevation at the end of
    the step, and floats again.  ``Dmin`` and ``z0b_min`` do not enter.
    Mutant: the depth of the water held at ``Dmin``."""
    tide = lambda x, y, t: 2.0 * np.cos(np.pi * t / (4 * DT)) + 0 * x
    case = Case(bed=lambda x, y: 10.0 + 0 * x, zeta=tide, u=lambda x, y, s, t: 0.05 + 0 * x, n_times=13)
    path = write(tmp_path / "flow.nc", case)
    drafts = np.array([7.0, 9.5, 11.5, 12.5])
    seeds = [ic.row(0.02, 0.01 * (1 + i), 300.0, 200.0, d / RATIO) for i, d in enumerate(drafts)]
    out = _run(tmp_path, "out", "fvcom", path, path, seeds, {"iceberg": {**ic.SIZE_COLUMNS, "atmos_stream": "atmos",
               **STILL}}, dt=600.0, steps=66, streams=_wind(tmp_path), Dmin=9.0, z0b_min=0.5)
    end = (np.arange(66) + 1) * 600.0 / DT
    k = np.minimum(end.astype(int), 11)
    water = 10.0 + (1 - (end - k)) * tide(0.0, 0.0, k * DT) + (end - k) * tide(0.0, 0.0, (k + 1) * DT)
    np.testing.assert_allclose(out["berg_water_depth"], np.broadcast_to(water, (4, 66)), rtol=0, atol=1e-6)
    np.testing.assert_array_equal(out["status"], np.where(drafts[:, None] > water, ic.SETTLED, ic.SURFACED))
    assert (out["z"] == 0.0).all() and list(out["berg_n_refloated"]) == [0, 1, 1, 0]


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
def test_a_surface_run_and_a_cut_column(tmp_path, capsys):
    """A 2-D run takes the current of the top layer.  A column cut by ``mode.max_levels`` ends above the bed,
    and both commands refuse it before the run.
    Mutant: the refusal taken out."""
    case = Case()
    case.u[:] = U[None, :, None]
    path = write(tmp_path / "flow.nc", case)
    seeds, streams = [ic.row(0.03, 0.03, 300.0, 200.0, 9.0)], _wind(tmp_path)
    berg = {**ic.SIZE_COLUMNS, "atmos_stream": "atmos", **STILL}
    flat = {**berg, "current": "surface", "side_melt": "neshyba_josberger1980", "basal_level": "surface",
            "slip_ref": "current"}
    out = _run(tmp_path, "flat", "fvcom", path, path, seeds, {"iceberg": flat}, streams=streams, three_d=False)
    np.testing.assert_allclose((out["lon"][0, -1] - 0.03) * M, U[0] * 12 * 600.0, rtol=1e-6)
    with pytest.raises(ValueError, match="max_levels"):
        _run(tmp_path, "cut", "fvcom", path, path, seeds, {"iceberg": berg}, streams=streams, mode={"max_levels": 3})
    assert kelp(["info", str(tmp_path / "cut.yaml")]) == 1
    assert "max_levels" in capsys.readouterr().err
