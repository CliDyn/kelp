"""Statistical validation of the diel vertical migration module with a constant ``A_z`` (slow).

A configured run (``run_tracking`` on a YAML config written into ``tmp_path``) on the flat
one-column case of ``tests/_column_mesh.py`` with no flow: 20 000 particles released uniformly
in the night band of ``solar_switch`` at 60° N, 5° E from 2009-05-01 00:00 UTC, swimming at
5 mm/s between a night band [0, 20] m and a day band [40, 60] m of a closed 100 m column,
kicked with ``A_z = 1e-2`` m²/s (reflected at the surface and the bed, swimming after the
reflection), ``dt = 10 s`` for 36 h.  The fraction of particles inside the active band at the
10-min records nearest local solar noon, midnight and the next noon is compared with a
fine-grid Eulerian finite-volume solution of ``∂c/∂t = -∂(wc)/∂z + A_z ∂²c/∂z²`` (zero flux at
both ends, Richardson-extrapolated from two grids), within 4 binomial standard errors plus the
measured ``O(dt_sub)`` bias of the explicit scheme at 10 s (0.004).

About 20 000 particles × 12 960 steps: run in the slow tier (``-m slow``) only.  Only
synthetic data written into ``tmp_path``.  The test names in its docstring the mutant of the
source that turns it red.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from kelp.core.config import load_config
from tests import _column_mesh as cm

LON, LAT = 5.0, 60.0
NIGHT, DAY = (0.0, 20.0), (40.0, 60.0)
DT = 10.0
#: the sample records (s after 2009-05-01 00:00 UTC: 11:40, 23:40, 11:40 of the next day), the
#: active band there, the Eulerian fraction and its tolerance
SAMPLES = [(42000.0, DAY, 0.8333, 0.0145), (85200.0, NIGHT, 0.8700, 0.0135),
           (128400.0, DAY, 0.8333, 0.0145)]
EPS_EDGE = 1.0e-6


@pytest.fixture(autouse=True)
def generated(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))


def band_fractions(tmp_path, *, n_particles: int, hours: float, seed: int = 20261213):
    """Run the case with ``n_particles`` for ``hours``; ``{sample time: fraction inside the
    active band}`` for every sample the run reaches, and the run's ``column_n_sub``."""
    import xarray as xr
    from kelp.tracking import run_tracking
    rng = np.random.default_rng(seed)
    z0 = rng.uniform(NIGHT[0], NIGHT[1], n_particles)
    n_steps = int(round(hours * 3600.0 / DT))
    mesh, data = cm.column_files(tmp_path / "data", [float(z) for z in range(0, 101, 10)],
                                 n_time=int(hours) + 3, center=(LON - 0.05, LAT + 0.05),
                                 t0="2009-05-01 00:00:00")
    modules = {"dvm": {"rule": "solar_switch", "w_down": 5.0e-3, "day_band": list(DAY),
                       "night_band": list(NIGHT)}}
    cfg = cm.column_config(tmp_path / "run", mesh, data, [(LON, LAT, float(z)) for z in z0],
                           dt=DT, n_steps=n_steps, modules=modules,
                           diffusion={"enabled": True, "az_enabled": True, "az_const": 1.0e-2,
                                      "seed": 7},
                           numerics={"output_freq": 60})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(load_config(str(cfg)))
    out = {}
    with xr.open_dataset(str(tmp_path / "run" / "out.nc"), decode_times=False) as ds:
        times = np.asarray(ds["time"].values)
        n_sub = int(ds.attrs["column_n_sub"])
        for t, band, _, _ in SAMPLES:
            hit = np.flatnonzero(times == t)
            if hit.size:
                z = np.asarray(ds["z"].isel(time=int(hit[0])).values)
                out[t] = float(np.mean((z >= band[0] - EPS_EDGE) & (z <= band[1] + EPS_EDGE)))
    return out, n_sub


@pytest.mark.slow
def test_constant_az_band_fraction(tmp_path):
    """20 000 particles, 36 h: the fraction inside the active band is 0.8333 ± 0.0145 at
    11:40 UTC (day band), 0.8700 ± 0.0135 at 23:40 (night band) and 0.8333 ± 0.0145 at 11:40
    of the next day, with one sub-step of 10 s.

    Mutant: the kick without its factor 2 (``sqrt(az·dt_sub)·xi``: half the diffusivity) ->
    red (the day-band fraction rises towards 20/(20 + 2·1 m) = 0.909)."""
    got, n_sub = band_fractions(tmp_path, n_particles=20_000, hours=36.0)
    assert n_sub == 1
    assert sorted(got) == [t for t, _, _, _ in SAMPLES]
    for t, _, want, tol in SAMPLES:
        assert abs(got[t] - want) <= tol, (t, got[t], want, tol)
