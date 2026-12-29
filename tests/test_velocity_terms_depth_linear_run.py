"""A configured run with ``mode.uv_vertical: linear`` and a module that adds a velocity: the path is
that of a plain-Python calculation, with the current read at the depth of each stage.

Red when the refusal of depth-linear ``u``, ``v`` returns, and when the terms take the current of the
layer.  Only synthetic files in ``tmp_path``.
"""
from __future__ import annotations

import pytest

from kelp.core.geometry import wrap_lon
from kelp.engine import registry
from kelp.tracking import run_tracking
from kelp.writers import load_trajectories
from tests import test_uv_vertical_elements_run as run_case
from tests._stage_probe import StageProbe
from tests.test_integrators_depth_linear import HAND

DU, DV = 0.02, -0.01            # the added velocity (m/s)
METRES = 111120.0


@pytest.mark.parametrize("integrator, extra", [("rk2", {}), ("rk4", {"prefetch_size": 3})])
def test_a_run_with_an_added_velocity(tmp_path, monkeypatch, capsys, integrator, extra):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "generated"))
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(StageProbe)
    cfg = run_case._cfg(run_case._env(tmp_path), integrator=integrator, **extra)
    cfg.modules = {"stage_probe": {"const_u": DU, "const_v": DV}}
    run_tracking(cfg)
    assert "family unfused" in capsys.readouterr().out
    got = load_trajectories(cfg.data.output_path)
    for i, (lon, lat, z) in enumerate(run_case.SEEDS):
        for s in range(run_case.N_STEPS):
            def current(k, x, y, depth):
                u, v = run_case._hand_uv(x, y, depth, s + run_case.STAGE_C[integrator][k])
                return u + DU, v + DV
            dlon, dlat, _ = HAND[integrator](lon, lat, z, run_case.DT, 1.0, 0.0, current)
            lon, lat = float(wrap_lon(lon + dlon)), lat + dlat
            assert abs(got["lon"][i, s] - lon) * METRES < 1e-6
            assert abs(got["lat"][i, s] - lat) * METRES < 1e-6
