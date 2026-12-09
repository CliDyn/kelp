"""Hand-driven particle track helpers for in-run statistics tests.

Provides :func:`drive` (steps a statistics set along explicit post-hook
positions and statuses, applying release activation before each step) and
:data:`REGIONS_SECTION` (a minimal grid + boxes section for ``regions`` tests).
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from kelp.core.particles import ParticleStatus

_ALIVE = int(ParticleStatus.ALIVE)
_NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)


def drive(stats, init, track: Sequence[Tuple[Any, Any, Any]], *,
          z: Optional[Sequence[Any]] = None, start_step: int = 0) -> None:
    """Drive ``stats.update`` along ``track`` starting from ``init``.

    Parameters
    ----------
    stats : StatisticsSet
        An already begun statistics set.
    init : ParticleState
        Initial state before step ``start_step``.
    track : sequence of (lon, lat, status)
        One entry per step, giving the **post-hook** positions and statuses.
        The pre-step state of step ``g`` is the post-hook state of step
        ``g - 1`` (``init`` at the first step) with ``NOT_RELEASED`` turned
        to ``ALIVE`` where ``g >= release_step``.
    z : sequence of array_like, optional
        Post-hook depths per step (default: keep the state's ``z``).
    start_step : int, optional
        Global step index of ``track[0]`` (default 0).
    """
    cur = init
    for k, (lon, lat, status) in enumerate(track):
        g = int(start_step) + k
        prev = cur
        not_rel = prev.status == _NOT_RELEASED
        if not_rel.any():
            r = (prev.release_step if prev.release_step is not None
                 else np.zeros(prev.n_particles, dtype=np.int32))
            act = not_rel & (g >= r)
            if act.any():
                prev = prev.replace(
                    status=np.where(act, _ALIVE, prev.status).astype(prev.status.dtype))
        kw: Dict[str, Any] = {
            "lon": np.asarray(lon, dtype=np.float64),
            "lat": np.asarray(lat, dtype=np.float64),
            "status": np.asarray(status, dtype=prev.status.dtype),
        }
        if z is not None:
            kw["z"] = np.asarray(z[k], dtype=np.float64)
        state = prev.replace(**kw)
        stats.update(prev, state, g)
        cur = state


def REGIONS_SECTION(**item_keys: Any) -> Dict[str, Any]:
    """A minimal statistics section with grid ``g``, labels ``sectors`` (A, B),
    labels ``gates`` (west) and one ``regions`` item ``meander``.

    ``**item_keys`` are merged into the item dict; passing a key with value
    ``None`` omits it (for example ``source_labels=None`` exercises the
    default source layer).
    """
    item: Dict[str, Any] = {
        "name": "meander",
        "type": "regions",
        "labels": "sectors",
        "source_labels": "gates",
    }
    for k, v in item_keys.items():
        if v is None:
            item.pop(k, None)
        else:
            item[k] = v
    return {
        "grids": {
            "g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}},
        },
        "labels": {
            "sectors": {
                "grid": "g",
                "boxes": {
                    "A": [4.0, 5.0, 3.0, 7.0],
                    "B": [5.0, 6.0, 3.0, 7.0],
                },
            },
            "gates": {
                "grid": "g",
                "boxes": {
                    "west": [3.5, 4.0, 3.0, 7.0],
                },
            },
        },
        "items": [item],
    }


def antimeridian_case(tmp_path, n_time: int = 6):
    """Unrotated synthetic FESOM2 2-D case centred at (180 E, 5 N).

    Built from :func:`tests.test_rotated_frame._midlat_fesom2_files` with
    constant 1 m s-1 eastward flow and hourly records.  A particle released at
    (179.95 E, 5.0 N) crosses 180 degrees during step 1.
    """
    from kelp.core.config import MeshConfig, ModeConfig
    from kelp.readers import get_reader
    from tests import _stats_synth as synth
    from tests.test_rotated_frame import _midlat_fesom2_files

    mp, dp, _lon, _lat = _midlat_fesom2_files(
        tmp_path, tag="am", lat_centre=5.0, lon_centre=180.0, n_time=n_time)
    reader = get_reader("fesom2")
    mesh = reader.load_mesh(MeshConfig(type="fesom2", meshpath=str(mp)))
    mode = ModeConfig(Fdrift2D=True, Fdrift3D=False)
    ds = reader.open_dataset(str(dp), mode_cfg=mode)
    times = np.arange(n_time, dtype=np.float64) * 3600.0
    return synth.Case(mesh=mesh, ds=ds, reader=reader, mode=mode,
                      file_times=times, file_dt=3600.0)
