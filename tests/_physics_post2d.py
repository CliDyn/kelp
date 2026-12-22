"""Test physics kernels of ``post_step`` kernels that write properties (2-D runs).

Every kernel proposes no change (status 0, reason 0) and writes properties
after its two codes, some under a write mask:

- ``post_count(g, n_seen)``: ``n_seen + 1`` (written everywhere), ``g + 1``
  (the first step the kernel ran in, counted from 1) and the mask
  ``n_seen == 0`` for it; ``post_count_all(g, n_seen)``: the same two values
  without the mask;
- ``post_geo(lon_geo, lat_geo)``: the geographic position of the particle;
- ``post_calendar(cal_md0, cal_md, cal_dyear)``: the three calendar inputs;
- ``post_value(x)``: the input ``x`` with the mask 1 (written everywhere the
  kernel runs);
- ``post_depth(depth_nn, ice_conc, coastal)``: the depth of the nearest node
  and two of the pure-ice inputs.
"""
from kelp.api import ops


def post_count(g, n_seen):
    """Codes 0, 0; ``n_seen + 1``; ``g + 1`` under the mask ``n_seen == 0``."""
    return (0, 0, n_seen + 1.0, g + 1.0, ops.select(n_seen == 0.0, 1.0, 0.0))


def post_geo(lon_geo, lat_geo):
    """Codes 0, 0; the geographic longitude and latitude."""
    return (0, 0, lon_geo + 0.0, lat_geo + 0.0)


def post_calendar(cal_md0, cal_md, cal_dyear):
    """Codes 0, 0; the calendar inputs of the step."""
    return (0, 0, cal_md0 + 0.0, cal_md + 0.0, cal_dyear + 0.0)


def post_value(x):
    """Codes 0, 0; ``x`` under the mask 1."""
    return (0, 0, x + 0.0, 1.0)


def post_depth(depth_nn, ice_conc, coastal):
    """Codes 0, 0; the nearest node's depth, the concentration and the coastal flag."""
    return (0, 0, depth_nn + 0.0, ice_conc + 0.0, coastal + 0.0)


def post_count_all(g, n_seen):
    """Codes 0, 0; ``n_seen + 1`` and ``g + 1``, both without a mask."""
    return (0, 0, n_seen + 1.0, g + 1.0)
