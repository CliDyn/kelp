"""Test physics kernels for the two driven hooks and the vertical column step.

``init_w``, ``init_w_column``, ``init_w_draw`` and ``init_w_lognormal`` give a
particle its own vertical speed: a run constant, a column of the seed file, the
constant times a uniform draw, or a lognormal draw around a median, the draws
keyed by the particle's release step.  ``w_term`` is
that speed as a term of the vertical velocity, positive down and reversed
in a backward run.

``echo_float`` and ``echo_uint`` return one input of the ``init_particles``
hook as a float: the second for the unsigned 64-bit inputs (``pid``,
``release_g``, ``g``, ``seed``, ``real_id``, ``module_id``), as ``x + 0.0``
because a kernel calls no builtin.  ``echo_term`` is a linear combination of
every input of the ``vertical_velocity`` hook with its own coefficient.
"""
from kelp.api import ops


def init_w(w):
    """The run constant ``w`` (m/s, positive down)."""
    return w


def init_w_column(value):
    """The value of a seed-file column (m/s, positive down)."""
    return value


def init_w_draw(w, seed, real_id, pid, release_g, module_id):
    """``w`` times a uniform draw in ``[0, 1)`` of the stream 0 of the module, keyed by the release step."""
    return w * ops.rng_uniform01(seed, real_id, pid, release_g, ops.comp_code(0, 0, module_id))


def init_w_lognormal(median, sigma_ln, seed, real_id, pid, release_g, module_id):
    """A lognormal speed (m/s, positive down): ``median`` times ``exp(sigma_ln * xi)`` with the
    normal ``xi`` of the stream 0 of the module, keyed by the release step."""
    return median * ops.exp(sigma_ln * ops.rng_normal(seed, real_id, pid, release_g,
                                                      ops.comp_code(0, 0, module_id)))


def w_term(w_col, time_dir):
    """The particle's speed as a term of the vertical velocity (m/s, positive down)."""
    return w_col * time_dir


def echo_float(x):
    """A float input as it is."""
    return x


def echo_uint(x):
    """An unsigned 64-bit input as a float."""
    return x + 0.0


def echo_term(t, age, dt, time_dir, lon, lat, z_refl, dt_sub, sub_step, z_top, z_bot,
              c_t, c_age, c_dt, c_time_dir, c_lon, c_lat, c_z_refl, c_dt_sub, c_sub_step,
              c_z_top, c_z_bot):
    """Every input of the vertical velocity hook times its own coefficient, summed left to right."""
    return (c_t * t + c_age * age + c_dt * dt + c_time_dir * time_dir + c_lon * lon + c_lat * lat
            + c_z_refl * z_refl + c_dt_sub * dt_sub + c_sub_step * sub_step + c_z_top * z_top
            + c_z_bot * z_bot)


KERNEL_FUNCTIONS = (init_w, init_w_column, init_w_draw, init_w_lognormal, w_term, echo_float,
                    echo_uint, echo_term)
