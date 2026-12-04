"""Tests for expired status flag attributes and max-age restart metadata."""
from __future__ import annotations

import netCDF4 as nc4
import numpy as np
import pytest

from kelp.core.particles import ParticleStatus, make_state
from kelp.writers import (
    TrajectoryWriter,
    load_restart,
    load_trajectories,
    write_restart_file,
)

# ParticleStatus.EXPIRED (code 5) is defined in core/particles.py; fall back
# to the integer literal when running against a base tree without the enum member.
_EXPIRED = int(getattr(ParticleStatus, "EXPIRED", 5))


def _sample_state(P: int = 3):
    return make_state(np.linspace(5.0, 5.2, P), np.full(P, 50.0))


def _status_attrs(path: str) -> dict:
    """Read raw attributes of the ``status`` variable from NetCDF or Zarr."""
    if path.endswith(".zarr"):
        import zarr

        g = zarr.open_group(path, mode="r")
        return dict(g["status"].attrs)
    with nc4.Dataset(path, "r") as ds:
        sv = ds.variables["status"]
        return {k: sv.getncattr(k) for k in sv.ncattrs()}


@pytest.mark.parametrize("ext", ["nc", "zarr"])
def test_declare_expired_status(tmp_path, ext):
    """Calling ``declare_expired_status`` appends code 5 / ``expired`` to
    ``status`` flag attributes while leaving ``long_name`` and ``coordinates``
    intact; omitting the call leaves the 4-code schema unchanged.

    Red on base source because ``TrajectoryWriter.declare_expired_status``
    does not exist; red on a mutant that omits code 5, omits ``expired``,
    overwrites ``long_name``/``coordinates``, or writes code 5 unconditionally
    at ``open()``.
    """
    if ext == "zarr":
        pytest.importorskip("zarr")

    st = _sample_state()

    # Without declare_expired_status: unchanged 4-code flags.
    plain = str(tmp_path / f"plain.{ext}")
    with TrajectoryWriter(plain, 3) as w:
        w.append(st, 0.0)
    plain_attrs = _status_attrs(plain)
    assert list(plain_attrs["flag_values"]) == [1, 2, 3, 4]
    assert plain_attrs["flag_meanings"] == "alive beached outside not_released"
    assert plain_attrs["long_name"] == "particle status"
    assert plain_attrs["coordinates"] == "lat lon z"

    # With declare_expired_status: 5-code flags, other attrs preserved.
    exp = str(tmp_path / f"expired.{ext}")
    with TrajectoryWriter(exp, 3) as w:
        w.declare_expired_status()
        w.append(st, 0.0)
    exp_attrs = _status_attrs(exp)
    assert list(exp_attrs["flag_values"]) == [1, 2, 3, 4, 5]
    if ext == "nc":
        assert np.asarray(exp_attrs["flag_values"]).dtype == np.int32
    else:
        assert isinstance(exp_attrs["flag_values"], list)
    assert exp_attrs["flag_meanings"] == (
        "alive beached outside not_released expired"
    )
    assert exp_attrs["flag_meanings"].endswith(" expired")
    assert exp_attrs["long_name"] == "particle status"
    assert exp_attrs["coordinates"] == "lat lon z"


def test_declare_expired_status_buffered_zarr_flushes_and_reuse(tmp_path):
    """``declare_expired_status`` works in buffered NetCDF mode, survives
    multiple Zarr chunk flushes, resets on writer reuse across ``open()``s,
    and refuses calls when closed.

    Red on base source because ``declare_expired_status`` does not exist;
    red on a mutant that loses attrs across Zarr resizes or leaks state across
    writer reuse.
    """
    pytest.importorskip("zarr")
    st = _sample_state()

    # Buffered NetCDF (flush_every > 0)
    nc_buf = str(tmp_path / "buf.nc")
    with TrajectoryWriter(nc_buf, 3, flush_every=2) as w:
        w.append(st, 0.0)
        w.declare_expired_status()
        w.append(st, 1.0)
        w.append(st, 2.0)
    buf_attrs = _status_attrs(nc_buf)
    assert list(buf_attrs["flag_values"]) == [1, 2, 3, 4, 5]
    assert np.asarray(buf_attrs["flag_values"]).dtype == np.int32
    assert buf_attrs["flag_meanings"].endswith(" expired")
    assert buf_attrs["long_name"] == "particle status"
    assert buf_attrs["coordinates"] == "lat lon z"

    # Zarr across multiple obs-chunk flushes
    zp = str(tmp_path / "multi.zarr")
    w_z = TrajectoryWriter(zp, 3)
    w_z._backend._obs_chunk = 2
    with w_z:
        w_z.declare_expired_status()
        for k in range(5):
            w_z.append(st, float(k))
    z_attrs = _status_attrs(zp)
    assert z_attrs["flag_values"] == [1, 2, 3, 4, 5]
    assert z_attrs["flag_meanings"].endswith(" expired")
    assert z_attrs["long_name"] == "particle status"
    assert z_attrs["coordinates"] == "lat lon z"

    # Writer reuse: reopen without declare_expired_status resets to 4 codes.
    for name, kw in (("reuse.nc", {}), ("reuse_buf.nc", {"flush_every": 2}),
                     ("reuse.zarr", {})):
        p = str(tmp_path / name)
        w = TrajectoryWriter(p, 3, **kw)
        with w:
            w.declare_expired_status()
            w.append(st, 0.0)
        assert list(_status_attrs(p)["flag_values"]) == [1, 2, 3, 4, 5]
        with w:
            w.append(st, 0.0)
        reused = _status_attrs(p)
        assert list(reused["flag_values"]) == [1, 2, 3, 4]
        assert reused["flag_meanings"] == "alive beached outside not_released"

    # Closed / unopened writer raises RuntimeError.
    for name, kw in (("closed.nc", {}), ("closed_buf.nc", {"flush_every": 2}),
                     ("closed.zarr", {})):
        w = TrajectoryWriter(str(tmp_path / name), 3, **kw)
        with pytest.raises(RuntimeError, match="not open"):
            w.declare_expired_status()
        with w:
            w.append(st, 0.0)
        with pytest.raises(RuntimeError, match="not open"):
            w.declare_expired_status()


def test_restart_file_max_age(tmp_path):
    """``write_restart_file(..., max_age_steps=24)`` stores global attribute
    ``restart_max_age_steps`` and ``load_restart`` returns ``24``; omitting
    the keyword writes no attribute and returns ``None``.

    Red on base source because ``write_restart_file`` lacks ``max_age_steps``
    and ``load_restart`` omits the ``max_age_steps`` key; red on a mutant that
    skips writing the attribute or writes it when ``None``.
    """
    st = _sample_state()

    with_age = str(tmp_path / "r_age.nc")
    write_restart_file(with_age, st, 7, 3, max_age_steps=24)
    loaded = load_restart(with_age)
    assert loaded["max_age_steps"] == 24
    assert type(loaded["max_age_steps"]) is int
    with nc4.Dataset(with_age, "r") as ds:
        assert "restart_max_age_steps" in ds.ncattrs()
        assert int(ds.getncattr("restart_max_age_steps")) == 24

    without_age = str(tmp_path / "r_plain.nc")
    write_restart_file(without_age, st, 7, 3)
    loaded_plain = load_restart(without_age)
    assert loaded_plain["max_age_steps"] is None
    with nc4.Dataset(without_age, "r") as ds:
        assert "restart_max_age_steps" not in ds.ncattrs()


@pytest.mark.parametrize("ext", ["nc", "zarr"])
def test_trajectory_checkpoint_max_age(tmp_path, ext):
    """A trajectory store with global attribute ``max_age_steps`` and an
    embedded checkpoint exposes ``max_age_steps`` through ``load_restart``;
    without the attribute it returns ``None``.

    Red on base source because ``load_restart`` lacks ``max_age_steps``; red
    on a mutant that only inspects ``restart_max_age_steps`` and ignores the
    trajectory store's global ``max_age_steps`` attribute.
    """
    if ext == "zarr":
        pytest.importorskip("zarr")

    st = _sample_state()

    with_age = str(tmp_path / f"ckpt_age.{ext}")
    with TrajectoryWriter(with_age, 3) as w:
        w.set_global_attr("max_age_steps", 24)
        w.append(st, 0.0)
        w.write_checkpoint(st, 7, 3)
    loaded = load_restart(with_age)
    assert loaded["max_age_steps"] == 24
    assert type(loaded["max_age_steps"]) is int

    without_age = str(tmp_path / f"ckpt_plain.{ext}")
    with TrajectoryWriter(without_age, 3) as w:
        w.append(st, 0.0)
        w.write_checkpoint(st, 7, 3)
    assert load_restart(without_age)["max_age_steps"] is None


def test_trajectory_checkpoint_max_age_buffered_and_precedence(tmp_path):
    """Buffered NetCDF checkpoints carry ``max_age_steps``; when both
    ``restart_max_age_steps`` and ``max_age_steps`` exist, the standalone
    attribute wins.

    Red on base source because ``load_restart`` lacks ``max_age_steps``; red
    on a mutant that reverses the attribute lookup order.
    """
    st = _sample_state()
    buf_path = str(tmp_path / "ckpt_buf.nc")
    with TrajectoryWriter(buf_path, 3, flush_every=2) as w:
        w.set_global_attr("max_age_steps", 12)
        w.append(st, 0.0)
        w.write_checkpoint(st, 4, 2)
    assert load_restart(buf_path)["max_age_steps"] == 12

    prec_path = str(tmp_path / "prec.nc")
    write_restart_file(prec_path, st, 4, 2, max_age_steps=24)
    with nc4.Dataset(prec_path, "a") as ds:
        ds.setncattr("max_age_steps", 99)
    assert load_restart(prec_path)["max_age_steps"] == 24


def test_expired_status_round_trip(tmp_path):
    """A state holding statuses ``[1, 5, 4]`` and a ``release_step`` array
    persists across ``write_restart_file`` -> ``load_restart`` and
    through trajectory writers on both backends with status ``5`` preserved.

    Red on base source because ``write_restart_file`` lacks ``max_age_steps``
    and ``load_restart`` lacks ``max_age_steps``; also verifies status code 5
    passes through both checkpoint and trajectory I/O untouched.
    """
    pytest.importorskip("zarr")
    st = _sample_state(3)
    st = st.replace(
        status=np.array(
            [int(ParticleStatus.ALIVE), _EXPIRED, int(ParticleStatus.NOT_RELEASED)],
            dtype=np.int32,
        ),
        release_step=np.array([0, 0, 10], dtype=np.int32),
    )

    p = str(tmp_path / "restart_exp.nc")
    write_restart_file(p, st, 5, 2, max_age_steps=6)
    r = load_restart(p)
    np.testing.assert_array_equal(r["state"].status, [1, 5, 4])
    np.testing.assert_array_equal(r["release_step"], [0, 0, 10])
    np.testing.assert_array_equal(r["state"].release_step, [0, 0, 10])
    assert r["max_age_steps"] == 6

    for ext in ("nc", "zarr"):
        tp = str(tmp_path / f"traj_exp.{ext}")
        with TrajectoryWriter(tp, 3) as w:
            w.declare_expired_status()
            w.set_global_attr("max_age_steps", 6)
            w.append(st, 3600.0)
            w.write_checkpoint(st, 5, 2)
        tr = load_trajectories(tp)
        np.testing.assert_array_equal(tr["status"][:, 0], [1, 5, 4])
        rc = load_restart(tp)
        np.testing.assert_array_equal(rc["state"].status, [1, 5, 4])
        np.testing.assert_array_equal(rc["release_step"], [0, 0, 10])
        assert rc["max_age_steps"] == 6
