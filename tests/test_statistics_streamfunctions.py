"""In-run statistics: the transport helpers of ``kelp.statistics.analysis``.

``face_divergence``, ``barotropic_streamfunction`` and
``overturning_streamfunction`` read the store of a ``face_transports`` item.
The stores are built by hand-driven sets (the helpers of
``tests/test_statistics_face_transports.py``): every particle follows a
prescribed track, one step at a time, so each expected value follows from the
geometry of the tracks alone.

The analytic cases: closed stream tubes of a solid-body rotation (one
particle per radius, weight ``Omega * r * dr``, returned exactly to its
start), a tube stopped half way, a closed circumpolar tube, a closed gyre
across the grid's first meridian, a throughflow of a regional grid, a
northward jet, a two-layer exchange.  Conventions pinned here: eastward
transport ``-dpsi/dy``, northward ``dpsi/dx``, ``psi = 0`` at the corner of
the grid's first latitude and longitude edges; the residual of the two
integration paths is the divergence summed over the cells south-west of
each corner; the overturning is the net northward transport between the
first vertical edge and each edge below it.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from kelp.statistics.analysis import (barotropic_streamfunction, face_divergence,
                                      overturning_streamfunction)
from tests.test_statistics_face_transports import (_fields, _ft, _groups_file, _hand, _move,
                                                   _section, _store)

OMEGA = 1e-3
#: A 0.5-degree regional grid about the rotation centre (10 E, 0), a regional
#: grid 0-40 E x 0-20 N, a small regional grid, full-turn grids from 0 and
#: from -180, and the 0.5-degree grid over the 2-D mesh.
GRIDS = {"rot": {"lonlat": {"lon": [0, 20, 0.5], "lat": [-10, 10, 0.5]}},
         "reg": {"lonlat": {"lon": [0, 40, 1], "lat": [0, 20, 1]}},
         "r": {"lonlat": {"lon": [0, 10, 1], "lat": [0, 10, 1]}},
         "g1": {"lonlat": {"lon": [0, 360, 1], "lat": [-90, 90, 1]}},
         "g2": {"lonlat": {"lon": [-180, 180, 2], "lat": [-90, 90, 2]}},
         "g10": {"lonlat": {"lon": [-180, 180, 10], "lat": [-90, 90, 10]}},
         "m": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}
DEPTH_BINS = {"z": [0.0, 100.0, 500.0], "zz": [0.0, 50.0, 100.0],
              "s": [10.0, 100.0, 500.0]}


def _sec(items, **top):
    out = {"grids": GRIDS, "depth_bins": DEPTH_BINS}
    out.update(top)
    return _section(items, **out)


def _wrap(lon):
    return (np.asarray(lon, dtype=np.float64) + 180.0) % 360.0 - 180.0


def _run(tmp_path, section, tracks, *, weights=None, three_d=False, name="s.zarr",
         fields=None, **kw):
    """Open the store of a set that moved ``n`` particles along ``tracks``
    (``(S + 1, n, 2 | 3)``: lon, lat[, z] per position), one step per row."""
    tracks = np.asarray(tracks, dtype=np.float64)
    n_steps, n = tracks.shape[0] - 1, tracks.shape[1]
    if weights is not None:
        kw["particle_weights"] = np.asarray(weights, dtype=np.float64)
    h = _hand(tmp_path, section, n, three_d=three_d, n_steps=n_steps,
              output_path=str(tmp_path / name), **kw)
    for g in range(n_steps):
        _move(h, g, tuple(tracks[g].T), tuple(tracks[g + 1].T),
              fields=None if fields is None else fields(h, g))
    return _store(tmp_path, h, n_steps - 1, name)


def _circle(centre, radius, n_turn, *, theta0=0.0, turns=1.0, wrap=False):
    """Positions ``(n_turn * turns + 1, n, 2)`` counter-clockwise on circles
    of the given radii; a whole number of turns ends exactly on the start."""
    radius = np.atleast_1d(np.asarray(radius, dtype=np.float64))
    k = np.arange(int(round(n_turn * turns)) + 1)
    theta = theta0 + 2.0 * np.pi * k / n_turn
    if float(turns).is_integer():
        theta[-1] = theta[0]
    lon = centre[0] + radius[None, :] * np.cos(theta)[:, None]
    lat = centre[1] + radius[None, :] * np.sin(theta)[:, None]
    if wrap:
        lon = _wrap(lon)
    return np.stack([lon, lat], axis=-1)


def _rotation(dr, *, n_turn=720, r_max=8.0):
    """Closed stream tubes of a solid-body rotation about (10 E, 0): radii
    ``(k + 0.5) dr < r_max``, weights ``OMEGA * r * dr``."""
    r = (np.arange(int(round(r_max / dr))) + 0.5) * dr
    return _circle((10.0, 0.0), r, n_turn), OMEGA * r * dr


def _corners(ds):
    lon_c = ds["lon_corner"].values
    lat_c = ds["lat_edge"].values
    return np.meshgrid(lat_c, lon_c, indexing="ij")


def _rotation_error(tmp_path, dr, name):
    tracks, w = _rotation(dr)
    res = _run(tmp_path, _sec([_ft("flux", "rot", weighted=True)], weights={"quantum": 1e-12}),
               tracks, weights=w, name=name)
    psi = barotropic_streamfunction(res, "flux")
    lat_c, lon_c = _corners(psi)
    r = np.hypot(lon_c - 10.0, lat_c)
    r_max = 8.0
    inside = r < r_max - 2.0 * dr
    want = 0.5 * OMEGA * (r ** 2 - r_max ** 2)
    err = float(np.abs(psi["psi_north"].values - want)[inside].max())
    return err, float(w.max()), psi


# ---------------------------------------------------------------------------
# Closed and open stream tubes
# ---------------------------------------------------------------------------

def test_closed_tubes_have_no_divergence_and_no_residual(tmp_path):
    tracks, w = _rotation(0.5)
    res = _run(tmp_path, _sec([_ft("flux", "rot", weighted=True)], weights={"quantum": 1e-12}),
               tracks, weights=w)
    div = face_divergence(res, "flux", weighted=False)
    assert div["divergence"].dtype == np.int64
    assert int(np.abs(res.items["flux"]["east"]).sum()) > 100      # the tubes cross faces
    assert int(abs(div["divergence"]).max()) == 0
    psi = barotropic_streamfunction(res, "flux", weighted=False)
    assert psi["residual"].dtype == np.int64
    assert int(abs(psi["residual"]).max()) == 0                     # integers
    assert float(abs(face_divergence(res, "flux")["divergence"]).max()) == 0.0
    assert float(abs(barotropic_streamfunction(res, "flux")["residual"]).max()) == 0.0


def test_streamfunction_of_a_solid_body_rotation(tmp_path):
    # psi = 0.5 Omega (r**2 - R**2) at the corners with r < R - 2 dr (counter-clockwise:
    # a minimum at the centre); the error is under half of one tube's weight (measured
    # 0.39 of the largest weight here, 0.48 with dr 0.2); weights of the radii shifted by
    # one tube give 0.97, a centre moved by half a cell 1.03
    err, wmax, psi = _rotation_error(tmp_path, 0.5, "a.zarr")
    assert psi["psi_north"].dims == ("lat_edge", "lon_corner")
    assert psi.attrs["anchor"] == "corner"
    assert float(psi["psi_north"].sel(lat_edge=0.0, lon_corner=10.0)) < 0.0
    assert float(psi["psi_north"].isel(lat_edge=0, lon_corner=0)) == 0.0
    assert err <= 0.6 * wmax, (err, wmax)


def test_finer_seeding_is_closer(tmp_path):
    errs = [_rotation_error(tmp_path, dr, f"d{i}.zarr")[0]
            for i, dr in enumerate((0.2, 0.1, 0.05))]
    for coarse, fine in zip(errs, errs[1:]):
        assert 0.4 < fine / coarse < 0.6, errs


def test_an_open_tube_is_a_source_and_a_sink(tmp_path):
    # a tube of weight 5 stopped half way round: +5 in its start cell (a start, an
    # outflow), -5 in its end cell (an end, an inflow), 0 elsewhere
    tracks = _circle((10.0, 0.0), 3.1, 720, theta0=0.1, turns=0.5)
    res = _run(tmp_path, _sec([_ft("flux", "rot", weighted=True)], weights={"quantum": 1.0}),
               tracks, weights=[5.0])
    div = face_divergence(res, "flux")["divergence"]
    start, end = tracks[0, 0], tracks[-1, 0]

    def cell(p):
        return int(math.floor((p[1] + 10.0) / 0.5)), int(math.floor(p[0] / 0.5))
    want = np.zeros(div.shape)
    want[cell(start)] = 5.0
    want[cell(end)] = -5.0
    np.testing.assert_array_equal(div.values, want)
    count = face_divergence(res, "flux", weighted=False)["divergence"].values
    np.testing.assert_array_equal(count, (want / 5.0).astype(np.int64))


def test_closed_circumpolar_tube_has_no_residual(tmp_path):
    # one particle of weight 100 once round the globe along 52.5 S, eastward, back to
    # its start: residual 0; psi = -100 north of the tube and 0 south of it
    lon = _wrap(0.25 + 0.5 * np.arange(721))
    lon[-1] = lon[0]
    tracks = np.stack([lon, np.full(lon.size, -52.5)], axis=-1)[:, None, :]
    res = _run(tmp_path, _sec([_ft("flux", "g1", weighted=True)], weights={"quantum": 1.0}),
               tracks, weights=[100.0])
    psi = barotropic_streamfunction(res, "flux")
    assert float(abs(psi["residual"]).max()) == 0.0
    north = psi["lat_edge"].values > -52.5
    for name in ("psi_north", "psi_east"):
        v = psi[name].values
        assert (v[north] == -100.0).all() and (v[~north] == 0.0).all(), name


def test_closed_gyre_across_the_first_meridian_has_no_residual(tmp_path):
    # the grid starts at -180; a closed counter-clockwise tube of weight 50 about
    # (180, 10 N): residual 0, the two paths agree, psi = -50 inside and 0 outside
    tracks = _circle((180.0, 10.0), 5.0, 720, wrap=True)
    res = _run(tmp_path, _sec([_ft("flux", "g2", weighted=True)], weights={"quantum": 1.0}),
               tracks, weights=[50.0])
    psi = barotropic_streamfunction(res, "flux")
    assert float(abs(psi["residual"]).max()) == 0.0
    np.testing.assert_array_equal(psi["psi_north"].values, psi["psi_east"].values)
    lat_c, lon_c = _corners(psi)
    d = np.hypot(_wrap(lon_c - 180.0), lat_c - 10.0)
    v = psi["psi_north"].values
    assert (d < 4.0).sum() > 4 and (v[d < 4.0] == -50.0).all()
    assert (v[d > 6.0] == 0.0).all()


def test_flow_through_a_regional_grid_has_no_residual(tmp_path):
    # weight 10 eastward along 7.5 N through 0-40 E x 0-20 N, in by the west edge and
    # out by the east edge: residual 0; psi = -10 north of the path, 0 south of it
    lon = -5.0 + 0.5 * np.arange(101)
    tracks = np.stack([lon, np.full(lon.size, 7.5)], axis=-1)[:, None, :]
    res = _run(tmp_path, _sec([_ft("flux", "reg", weighted=True)], weights={"quantum": 1.0}),
               tracks, weights=[10.0])
    psi = barotropic_streamfunction(res, "flux")
    assert float(abs(psi["residual"]).max()) == 0.0
    assert psi.sizes["lon_corner"] == 41
    north = psi["lat_edge"].values > 7.5
    for name in ("psi_north", "psi_east"):
        v = psi[name].values
        assert (v[north] == -10.0).all() and (v[~north] == 0.0).all(), name


def _random_tracks(rng, n, n_steps, lon0, lat0, scale):
    steps = rng.normal(0.0, scale, (n_steps, n, 2))
    pos = np.concatenate([np.stack([lon0, lat0], axis=-1)[None], steps], axis=0).cumsum(axis=0)
    closed = rng.uniform(size=n) < 0.5
    pos[-1, closed] = pos[0, closed]                           # half of them closed
    pos[..., 0] = _wrap(pos[..., 0])
    return pos


@pytest.mark.parametrize("grid", ["r", "g10"])
def test_residual_is_the_cumulated_divergence(grid, tmp_path):
    rng = np.random.default_rng(20261206)
    n, n_steps = 40, 40
    if grid == "r":
        lon0, lat0, scale = rng.uniform(-1, 11, n), rng.uniform(-1, 11, n), 0.7
    else:
        lon0, lat0, scale = rng.uniform(-180, 180, n), rng.uniform(-50, 50, n), 7.0
    tracks = _random_tracks(rng, n, n_steps, lon0, lat0, scale)
    weights = rng.integers(-5, 9, n).astype(np.float64)
    res = _run(tmp_path, _sec([_ft("flux", grid, weighted=True)], weights={"quantum": 0.25}),
               tracks, weights=weights)
    for weighted in (False, True):
        div = face_divergence(res, "flux", weighted=weighted)["divergence"].values
        psi = barotropic_streamfunction(res, "flux", weighted=weighted)
        assert np.abs(div).sum() > 0                                  # open tracks
        cum = np.zeros((div.shape[0] + 1, div.shape[1] + 1), dtype=div.dtype)
        cum[1:, 1:] = div.cumsum(axis=0).cumsum(axis=1)
        np.testing.assert_array_equal(psi["residual"].values, cum)
        np.testing.assert_array_equal(psi["residual"].values,
                                      psi["psi_north"].values - psi["psi_east"].values)


def test_residual_with_down_is_the_cumulated_horizontal_divergence(tmp_path):
    # a closed overturning cell: north at 30 m, down across 50 and 100 m, south at
    # 120 m (below the depth bins: in outside, on no horizontal face), up again.  The
    # full divergence (with down) is zero everywhere; the residual is the horizontal
    # divergence summed south-west of each corner, which is not zero here
    lat = np.linspace(2.5, 7.5, 11)
    north = np.stack([np.full(lat.size, 5.5), lat, np.full(lat.size, 30.0)], axis=-1)
    z = np.linspace(30.0, 120.0, 6)[1:]
    down = np.stack([np.full(z.size, 5.5), np.full(z.size, 7.5), z], axis=-1)
    south = np.stack([np.full(lat.size, 5.5), lat[::-1], np.full(lat.size, 120.0)], axis=-1)[1:]
    up = np.stack([np.full(z.size, 5.5), np.full(z.size, 2.5), z[::-1]], axis=-1)
    up[-1, 2] = 30.0
    track = np.concatenate([north, down, south, up])
    track[-1] = track[0]                                         # closed
    section = _sec([_ft("full", "r", faces=["east", "north", "down"],
                        vertical={"depth_bins": "zz"}),
                    _ft("hz", "r", vertical={"depth_bins": "zz"})])
    res = _run(tmp_path, section, track[:, None, :], three_d=True)
    full = face_divergence(res, "full")["divergence"].values
    assert int(np.abs(full).sum()) == 0
    horizontal = face_divergence(res, "hz")["divergence"].values  # summed over vertical
    assert int(np.abs(horizontal).sum()) > 0
    cum = np.zeros((horizontal.shape[0] + 1, horizontal.shape[1] + 1), dtype=np.int64)
    cum[1:, 1:] = horizontal.cumsum(axis=0).cumsum(axis=1)
    residual = barotropic_streamfunction(res, "full")["residual"].values
    np.testing.assert_array_equal(residual, cum)
    assert int(np.abs(residual).max()) == 1
    np.testing.assert_array_equal(barotropic_streamfunction(res, "hz")["residual"].values, cum)


def _zonal_result(tmp_path, lon0, direction, name):
    """A configured run of ``case_2d`` (constant eastward flow) with a
    ``face_transports`` item; the store and the positions of the run."""
    from kelp.core.config import NumericsConfig
    from kelp.core.particles import make_state
    from kelp.statistics import open_statistics
    from tests import _stats_synth as synth
    case = synth.case_2d(n_time=10, u=0.3)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True, output_freq=1)
    section = {"grids": {"m": GRIDS["m"]}, "items": [_ft("ft", "m")]}
    lat = np.array([3.6, 4.2, 4.8, 5.4, 6.0, 6.6])
    init = make_state(np.asarray(lon0, dtype=np.float64), lat)
    d = tmp_path / name
    d.mkdir()
    stats = synth.stats_for(section, case, d, n_particles=6, planned_steps=8,
                            numerics=numerics, output_path=str(d / "s.zarr"))
    rec = synth.run(case, init, numerics, n_steps=8, direction=direction,
                    stats=stats)["record"].to_arrays()
    return open_statistics(str(d / "s.zarr")), rec, lat


@pytest.mark.parametrize("direction", [1, -1])
def test_divergence_counts_starts_and_ends_in_physical_time(direction, tmp_path):
    # forward: + in the cell where each particle starts, - where it ends; backward:
    # the run's last position is the start in physical time, so the signs exchange
    lon0 = np.array([4.44, 4.46, 4.48, 4.49, 4.30, 4.495]) + (0.0 if direction > 0 else 0.07)
    res, rec, lat = _zonal_result(tmp_path, lon0, direction, f"d{direction}")
    lon_end = rec["lon"][-1]
    first, last = (lon0, lon_end) if direction > 0 else (lon_end, lon0)
    div = face_divergence(res, "ft")["divergence"]
    want = np.zeros(div.shape, dtype=np.int64)
    for p in range(6):
        j = int(math.floor((lat[p] - 3.0) / 0.5))
        want[j, int(math.floor((first[p] - 3.0) / 0.5))] += 1
        want[j, int(math.floor((last[p] - 3.0) / 0.5))] -= 1
    assert int(np.abs(want).sum()) >= 4                          # some particles crossed
    np.testing.assert_array_equal(div.values, want)


# ---------------------------------------------------------------------------
# One family, the sign, the full turn
# ---------------------------------------------------------------------------

def _jet_tracks(lat_from=-2.0, lat_to=12.0, lons=(4.25, 4.5, 4.75), n_pos=57):
    lat = np.linspace(lat_from, lat_to, n_pos)
    return np.stack([np.broadcast_to(np.asarray(lons), (lat.size, len(lons))),
                     np.broadcast_to(lat[:, None], (lat.size, len(lons)))], axis=-1)


def test_one_horizontal_family_gives_one_path(tmp_path):
    section = _sec([_ft("n", "r", faces=["north"]), _ft("e", "reg", faces=["east"]),
                    _ft("en", "r")])
    jet = _jet_tracks(n_pos=101)                                     # north through r
    zonal = np.stack([-5.0 + 0.5 * np.arange(101), np.full(101, 7.5)], axis=-1)[:, None, :]
    tracks = np.concatenate([jet, zonal], axis=1)
    res = _run(tmp_path, section, tracks)
    pn = barotropic_streamfunction(res, "n")
    assert sorted(pn.data_vars) == ["psi_north"] and pn.attrs["anchor"] == "first meridian"
    north = res.items["n"]["north"].values
    want = np.zeros((north.shape[0], north.shape[1] + 1), dtype=np.int64)
    want[:, 1:] = north.cumsum(axis=1)
    np.testing.assert_array_equal(pn["psi_north"].values, want)
    assert pn["psi_north"].sel(lon_corner=5.0).values.tolist() == [3] * 11
    pe = barotropic_streamfunction(res, "e")
    assert sorted(pe.data_vars) == ["psi_east"] and pe.attrs["anchor"] == "first parallel"
    east = res.items["e"]["east"].values
    want = np.zeros((east.shape[0] + 1, east.shape[1]), dtype=np.int64)
    want[1:] = -east.cumsum(axis=0)
    np.testing.assert_array_equal(pe["psi_east"].values, want)
    assert (pe["psi_east"].values[pe["lat_edge"].values > 7.5] == -1).all()
    assert barotropic_streamfunction(res, "en").attrs["anchor"] == "corner"


def test_sign_convention_on_a_northward_jet(tmp_path):
    # particles moving north between 4 E and 5 E through a regional grid, from south of
    # it to north of it: psi rises by their weight from west of the jet to east of it,
    # at every latitude edge, on both paths
    res = _run(tmp_path, _sec([_ft("flux", "r", weighted=True)], weights={"quantum": 1.0}),
               _jet_tracks(), weights=[1.0, 2.0, 3.0])
    psi = barotropic_streamfunction(res, "flux")
    lon_c = psi["lon_corner"].values
    for name in ("psi_north", "psi_east"):
        v = psi[name].values
        assert (v[:, lon_c <= 4.0] == 0.0).all() and (v[:, lon_c >= 5.0] == 6.0).all(), name


def test_full_turn_grid_closes_psi_east_at_the_last_corner(tmp_path):
    gyre = _circle((180.0, 10.0), 5.0, 720, wrap=True)
    lon = _wrap(0.25 + 0.5 * np.arange(721))
    lon[-1] = lon[0]
    ring = np.stack([lon, np.full(lon.size, -52.5)], axis=-1)[:, None, :]
    res = _run(tmp_path, _sec([_ft("flux", "g2")]), np.concatenate([gyre, ring], axis=1))
    psi = barotropic_streamfunction(res, "flux")
    lon_c = psi["lon_corner"].values
    assert lon_c.size == 181 and lon_c[-1] == lon_c[0] + 360.0
    assert int(psi["psi_east"].min()) == -2                   # inside the gyre, north of the ring
    np.testing.assert_array_equal(psi["psi_east"].values[:, -1], psi["psi_east"].values[:, 0])
    np.testing.assert_array_equal(psi["psi_north"].values[:, -1], psi["psi_north"].values[:, 0])


# ---------------------------------------------------------------------------
# Overturning
# ---------------------------------------------------------------------------

def _exchange_tracks():
    lat = np.linspace(2.5, 7.5, 21)
    upper = np.stack([np.full(lat.size, 5.5), lat, np.full(lat.size, 50.0)], axis=-1)
    lower = np.stack([np.full(lat.size, 6.5), lat[::-1], np.full(lat.size, 300.0)], axis=-1)
    return np.stack([upper, lower], axis=1)


def test_overturning_of_a_two_layer_exchange(tmp_path):
    # weight 3 northward in the upper bin, 3 southward in the lower one
    section = _sec([_ft("flux", "r", weighted=True, vertical={"depth_bins": "z"})],
                   weights={"quantum": 1.0, "units": "Sv"})
    res = _run(tmp_path, section, _exchange_tracks(), weights=[3.0, 3.0], three_d=True)
    psi = overturning_streamfunction(res, "flux")
    assert psi.dims == ("vertical_edge", "lat_edge")
    assert psi["vertical_edge"].values.tolist() == [0.0, 100.0, 500.0]
    crossed = (psi["lat_edge"].values >= 3.0) & (psi["lat_edge"].values <= 7.0)
    assert (psi.values[0] == 0.0).all()
    assert (psi.values[1, crossed] == 3.0).all() and (psi.values[1, ~crossed] == 0.0).all()
    assert (psi.values[2] == 0.0).all()
    assert psi.attrs["units"] == "Sv" and psi.attrs["time_division"] == "none"
    count = overturning_streamfunction(res, "flux", weighted=False)
    assert count.dtype == np.int64 and count.attrs["units"] == "particles"
    assert count.values[1, crossed].tolist() == [1] * int(crossed.sum())


def test_overturning_reference_is_the_first_configured_edge(tmp_path):
    # depth bins from 10 m: psi = 0 at 10 m; a crossing at 5 m (above the first edge)
    # is in outside, not in psi
    lat = np.linspace(2.5, 7.5, 21)
    shallow = np.stack([np.full(lat.size, 5.5), lat, np.full(lat.size, 5.0)], axis=-1)
    upper = np.stack([np.full(lat.size, 6.5), lat, np.full(lat.size, 50.0)], axis=-1)
    section = _sec([_ft("flux", "r", vertical={"depth_bins": "s"})])
    res = _run(tmp_path, section, np.stack([shallow, upper], axis=1), three_d=True)
    psi = overturning_streamfunction(res, "flux")
    assert psi["vertical_edge"].values.tolist() == [10.0, 100.0, 500.0]
    assert psi["vertical_edge"].attrs["units"] == "m"
    assert psi.sel(lat_edge=5.0).values.tolist() == [0, 1, 1]
    assert int(res.items["flux"]["outside"].sel(face="north")) == 5   # the 5 m crossings
    assert "shallowest configured depth edge" in psi.attrs["convention"]


def test_overturning_on_a_scalar_axis(tmp_path):
    # thetao = 10 + 0.5 (lat - 5) + ...: the crossing of the parallel 5.0 is at 10.018,
    # bin 1 of the edges [9.9, 10.0, 10.1, 10.3]
    item = _ft("flux", "m", faces=["north"],
               vertical={"variable": "thetao", "edges": [9.9, 10.0, 10.1, 10.3]})
    tracks = np.array([[[4.2, 4.9]], [[4.2, 5.3]]])
    res = _run(tmp_path, _sec([item], variables=["thetao"]), tracks, scalars=True,
               fields=lambda h, g: _fields(h, g))
    psi = overturning_streamfunction(res, "flux")
    assert psi["vertical_edge"].values.tolist() == [9.9, 10.0, 10.1, 10.3]
    assert psi.sel(lat_edge=5.0).values.tolist() == [0, 0, 1, 1]
    assert int(np.abs(psi).sum()) == 2


def test_helpers_keep_the_by_dims(tmp_path):
    n = 4
    gpath = _groups_file(tmp_path, np.arange(n), [0, 1, 1, 0], [0, 1])
    section = _sec([_ft("flux", "r", by=["window", "group"], window="d",
                        vertical={"depth_bins": "z"}),
                    _ft("base", "r", vertical={"depth_bins": "z"})],
                   windows={"d": {"every_days": 1}}, groups={"file": str(gpath), "var": "group"})
    lat = np.linspace(2.5, 7.5, 31)
    tracks = np.stack([np.broadcast_to(np.array([2.5, 3.5, 4.5, 5.5]), (lat.size, n)),
                       np.broadcast_to(lat[:, None], (lat.size, n)),
                       np.full((lat.size, n), 50.0)], axis=-1)
    tracks[:, 2, 2] = 300.0
    res = _run(tmp_path, section, tracks, three_d=True)
    div = face_divergence(res, "flux")
    psi = barotropic_streamfunction(res, "flux")
    moc = overturning_streamfunction(res, "flux")
    assert div["divergence"].dims == ("window", "group", "lat", "lon")
    assert psi["psi_north"].dims == ("window", "group", "lat_edge", "lon_corner")
    assert moc.dims == ("window", "group", "vertical_edge", "lat_edge")
    for out in (div, psi, moc):
        assert "window_start" in out.coords and "group" in out.coords
    assert div.sizes["window"] == 2
    base_div = face_divergence(res, "base")["divergence"]
    np.testing.assert_array_equal(div["divergence"].sum(("window", "group")).values,
                                  base_div.values)
    np.testing.assert_array_equal(moc.sum(("window", "group")).values,
                                  overturning_streamfunction(res, "base").values)
    assert int(np.abs(moc).sum()) > 0
    np.testing.assert_array_equal(psi["psi_north"].sum(("window", "group")).values,
                                  barotropic_streamfunction(res, "base")["psi_north"].values)


# ---------------------------------------------------------------------------
# Refusals, outside, units
# ---------------------------------------------------------------------------

def test_helpers_refuse_what_they_cannot_serve(tmp_path):
    section = _sec([
        {"name": "c", "type": "counts", "by": ["cell"], "grid": "r"},
        _ft("e", "r", faces=["east"], vertical={"depth_bins": "z"}),
        _ft("n", "r", faces=["north"]),
        _ft("d", "r", faces=["down"], vertical={"depth_bins": "z"}),
        _ft("en", "r"),
    ])
    tracks = np.array([[[4.5, 4.5, 50.0]], [[5.5, 5.5, 150.0]]])
    res = _run(tmp_path, section, tracks, three_d=True)
    helpers = (face_divergence, barotropic_streamfunction, overturning_streamfunction)
    for helper in helpers:
        with pytest.raises(ValueError, match="'face_transports'"):
            helper(res, "c")
        with pytest.raises(ValueError, match="not found"):
            helper(res, "nothing")
        with pytest.raises(ValueError, match="weighted=True"):
            helper(res, "en", weighted=True)
    msg = "the divergence of a cell needs its east and north faces; the item lists {}; missing: {}"
    for name, listed, missing in (("e", "east", "north"), ("n", "north", "east"),
                                  ("d", "down", "east, north")):
        with pytest.raises(ValueError, match=msg.format(listed, missing)):
            face_divergence(res, name)
    with pytest.raises(ValueError, match="needs the north faces; the item lists east"):
        overturning_streamfunction(res, "e")
    with pytest.raises(ValueError, match="needs a vertical axis"):
        overturning_streamfunction(res, "en")
    with pytest.raises(ValueError, match="needs the east or the north faces; the item lists down"):
        barotropic_streamfunction(res, "d")


def test_divergence_reports_outside(tmp_path):
    # a crossing of the meridian 5.0 at 150 m, below the depth bins [0, 50, 100]
    section = _sec([_ft("flux", "r", weighted=True, vertical={"depth_bins": "zz"})],
                   weights={"quantum": 1.0})
    tracks = np.array([[[4.5, 4.5, 150.0]], [[5.5, 4.5, 150.0]]])
    res = _run(tmp_path, section, tracks, weights=[-2.0], three_d=True)
    count = face_divergence(res, "flux", weighted=False)
    assert count["outside"].dims == ("face",)
    assert count["outside"].values.tolist() == [1, 0]
    assert count["face"].values.tolist() == ["east", "north"]
    weighted = face_divergence(res, "flux")
    assert weighted["outside"].values.tolist() == [2.0, 0.0]
    assert count.attrs["vertical_sum"] == 1
    assert int(np.abs(count["divergence"]).sum()) == 0          # the crossing is on no face


def test_divergence_with_down_is_per_depth_bin(tmp_path):
    # one particle sinks across the depth edge 100 inside a cell and then moves east
    section = _sec([_ft("flux", "r", faces=["east", "north", "down"],
                        vertical={"depth_bins": "z"})])
    tracks = np.array([[[4.5, 4.5, 50.0]], [[4.5, 4.5, 150.0]], [[5.5, 4.5, 150.0]]])
    res = _run(tmp_path, section, tracks, three_d=True)
    div = face_divergence(res, "flux")
    assert div["divergence"].dims == ("vertical", "lat", "lon") and div.attrs["vertical_sum"] == 0
    v = div["divergence"]
    assert int(v.sel(vertical=0, lat=4.5, lon=4.5)) == 1           # the start
    assert int(v.sel(vertical=1, lat=4.5, lon=5.5)) == -1          # the end
    assert int(np.abs(v).sum()) == 2
    assert div["vertical_lo"].values.tolist() == [0.0, 100.0]


def test_units_without_weight_units(tmp_path):
    lat = np.linspace(2.5, 7.5, 11)
    tracks = np.stack([np.full(lat.size, 4.5), lat], axis=-1)[:, None, :]
    res = _run(tmp_path, _sec([_ft("flux", "r", weighted=True)], weights={"quantum": 0.5}),
               tracks, weights=[1.5], name="a.zarr")
    for out in (face_divergence(res, "flux"), barotropic_streamfunction(res, "flux")):
        assert "units" not in out.attrs
        assert out.attrs["time_division"] == "none" and "convention" in out.attrs
    count = face_divergence(res, "flux", weighted=False)
    assert count.attrs["units"] == "particles"
    psi = barotropic_streamfunction(res, "flux")
    assert float(psi["psi_north"].sel(lat_edge=5.0, lon_corner=5.0)) == 1.5
    res = _run(tmp_path, _sec([_ft("flux", "r", weighted=True)],
                              weights={"quantum": 0.5, "units": "Sv"}),
               tracks, weights=[1.5], name="b.zarr")
    assert face_divergence(res, "flux").attrs["units"] == "Sv"
    assert barotropic_streamfunction(res, "flux").attrs["units"] == "Sv"
