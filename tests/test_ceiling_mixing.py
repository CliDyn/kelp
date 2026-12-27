"""The vertical kick under an ice shelf: ``numerics/diffusion.py:az_field_kick`` with a top that is
an interface below the first one, ``_loop_az_kick_sub_steps`` and ``_apply_split_az_kick`` with a
top per particle (``tops``); then whole runs, in which the kick comes after the rule of the ice
(``kelp.engine.ceiling``).  Synthetic columns and meshes only.
"""
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from kelp.core.particles import ParticleStatus
from kelp.numerics import diffusion as dif
from kelp.numerics.integrators import _apply_split_az_kick
from tests import _cavity_case as cavity
from tests import _shelf_case as shelf
from tests._bitwise import golden_env_matches
from tests._cavity_case import FRONT, RAMP
from tests.test_3d_analytical import _make_mesh, _make_vel_3d
from tests.test_az_diffusion import _az_args, _state_at

DATA = Path(__file__).resolve().parent / "data"
LEVELS = np.array([0.0, 5.0, 10.0, 20.0, 40.0, 60.0, 100.0, 150.0, 200.0, 300.0, 400.0])
#: three times larger on the base at 100 m than in the water below it and in the ice above it
LARGE_ON_THE_BASE = np.where(LEVELS == 100.0, 0.03, 0.01)
BINS = np.array([100.0, 105.0, 115.0, 150.0, 200.0, 300.0, 400.0])


def _kicks(z, top, bed, values, h, n=1, *, edges=LEVELS, const=0.0, first=0, step=0, **tops):
    """``n`` kicks of ``h`` seconds in one column ``[top, bed]``: in the field ``values`` on
    ``edges``, or with ``values`` None of the constant ``const``."""
    z, out = np.array(z, dtype=float), np.empty(len(z))
    field = np.zeros((edges.size, 1)) if values is None else np.array(values, float)[:, None].copy()
    dif._loop_az_kick_sub_steps(
        z, np.ones(z.size, bool), np.full(z.size, float(bed)), float(top),
        np.zeros(z.size, np.int32), values is not None, field, const, edges, float(h), n,
        np.uint64(3), np.uint64(0), np.uint64(step), out, np.uint64(first), **tops)
    return out


def _even(n, top, bed):
    return top + (np.arange(n) + 0.5) / n * (bed - top)


def _share(z, bins):
    """The count over the even one in every bin."""
    return np.histogram(z, bins)[0] / (z.size * np.diff(bins) / (bins[-1] - bins[0]))


def _columns(rng, n):
    """``n`` random columns of 7 interfaces from 0 on: (interfaces, ``A_z`` on them, bed, depths
    from the surface to the bed, seconds of a kick).  ``A_z`` is 0 on some interfaces, every
    third bed lies between two of them."""
    for c in range(n):
        edges = np.r_[0.0, rng.choice([0.5, 3.0, 20.0], 6).cumsum()]
        values = 10.0 ** rng.uniform(-5, 0, 7) * rng.choice([0.0, 1.0, 1.0, 1.0], 7)
        bed = edges[-1] - (c % 3 == 0) * rng.uniform(0.1, 0.8) * (edges[-1] - edges[-2])
        z = np.r_[edges[:-1], bed, rng.uniform(0.0, bed, 33)]
        yield edges, values, bed, z, float(rng.choice([20.0, 300.0, 3600.0]))


# ---------------------------------------------------------------------------
# a top at the first interface: nothing changes
# ---------------------------------------------------------------------------

def _open_sea():
    """What ``tests/data/az_kick_open_sea.npz`` holds: 60 random columns with their top at the
    surface, one and three kicks in the field and three of a constant."""
    out = {"one": [], "three": [], "constant": []}
    for c, (edges, values, bed, z, h) in enumerate(_columns(np.random.default_rng(12), 60)):
        key = dict(edges=edges, first=1000 * c, step=c)
        out["one"].append(_kicks(z, 0.0, bed, values, h, **key))
        out["three"].append(_kicks(z, 0.0, bed, values, h, 3, **key))
        out["constant"].append(_kicks(z, 0.0, bed, None, h, 3, const=1e-3, **key))
    return {name: np.array(rows) for name, rows in out.items()}


def test_top_at_the_surface_same_bits():
    """The depths that the kick gave before it knew a top below the first interface (the file was
    written with that source): bit for bit where the golden runs are, else to 1e-5 m (the last digit
    of an ``A_z`` near 0 moves a depth by up to 1e-6 m, through the square root of the kick).
    Mutant: ``own += 1`` also for a top at the surface -> red."""
    got = _open_sea()
    with np.load(DATA / "az_kick_open_sea.npz") as f:
        assert sorted(f.files) == sorted(got)
        for name, z in got.items():
            np.testing.assert_allclose(z, f[name], rtol=0.0, atol=1e-5, err_msg=name)
            if golden_env_matches(DATA / "golden_3d"):
                assert z.tobytes() == f[name].tobytes(), name


# ---------------------------------------------------------------------------
# az_field_kick with a top below the first interface
# ---------------------------------------------------------------------------

def test_even_column_stays_even_field_large_on_the_base():
    """200 kicks of 600 s below a base at 100 m, ``A_z`` largest on it.
    Red before: 1.6 times the even count in the first 5 m (the ways in ``s`` went on into the
    ice, the depths found there were put on the base)."""
    z = _kicks(_even(60_000, 100.0, 400.0), 100.0, 400.0, LARGE_ON_THE_BASE, 600.0, 200)
    assert z.min() >= 100.0
    np.testing.assert_allclose(_share(z, BINS), 1.0, atol=0.08)


def test_from_the_base_the_kick_moves():
    """On the base a particle belongs to the water below it, not to the layer of ice above.
    Mutant: ``own += 1`` left out -> about half of them stay, red."""
    z = _kicks(np.full(20_000, 100.0), 100.0, 400.0, LARGE_ON_THE_BASE, 600.0)
    assert (z > 100.0).mean() > 0.95
    assert z.min() >= 100.0


def test_no_mixing_on_the_base():
    """``A_z`` = 0 on the base and in the ice, as a model may write it: who starts on the base
    leaves it (as from the surface, ``test_az_field_kick.py``), an even column stays even.
    Red before: nobody ever leaves the base."""
    values = np.where(LEVELS <= 100.0, 0.0, 0.01)
    assert (_kicks(np.full(5000, 100.0), 100.0, 400.0, values, 600.0) > 100.0).all()
    z = _kicks(_even(60_000, 100.0, 400.0), 100.0, 400.0, values, 600.0, 200)
    np.testing.assert_allclose(_share(z, BINS), 1.0, atol=0.08)


@pytest.mark.parametrize("bed", [400.0, 330.0])
def test_a_column_of_one_wet_layer(bed):
    """The base on the last interface above the bed, the bed on an interface or above it: the
    whole water is one layer.  Red before, as above: the ice takes part in the kick."""
    values = np.where(LEVELS == 300.0, 0.03, 0.01)
    z = _kicks(_even(60_000, 300.0, bed), 300.0, bed, values, 600.0, 200)
    assert z.min() >= 300.0 and z.max() <= bed
    np.testing.assert_allclose(_share(z, np.linspace(300.0, bed, 7)), 1.0, atol=0.05)
    assert (_kicks(np.full(5000, 300.0), 300.0, bed, values, 600.0) > 300.0).mean() > 0.95


def test_the_kick_under_ice_is_the_kick_in_the_column_cut_at_the_base():
    """Random columns with the top on each of their interfaces: the depths are those in the
    same water without the layers above, bit for bit, whatever ``A_z`` is in the ice.
    Particles above the top and on it, on every interface and on the bed.
    Mutants, each red: ``own += 1`` left out; the way up to the first interface; one layer
    too many on the way up."""
    moved = 0
    for c, (edges, values, bed, z, h) in enumerate(_columns(np.random.default_rng(5), 60)):
        for k in range(1, edges.size - 1):
            key = dict(first=1000 * c, step=k)
            got = _kicks(z, edges[k], bed, values, h, 2, edges=edges, **key)
            want = _kicks(z, edges[k], bed, values[k:], h, 2, edges=edges[k:].copy(), **key)
            np.testing.assert_array_equal(got, want, err_msg=f"{c} {k}")
            assert got.min() >= edges[k] and got.max() <= bed
            moved += (got[z == edges[k]] > edges[k]).sum()
    assert moved > 100


def test_the_base_below_the_kept_levels():
    """``mode.max_levels`` cuts the table above the base, the bed stays where it is: no level
    of the column is left, every particle is put on the base.  Red before: left at 40 m, the
    last level kept, where the kick was refused."""
    values = np.array([1e-4, 1e-4, 1e-4, 1e-4, 0.05])
    z = _kicks(_even(500, 0.0, 400.0), 100.0, 400.0, values, 600.0, edges=LEVELS[:5].copy())
    np.testing.assert_array_equal(z, 100.0)


# ---------------------------------------------------------------------------
# the sub-step loop with a top per particle
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("values, const", [(LARGE_ON_THE_BASE, 0.0), (None, 0.02)],
                         ids=["field", "constant"])
def test_every_particle_has_its_own_top(values, const):
    """Particles with the tops 0, 5, 100 and 300 m in one call: each has the depth of a call with
    that one top; the scalar ``z_top`` is not read.  With ``tops`` = 0 the bits of a call
    without them.  Mutant: ``z_top`` left in one of the two branches -> red."""
    P = 4000
    tops = np.tile([0.0, 5.0, 100.0, 300.0], P // 4)
    z = tops + np.random.default_rng(8).uniform(0.0, 1.0, P) * (400.0 - tops)
    z[:200] = tops[:200]
    got = _kicks(z, 0.0, 400.0, values, 600.0, 5, const=const, tops=tops)
    for top in np.unique(tops):
        one = _kicks(z, top, 400.0, values, 600.0, 5, const=const)
        np.testing.assert_array_equal(got[tops == top], one[tops == top])
    np.testing.assert_array_equal(_kicks(z, 0.0, 400.0, values, 600.0, 5, const=const,
                                         tops=np.zeros(P)),
                                  _kicks(z, 0.0, 400.0, values, 600.0, 5, const=const))


@pytest.mark.parametrize("values, const", [(LARGE_ON_THE_BASE, 0.0), (None, 0.02)],
                         ids=["field", "constant"])
def test_even_columns_stay_even_with_tops(values, const):
    """Half of the water under a base at 100 m, half in the open sea, each even in its own column.
    Red before for the constant with the scalar top: particles in the ice."""
    P = 60_000
    tops = np.repeat([100.0, 0.0], P)
    z = np.r_[_even(P, 100.0, 400.0), _even(P, 0.0, 400.0)]
    z = _kicks(z, 0.0, 400.0, values, 600.0, 200, const=const, tops=tops)
    assert z[:P].min() >= 100.0 and z[P:].min() < 5.0
    np.testing.assert_allclose(_share(z[:P], BINS), 1.0, atol=0.08)
    np.testing.assert_allclose(_share(z[P:], np.r_[0.0, 20.0, 60.0, BINS[[0, 3, 4, 5, 6]]]), 1.0,
                               atol=0.08)


# ---------------------------------------------------------------------------
# the kick of a step
# ---------------------------------------------------------------------------

def _step(z, tops, field, *, n_sub=1, time_dir=1.0, depth=400.0, **kw):
    """One step of 1800 s of ``_apply_split_az_kick`` over nodes that are ``depth`` deep."""
    mesh = _make_mesh(5.0, 5.0, z_levels=LEVELS, bottom_depth=depth)
    vel = _make_vel_3d(mesh)
    if field:
        vel.az = np.repeat(LARGE_ON_THE_BASE[:, None], mesh.n_nodes, axis=1)
    state = _state_at(mesh, len(z), 0.0).replace(z=np.array(z, dtype=float), **kw)
    args = _az_args(az_const=0.0 if field else 0.02, seed=3)._replace(az_n_sub=n_sub)
    extra = {} if tops is None else {"tops": np.array(tops, dtype=float)}
    return _apply_split_az_kick(state, state, mesh, 1800.0, args, vel, time_dir=time_dir, **extra)


@pytest.mark.parametrize("field", [True, False], ids=["field", "constant"])
@pytest.mark.parametrize("n_sub", [1, 6])
def test_the_kick_of_a_step_takes_the_tops(field, n_sub):
    """The numbers of the loop with ``tops``, for one kick too, the same backward; with ``tops`` = 0
    the bits of the step without them.
    Mutants, each red: ``tops`` read for more than one sub-step only; not handed to the loop."""
    P = 3000
    tops = np.tile([0.0, 100.0, 300.0], P // 3)
    z = tops + np.random.default_rng(9).uniform(0.0, 1.0, P) * (400.0 - tops)
    got = _step(z, tops, field, n_sub=n_sub)
    want = _kicks(z, 0.0, 400.0, LARGE_ON_THE_BASE if field else None, 1800.0 / n_sub, n_sub,
                  const=0.02, tops=tops)
    np.testing.assert_array_equal(got.z, want)
    assert (got.z >= tops).all() and (got.z != z).mean() > 0.9
    np.testing.assert_array_equal(_step(z, tops, field, n_sub=n_sub, time_dir=-1.0).z, want)
    np.testing.assert_array_equal(_step(z, np.zeros(P), field, n_sub=n_sub).z,
                                  _step(z, None, field, n_sub=n_sub).z)


@pytest.mark.parametrize("field", [True, False], ids=["field", "constant"])
def test_a_bed_above_the_top_and_particles_at_rest(field):
    """The nearest node need not be a corner of the element: where its bed lies above the top of
    the element the particle is put on the top.  Only ALIVE particles are moved.
    Mutant: ``tops`` not handed to the loop -> red."""
    np.testing.assert_array_equal(_step([100.0, 120.0], [100.0, 100.0], field, depth=60.0).z, 100.0)
    status = np.array([ParticleStatus.ALIVE, ParticleStatus.BEACHED, ParticleStatus.ALIVE], np.int32)
    end = _step([150.0, 150.0, 150.0], [100.0, 0.0, 100.0], field, status=status)
    assert end.z[1] == 150.0 and (end.z[[0, 2]] != 150.0).all()


# ---------------------------------------------------------------------------
# runs: the kick after the rule of the ice
# ---------------------------------------------------------------------------

LAT = 60.23                 # beside a grid line of the mesh
AZ = np.tile(LARGE_ON_THE_BASE, (8, 1))
DAY = 48                    # steps of 1800 s


def _run(c, folder, seeds, n_steps, *, keys, modules=None, **numerics):
    """``(lon, z)``, ``(particles, records)``, of a run in steps of 1800 s with every step
    recorded; ``keys``: those of ``numerics.diffusion``.  No record lies above the base."""
    diffusion = {"enabled": True, "scheme": "uniform", "seed": 5, "az_enabled": True, **keys}
    cfg = shelf.config(getattr(c, "shelf", c), folder, seeds, dt=1800.0, n_steps=n_steps,
                       numerics={"diffusion": diffusion, **numerics},
                       **({"modules": modules} if modules else {}))
    ran = shelf.kelp("run", cfg)
    assert ran.code == 0, ran.err
    with xr.open_dataset(folder / "tracks.nc", decode_times=False) as ds:
        lon, lat, z = (ds[k].values for k in ("lon", "lat", "z"))
        assert (ds["status"].values == ParticleStatus.ALIVE).all()
    if hasattr(c, "top_at"):
        assert (z >= c.top_at(lon, lat) - 1e-9).all()
    return lon, z


def _seeds(lon, depths):
    return [[lon, LAT, z] for z in depths]


def _stays_even(z, top, bed):
    """Even at the end over six bins, in the mean over the records also in the 5 m below the
    top, and nobody is on the top itself: that is where the rule of the ice puts a particle that a
    kick before it took into the ice."""
    assert z.shape == (4000, 2 * DAY)
    count, even = np.histogram(z[:, -1], BINS)[0], 4000 * np.diff(BINS) / (bed - top)
    assert (abs(count - even) < 4.0 * np.sqrt(even)).all(), count / even
    near = (z < top + 5.0).mean() / (5.0 / (bed - top))
    assert abs(near - 1.0) < 0.12, near
    assert not (z == top).any()


@pytest.fixture(scope="module")
def front(tmp_path_factory):
    """Still water, a base at 100 m from 1 E on, ``A_z`` as above."""
    return cavity.build(tmp_path_factory.mktemp("front"), FRONT, az=AZ)


@pytest.mark.parametrize("sub", [None, 300.0], ids=["one kick", "sub-steps"])
def test_even_column_run_constant(front, tmp_path, sub):
    """Two days below a base at 100 m with 0.1 m2/s.
    Red before: the kick was folded at the sea surface inside the step and the particle then put
    on the base."""
    _lon, z = _run(front, tmp_path, _seeds(1.7, _even(4000, 100.0, 400.0)), 2 * DAY,
                   keys={"az_const": 0.1, "az_dt_sub_max": sub})
    _stays_even(z, 100.0, 400.0)


@pytest.mark.parametrize("sub", [1800.0, None], ids=["one kick", "sub-steps"])
def test_even_column_run_field(front, tmp_path, sub):
    """The same in the field, with one kick and with the six of the default.  Red before."""
    _lon, z = _run(front, tmp_path, _seeds(1.7, _even(4000, 100.0, 400.0)), 2 * DAY,
                   keys={"var_az": "Av", "az_dt_sub_max": sub})
    _stays_even(z, 100.0, 400.0)


def test_mixing_near_a_base(tmp_path):
    """A week of 0.01 m2/s from 205 to 208 m below a base at 200 m.  Red before, as above: a
    good part of the records lay exactly on the base."""
    c = cavity.build(tmp_path, RAMP)
    _lon, z = _run(c, tmp_path / "run", _seeds(1.7, np.linspace(205.0, 208.0, 50)), 336,
                   keys={"az_const": 1e-2})
    assert not (z == 200.0).any()
    assert (z < 205.0).any()


def test_wall_then_kick(tmp_path):
    """A current against a face from a base at 5 m to one at 100 m: a particle that is held is
    kicked in the column where it is held.  As long as it is held it has the depths, bit for
    bit, of the same particle in still water, none on the base at 5 m.  One that comes within a
    layer (50 m) of the base behind the face goes on.
    Red before: folded at 0 and put on 5 m.
    Mutant: the tops of the end of the step for the kick -> held ones at 100 m, red."""
    got = {}
    for name, u in (("current", 0.1), ("still", 0.0)):
        c = cavity.build(tmp_path / name, lambda x: np.where(x > 1.0, 100.0, 5.0), u=u)
        got[name] = _run(c, tmp_path / name / "run", _seeds(0.9985, np.full(300, 15.0)), 60,
                         keys={"az_const": 1e-2})
    (lon, z), (_lon, still) = got["current"], got["still"]
    held = np.logical_and.accumulate(lon == lon[:, :1], axis=1)
    np.testing.assert_array_equal(z[held], still[held])
    assert held[:, 40].mean() > 0.5 and 0 < (~held[:, -1]).sum()
    assert not (still == 5.0).any() and (still < 10.0).any()


@pytest.mark.parametrize("keys", [{"az_const": 0.05}, {"var_az": "Av"}], ids=["constant", "field"])
def test_open_sea_beside_the_ice_has_the_same_numbers(tmp_path, keys):
    """Particles that stay in the open sea of a mesh with cavities, with a current and a
    horizontal kick: position and depth are those of the mesh without the ice, bit for bit
    (the same draws, whether the kick is made inside the step or after the rule).
    Mutant: another component or step in the draws of the later kick -> red."""
    seeds = _seeds(0.4, _even(200, 0.0, 400.0))
    ice = cavity.build(tmp_path / "ice", FRONT, u=0.02, az=AZ)
    sea = shelf.build(tmp_path / "sea", u=0.02, az=AZ)
    for sub in (None, 1800.0, 600.0):
        more = {**keys, "kh_zonal": 5.0, "kh_meridional": 5.0, "az_dt_sub_max": sub}
        a, b = (_run(c, tmp_path / f"{name}{sub}", seeds, 20, keys=more)
                for name, c in (("a", ice), ("b", sea)))
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        assert (a[1][:, -1] != a[1][:, 0]).all()


def test_one_kick_with_a_column_step(front, tmp_path):
    """A module with a column step makes the kick there, and only there: in the open sea the run
    with ``buoyancy`` at speed 0 has the depths of the run without modules.
    Mutant: the later kick also with an active column step -> two kicks, red."""
    still = {"buoyancy": {"w_sink": {"source": "constant", "value": 0.0},
                          "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}}
    a, b = (_run(front, tmp_path / name, _seeds(0.4, _even(200, 0.0, 400.0)), 10,
                 keys={"az_const": 0.05}, modules=modules)[1]
            for name, modules in (("none", None), ("still", still)))
    np.testing.assert_array_equal(a, b)


def test_a_module_that_leaves_the_vertical_alone(front, tmp_path):
    """Particles that only lose weight (``bgc_traits``) under the ice: no column step runs, the
    kick is that of the run without modules.
    Mutant: the later kick only in a run without modules -> red."""
    seeds = _seeds(1.7, _even(200, 100.0, 200.0))
    a, b = (_run(front, tmp_path / name, seeds, 20, keys={"az_const": 0.05}, modules=modules)[1]
            for name, modules in (("none", None), ("loss", {"bgc_traits": {"m0": 1e-7}})))
    np.testing.assert_array_equal(a, b)
    assert not (a == 100.0).any()


def test_no_cavities_keeps_the_kick_in_the_step(tmp_path, monkeypatch):
    """On a mesh without ice the step function makes the kick as before.
    Mutant: the ceiling not asked -> red."""
    from kelp.engine import column

    def never(*args, **kw):
        raise AssertionError("the kick was taken out of the step")
    monkeypatch.setattr(column, "hand_over_kick", never)
    c = shelf.build(tmp_path, u=0.0)
    _lon, z = _run(c, tmp_path / "run", _seeds(1.7, [100.0, 200.0]), 5, keys={"az_const": 0.05})
    assert (z[:, -1] != z[:, 0]).all()
