"""The current over the draft of a particle in the integrator, and the samples of a step.

A particle with a draft moves with the current of the top layer plus the mean over its draft
minus the top layer, formed at every integrator stage (``engine.velocity_terms.ColumnSource``).
Once per step the loop takes the mean current, the top layer, and temperature averaged over the
draft or read at its end (``sample_columns``, ``sample_primary(depths=...)``).

The runs are configured FESOM2 runs of ``tests/_physics_column_probe`` on a box around (5, 5)
with the interfaces 0, 10, 25, 50, 100, 200, 400 m.  In the layers the current is 0.30, 0.25,
0.20, 0.10, 0.05, 0 m/s and the temperature 5, 4, 3, 2, 1, 0 °C where a test does not say
otherwise; the expected values are sums over these layers written out in the tests.
"""
from __future__ import annotations

import numpy as np
import pytest

from kelp.engine import registry
from kelp.numerics import column_mean, integrators
from tests import _physics_column_probe as P
from tests._bitwise import assert_bitwise
from tests._physics_column_probe import DAY, HOUR, LEVELS, MEAN_70, SHEAR, TEMP

M = 111120.0            # metres per degree of latitude in a run


@pytest.fixture(autouse=True)
def _probe(monkeypatch, tmp_path_factory):
    """The probe registered; the drivers of this file compiled once, in one folder."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(P.DraftProbe)
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.getbasetemp() / "drivers"))
    P.WATCHED.clear()


def _eddy(k, lon, lat):
    """A current of record ``k`` that turns around the box, the same in every layer."""
    return 0.5 * np.sin(0.8 * lat + 0.3 * k)[None, :] + 0.02 * lon[None, :]


def _eddy_v(k, lon, lat):
    return 0.4 * np.cos(0.7 * lon - 0.2 * k)[None, :]


def _sheared(k, lon, lat):
    """:func:`_eddy` that weakens with depth."""
    return _eddy(k, lon, lat) * np.linspace(1.0, 0.1, 6)[:, None]


def _sheared_v(k, lon, lat):
    return _eddy_v(k, lon, lat) * np.linspace(1.0, -0.3, 6)[:, None]


# ---------------------------------------------------------------------------
# the path
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rotation", [None, "fesom2"])
@pytest.mark.parametrize("layout", ["node", "element"])
@pytest.mark.parametrize("integrator", ["euler", "rk2", "rk4"])
def test_uniform_column_is_the_surface_path(tmp_path, integrator, layout, rotation):
    """In a current that is the same in every layer a particle with a draft of 5, 70 or 350 m
    follows the particle without the draft term for 40 steps, bit for bit, also between the
    records and on a rotated mesh.  Mutant: the mean formed as the sum of thickness times
    current, minus the top layer -> red."""
    seeds = [(4.1, 4.3, 5.0), (5.6, 5.2, 70.0), (4.9, 6.1, 350.0), (6.2, 3.8, 123.4)]
    kw = dict(seeds=seeds, dt=3 * HOUR, n_steps=40, integrator=integrator, mesh_={
        "rotation": rotation} if rotation else None)
    mesh = P.box(tmp_path)
    data = P.flow(tmp_path, mesh, _eddy, _eddy_v, layout=layout)
    a, b = (P.run(P.case(tmp_path / name, mesh=mesh, data=data, layout=layout,
                         probe={"anomaly": name == "draft"}, **kw)) for name in ("draft", "top"))
    assert np.all(a["status"] == 6)
    assert np.all(np.hypot(a["lon"][:, -1] - a["lon"][:, 0], a["lat"][:, -1] - a["lat"][:, 0])
                  > 0.3)
    for name in ("lon", "lat", "vel_u", "vel_v"):
        assert_bitwise(a[name], b[name], name)


@pytest.mark.parametrize("layout", ["node", "element"])
def test_sheared_column_distance(tmp_path, layout):
    """Ten days with a draft of 70 m: 169 714.2857 m to the east, the mean current 0.196428571429
    m/s; a draft of 0 follows the top layer (259 200 m).  Mutant: the anomaly left out -> red."""
    t = P.run(P.case(tmp_path, seeds=[(3.0, 4.6, 70.0), (3.0, 4.6, 0.0)], dt=6 * HOUR,
                     n_steps=40, n_time=11, u=SHEAR, layout=layout))
    east = (t["lon"][:, -1] - 3.0) * M * np.cos(np.radians(4.6))
    np.testing.assert_allclose(east, [169714.2857, 259200.0], rtol=1e-6)
    np.testing.assert_allclose(t["lat"], 4.6, rtol=0, atol=1e-12)


#: integrator -> where in the step the current is taken that moves the particle, for a current
#: that changes linearly in time
_AT = {"euler": 0.0, "rk2": 0.5, "rk4": 0.5}


@pytest.mark.parametrize("mode", ["interpolated", "discrete"])
@pytest.mark.parametrize("layout", ["node", "element"])
@pytest.mark.parametrize("integrator", ["euler", "rk2", "rk4"])
def test_stage_time_weights(tmp_path, integrator, layout, mode):
    """The current of record ``k`` is ``1 + k/2`` times the profile.  A step from ``t`` moves by
    the mean over the draft at ``t`` (Euler) or at the middle of the step (RK2, and RK4, exact
    for a linear change), in the first and the last interval of the records and in discrete mode,
    where the last step has no next record and keeps its own.
    Mutants: the stage weight 0 -> red (RK2, RK4); ``dt / record interval`` in place of ``dt /
    dt_to_next`` -> red (RK2, RK4 between the records)."""
    n_time = 4
    discrete = mode == "discrete"
    dt, n_steps = (DAY, n_time) if discrete else (6 * HOUR, 4 * (n_time - 1))
    t = P.run(P.case(tmp_path, seeds=[(4.0, 4.6, 70.0), (4.0, 4.6, 0.0)], dt=dt, n_steps=n_steps,
                     n_time=n_time, u=lambda k, x, y: (1.0 + 0.5 * k) * SHEAR[:, None],
                     layout=layout, integrator=integrator,
                     numerics={"temporal_interp": not discrete}))
    start = np.arange(n_steps) * dt / DAY
    at = start + _AT[integrator] * dt / DAY
    if discrete:
        at[-1] = start[-1]
    lon = np.column_stack([np.full(2, 4.0), t["lon"]])
    step = np.diff(lon, axis=1) * M * np.cos(np.radians(4.6))
    want = np.outer([MEAN_70, 0.30], dt * (1.0 + 0.5 * at))
    np.testing.assert_allclose(step, want, rtol=1e-9)


def test_fused_rk2_3d_equals_unfused(tmp_path, monkeypatch):
    """3-D RK2 with node velocities: the fused path in blocks of 1 and of 16384 particles and the
    unfused path give the same bytes in a current that varies in space, depth and time.
    Mutant: the depths of the whole array read in every block -> red."""
    from kelp.backends.numba import rk_driver
    rng = np.random.default_rng(1)
    seeds = [(*rng.uniform(3.5, 6.5, 2), d) for d in rng.uniform(1.0, 390.0, 25)]
    mesh = P.box(tmp_path)
    data = P.flow(tmp_path, mesh, _sheared, _sheared_v)
    families = []
    choice = integrators._fused_choice

    def run(name, *, block=rk_driver.DEFAULT_BLOCK, fused=True):
        def chosen(*a, **k):
            families.append(choice(*a, **k) if fused else "unfused")
            return families[-1]
        monkeypatch.setattr(integrators, "_fused_choice", chosen)
        monkeypatch.setitem(rk_driver.generic_step.__kwdefaults__, "block", block)
        return P.run(P.case(tmp_path / name, mesh=mesh, data=data, seeds=seeds, dt=6 * HOUR,
                            n_steps=6, probe={"sample": ["mean"]}))

    a = run("fused")
    assert set(families) == {"rk2_3d_bary_tinterp"}
    others = {"blocks of 1": run("ones", block=1), "unfused": run("unfused", fused=False)}
    assert np.unique(a["vel_u"][:, 0]).size == 25
    for label, b in others.items():
        for name in ("lon", "lat", "status", "vel_u", "vel_v", "probe_um"):
            assert_bitwise(a[name], b[name], f"{label}: {name}")


# ---------------------------------------------------------------------------
# the samples of the step start
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kelvin", [False, True])
def test_depths_of_scalars(tmp_path, kelvin):
    """Temperature at the end of the draft, its mean over the draft and the mean of the melt
    rate.  Draft 70 m over a deep bed: 2.1333 °C at the keel (between the middles of the layers
    at 37.5 and 75 m), the mean 225/70.  Draft 150 m over a bed at 60 m: the last wet layer
    (3 °C) goes on, so the mean is 485/150.  The sample without a depth stays at the surface.
    Mutant: the depth of the particle in place of the property -> red."""
    bed = lambda lon, lat: np.where(lon > 5.5, 60.0, 400.0)
    offset = 273.15 if kelvin else 0.0
    t = P.run(P.case(tmp_path, seeds=[(3.6, 4.6, 70.0), (7.6, 4.6, 150.0)], dt=6 * HOUR,
                     n_steps=2, bed=bed, u=0.0, temp=TEMP + offset,
                     probe={"sample": ["temp"], "offset": offset}))
    np.testing.assert_array_equal(t["probe_temp_ok"], 1.0)

    def rate(values, thickness):
        c1, c2 = P.RATE
        values, thickness = np.asarray(values, float), np.asarray(thickness, float)
        return ((c1 * values + c2 * values ** 2) * thickness).sum() / thickness.sum()

    want = {"probe_ttop": (5.0, 5.0), "probe_tkeel": (3.0 - 32.5 / 37.5, 3.0),
            "probe_tmean": (225.0 / 70.0, 485.0 / 150.0)}
    for name, values in want.items():
        np.testing.assert_allclose(t[name][:, 0], np.array(values) + offset, rtol=1e-12,
                                   err_msg=name)
    np.testing.assert_allclose(t["probe_trate"][:, 0], [
        rate([5, 4, 3, 2], [10, 15, 25, 20]), rate([5, 4, 3], [10, 15, 125])], rtol=1e-11)


def test_samples_at_the_step_start(tmp_path):
    """Between the records the samples have the time of the step start, and the position: with a
    current and a temperature that grow by half their first value per day, step ``g`` of 6 h
    sees ``1 + g/8`` times the first record.  Mutant: the weight of the step start left out
    (``alpha0 = 0``) -> red."""
    grow = lambda base: lambda k, x, y: (1.0 + 0.5 * k) * base[:, None]
    t = P.run(P.case(tmp_path, seeds=[(4.0, 4.6, 70.0)], dt=6 * HOUR, n_steps=8,
                     u=grow(SHEAR), v=grow(-SHEAR), temp=grow(TEMP),
                     probe={"sample": ["mean", "top", "temp"]}))
    f = 1.0 + np.arange(8) / 8.0
    for name, first in (("probe_um", MEAN_70), ("probe_vm", -MEAN_70), ("probe_ut", 0.3),
                        ("probe_vt", -0.3), ("probe_tmean", 225.0 / 70.0),
                        ("probe_tkeel", 3.0 - 32.5 / 37.5)):
        np.testing.assert_allclose(t[name][0], first * f, rtol=1e-12, err_msg=name)
    for name in ("probe_m_ok", "probe_t_ok", "probe_temp_ok"):
        np.testing.assert_array_equal(t[name], 1.0)


def _parts(tmp_path, **kw):
    """The mesh of a small box and the velocity of its first record."""
    from kelp.core.config import load_config
    from kelp.readers import get_reader
    config = load_config(str(P.case(tmp_path, seeds=[(5.0, 5.0, 70.0)], dt=HOUR, n_steps=1,
                                    u=SHEAR, temp=TEMP, grid={"half": 2.0}, **kw)))
    reader = get_reader("fesom2")
    mesh = reader.load_mesh(config.mesh)
    ds = reader.open_dataset(config.data.ncinput)
    return mesh, reader.read_velocities(ds, 0, mesh, config.mode, sample_vars=["temp"])


def _field(evaluator, role, **kw):
    return registry.ColumnField(**{
        "module": "draft_probe", "module_id": 122, "kind": "passive_step", "evaluator": evaluator,
        "role": role, "north": None, "source_var": None, "depth_from": "d", "params": None,
        "offset_const": None, **kw})


def test_sampled_statuses_and_tables(tmp_path):
    """A sample exists for the particles with a live position (alive, surfaced, settled,
    beached) and is 0 with the validity 0 for the others; the tables of the columns are built at
    their first use, one for velocities and scalars on the nodes, and none for the top layer.
    Mutants: every particle sampled -> red; one pass for the mean and the layer at one depth ->
    red."""
    from kelp.core.particles import make_state
    from kelp.engine.velocity_terms import sample_columns
    mesh, vel = _parts(tmp_path)
    state = make_state(np.full(6, 5.1), np.full(6, 4.8)).replace(
        status=np.array([1, 0, 6, 7, 2, 3], np.int32), extras={"d": np.full(6, 70.0)})
    tables = {}
    kw = dict(tables=tables, constants={}, sample_interp="nearest")
    top = sample_columns([_field("column_top", "a", north="b", depth_from=None)], vel, mesh, state,
                         **kw)
    assert tables == {} and sorted(top) == [("primary", 122, "a"), ("primary", 122, "b")]
    # the mean over a depth and the layer at it, of the same property
    got = sample_columns([_field("column_mean", "u", north="v"),
                          _field("column_at", "k", north="l"),
                          _field("column_mean", "t", source_var="temp")], vel, mesh, state, **kw)
    assert list(tables) == [("node", 6, True, "layer")]
    live = np.array([1.0, 0.0, 1.0, 1.0, 1.0, 0.0])
    for samples, role, value in ((top, "a", 0.3), (got, "u", MEAN_70), (got, "k", 0.1),
                                 (got, "t", 225.0 / 70.0)):
        field, ok = samples[("primary", 122, role)]
        np.testing.assert_array_equal(ok, live)
        np.testing.assert_allclose(field, value * live, rtol=1e-12)


def test_scalar_not_on_the_layers_refused(tmp_path):
    """The mean needs one value per layer: a field on the interfaces, or without a depth, is
    refused, naming the module and the variable.  Mutant: the check dropped -> red (the
    interface values taken for layers)."""
    from kelp.core.particles import make_state
    from kelp.engine.velocity_terms import sample_columns
    mesh, vel = _parts(tmp_path)
    state = make_state([5.1], [4.8]).replace(extras={"d": np.array([70.0])})
    for shape in ((7, mesh.n_nodes), (mesh.n_nodes,)):
        vel.scalars = {"temp": np.ones(shape)}
        with pytest.raises(ValueError, match="modules.draft_probe: the mean of 'temp' over a "
                                             "depth needs a field on the 6 layers"):
            sample_columns([_field("column_mean", "t", source_var="temp")], vel, mesh, state,
                           tables={}, constants={}, sample_interp="nearest")


@pytest.mark.parametrize("layout,probe,two_d,built", [
    ("node", {"sample": ["mean", "temp"]}, False, ["node"]),
    ("element", {"sample": ["mean", "temp"]}, False, ["element", "node"]),
    ("node", {"anomaly": False, "sample": ["top"]}, False, []),
    ("node", {"anomaly": False, "sample": ["top"]}, True, [])])
def test_tables_built_once_a_run(tmp_path, monkeypatch, layout, probe, two_d, built):
    """A run builds each table of columns once, at its first use, and none when it reads the top
    layer only; a 2-D run reads the top layer of its 2-D fields.
    Mutant: the tables built anew at every step -> red."""
    seen = []
    real = column_mean.column_table

    def table(mesh, layout, n_layers, **kw):
        seen.append(layout)
        return real(mesh, layout, n_layers, **kw)

    monkeypatch.setattr(column_mean, "column_table", table)
    t = P.run(P.case(tmp_path, seeds=[(4.0, 4.6, 70.0)], dt=6 * HOUR, n_steps=3, u=SHEAR,
                     temp=None if two_d else TEMP, layout=layout, probe=probe, two_d=two_d))
    assert sorted(seen) == built
    if "top" in probe["sample"]:
        np.testing.assert_allclose(t["probe_ut"], 0.3, rtol=1e-12)
        np.testing.assert_array_equal(t["probe_t_ok"], 1.0)


def test_max_levels(tmp_path):
    """A run that reads the layers down to 100 m gives the bytes of the whole run for drafts above
    100 m; a draft of 150 m finds no water below the layers read.
    Mutant: the columns of the uncut table -> red (a layer beyond the field)."""
    mesh = P.box(tmp_path)
    data = P.flow(tmp_path, mesh, _sheared, _sheared_v, temp=TEMP)
    kw = dict(mesh=mesh, data=data, seeds=[(4.0, 4.6, 70.0), (5.7, 5.2, 99.0), (6.1, 4.4, 150.0)],
              dt=6 * HOUR, n_steps=5, probe={"sample": ["mean", "top", "temp"]})
    a, b = P.run(P.case(tmp_path / "a", **kw)), P.run(
        P.case(tmp_path / "b", mode={"max_levels": 5}, **kw))
    assert LEVELS[4] == 100.0
    for name in ("lon", "lat", "probe_um", "probe_tmean", "probe_trate"):
        assert_bitwise(a[name][:2], b[name][:2], name)
    # the layers of _sheared: 1, 0.82, 0.64, 0.46 times the top one
    np.testing.assert_allclose(b["probe_um"][2] / b["probe_ut"][2], (
        10 * 1.0 + 15 * 0.82 + 25 * 0.64 + 50 * 0.46) / 150.0, rtol=1e-11)


def test_payload():
    """``(u_a, v_a, u_b, v_b, u_t, v_t)``, the weight of ``b`` and the time to ``t``: between two
    records, on a record, and without a next record.  Mutant: ``t`` taken from ``a`` -> red."""
    from kelp.core.io import LazyLerpField, VelocityField
    from kelp.engine.velocity_terms import column_payload

    def record(x):
        return VelocityField(u=np.full(3, x), v=np.full(3, -x), eta=np.zeros(3))

    a, b = record(1.0), record(2.0)
    lazy = LazyLerpField(a, b, 0.25)
    firsts = lambda p: ([float(x[0]) for x in p[0]], *p[1:])
    assert firsts(column_payload(lazy, b, 100.0)) == ([1, -1, 2, -2, 2, -2], 0.25, 100.0)
    assert firsts(column_payload(lazy, None, None)) == ([1, -1, 2, -2, 2, -2], 0.25, None)
    assert firsts(column_payload(a, b, 100.0)) == ([1, -1, 1, -1, 2, -2], 0.0, 100.0)
    assert firsts(column_payload(a, None, None)) == ([1, -1, 1, -1, 1, -1], 0.0, None)
    assert not {"u", "v"} & set(vars(lazy))         # nothing was blended


def test_info_names_the_averages(tmp_path):
    """``kelp info`` lists the averages and what goes with them; a scalar at the particle's own
    depth is not in the line, as before.  Mutant: only the streams listed -> red."""
    from tests.test_primary_passive import _info
    text = _info(P.case(tmp_path, seeds=[(4.0, 4.6, 70.0)], dt=6 * HOUR, n_steps=3, u=SHEAR,
                        temp=TEMP, probe={"sample": ["mean", "top", "temp"]}))
    line = next(x for x in text.splitlines() if x.lstrip().startswith("fields:"))
    assert line.split("fields:")[1].strip() == (
        "primary t_keel (temp, at the depth probe_depth), "
        "primary u_anom/v_anom (velocity, mean over probe_depth minus top layer), "
        "primary u_mean/v_mean (velocity, mean over probe_depth), "
        "primary u_top/v_top (velocity, top layer), "
        "primary t_mean (temp, mean over probe_depth), "
        "primary t_rate (temp, mean over probe_depth)")
