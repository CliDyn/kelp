"""Statistics weights taken every step from a particle property.

``statistics.weights: {property, quantum, max, units}``: at every step end the
weight of a particle is the value of a float64 property of the run's modules,
and the items add ``q_p = rint(value / quantum)`` (int64, ties to even) where a
count adds 1.  The headroom term comes from ``max / quantum``, never from the
values; a value that is not finite or beyond ``max`` stops the run.  The
property's writer is the module of ``tests/_weight_probe`` (``wprobe = wprobe *
factor`` at every step, or a set value at one step); the runs are configured
runs on the synthetic z-level case of ``tests/_column_runs``.  Every expected
integer is formed here from the seed weights; each test names the change of the
source that turns it red.
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import kelp
from kelp.core.config import NumericsConfig, load_config
from kelp.core.particles import make_state
from kelp.core.properties import Extras, PropertySpec
from kelp.statistics import open_statistics
from kelp.statistics.config import (WeightsSpec, check_weights_property, info_lines,
                                    parse_statistics)
from kelp.statistics.weights import (DynamicWeights, check_start_values, merged_record,
                                     record_section, resolve_weights)
from tests._info_refusal import refusal
from tests import _column_runs as cr
from tests import _stats_synth as synth
from tests import _weight_probe as wp

#: the weights of the eight seeds of ``_column_runs``
WEIGHTS = [2e5, 5e5, 1e6, 0.1, 3.0, 7.0, 12.5, 100.25]
GRID = {"g": {"lonlat": {"lon": [4.0, 6.0, 0.5], "lat": [4.0, 6.0, 0.5]}},
        "fine": {"lonlat": {"lon": [4.0, 6.0, 0.01], "lat": [4.0, 6.0, 0.01]}}}
WINDOW = {"w": {"every_days": 1.0}}
DYNAMIC = {"property": "wprobe", "quantum": 1.0, "max": 1e6, "units": "individuals"}
COUNTS = {"name": "c", "type": "counts", "grid": "g", "by": ["cell"], "weighted": True}
BUDGET = {"name": "b", "type": "budget", "window": "w", "by": ["window"], "weighted": True}


def _register(cls=wp.WeightProbe):
    from kelp.engine import registry
    registry.register_module(cls)


@pytest.fixture(autouse=True)
def _module(monkeypatch):
    """The module registered for one test; each run writes its drivers beside its output."""
    from kelp.engine import registry
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    _register()


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    return cr.zlevel_case(tmp_path_factory.mktemp("dynamic_weights"))


def _section(items, weights=DYNAMIC, **top):
    raw = {"grids": GRID, "windows": WINDOW, "items": items}
    if weights is not None:
        raw["weights"] = weights
    raw.update(top)
    return copy.deepcopy(raw)


def _seed_text(weights, header="", rows=cr.SEEDS):
    if weights is not None:
        rows = [(*row, 0.0, w) for row, w in zip(rows, weights)]
    return header + "".join(" ".join(repr(float(x)) for x in row) + "\n" for row in rows)


def _config(folder: Path, case, *, items=(COUNTS,), weights=DYNAMIC, seeds=WEIGHTS, probe=None,
            header="", section=None, n_steps=6, rows=cr.SEEDS, **kw) -> Path:
    """The YAML of a run of the module with a statistics section and a seed file (``seeds``:
    the weight column, None: no column)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "seeds.dat"
    path.write_text(_seed_text(seeds, header, rows))
    kw.setdefault("integrator", "euler")
    kw.setdefault("numerics", {"dt": 600.0})
    kw.setdefault("output", "out.zarr")
    return cr.config(folder, *case, seeds=path, n_steps=n_steps,
                     modules={"weight_probe": probe or {}},
                     statistics=_section(list(items), weights) if section is None else section,
                     **kw)


def _main(*args) -> int:
    from kelp.cli.main import main
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return int(main([str(a) for a in args]) or 0)


def _run(cfg: Path, *extra) -> Path:
    """``kelp run``; the statistics store."""
    assert _main("run", cfg, *extra) == 0
    return Path(cfg).parent / "out_stats.zarr"


def _refused_run(cfg: Path, *extra) -> str:
    with refusal(ValueError) as exc:
        _main("run", cfg, *extra)
    return str(exc.value)


def _info(cfg: Path):
    """``(exit code, output, error text)`` of ``kelp info``."""
    from kelp.cli.main import main
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
            warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rc = int(main(["info", str(cfg)]) or 0)
    return rc, out.getvalue(), err.getvalue()


def _weight_lines(out: str):
    """The ``weights:`` line of ``kelp info`` and the lines indented below it."""
    lines = out.splitlines()
    i = [k for k, ln in enumerate(lines) if ln.startswith("    weights:")]
    assert len(i) == 1, out
    below = []
    for ln in lines[i[0] + 1:]:
        if not ln.startswith("      "):
            break
        below.append(ln)
    return [lines[i[0]]] + below


def _generation(store):
    from kelp.statistics.store import read_generation
    return read_generation(str(store))


def _outputs(folder: Path):
    return sorted(p.name for p in folder.iterdir() if p.name.startswith("out"))


# ---------------------------------------------------------------------------
# The configuration
# ---------------------------------------------------------------------------


def test_parse_rules(tmp_path):
    """``property`` and ``max`` together, ``max >= quantum`` and ``rint(max / quantum) < 2**53``.
    Mutants: ``<=`` for the limit 2**53 -> red; ``max > quantum`` -> red."""
    def parse(**weights):
        return parse_statistics(_section([COUNTS], weights), tmp_path)

    got = parse(**DYNAMIC)
    assert got.weights == WeightsSpec(1.0, "individuals", "wprobe", 1e6)
    assert json.loads(got.text)["weights"] == {
        "quantum": 1.0, "units": "individuals", "property": "wprobe", "max": 1e6}
    static = parse(quantum=1.0)
    assert static.weights == WeightsSpec(1.0) and (static.weights.property,
                                                   static.weights.max) == (None, None)
    assert json.loads(static.text)["weights"] == {"quantum": 1.0, "units": None}

    p = "statistics.weights"
    for weights, text in (
            ({"quantum": 1.0, "max": 5.0},
             f"{p}.max: valid only with statistics.weights.property; a weight from the seed file "
             "is bounded by its values"),
            ({"quantum": 1.0, "property": "", "max": 5.0}, f"{p}.property: got ''"),
            ({"quantum": 1.0, "property": 3, "max": 5.0}, f"{p}.property: got 3 (int)"),
            ({"quantum": 1.0, "property": "wprobe"},
             f"{p}.max: required with statistics.weights.property (the largest |value| the "
             "property takes)"),
            ({"quantum": 2.0, "property": "wprobe", "max": 1.5},
             f"{p}.max: 1.5 is below quantum 2.0; valid: max >= quantum"),
            ({"quantum": float("inf"), "property": "wprobe", "max": 1.0}, f"{p}.quantum: got inf"),
            ({"quantum": 0, "property": "wprobe", "max": 1.0}, f"{p}.quantum: got 0"),
            ({"quantum": 1.0, "property": "wprobe", "max": float("nan")}, f"{p}.max: got nan"),
            ({"quantum": 1.0, "property": "wprobe", "max": 2.0 ** 53},
             f"{p}.max: max / quantum rounds to 9007199254740992, which is not below 2**53; "
             "valid: a smaller max or a larger quantum"),
            ({"quantum": 1e-300, "property": "wprobe", "max": 1e300},
             f"{p}.max: max / quantum rounds to inf, which is not below 2**53")):
        with pytest.raises(ValueError) as exc:
            parse(**weights)
        assert str(exc.value).startswith(text), str(exc.value)
    assert parse(quantum=2.0, property="wprobe", max=2.0).weights.max == 2.0
    assert parse(quantum=1.0, property="wprobe", max=2.0 ** 53 - 1).weights.max == 2.0 ** 53 - 1


def test_property_resolution(tmp_path, case):
    """The property must be a float64 property of the run's modules, of scope ``record`` and kept
    in the restart; checked by ``load_config`` and by a run of a config built in Python.
    Mutant: the check left out of ``check_statuses`` -> red."""
    from kelp.tracking import run_tracking
    count = PropertySpec("wcount", "int32", to_write=False)

    class Other(wp.WeightProbe):
        name = "weight_other"
        module_id = 103

        def properties(self):
            return (count,)

        def kernels(self):
            return ()

    good = load_config(str(_config(tmp_path / "run", case)))
    head = "statistics.weights.property: "
    unknown = (head + "'missing' is not a property of the run's modules; valid: a float64 "
               "property of a configured module ")
    path = _config(tmp_path / "yaml", case, weights={**DYNAMIC, "property": "missing"})
    with pytest.raises(ValueError, match=re.escape(unknown + "(weight_probe: wprobe)")):
        load_config(str(path))

    def refused(name, modules):
        w = dataclasses.replace(good.statistics.weights, property=name)
        cfg = dataclasses.replace(good, modules=modules, statistics=dataclasses.replace(
            good.statistics, weights=w))
        with contextlib.redirect_stdout(io.StringIO()), pytest.raises(ValueError) as exc:
            run_tracking(cfg)
        return str(exc.value)

    assert refused("missing", {"weight_probe": {}}) == unknown + "(weight_probe: wprobe)"
    assert refused("missing", {"weight_probe": {"second": True}}) == (
        unknown + "(weight_probe: wprobe, wseed)")
    assert refused("missing", None) == unknown + "(the run has no modules section)"
    assert _outputs(tmp_path / "run") == []

    # an int32 property and one not kept in the restart
    stats = good.statistics
    fresh = PropertySpec("wfresh", "float64", restart=False, to_write=False)
    whole = PropertySpec("wsum", "float64", scope="trajectory")
    for spec, text in ((count, "int32 property (scope record, restart True)"),
                       (fresh, "float64 property (scope record, restart False)"),
                       (whole, "float64 property (scope trajectory, restart True)")):
        named = dataclasses.replace(stats, weights=dataclasses.replace(
            stats.weights, property=spec.name))
        with pytest.raises(ValueError) as exc:
            check_weights_property(named, (count, fresh, whole))
        assert str(exc.value) == (f"{head}'{spec.name}' is a {text}; valid: a float64 property of "
                                  "scope record kept in the restart")
    check_weights_property(stats, (PropertySpec("wprobe", "float64"),))
    static = dataclasses.replace(stats, weights=WeightsSpec(1.0))
    check_weights_property(static, None)                       # a static weight: no property
    _register(Other)
    both = {"weight_probe": {}, "weight_other": {}}
    assert "is a int32 property (scope record, restart True)" in refused("wcount", both)
    # only what fits is listed
    assert refused("missing", both) == unknown + "(weight_probe: wprobe)"
    assert refused("missing", {"weight_other": {}}) == unknown + "(the run's modules have none)"


def _write_layers(path: Path, n: int) -> str:
    """``n`` label layers on the grid ``g``, every one label 0 everywhere."""
    import xarray as xr
    c = 4.25 + 0.5 * np.arange(4)
    xr.Dataset({"label": (("layer", "lat", "lon"), np.zeros((n, 4, 4), dtype=np.int32))},
               coords={"lon": c, "lat": c}).to_netcdf(path)
    return str(path)


SCOPE = {"particles": 10_000_000, "steps": 8760}
SUMS = {"name": "s", "type": "sums", "grid": "g", "by": ["cell"], "quantities": ["z"],
        "weighted": True}
LAYERED = {"name": "s", "type": "sums", "labels": "ten", "by": ["label"], "quantities": ["z"],
           "weighted": True}
BIG = {"particles": 2 ** 20, "steps": 2 ** 20}


@pytest.mark.parametrize("item, quantum, limit, scope, z, refused", [
    (BUDGET, 0.01, 1e6, SCOPE, None, None),
    (BUDGET, 1.0, 105289635.0, SCOPE, None, None),
    (BUDGET, 1.0, 105289636.0, SCOPE, None, "outside_weight"),
    ({**BUDGET, "every_steps": 100}, 1.0, 105289636.0, SCOPE, None, "outside_weight"),
    (SUMS, 100.0, 1e6, SCOPE, None, None),
    (SUMS, 50.0, 1e6, SCOPE, None, "wsum_z"),
    (SUMS, 1.0, 17548.0, SCOPE, None, None),
    (SUMS, 1.0, 17549.0, SCOPE, None, "wsum_z"),
    (SUMS, 50.0, 1e6, SCOPE, {"quantum": 20.0, "max": 12000.0}, None),
    (LAYERED, 1.0, 1754.0, SCOPE, None, None),
    (LAYERED, 1.0, 1755.0, SCOPE, None, "wsum_z"),
    (BUDGET, 1.0, 2.0 ** 23, BIG, None, "outside_weight"),
    (BUDGET, 1.0, 2.0 ** 23 - 1, BIG, None, None),
])
def test_headroom_terms(tmp_path, case, item, quantum, limit, scope, z, refused):
    """The int64 bound with the term ``rint(max / quantum)``: the run's preflight and ``kelp
    info`` give one verdict, while every particle weighs 1 (far below ``max``).
    Mutants: the term from the start values -> red; ``wsum`` without the quantity's ``i_max`` ->
    red; ``outside_weight`` with the step bound of the window -> red."""
    top = {"headroom": scope}
    if z is not None:
        top["quantities"] = {"z": z}
    if item is LAYERED:
        top["labels"] = {"ten": {"grid": "g", "file": _write_layers(tmp_path / "ten.nc", 10),
                                 "var": "label"}}
    section = _section([item], {**DYNAMIC, "quantum": quantum, "max": limit}, **top)
    c3 = synth.case_3d(n_time=4)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    stats = synth.stats_for(section, c3, tmp_path, n_particles=2, planned_steps=2,
                            numerics=numerics, modules={"weight_probe": {}})
    state = make_state(np.array([4.6, 5.2]), np.array([4.8, 5.1]), np.array([5.0, 6.0]))

    def preflight():
        stats.preflight(state=state, mesh=c3.mesh, mode=c3.mode, numerics=numerics, ds=c3.ds,
                        sim_time_start=0.0, start_time_idx=0, file_times=c3.file_times,
                        n_time_total=4, on_exhausted="stop", temporal_interp=True, dt=3600.0,
                        direction=1, start_step_i=0, n_steps=2, particle_offset=0,
                        realization_id=0)

    cfg = _config(tmp_path / "info", case, section=section, seeds=[1.0] * 8)
    if refused is None:
        preflight()
        assert stats.weights.max_term == int(np.rint(limit / quantum))
        rc, _out, err = _info(cfg)
        assert rc == 0, err
        return
    with pytest.raises(ValueError, match=rf"accumulator '{refused}' could reach .*2\*\*63"
                                         r".*a larger statistics\.weights\.quantum"):
        preflight()
    rc, _out, err = _info(cfg)
    assert rc == 1 and f"accumulator '{refused}' could reach" in err, err
    assert err.strip() == "error: statistics: " + _refused_run(cfg)
    assert _outputs(tmp_path / "info") == []


def test_interval_items_refused(tmp_path):
    """An item that books an interval at its end takes no weight that changes on the way.
    Mutant: ``regions`` left out of the list -> red."""
    top = {"labels": {"boxes": {"grid": "g", "boxes": {"west": [4.0, 5.0, 4.0, 6.0]}}},
           "fields": {"ssh": {"grid": "g", "file": "ssh.nc", "var": "zos"}}}
    items = {
        "regions": {"name": "r", "type": "regions", "labels": "boxes"},
        "field_events": {"name": "e", "type": "field_events", "field": "ssh", "levels": [0.0],
                         "holds": [{"offset": 0.1, "days": 7}]},
        "field_excursions": {"name": "x", "type": "field_excursions", "field": "ssh",
                             "levels": [0.0], "offsets": [0.1], "duration_edges_days": [0, 1]}}
    for kind, item in items.items():
        both = [COUNTS, {**item, "weighted": True}]
        with pytest.raises(ValueError) as exc:
            parse_statistics(_section(both, **top), tmp_path)
        assert str(exc.value) == (
            f"statistics.items[1] ({kind}): weighted: true with a weight that changes during the "
            "run (statistics.weights.property) is not defined for an item that books an interval "
            "at its end; valid: weighted: false, or a weight from the seed file "
            "(statistics.weights without property)")
        parse_statistics(_section(both, {"quantum": 1.0}, **top), tmp_path)
        parse_statistics(_section([COUNTS, item], **top), tmp_path)


# ---------------------------------------------------------------------------
# The integers of a step
# ---------------------------------------------------------------------------


def _quantise(values, quantum, limit, *, numpy_pass=False):
    from kelp.statistics import weights_kernel as wk
    values = np.asarray(values, dtype=np.float64)
    q = np.full(values.shape, -7, dtype=np.int64)
    flags = np.full(values.shape, 9, dtype=np.uint8)
    f = wk._quantise_numpy if numpy_pass else wk.quantise_dynamic
    return int(f(values, quantum, limit, q, flags)), q.tolist(), flags.tolist()


@pytest.mark.parametrize("numpy_pass", [False, True])
def test_quantise_ties_to_even(numpy_pass):
    """Half to even, zero accepted, signs kept, a failing slot 0 with its flag set; the pass
    without Numba gives the same.
    Mutants: ``floor(x)`` -> red; ``floor(x + 0.5)`` -> red."""
    def q(values, quantum=1.0, limit=1e6):
        return _quantise(values, quantum, limit, numpy_pass=numpy_pass)

    assert q([2.5, 3.5, 2.4999, 0.0]) == (0, [2, 4, 2, 0], [0] * 4)
    assert q([-2.5, -3.5, 1e6, -1e6, 0.4]) == (0, [-2, -4, 10 ** 6, -10 ** 6, 0], [0] * 5)
    above = np.nextafter(1e6, 2e6)
    assert q([np.nan, 5.0, np.inf, -np.inf, above, -above]) == (
        5, [0, 5, 0, 0, 0, 0], [1, 0, 1, 1, 1, 1])
    top = 2.0 ** 53 - 1
    assert q([top, -top, top - 1], 1.0, top) == (
        0, [2 ** 53 - 1, 1 - 2 ** 53, 2 ** 53 - 2], [0] * 3)


def test_kernel_and_numpy_pass_agree():
    """The compiled pass equals ``np.rint(w / quantum)`` on 20000 values of both signs."""
    rng = np.random.default_rng(5)
    w = rng.uniform(-1.0, 1.0, 20000) * 10.0 ** rng.integers(-6, 7, 20000)
    for quantum in (0.3, 0.25, 7e-3):
        n, q, _ = _quantise(w, quantum, 1e6)
        assert n == 0
        np.testing.assert_array_equal(q, np.rint(w / quantum).astype(np.int64))
        assert _quantise(w, quantum, 1e6, numpy_pass=True)[1] == q


def test_bound_with_non_power_of_two_quantum(tmp_path):
    """Quantum 0.3 at the bound: the quotient of an accepted value is an exact integer below
    2**53, also where rebuilding the weight from its integer would give another integer."""
    def parse(limit):
        return parse_statistics(_section([COUNTS], {**DYNAMIC, "quantum": 0.3, "max": limit}),
                                tmp_path).weights

    limit = 2702159776422297.0
    spec = parse(limit)
    assert DynamicWeights.from_spec(spec, 1).max_term == 9007199254740990
    with pytest.raises(ValueError, match="rounds to 9007199254740992, which is not below"):
        parse(2702159776422297.5)
    k = 3948560491408569
    w = k * 0.3
    want = 3948560491408570                                # not k: no path may rebuild k
    assert int(np.rint(w / 0.3)) == want
    assert _quantise([w, limit], 0.3, limit)[:2] == (0, [want, 9007199254740990])
    assert _quantise([w], 0.3, limit, numpy_pass=True)[1] == [want]
    assert resolve_weights(WeightsSpec(0.3), np.array([w]), n_particles=1).q.tolist() == [want]


def test_term_floor():
    """The headroom term is at least 1 (built directly: no configuration has max < quantum).
    Mutant: the floor dropped -> red."""
    dw = DynamicWeights(property="p", quantum=1.0, max=0.4, units=None, n=1)
    assert dw.max_term == 1 and type(dw.max_term) is int
    assert DynamicWeights("p", 0.01, 1e6, None, 1).max_term == 10 ** 8


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("probe, shown", [
    ({"nan": True}, "nan"),
    ({"value": 1e6 * (1 + 2.0 ** -52)}, repr(1e6 * (1 + 2.0 ** -52)))])
def test_value_check_stops_the_run(tmp_path, case, probe, shown):
    """A property beyond ``max``, or NaN, at the end of step 5 stops the run there with the
    particle and the step named; the checkpoint of step 4 stays loadable.
    Mutant: the per-step check removed -> red."""
    from kelp.writers import load_restart
    assert shown == "nan" or float(shown) > 1e6
    cfg = _config(tmp_path, case, probe={"at": 5, **probe}, n_steps=8,
                  header="# kelp particle_offset 40\n",
                  section=_section([COUNTS], headroom={"particles": 100, "steps": 10}))
    text = _refused_run(cfg, "--checkpoint-freq", 5)
    assert text == (f"statistics.weights: the property wprobe of particle 40 is {shown} at the end "
                    "of step 5, beyond max 1000000.0 (or not finite) (8 particles fail at this "
                    "step); valid: a larger statistics.weights.max")
    restart = load_restart(str(tmp_path / "out_stats_restart.nc"))
    np.testing.assert_array_equal(restart["state"].extras["wprobe"], WEIGHTS)
    assert restart["statistics"] is not None


def test_start_value_above_max_refused(tmp_path, case):
    """A seed weight above ``max``: refused before any output, the particle named; ``kelp info``
    gives the same message."""
    seeds = list(WEIGHTS)
    seeds[3] = 1000001.0
    cfg = _config(tmp_path, case, seeds=seeds)
    text = _refused_run(cfg)
    assert text == ("statistics.weights: the property wprobe of particle 3 is 1000001.0 at the "
                    "start of the run, beyond max 1000000.0 (or not finite); valid: a larger "
                    "statistics.weights.max")
    assert _outputs(tmp_path) == []
    rc, _out, err = _info(cfg)
    assert rc == 1 and err.strip() == "error: statistics: " + text
    # a scalar start value is checked once
    with pytest.raises(ValueError, match="of particle 12 is inf at the start of the run, beyond "
                                         r"max 5\.0 \(or not finite\); valid"):
        check_start_values(WeightsSpec(1.0, None, "p", 5.0), np.float64("inf"),
                           particle_offset=12, where="at the start of the run")


def _spy_updates(monkeypatch):
    """What each ``StatisticsSet.update`` saw: ``(g, status after, property before, property
    after, weight_q)``."""
    from kelp.statistics.collection import StatisticsSet
    seen, real = [], StatisticsSet.update

    def update(self, prev_state, state, g, *args, **kwargs):
        real(self, prev_state, state, g, *args, **kwargs)
        assert not self.ctx.weight_q.flags.writeable           # one buffer, no item writes it
        seen.append((g, state.status.copy(), prev_state.extras["wprobe"].copy(),
                     state.extras["wprobe"].copy(), self.ctx.weight_q.copy(),
                     int(self.item("c").commit()["weight"].data.sum())))
    monkeypatch.setattr(StatisticsSet, "update", update)
    return seen


def test_weight_from_post_step_state(tmp_path, case, monkeypatch):
    """A property halved at every step: the weight a count adds at step ``g`` is
    ``rint(w0 * 0.5**(g + 1))``, the value after the step.
    Mutants: ``q`` from the state before the step -> red; ``q`` formed once at the start ->
    red."""
    seen = _spy_updates(monkeypatch)
    seeds = [2e5, 5e5, 1e6, 0.1, 3.0, 7.0, 12.0, 101.0]
    store = _run(_config(tmp_path, case, seeds=seeds, probe={"factor": 0.5}, n_steps=5))
    assert [s[0] for s in seen] == list(range(5))
    total = 0
    for g, status, before, after, q, running in seen:
        want = np.rint(np.array(seeds) * 0.5 ** (g + 1)).astype(np.int64)
        np.testing.assert_array_equal(after, np.array(seeds) * 0.5 ** (g + 1))
        np.testing.assert_array_equal(before, np.array(seeds) * 0.5 ** g)
        np.testing.assert_array_equal(q, want)
        assert (status == 1).all()                             # every particle is counted
        total += int(want.sum())
        assert running == total
    gen = _generation(store)
    assert int(gen["dense"]["c"]["weight"][0].sum()) == total
    attrs = gen["item_attrs"]["c"]
    assert (attrs["weight_property"], attrs["weight_max"], attrs["weight_quantum"],
            attrs["weight_units"]) == ("wprobe", 1e6, 1.0, "individuals")

    ds = open_statistics(str(store)).items["c"]
    assert ds["weight"].dtype == np.float64 and ds["weight"].attrs["units"] == "individuals"
    np.testing.assert_array_equal(
        ds["weight"].values,
        gen["dense"]["c"]["weight"][0].astype(np.float64) * attrs["weight_quantum"])
    assert float(ds["weight"].sum()) == total * attrs["weight_quantum"]
    assert (ds.attrs["weight_property"], ds.attrs["weight_max"]) == ("wprobe", 1e6)


def test_no_value_check_in_preflight(tmp_path, case):
    """The values are checked at the start of the run and in ``begin``, not in the set's
    preflight, which runs before the properties exist.
    Mutant: the check moved into ``preflight`` -> red (every fresh run refused)."""
    _run(_config(tmp_path / "run", case, n_steps=2))

    c2 = synth.case_2d(n_time=4)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    init = make_state(np.array([4.1, 4.6]), np.array([4.1, 4.1]))
    store = tmp_path / "s.zarr"

    def build(**kw):
        return synth.stats_for(_section([COUNTS]), c2, tmp_path, n_particles=2, planned_steps=4,
                               numerics=numerics, modules={"weight_probe": {}},
                               output_path=str(store), **kw)

    # a direct call without the modules: refused before any output
    with pytest.raises(ValueError, match=r"'wprobe' is not a property of the run's modules.*the "
                                         "run has no modules section"):
        synth.run(c2, init, numerics, n_steps=4, stats=build())
    assert not store.exists()
    no_property = (r"^statistics\.weights\.property: the state has no float64 property 'wprobe' of "
                   r"2 particles; valid: a state from the run's modules \(run_single_realization "
                   r"builds it\)$")
    for extras, text in (
            ({}, no_property),
            ({"wprobe": np.ones(2, dtype=np.float32)}, no_property),
            ({"wprobe": np.array([1.0, -1000000.5])},
             "of particle 1 is -1000000.5 at the start of the run, beyond max")):
        s = build()
        with pytest.raises(ValueError, match=text):
            _begin(s, c2, init.replace(extras=Extras(extras)), numerics)
        assert not store.exists() and s.ctx is None
    with pytest.raises(ValueError, match=re.escape(
            "build_statistics_set: particle_weights given, but statistics.weights.property takes "
            "the weight from the particle property; valid: no particle_weights")):
        build(particle_weights=np.ones(2))


def _begin(stats, case, state, numerics, particle_offset=0):
    stats.begin(mesh=case.mesh, state=state, mode=case.mode, numerics=numerics, t_g0=0.0,
                on_axis=True, epoch=None, dt=3600.0, direction=1, start_step_i=0, n_steps=4,
                particle_offset=particle_offset, realization_id=0)


def _two_failures(tmp: str) -> str:
    """The refusal of a step in which the particles of the slots 17 and 3 are beyond ``max``
    (run in a process of its own)."""
    from kelp.core.config import DataConfig
    _register()
    n = 40
    c2 = synth.case_2d(n_time=4)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    stats = synth.stats_for(
        _section([COUNTS], headroom={"particles": 1000, "steps": 4}), c2, Path(tmp),
        n_particles=n, planned_steps=4, numerics=numerics, modules={"weight_probe": {}},
        particle_offset=100, data=DataConfig(particle_offset=100))
    state = make_state(np.full(n, 4.6), np.full(n, 4.6)).replace(
        extras=Extras({"wprobe": np.ones(n)}))
    _begin(stats, c2, state, numerics, particle_offset=100)
    stats.update(state, state, 0)
    values = np.ones(n)
    values[17], values[3] = np.inf, 2e6
    try:
        stats.update(state, state.with_extras(wprobe=values), 1)
    except ValueError as exc:
        return str(exc)
    return "accepted"


@pytest.mark.parametrize("threads", [1, 4])
def test_smallest_failing_particle(tmp_path, threads):
    """The message names the first failing particle and the number of failing ones on every
    thread count.  Mutant: the last failing slot named -> red."""
    root = Path(__file__).resolve().parents[1]
    src = str(Path(kelp.__file__).resolve().parents[1])
    env = dict(os.environ, NUMBA_NUM_THREADS=str(threads),
               PYTHONPATH=os.pathsep.join([src, str(root)]))
    code = ("import sys\nfrom tests.test_statistics_dynamic_weights import _two_failures\n"
            "print(_two_failures(sys.argv[1]))\n")
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path)], env=env, cwd=root,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == (
        "statistics.weights: the property wprobe of particle 103 is 2000000.0 at the end of step "
        "1, beyond max 1000000.0 (or not finite) (2 particles fail at this step); valid: a larger "
        "statistics.weights.max")


#: weights of the runs with every item (small: the squares of ``age_moments`` need headroom)
SMALL = [20.0, 50.0, 100.0, 0.75, 3.0, 7.0, 12.5, 100.25]
#: hourly steps with crossings of the lines and of 25 m, and a particle that leaves the mesh
MOVING = dict(rows=cr.SEEDS[:7] + [(5.995, 5.0, 20.0)], seeds=SMALL, numerics={"dt": 3600.0})
#: every item type that takes a dynamic weight
ALL_ITEMS = [
    COUNTS, BUDGET, SUMS,
    {"name": "f", "type": "failures", "grid": "g", "by": ["cell"], "weighted": True},
    {"name": "x", "type": "crossings", "by": ["line", "direction"], "weighted": True,
     "first_of_set": True, "log": True,
     "lines": {"inline": [{"name": "west", "coords": [[4.615, 4.0], [4.615, 6.0]]},
                          {"name": "east", "coords": [[5.41, 4.0], [5.41, 6.0]]}]}},
    {"name": "h", "type": "horizon_crossings", "by": ["direction"], "depth": 25.0,
     "weighted": True},
    {"name": "p", "type": "snapshots", "grid": "g", "by": ["cell"], "weighted": True,
     "ages_days": [1 / 12]},
    {"name": "a", "type": "age_moments", "by": [], "displacement": True, "weighted": True,
     "ages_days": [1 / 24, 1 / 12]},
    {"name": "t", "type": "face_transports", "grid": "fine", "faces": ["east", "north"],
     "weighted": True},
]


def test_static_parity(tmp_path, case):
    """A property that never changes against the static weight of the same seed column: every
    array of every item equal bit for bit; the records differ in the weights alone."""
    from tests._bitwise import assert_bitwise
    probe = {"factor": 1.0}
    units = {"quantum": 0.25, "units": "individuals"}
    static, dynamic = (
        _generation(_run(_config(tmp_path / name, case, items=ALL_ITEMS, probe=probe,
                                 weights=weights, **MOVING)))
        for name, weights in (("s", units),
                              ("d", {**units, "property": "wprobe", "max": 200.0})))
    for part in ("dense", "tables", "coords"):
        assert static[part].keys() == dynamic[part].keys()
        for item, arrays in static[part].items():
            assert arrays.keys() == dynamic[part][item].keys()
            for name, (arr, _dims) in arrays.items():
                got = dynamic[part][item][name][0]
                if arr.dtype.kind in "US":
                    assert (got == arr).all()
                else:
                    assert_bitwise(got, arr, f"{item}.{name}")
    for item, name in (("c", "weight"), ("b", "weight"), ("s", "wsum_z"), ("s", "n_weight"),
                       ("f", "weight"), ("x", "weight"), ("x", "first_hit_weight"),
                       ("h", "weight"), ("p", "weight"), ("a", "wsum_dx"),
                       ("a", "n_disp_weight"), ("t", "east_weight")):
        assert np.any(static["dense"][item][name][0]), (item, name)     # the events happened
    for item, attrs in static["item_attrs"].items():
        got = dict(dynamic["item_attrs"][item])
        assert (got.pop("weight_property"), got.pop("weight_max")) == ("wprobe", 200.0)
        assert got == attrs
    a, b = (g["root_attrs"]["compat"] for g in (static, dynamic))
    assert a.keys() == b.keys()
    for sec in a:
        va, vb = json.loads(a[sec]["text"]), json.loads(b[sec]["text"])
        if sec == "weights":
            assert vb == {"max": 200.0, "particles": 8, "property": "wprobe", "quantum": 0.25,
                          "units": "individuals"}
            assert set(va) == {"quantum", "units", "particles", "sum_q", "sha256"}
        elif sec == "statistics":
            wa, wb = va.pop("weights"), vb.pop("weights")
            assert va == vb and wb == {**wa, "property": "wprobe", "max": 200.0}
        elif sec in ("run", "data_stat"):               # the folder of each run
            norm = [a[sec]["text"].replace(str(tmp_path / "s"), "<dir>"),
                    b[sec]["text"].replace(str(tmp_path / "d"), "<dir>")]
            if sec == "run":
                assert norm[0] == norm[1]
        else:
            assert va == vb, sec


def test_record_and_resume(tmp_path, case):
    """The compatibility record holds nothing that changes during the run, so the legs of a
    decaying run are accepted and equal the uncut run.
    Mutant: the sum of the integers kept in the record -> red (the resumed leg refused)."""
    from tests import _resume_helpers as rh
    dw = DynamicWeights("bgc_n", 1.0, 1000000.0, "individuals", 1000)
    text = ('{"max":1000000.0,"particles":1000,"property":"bgc_n","quantum":1.0,'
            '"units":"individuals"}')
    assert record_section(dw.record()) == {
        "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest()}
    assert dw.summary_line() == (
        "weights: property bgc_n, quantum 1.0 individuals, max 1000000.0 (1000000 quanta per "
        "particle); taken every step from the particle; a value beyond max stops the run")

    cfgs = [_config(tmp_path / name, case, items=[COUNTS, BUDGET, SUMS], probe={"factor": 0.75})
            for name in ("whole", "cut")]
    with contextlib.redirect_stdout(io.StringIO()):
        rh.uncut(cfgs[0])
        assert rh.jobs(cfgs[1], (1, 3)) == [75, 75, 0]
    whole, cut = (_generation(tmp_path / n / "out_stats.zarr") for n in ("whole", "cut"))
    assert whole["root_attrs"]["compat"]["weights"] == cut["root_attrs"]["compat"]["weights"]
    want = sum(int(np.rint(np.array(WEIGHTS) * 0.75 ** (g + 1)).sum()) for g in range(6))
    for item, arrays in whole["dense"].items():
        for name, (arr, _dims) in arrays.items():
            np.testing.assert_array_equal(cut["dense"][item][name][0], arr, f"{item}.{name}")
    b = cut["dense"]["b"]
    assert int(b["weight"][0].sum() + b["outside_weight"][0].sum()) == want


def test_resumed_values_are_checked_before_the_store(tmp_path, case, monkeypatch):
    """A resumed run checks the restart's values, not the seed column or the initial value."""
    from kelp import tracking
    seen, real = [], tracking._check_weight_start_values

    def check(*args):
        seen.append(args[3])
        return real(*args)

    monkeypatch.setattr(tracking, "_check_weight_start_values", check)
    cfg = _config(tmp_path, case, probe={"factor": 0.5}, n_steps=4)
    args = ("run", cfg, "--resume", "--stop-every", "2")
    assert [_main(*args) for _ in range(2)] == [75, 0]
    assert seen[0] is None
    values = seen[1]["restart"]["state"].extras["wprobe"]
    np.testing.assert_array_equal(values, np.array(WEIGHTS) * 0.5 ** 3)
    values[5] = np.nan
    config = load_config(str(cfg))
    from kelp.engine.registry import resolve_config
    with pytest.raises(ValueError, match="of particle 5 is nan at the start of the run"):
        real(config, resolve_config(config), None, seen[1], np.array(WEIGHTS))


def _shard(folder, case, k, *, weights=DYNAMIC, **kw):
    """The run of the seeds ``4 k .. 4 k + 3`` as a shard of the eight."""
    folder.mkdir(parents=True)
    rows = _seed_text(WEIGHTS).splitlines(keepends=True)[4 * k:4 * k + 4]
    cfg = _config(folder, case, weights=weights, probe={"factor": 0.5},
                  section=_section([COUNTS, BUDGET], weights,
                                   headroom={"particles": 8, "steps": 6}), **kw)
    (folder / "seeds.dat").write_text(f"# kelp particle_offset {4 * k}\n" + "".join(rows))
    return _run(cfg)


def test_merge_rules(tmp_path, case):
    """Shards of one dynamic run merge, their particles summed; a static and a dynamic store, or
    two with another ``max``, do not.
    Mutant: ``property`` and ``max`` not compared in the weights record -> red."""
    from kelp.statistics import merge
    from kelp.statistics.merge import concat_statistics
    a, b = (_shard(tmp_path / f"s{k}", case, k) for k in range(2))
    whole = _run(_config(tmp_path / "whole", case, probe={"factor": 0.5},
                         section=_section([COUNTS, BUDGET],
                                          headroom={"particles": 8, "steps": 6})))
    concat_statistics([str(b), str(a)], str(tmp_path / "merged.zarr"), kind="shards",
                      expected_particles=8)
    got, want = _generation(tmp_path / "merged.zarr"), _generation(whole)
    for item, arrays in want["dense"].items():
        for name, (arr, _dims) in arrays.items():
            np.testing.assert_array_equal(got["dense"][item][name][0], arr, f"{item}.{name}")
    assert json.loads(got["root_attrs"]["compat"]["weights"]["text"]) == {
        "max": 1e6, "particles": 8, "property": "wprobe", "quantum": 1.0, "units": "individuals"}

    other = _shard(tmp_path / "max", case, 1, weights={**DYNAMIC, "max": 2e6})
    with pytest.raises(ValueError, match=r"weights\.max"):
        concat_statistics([str(a), str(other)], str(tmp_path / "no.zarr"), kind="shards",
                          expected_particles=8)
    assert not (tmp_path / "no.zarr").exists()

    # the weights records alone (the statistics section of the record differs too)
    class Input:
        path = "p"

        def __init__(self, record):
            self.attrs = {"compat": {"weights": record_section(record)}}

    dynamic = DynamicWeights("wprobe", 1.0, 1e6, None, 4).record()
    plain = resolve_weights(WeightsSpec(1.0), np.ones(4), n_particles=4).record()
    kept = [merge._compat(Input(r), kind)["weights"] for kind in ("shards", "jobs")
            for r in (dynamic, plain)]
    assert kept == 2 * [{"quantum": 1.0, "units": None, "property": "wprobe", "max": 1e6},
                        {"quantum": 1.0, "units": None, "property": None, "max": None}]
    for kind in ("shards", "jobs"):
        assert merged_record(kind, [(0, 4, dynamic), (4, 4, dynamic)]) == {
            **dynamic, "particles": 8}
        assert set(merged_record(kind, [(0, 4, plain), (4, 4, plain)])) == set(plain)

    # two jobs on the same steps and cells: the weighted sums add
    jobs = [_run(_config(tmp_path / f"j{k}", case, probe={"factor": 0.5},
                         seeds=[w / (k + 1) for w in WEIGHTS[::1 - 2 * k]],
                         section=_section([COUNTS, BUDGET], job=k,
                                          headroom={"particles": 16, "steps": 6})))
            for k in range(2)]
    concat_statistics([str(p) for p in jobs], str(tmp_path / "jobs.zarr"), kind="jobs")
    got = _generation(tmp_path / "jobs.zarr")
    one, two = (_generation(p) for p in jobs)
    for item, name in (("c", "weight"), ("b", "weight"), ("b", "outside_weight")):
        parts = [g["dense"][item][name][0] for g in (one, two)]
        np.testing.assert_array_equal(got["dense"][item][name][0], parts[0] + parts[1],
                                      f"{item}.{name}")
    assert not np.array_equal(one["dense"]["c"]["weight"][0], two["dense"]["c"]["weight"][0])
    assert int(got["dense"]["c"]["weight"][0].sum()) > 0
    record = json.loads(got["root_attrs"]["compat"]["weights"]["text"])
    assert (record["particles"], record["property"], record["max"]) == (16, "wprobe", 1e6)
    attrs = got["item_attrs"]["c"]
    assert (attrs["weight_property"], attrs["weight_max"]) == ("wprobe", 1e6)


def test_merge_static_with_dynamic_refused(tmp_path, case):
    """Two shards of one configuration but for the weights: static and dynamic."""
    from kelp.statistics.merge import concat_statistics
    a = _shard(tmp_path / "a", case, 0, weights={"quantum": 0.01})
    b = _shard(tmp_path / "b", case, 1, weights={"quantum": 0.01, "property": "wprobe",
                                                 "max": 1e6})
    with pytest.raises(ValueError, match=r"differ in \S*weights\.(property|max)"):
        concat_statistics([str(a), str(b)], str(tmp_path / "no.zarr"), kind="shards",
                          expected_particles=8)


def test_compare_statistics_property(tmp_path, case):
    """The property is part of what the statistics mean, ``max`` is not.
    Mutant: the property left out of the comparison -> red."""
    from kelp.statistics.analysis import compare_statistics
    probe = {"second": True, "initial": 7.0}

    def store(name, **weights):
        return str(_run(_config(tmp_path / name, case, probe=probe, n_steps=2,
                                weights={"quantum": 0.01, **weights})))

    static = store("static")
    one = store("one", property="wprobe", max=1e6)
    larger = store("larger", property="wprobe", max=2e6)
    other = store("other", property="wseed", max=1e6)
    for pair in ((static, one), (one, other)):
        with pytest.raises(ValueError, match=r"weights\.property"):
            compare_statistics(list(pair), names=["a", "b"])
    assert set(compare_statistics([one, larger], names=["a", "b"]))


# ---------------------------------------------------------------------------
# kelp info
# ---------------------------------------------------------------------------

LINE = ("    weights: property wprobe, quantum 1.0 individuals, max 1000000.0 (1000000 quanta per "
        "particle); taken every step from the particle; a value beyond max stops the run")


def test_info_dynamic_weights(tmp_path, case):
    """The two weight lines of ``kelp info``; the seed column is not needed and never enters the
    headroom.
    Mutant: the headroom term from the seed column -> red."""
    head = "      start values: "
    cfg = _config(tmp_path / "col", case)
    rc, out, err = _info(cfg)
    assert rc == 0, err
    assert _weight_lines(out) == [LINE, head + "from the seed file's weight column, 8 values from "
                                  "0.1 to 1000000 (all within max)"]
    # the run prints the first line, among the lines of its "Statistics:" block
    buf = io.StringIO()
    from kelp.tracking import run_tracking
    with contextlib.redirect_stdout(buf):
        run_tracking(load_config(str(cfg)))
    assert _weight_lines(buf.getvalue()) == [LINE]

    # no weight column (the static path refuses such a file)
    cfg = _config(tmp_path / "bare", case, seeds=None)
    rc, out, err = _info(cfg)
    assert rc == 0, err
    assert _weight_lines(out) == [LINE, head + "the property's initial value 7 on every particle "
                                  "(the seed file has no weight column)"]
    # no seed file
    config = load_config(str(cfg))
    (tmp_path / "bare" / "seeds.dat").unlink()
    import xarray as xr
    with xr.open_dataset(config.data.ncinput) as ds:
        lines = info_lines(config, ds)
        assert _weight_lines("\n".join(lines)) == [
            LINE, head + "the property's initial value 7 (no seed file to read)"]
    # the property does not start from the column, which is there
    rc, out, err = _info(_config(tmp_path / "own", case, probe={"from_seed": False}))
    assert rc == 0, err
    assert _weight_lines(out)[1:] == [head + "the property's initial value 7 on every particle (a module may set its "
        "own at the release)"]

    # a value that rounds to 0 at the quantum: accepted by a dynamic weight
    small = [0.4] + WEIGHTS[1:]
    rc, out, err = _info(_config(tmp_path / "zero", case, seeds=small))
    assert rc == 0 and "8 values from 0.1 to" in out, err

    # max beyond the headroom, the seed values far below it: refused as the run refuses it
    cfg = _config(tmp_path / "far", case, seeds=[1.0] * 8, section=_section(
        [BUDGET], {**DYNAMIC, "max": 105289636.0}, headroom=SCOPE))
    rc, _out, err = _info(cfg)
    assert rc == 1 and "accumulator 'outside_weight' could reach" in err, err
    assert err.strip() == "error: statistics: " + _refused_run(cfg)


def test_info_property_checks(tmp_path, case):
    """``info_lines`` checks the property itself (a config changed in Python skips
    ``load_config``) and the start values, over the pulses too."""
    import xarray as xr
    config = load_config(str(_config(tmp_path, case)))
    with xr.open_dataset(config.data.ncinput) as ds:
        weights = dataclasses.replace(config.statistics.weights, property="gone")
        broken = dataclasses.replace(config, statistics=dataclasses.replace(
            config.statistics, weights=weights))
        with pytest.raises(ValueError, match=re.escape(
                "statistics.weights.property: 'gone' is not a property of the run's modules; "
                "valid: a float64 property of a configured module (weight_probe: wprobe)")):
            info_lines(broken, ds)
        (tmp_path / "seeds.dat").write_text(_seed_text(
            [1.0, 1e6, 3e6] + WEIGHTS[3:], "# kelp particle_offset 16\n"))
        config.time.n_pulses = 2
        with pytest.raises(ValueError, match=re.escape(
                "statistics.weights: the property wprobe of particle 18 is 3000000.0 at the start "
                "of the run, beyond max 1000000.0 (or not finite) (2 particles fail at this step); "
                "valid: a larger statistics.weights.max")):
            info_lines(config, ds)


def test_start_values_follow_the_weights_property(tmp_path, case):
    """The seed column is checked only when the weights property itself starts from it.
    Mutants: the column used when any property declares ``initial_from`` -> red; the static
    weights resolved next to a property -> red."""
    probe = {"second": True, "initial": 7.0}
    seeds = [5e6] + WEIGHTS[1:]
    small = {**DYNAMIC, "max": 10.0}
    cfg = _config(tmp_path / "own", case, probe=probe, seeds=seeds, weights=small, n_steps=2)
    rc, out, err = _info(cfg)
    assert rc == 0, err
    assert _weight_lines(out)[1:] == [
        "      start values: the property's initial value 7 on every particle (a module may set its "
        "own at the release)"]
    gen = _generation(_run(cfg))
    assert int(gen["dense"]["c"]["weight"][0].sum()) == 2 * 8 * 7

    cfg = _config(tmp_path / "seeded", case, probe=probe, seeds=seeds, n_steps=2,
                  weights={**small, "property": "wseed"})
    text = _refused_run(cfg)
    assert text.startswith("statistics.weights: the property wseed of particle 0 is 5000000.0 at "
                           "the start of the run, beyond max 10.0 (or not finite) (")
    assert _outputs(tmp_path / "seeded") == []
    rc, _out, err = _info(cfg)
    assert rc == 1 and err.strip() == "error: statistics: " + text

    # a seed file without the fifth column: the property starts at its initial value
    gen = _generation(_run(_config(tmp_path / "bare", case, seeds=None, n_steps=2)))
    assert int(gen["dense"]["c"]["weight"][0].sum()) == 2 * 8 * 7


# ---------------------------------------------------------------------------
# Runs with a static weight
# ---------------------------------------------------------------------------

#: written by the source before the dynamic weight (see ``test_static_runs_unchanged``)
STATIC = {
    "arrays": "b7d9189da2f22cea",
    "attrs": "096f810d82ce9de2",
    "sections": ["data_stat", "modules", "provenance", "resolved", "run",
                 "statistics", "weights"],
    "weights": '{"particles":8,"quantum":0.05,'
               '"sha256":"8f07803c70237e56b74ec267c024633b72145e205488ec6f962d23c33a26e53c",'
               '"sum_q":5870,"units":"kg"}',
    "statistics": "7b99d77d56f48c6b",
    "info": [
        "  Statistics:        9 items, store <run>/out_stats.zarr, trajectories=all, cap 8 GiB "
        "(8589934592 B)",
        "    inputs (from metadata): 13.4 KiB (13736 B): grids.g 80 B, grids.fine 3.1 KiB, "
        "lines.x 10.2 KiB",
        "    item c (counts, by [cell]): 16 bins, 272 B",
        "    item b (budget, by [window]): at most 8 bins, at most 144 B",
        "    item s (sums, by [cell]): 16 bins, 10 arrays, 1.0 KiB (1040 B); quanta z 2",
        "    item f (failures, by [cell]): 48 bins, 784 B",
        "    item x (crossings, by [line, direction]): 4 bins, 160 B; first line reached: 21 B "
        "per particle",
        "    item h (horizon_crossings, by [direction]): 2 bins, 48 B",
        "    item p (snapshots, by [cell]): 16 bins, 304 B",
        "    item a (age_moments, by []): 2 ages, blocks displacement, 2 bins, 18 arrays, 320 "
        "B, state 2 B per particle; quanta dx 100",
        "    item t (face_transports, by []): grid fine 200 x 200 (regional), no vertical axis, "
        "faces east north, 80400 bins (east 40200, north 40200), 1.2 MiB (1286432 B)",
        "    weights: quantum 0.05 kg, max |q_p| = 2005, largest relative rounding error 0",
        "    peak memory: printed by the run (with the per-particle state and the buffers of "
        "every realization)",
    ],
}


def _static_facts(folder: Path, case) -> dict:
    """The facts of a run with a static weight that must not change: the SHA-256 of the
    raw integer arrays, the attributes, the sections of the compatibility record and the ``kelp
    info`` lines, with the folders replaced."""
    cfg = _config(folder, case, items=ALL_ITEMS, weights={"quantum": 0.05, "units": "kg"},
                  **MOVING)
    gen = _generation(_run(cfg))
    where = [(str(folder), "<run>"), (str(Path(case[0]).parent), "<case>")]

    def clean(text):
        for a, b in where:
            text = text.replace(a, b)
        return text

    def digest(text):
        return hashlib.sha256(clean(text).encode()).hexdigest()[:16]

    arrays = hashlib.sha256()
    for part in ("dense", "tables", "coords"):
        for item in sorted(gen[part]):
            for name in sorted(gen[part][item]):
                a, dims = gen[part][item][name]
                arrays.update(f"{part}/{item}/{name}{a.dtype.str}{a.shape}{dims}".encode())
                if a.dtype.kind in "iu":                     # floats depend on the machine
                    arrays.update(np.ascontiguousarray(a).tobytes())
    compat = gen["root_attrs"]["compat"]
    _rc, out, _err = _info(cfg)
    lines = clean(out).splitlines()
    first = [k for k, ln in enumerate(lines) if ln.startswith("  Statistics:")][0]
    return {
        "arrays": arrays.hexdigest()[:16],
        "attrs": digest(json.dumps(gen["item_attrs"], sort_keys=True, default=str)),
        "sections": sorted(compat),
        "weights": compat["weights"]["text"],
        "statistics": digest(compat["statistics"]["text"]),
        "info": [ln for ln in lines[first:] if "parallel partials" not in ln
                 and not ln.startswith("  Output: replaces")],          # the store of the run above
    }


def test_static_runs_unchanged(tmp_path, case):
    """A run with a static weight keeps its arrays, attributes, records and ``kelp info`` text:
    the literals were formed by the source before the dynamic weight existed."""
    assert _static_facts(tmp_path / "static", case) == STATIC
