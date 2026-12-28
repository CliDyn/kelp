"""A particle property that starts from the weight column of the seed file.

``PropertySpec(initial_from="seed_weight")``: on a fresh call every slot (the
ones not released yet included) starts at the fifth column of its seed row, a
pulsed release repeating the column; a seed file without the column gives the
property's ``initial``.  A resumed call takes the property from the restart.
The runs are configured runs on the synthetic z-level case of
``tests/_column_runs`` with the module of ``tests/_weight_probe``; each test
names the change of the source that turns it red.
"""
from __future__ import annotations

import contextlib
import io
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from kelp.api import PropertySpec
from kelp.core.particles import ParticleStatus
from kelp.core.properties import build_extras, check_property_specs
from kelp.core.release import build_release_state
from tests._info_refusal import refusal
from tests import _column_runs as cr
from tests import _weight_probe as wp
from tests._bitwise import assert_bitwise

#: the weights of the eight seeds of ``_column_runs`` (a different one per particle)
WEIGHTS = [2e5, 5e5, 1e6, 0.1, 3.0, 7e-3, 12.5, 1.0 / 3.0]
SEEDED = PropertySpec("wprobe", "float64", initial=7.0, initial_from="seed_weight")


@pytest.fixture(autouse=True)
def _module(monkeypatch):
    """The module registered for one test; each run writes its drivers beside its output."""
    from kelp.engine import registry
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(wp.WeightProbe)
    monkeypatch.setattr(wp, "SEEN", [])


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    wd = tmp_path_factory.mktemp("initial_from")
    return cr.zlevel_case(wd)


def _seeds(weights, n=None):
    """The seed rows ``lon lat depth 0 weight``; ``weights`` None: three columns."""
    rows = cr.SEEDS[:n]
    if weights is None:
        return rows
    return [(*row, 0.0, w) for row, w in zip(rows, weights)]


def _write_seeds(path: Path, rows) -> Path:
    path.write_text("".join(" ".join(repr(float(x)) for x in row) + "\n" for row in rows))
    return path


def _config(folder: Path, case, *, probe=None, seeds=None, n=None, weights=WEIGHTS, **kw) -> Path:
    mesh, data = case
    kw.setdefault("integrator", "euler")
    kw.setdefault("numerics", {"dt": 600.0})
    folder.mkdir(parents=True, exist_ok=True)
    if seeds is None:
        seeds = _write_seeds(folder / "seeds.dat", _seeds(weights, n))
    modules = None if probe is None else {"weight_probe": probe}
    return cr.config(folder, mesh, data, seeds=seeds, modules=modules, **kw)


def _main(cfg, *extra) -> int:
    from kelp.cli.main import main
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return int(main(["run", str(cfg), *extra]) or 0)


def _outputs(folder: Path):
    return sorted(p.name for p in folder.iterdir() if p.name.startswith("out"))


def _spy_starts(monkeypatch):
    """What each realization is called with and starts from: a list of
    ``{"seed_weights", "state", "extras"}``."""
    from kelp import tracking
    calls = []
    real_run, real_start = tracking.run_single_realization, tracking._start_extras

    def run(*args, **kwargs):
        calls.append({"seed_weights": kwargs["seed_weights"], "state": kwargs["init_state"]})
        return real_run(*args, **kwargs)

    def start(*args, **kwargs):
        out = real_start(*args, **kwargs)
        calls[-1]["extras"] = {k: v.copy() for k, v in out.items()}
        return out

    monkeypatch.setattr(tracking, "run_single_realization", run)
    monkeypatch.setattr(tracking, "_start_extras", start)
    return calls


def _spy_reads(monkeypatch):
    """The paths ``read_seed_weights_optional`` is called with."""
    from kelp.core import release
    reads, real = [], release.read_seed_weights_optional

    def read(path):
        reads.append(str(path))
        return real(path)

    monkeypatch.setattr(release, "read_seed_weights_optional", read)
    return reads


def test_setup_fills_every_slot():
    """The column fills all slots, the two not released yet included; without a column every
    slot starts at ``initial``.  A column of another length is refused.
    Mutants: only released slots filled -> red; the column ignored -> red."""
    from kelp.tracking import _start_extras
    state = build_release_state([4.6, 5.2, 4.9], [4.8, 5.1, 5.3], [1.0, 2.0, 3.0],
                                [0.0, 3000.0, 6000.0], dt=600.0)
    assert state.release_step.tolist() == [0, 5, 10]
    assert (state.status == int(ParticleStatus.NOT_RELEASED)).tolist() == [False, True, True]
    column = np.array([2e5, 5e5, 1e6])
    got = _start_extras(state, (SEEDED,), None, beach_enabled=False, resumed=False,
                        seed_weights=column)
    assert got["wprobe"].dtype == np.float64
    assert got["wprobe"].tolist() == [2e5, 5e5, 1e6]
    assert not np.shares_memory(got["wprobe"], column)
    two = build_release_state([4.6, 5.2], [4.8, 5.1], [1.0, 2.0], dt=600.0)
    got = _start_extras(two, (SEEDED,), None, beach_enabled=False, resumed=False,
                        seed_weights=None)
    assert got["wprobe"].tolist() == [7.0, 7.0]
    # a direct caller's explicit state wins over the column
    own = two.replace(extras={"wprobe": np.array([1.0, 2.0])})
    got = _start_extras(own, (SEEDED,), None, beach_enabled=False, resumed=False,
                        seed_weights=np.array([8.0, 9.0]))
    assert got["wprobe"].tolist() == [1.0, 2.0]
    with pytest.raises(ValueError, match="property 'wprobe': 2 start values for 3 particles"):
        build_extras((SEEDED,), 3, given={}, resumed=False,
                     initial_values={"wprobe": np.zeros(2)})


def test_mixed_rows_refused(tmp_path, case):
    """Rows with and without a fifth field are refused before any output, both lines named
    (comment lines counted), whichever comes first; a value that is not a finite number too.
    Mutants: a mixed file read as one without a column -> red; comment lines not counted ->
    red."""
    from kelp.core.release import read_seed_weights_optional
    from kelp.tracking import run_tracking
    from kelp.core.config import load_config
    row = " ".join(str(x) for x in cr.SEEDS[0])
    seeds = tmp_path / "seeds.dat"
    seeds.write_text(f"# lon lat depth release weight\n{row} 0 2.5\n{row} 0  # 4.0\n{row}\n")
    cfg = _config(tmp_path / "run", case, probe={}, seeds=seeds, n_steps=2)
    text = (f"seed file {str(seeds)!r}: line 3 has no fifth column while line 2 has one; "
            "valid: a weight on every row or on none")
    with contextlib.redirect_stdout(io.StringIO()), \
            pytest.raises(ValueError, match=re.escape(text)):
        run_tracking(load_config(str(cfg)))
    assert _outputs(tmp_path / "run") == []
    seeds.write_text(f"{row}\n\n{row} 0\n{row} 0 2.5\n")
    with pytest.raises(ValueError, match="line 1 has no fifth column while line 4 has one"):
        read_seed_weights_optional(str(seeds))
    for token, why in (("nan", "is not finite"), ("heavy", "is not a number")):
        seeds.write_text(f"{row} 0 1.0\n{row} 0 {token}\n")
        with pytest.raises(ValueError, match=f"line 2: the weight '{token}' {why}"):
            read_seed_weights_optional(str(seeds))
    seeds.write_text(f"{row} 0 1.0 1\n{row} 0 -2.0 # c\n")
    got = read_seed_weights_optional(str(seeds))
    assert got.dtype == np.float64 and got.tolist() == [1.0, -2.0]
    seeds.write_text(f"{row} 0\n{row}\n")
    assert read_seed_weights_optional(str(seeds)) is None


def test_pulses_tile_the_column(tmp_path, case, monkeypatch):
    """Three pulses of four seeds start at the column three times, in the order of the release
    positions, in each of two realizations; the file is read once.
    Mutant: each value repeated three times (``np.repeat``) -> red."""
    starts = _spy_starts(monkeypatch)
    reads = _spy_reads(monkeypatch)
    cfg = _config(tmp_path, case, probe={}, n=4, n_steps=3,
                  time_={"n_pulses": 3, "pulse_interval": 600.0, "num_runs": 2,
                         "run_interval": 1})
    assert _main(cfg) == 0
    assert len(starts) == 2 and len(reads) == 1
    for call in starts:
        np.testing.assert_array_equal(call["state"].lon,
                                      np.tile([s[0] for s in cr.SEEDS[:4]], 3))
        np.testing.assert_array_equal(call["extras"]["wprobe"], np.tile(WEIGHTS[:4], 3))


def test_resumed_call_keeps_restart_values(tmp_path, case, monkeypatch):
    """A resumed run continues the decayed values of the restart: the runs cut every two steps
    equal the uncut run bit for bit, and a resumed realization gets no column; an edited seed
    file is refused by the run record.
    Mutants: the column taken before the restart's values -> red; the column handed to a
    resumed realization -> red."""
    from kelp.tracking import _start_extras
    probe = {"factor": 0.5}
    whole = cr.run(_config(tmp_path / "whole", case, probe=probe, n_steps=6))
    want = cr.restart_arrays(whole["restart"])
    np.testing.assert_array_equal(want["extra_wprobe"], np.array(WEIGHTS) * 0.5 ** 6)

    starts = _spy_starts(monkeypatch)
    cfg = _config(tmp_path / "cut", case, probe=probe, n_steps=6)
    args = ("--resume", "--stop-every", "2")
    assert [_main(cfg, *args) for _ in range(3)] == [75, 75, 0]
    # the first leg stops after the global step 2: three steps
    np.testing.assert_array_equal(starts[1]["extras"]["wprobe"], np.array(WEIGHTS) * 0.5 ** 3)
    assert starts[0]["seed_weights"].tolist() == WEIGHTS
    assert [c["seed_weights"] is None for c in starts] == [False, True, True]
    from tests import _resume_helpers as rh
    traj, _stats, restart = rh._discover_outputs(tmp_path / "cut")
    cr.assert_same(cr.restart_arrays(restart), want, "restart")
    from kelp.writers import load_trajectories
    a, b = (load_trajectories(str(p))["wprobe"] for p in (traj, whole["traj"]))
    assert_bitwise(np.asarray(a), np.asarray(b), "wprobe")

    # the restart's values win over a column, also for a direct caller
    two = build_release_state([4.6, 5.2], [4.8, 5.1], [1.0, 2.0], dt=600.0)
    two = two.replace(extras={"wprobe": np.array([0.25, 0.5])})
    got = _start_extras(two, (SEEDED,), None, beach_enabled=False, resumed=True,
                        seed_weights=np.array([8.0, 9.0]))
    assert got["wprobe"].tolist() == [0.25, 0.5]

    # the fifth column edited between the legs
    cfg = _config(tmp_path / "edited", case, probe=probe, n_steps=6)
    assert _main(cfg, *args) == 75
    folder = tmp_path / "edited"
    traj, _stats, restart = rh._discover_outputs(folder)
    before = cr.traj_arrays(traj), Path(restart).read_bytes()
    _write_seeds(folder / "seeds.dat", _seeds([2.0 * w for w in WEIGHTS]))
    with refusal(ValueError, match=r"data_stat\.data\.inicloud"):
        _main(cfg, *args)
    cr.assert_same(cr.traj_arrays(traj), before[0], "refused resume")
    assert Path(restart).read_bytes() == before[1]


def test_initial_from_spec_rules():
    """The declarations refused, each naming the property.
    Mutant: any one of the rules left out -> red on its case."""
    from kelp.engine import registry
    from tests.test_update_state_contract import _facts

    def spec(name="p", dtype="float64", **kw):
        return PropertySpec(name, dtype, **{"initial": 1, "initial_from": "seed_weight", **kw})

    assert PropertySpec("p", "float64").initial_from is None
    assert check_property_specs([spec()])[0].initial_from == "seed_weight"
    needs = "property 'p': initial_from 'seed_weight' needs dtype float64, scope 'record' and " \
            "restart=True"
    for bad in (spec(dtype="int32"), spec(dtype="float32"), spec(scope="trajectory"),
                spec(restart=False)):
        with pytest.raises(ValueError, match=re.escape(needs)):
            check_property_specs([bad])
    # NaN is a valid start of a property not written, not of one that may start from it
    quiet = dict(initial=float("nan"), to_write=False)
    check_property_specs([spec(initial_from=None, **quiet)])
    with pytest.raises(ValueError, match="property 'p': initial_from 'seed_weight' needs a "
                                         "finite initial"):
        check_property_specs([spec(**quiet)])
    for other in ("mass", 1, True):
        with pytest.raises(ValueError, match=re.escape(
                f"property 'p': initial_from {other!r}; valid: None or 'seed_weight'")):
            check_property_specs([spec(initial_from=other)])
    two = ("properties 'p' and 'r' both declare initial_from 'seed_weight'; valid: one per run "
           "(the seed file has one weight column)")
    with pytest.raises(ValueError, match=re.escape(two)):
        check_property_specs([spec("p"), spec("q", initial_from=None), spec("r")])

    class SecondProbe(wp.WeightProbe):
        name = "weight_probe_b"
        module_id = 102

        def properties(self):
            return (PropertySpec("wother", "float64", initial=1.0, initial_from="seed_weight"),)

        def kernels(self):
            return ()

    registry.register_module(SecondProbe)
    with pytest.raises(ValueError, match=r"properties 'w\w+' and 'w\w+' both declare "
                                         "initial_from 'seed_weight'") as info:
        registry.resolve_modules({"weight_probe": {}, "weight_probe_b": {}}, _facts(streams=()))
    assert "'wprobe'" in str(info.value) and "'wother'" in str(info.value)


def test_preflight_seed_weights(tmp_path, monkeypatch):
    """``context.seed_weights()``: the column repeated for the pulses, read-only, read once;
    None without a column and without a seed file.
    Mutants: the column not tiled -> red; a writable array -> red; read at every call -> red."""
    from tests.test_module_preflight import _config as pre_config
    from tests.test_module_preflight import _context, _preflight
    reads = _spy_reads(monkeypatch)
    probe = {"weight_probe": {"probe_preflight": True}}
    column = _write_seeds(tmp_path / "w.dat", _seeds(WEIGHTS, 4))
    bare = _write_seeds(tmp_path / "bare.dat", _seeds(None, 4))
    for path, n_pulses in ((column, 3), (bare, 3), (None, 1)):
        _preflight(tmp_path, probe, seed_path=path, n_pulses=n_pulses)
    got, no_column, no_file = wp.SEEN
    assert got.dtype == np.float64
    np.testing.assert_array_equal(got, np.tile(WEIGHTS[:4], 3))
    with pytest.raises(ValueError, match="read-only"):
        got[0] = 1.0
    assert no_column is None and no_file is None
    assert reads == [str(column), str(bare)]
    for path in (column, bare):
        ctx = _context(pre_config(tmp_path, inicloud=path), seed_path=path)
        del reads[:]
        assert ctx.seed_weights() is ctx.seed_weights()
        assert len(reads) == 1


GRID = {"g": {"lonlat": {"lon": [4.0, 6.0, 0.5], "lat": [4.0, 6.0, 0.5]}}}
#: the release fingerprint of the eight seeds, formed by a run before ``initial_from`` existed
PLAIN_FINGERPRINT = "6a4e0311c5b5a5fa2dc2fe4d8c03b9267a7dbe55bc457b0b1b8a5428a356d470"


def _statistics(groups=None):
    by = ["cell"] if groups is None else ["group", "cell"]
    out = {"grids": GRID, "end_record": True,
           "items": [{"name": "c", "type": "counts", "grid": "g", "by": by}]}
    if groups is not None:
        out["groups"] = {"file": str(groups), "var": "group"}
    return out


def test_groups_fingerprint_covers_weight_column(tmp_path, case):
    """The second pass of ``statistics.groups`` with another weight column is refused when a
    property starts from it, before any output; without ``initial_from`` (and without
    ``statistics.weights``) the column is no input of the run: accepted, the fingerprint the
    one of the release alone.
    Mutant: column 5 not among the seed columns of the statistics -> red."""
    from kelp.statistics.analysis import write_groups
    from kelp.statistics.read import open_statistics
    other = [2.0 * w for w in WEIGHTS]

    def run(tag, probe, weights, groups=None):
        cfg = _config(tmp_path / tag, case, probe=probe, weights=weights, n_steps=3,
                      output="out.zarr", statistics=_statistics(groups))
        assert _main(cfg) == 0
        return open_statistics(str(tmp_path / tag / "out_stats.zarr"))

    def groups_of(res, tag):
        path = tmp_path / f"{tag}.nc"
        write_groups(str(path), res, np.arange(8) % 2)
        return path

    one = run("one", {}, WEIGHTS)
    assert one.attrs["release_fingerprint"] != PLAIN_FINGERPRINT
    groups = groups_of(one, "groups")
    with refusal(ValueError, match="release fingerprint.*seed column 5") as info:
        run("changed", {}, other, groups)
    assert "statistics.groups" in str(info.value)
    assert _outputs(tmp_path / "changed") == []
    assert run("same", {}, WEIGHTS, groups).attrs["release_fingerprint"] == \
        one.attrs["release_fingerprint"]

    off = {"from_seed": False}
    plain = run("plain", off, WEIGHTS)
    assert plain.attrs["release_fingerprint"] == PLAIN_FINGERPRINT
    two = run("plain_changed", off, other, groups_of(plain, "plain_groups"))
    assert two.attrs["release_fingerprint"] == PLAIN_FINGERPRINT
    # no weight column in the file: the property starts at initial, nothing to cover
    assert run("no_column", {}, None).attrs["release_fingerprint"] == PLAIN_FINGERPRINT


def test_no_initial_from_no_read(tmp_path, case, monkeypatch):
    """A run whose modules declare no ``initial_from``, and one without modules, never read the
    weight column; the stores equal those of a run whose column step is taken out.
    Mutant: the column read for every run with a module -> red."""
    from kelp import tracking
    from tests import _resume_helpers as rh
    reads = _spy_reads(monkeypatch)
    probe = {"from_seed": False, "factor": 0.5}
    got = cr.run(_config(tmp_path / "a" / "run", case, probe=probe, n_steps=3))
    cr.run(_config(tmp_path / "none", case, n_steps=3))
    assert reads == []
    # the same folder again: the stores record their paths
    kept = {}
    for key, path in got.items():
        kept[key] = tmp_path / f"kept_{Path(path).name}"
        Path(path).rename(kept[key])
    monkeypatch.setattr(tracking, "_initial_from_weights", lambda config, modules: None)
    again = cr.run(tmp_path / "a" / "run" / "config.yaml")
    for key in got:
        rh.assert_stores_bitwise(again[key], kept[key], label=key)
    np.testing.assert_array_equal(cr.restart_arrays(again["restart"])["extra_wprobe"],
                                  np.full(8, 7.0 * 0.5 ** 3))
