"""The reasons ICE_ABSENT (5) and LANDFAST (9) in the beaching layer, expiry, the
writer and the statistics, and the statistics a pure-ice run refuses.

- the beaching layer never resuspends a ``BEACHED`` particle whose reason is
  ``LANDFAST`` (only the module that set it releases it);
- ``expire_aged``: a ``BEACHED`` / ``LANDFAST`` particle expires at the
  maximum age whatever ``beaching.resuspension`` is, and its reason becomes
  ``NONE`` (the reason describes the current status);
- the ``reason`` coordinate of a ``failures`` item holds the run's declared
  reason codes in code order (``run_reasons``), and a reason is binned
  through a code -> index table; a run that declares only 0-4 keeps the
  coordinate ``0 ... 4``;
- ``failures`` gains ``beached_to_retired`` after every other transition in a
  run that declares RETIRED and ICE_ABSENT (ice melting under a beached or
  landfast particle), in the run and in ``kelp info``;
- the trajectory store's ``failure_reason`` flags list the declared reasons
  (``TrajectoryWriter.declare_reasons``), also in a resumed leg;
- with a masked primary velocity (pure ice) the statistics that interpolate
  the unmasked primary velocity (``u``, ``v``, ``u_eddy``, ``v_eddy``,
  ``statistics.references``, ``age_moments`` velocity blocks) and
  ``FlowSampler`` are refused before any output and by ``kelp info``;
- a statistics merge refuses stores whose reason coordinates differ.

The runs declare the reasons through the test module
``tests._module_probe.Outcomes`` (proposals ``retired/ice_absent`` and
``beached/landfast``), the masked primary velocity through
``tests._module_masked.Masked`` and :class:`QuietMasked` below.  Each test
names in its docstring the faulty implementation (mutant) that turns it red.
"""
from __future__ import annotations

import copy
import dataclasses
import io
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import yaml

import kelp.statistics.items  # noqa: F401  (registers the item types)
from kelp.api import BackwardPolicy, FieldRequirement, Resources
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason as R
from kelp.core.particles import failure_reason_to_string, make_state
from kelp.engine import registry
from kelp.writers import TrajectoryWriter
from tests import _resume_helpers as rh
from tests._module_masked import Masked
from tests._module_probe import Outcomes, with_modules
from tests._status_stats import ALL_THREE, GRID, RETIRED_ONLY, drive_steps, hand

ALIVE, BEACHED, OUTSIDE, EXPIRED = int(S.ALIVE), int(S.BEACHED), int(S.OUTSIDE), int(S.EXPIRED)
SURFACED, RETIRED = int(S.SURFACED), int(S.RETIRED)
NONE, ICE_ABSENT, LANDFAST = int(R.NONE), int(R.ICE_ABSENT), int(R.LANDFAST)
BASE_REASONS = (0, 1, 2, 3, 4)
ICE_REASONS = (0, 1, 2, 3, 4, 5, 9)
#: A module section declaring RETIRED with ICE_ABSENT and BEACHED with LANDFAST.
ICE_LIKE = {"outcomes": {"proposals": [["retired", "ice_absent"], ["beached", "landfast"]]}}
FAILURES = {"grids": GRID, "items": [{"name": "f", "type": "failures", "by": ["cell"],
                                      "grid": "g"}]}


class QuietMasked:
    """A masked primary velocity and nothing else: no property, no kernel,
    no proposal (so no module status that the status-aware statistics checks
    would refuse first)."""
    name = "quiet_masked"
    version = "1.0"
    module_id = 73

    @classmethod
    def parse_config(cls, raw):
        if raw:
            raise ValueError(f"unknown keys {sorted(raw)}; valid: none")
        return cls()

    def canonical_config(self):
        return {}

    def properties(self):
        return ()

    def required_fields(self):
        return (FieldRequirement("primary", "a_ice", "active_stage", evaluator="masked_uv",
                                 params={"floor": 0.01}),)

    def resources(self):
        return Resources()

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def kernels(self):
        return ()

    def proposals(self):
        return ()


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with :class:`Outcomes`, ``Masked`` and :class:`QuietMasked`."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(Outcomes)
    registry.register_module(Masked)
    registry.register_module(QuietMasked)
    return monkeypatch


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    """Generated drivers (if any) go into the test's own folder."""
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


def _cell(lon, lat):
    """The flat cell index of a position on :data:`GRID` (8 x 8 cells of 0.5
    degrees from 3 E, 3 N; lat-major)."""
    return int((lat - 3.0) // 0.5) * 8 + int((lon - 3.0) // 0.5)


def _dense(stats, name):
    return {k: v.data for k, v in stats.item(name).commit().items()}


def _info(cfg):
    """``kelp info`` of a YAML configuration: (exit code, stdout, stderr)."""
    from kelp.cli.main import main
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = main(["info", str(cfg)])
    return rc, out.getvalue(), err.getvalue()


def _run(cfg):
    """``run_tracking`` of a YAML configuration (warnings ignored)."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(load_config(str(cfg)))


def _case2d(tmp, *, modules=ICE_LIKE, statistics=None, ext=".zarr", **kw):
    """The flat 2-D case as YAML in ``tmp``, failure reasons tracked, with
    ``modules`` (None: no section)."""
    from tests import _stats_synth as synth
    cfg = synth.case_2d_yaml(tmp, ext=ext, statistics=copy.deepcopy(statistics),
                             track_failure_reason=True, **kw)
    if modules is not None:
        with_modules(cfg, modules)
    return cfg


def _reason_attrs(path) -> dict:
    """The raw attributes of the ``failure_reason`` variable (NetCDF or Zarr)."""
    path = str(path)
    if path.endswith(".zarr"):
        import zarr
        return dict(zarr.open_group(path, mode="r")["failure_reason"].attrs)
    import netCDF4 as nc4
    with nc4.Dataset(path, "r") as ds:
        v = ds.variables["failure_reason"]
        return {k: v.getncattr(k) for k in v.ncattrs()}


def _assert_reason_flags(attrs, codes, ext, long_name="particle failure reason"):
    assert [int(c) for c in attrs["flag_values"]] == list(codes)
    if ext == ".nc":
        assert np.asarray(attrs["flag_values"]).dtype == np.int8
    else:
        assert isinstance(attrs["flag_values"], list)
    assert attrs["flag_meanings"] == " ".join(failure_reason_to_string(c) for c in codes)
    assert attrs["long_name"] == long_name
    assert attrs["coordinates"] == "lat lon z"


# ---------------------------------------------------------------------------
# the beaching layer and expiry
# ---------------------------------------------------------------------------

def test_resuspension_skips_landfast():
    """``evaluate_beaching`` with automatic resuspension after one wet step on
    four BEACHED particles at the nodes of a 5 x 5 grid mesh (depth 50 m; node
    (4, 4) at 0.1 m, dry against ``depth_min`` 0.3 m): reason NONE on a wet
    node -> released; reason LANDFAST on a wet node -> stays (counter 0);
    reason NONE on the dry node -> stays; reason LANDFAST on the dry node ->
    stays.  A regression pin of the existing skip.

    Mutant: the LANDFAST skip removed from the resuspension block -> red (the
    second particle is released)."""
    from kelp.core.mesh import find_nearest_nodes
    from kelp.numerics.beaching import RESUSP_AUTO, evaluate_beaching
    from tests.test_beaching import _args, _grid_mesh, _vel

    mesh = _grid_mesh(np.linspace(0, 4, 5), np.linspace(0, 4, 5))
    mesh.depth[24] = 0.1                                       # node (4, 4): dry
    lon = np.array([1.0, 2.0, 4.0, 4.0])
    lat = np.array([1.0, 2.0, 4.0, 4.0])
    st = make_state(lon, lat)
    st = st.replace(nearest_node=find_nearest_nodes(mesh, st.lon, st.lat),
                    status=np.full(4, BEACHED, dtype=st.status.dtype),
                    failure_reason=np.array([NONE, LANDFAST, NONE, LANDFAST], dtype=np.int8))
    to_beach, to_release, _ = evaluate_beaching(
        st, mesh, _vel(mesh), _args(resuspension=RESUSP_AUTO, min_wet_steps=1),
        wet_streak=np.zeros(4, dtype=np.int32))
    assert to_release.tolist() == [True, False, False, False]
    assert not to_beach.any()
    # one wet step short of the release: only the free wet particle counts it
    _, to_release, streak = evaluate_beaching(
        st, mesh, _vel(mesh), _args(resuspension=RESUSP_AUTO, min_wet_steps=2),
        wet_streak=np.zeros(4, dtype=np.int32))
    assert not to_release.any()
    assert streak.tolist() == [1, 0, 0, 0]


def _aged_state(status, reason, release_step=None):
    n = len(status)
    st = make_state(np.linspace(1.0, 2.0, n), np.full(n, 1.0))
    st = st.replace(status=np.asarray(status, dtype=st.status.dtype))
    if reason is not None:
        st = st.replace(failure_reason=np.asarray(reason, dtype=np.int8))
    if release_step is not None:
        st = st.replace(release_step=np.asarray(release_step, dtype=np.int32))
    return st


def test_landfast_expires_with_reason_none():
    """``expire_aged`` at step 5 with a maximum age of 3 steps:

    - ``include_beached=False`` (``beaching.resuspension: never``): ALIVE,
      BEACHED/LANDFAST and SURFACED/SURFACE_HIT expire, BEACHED/NONE stays;
      every expired reason is NONE;
    - ``include_beached=True``: all four expire, reasons NONE;
    - with release steps ``[0, 0, 4, 0]``: the LANDFAST particle released at
      step 4 is not due and stays BEACHED/LANDFAST;
    - no reason 9 and no SURFACED particle: the ``failure_reason`` array
      returned is the same object; nothing due: the same state object;
    - a state without reasons: BEACHED never expires without
      ``include_beached``.

    Red on the source without the rule: the LANDFAST particle stays BEACHED
    under ``include_beached=False``, and keeps reason 9 under ``True``.
    Mutants: the clear of every expiring reason (not only SURFACED and
    LANDFAST) -> the same-object check red; LANDFAST eligible without the due
    test -> the release-step case red."""
    from kelp.core.release import expire_aged

    status = [ALIVE, BEACHED, BEACHED, SURFACED]
    reason = [NONE, LANDFAST, NONE, int(R.SURFACE_HIT)]
    for rs in (None, [0, 0, 0, 0]):
        out = expire_aged(_aged_state(status, reason, rs), 5, 3, include_beached=False)
        assert out.status.tolist() == [EXPIRED, EXPIRED, BEACHED, EXPIRED], rs
        assert out.failure_reason.tolist() == [NONE, NONE, NONE, NONE], rs
        out = expire_aged(_aged_state(status, reason, rs), 5, 3, include_beached=True)
        assert out.status.tolist() == [EXPIRED] * 4, rs
        assert out.failure_reason.tolist() == [NONE] * 4, rs
    out = expire_aged(_aged_state(status, reason, [0, 4, 0, 0]), 5, 3, include_beached=False)
    assert out.status.tolist() == [EXPIRED, BEACHED, BEACHED, EXPIRED]
    assert out.failure_reason.tolist() == [NONE, LANDFAST, NONE, NONE]
    # no reason 9, no SURFACED: the reason array is kept
    st = _aged_state([ALIVE, BEACHED, BEACHED], [NONE, NONE, int(R.TRAPPED)])
    out = expire_aged(st, 5, 3, include_beached=False)
    assert out.status.tolist() == [EXPIRED, BEACHED, BEACHED]
    assert out.failure_reason is st.failure_reason
    out = expire_aged(st, 5, 3, include_beached=True)
    assert out.status.tolist() == [EXPIRED] * 3
    assert out.failure_reason is st.failure_reason
    # nothing due: the same state
    st = _aged_state(status, reason)
    assert expire_aged(st, 2, 3, include_beached=False) is st
    # no reasons tracked
    st = _aged_state([ALIVE, BEACHED], None)
    out = expire_aged(st, 5, 3, include_beached=False)
    assert out.status.tolist() == [EXPIRED, BEACHED]
    assert out.failure_reason is None


# ---------------------------------------------------------------------------
# the statistics reason map and beached_to_retired
# ---------------------------------------------------------------------------

def test_reason_coordinate_declared_codes(tmp_path, sandbox):
    """A ``failures`` item with tracked reasons in a run declaring the reasons 5
    and 9 has the coordinate ``(0, 1, 2, 3, 4, 5, 9)``: four particles at
    their own cells go ALIVE -> BEACHED/LANDFAST (index 6), ALIVE ->
    RETIRED/ICE_ABSENT (index 5), ALIVE -> BEACHED/NONE (index 0) and ALIVE
    -> BEACHED with the undeclared reason 7 (not binned); ``run_reasons``
    gives the coordinate, ``(0 ... 4)`` without modules.

    Red on the source that indexes reasons by code (the coordinate stays
    ``0 ... 4`` and reason 9 is not binned).  Mutant: the code -> index table
    replaced by the code itself -> red (index 9 is outside the 7 entries, so
    the LANDFAST event is lost)."""
    from kelp.engine.status import declared_codes
    from kelp.statistics.config import run_reasons

    assert run_reasons(None) == BASE_REASONS
    assert run_reasons(declared_codes(False, extra_reasons=(9, 5))) == ICE_REASONS
    lon0 = [3.1, 3.6, 4.1, 4.6]
    lat0 = [3.1] * 4
    stats, init = hand(tmp_path, FAILURES, lon0, lat0, [0] * 4, modules=ICE_LIKE,
                       track_reason=True)
    item = stats.item("f")
    assert item.coords()["reason"].tolist() == list(ICE_REASONS)
    assert item.coords()["reason"].dtype == np.int32
    names = item.coords()["transition"].tolist()
    drive_steps(stats, init, [{"lon": lon0, "lat": lat0,
                               "status": [BEACHED, RETIRED, BEACHED, BEACHED],
                               "reason": [LANDFAST, ICE_ABSENT, NONE, int(R.MORTALITY)]}])
    count = _dense(stats, "f")["count"]                    # (cell, transition, reason)
    assert count.shape == (64, len(names), 7)
    want = np.zeros_like(count)
    want[_cell(lon0[0], lat0[0]), names.index("alive_to_beached"), 6] = 1
    want[_cell(lon0[1], lat0[1]), names.index("alive_to_retired"), 5] = 1
    want[_cell(lon0[2], lat0[2]), names.index("alive_to_beached"), 0] = 1
    assert np.array_equal(count, want)


def _info_item_line(out, name="f"):
    line = next(ln for ln in out.splitlines() if ln.strip().startswith(f"item {name} "))
    bins = int(line.split("): ")[1].split(" bins")[0])
    nbytes = int(line.rsplit("(", 1)[1].split(" B)")[0])
    return bins, nbytes


def test_beached_to_retired_last(tmp_path, sandbox):
    """``failure_transitions`` with RETIRED declared and ICE_ABSENT among the
    reasons ends with ``("beached_to_retired", 2, 8)``, after the expiry and
    the SURFACED pairs too; without reason 5, or without RETIRED, the list of
    earlier versions.  In a run declaring both (hand-driven set), a particle
    BEACHED/LANDFAST in step 0 that becomes RETIRED/ICE_ABSENT in step 1 is
    counted under ``beached_to_retired`` at reason index 5; ``kelp info`` of
    the same section prints the run's bins (64 cells x 5 transitions x 7
    reasons = 2240) and the byte count of the run's arrays.  A run whose
    RETIRED comes from a surface outcome (reason SURFACE_HIT) keeps
    ``TRANSITIONS + alive_to_retired``.

    Red on the source without the transition.  Mutant: ``kelp info`` items
    built without the run's reasons -> red (64 x 5 x 5 = 1600 bins)."""
    from kelp.statistics.items import TRANSITIONS, TRANSITIONS_EXPIRY, failure_transitions

    base = list(TRANSITIONS)
    assert list(failure_transitions(False, (RETIRED,), ICE_REASONS)) == (
        base + [("alive_to_retired", ALIVE, RETIRED), ("beached_to_retired", BEACHED, RETIRED)])
    got = failure_transitions(True, (SURFACED, RETIRED), (0, 1, 2, 3, 4, 5))
    assert got[-1] == ("beached_to_retired", BEACHED, RETIRED)
    assert list(got[:-1]) == list(failure_transitions(True, (SURFACED, RETIRED)))
    assert list(got[:len(TRANSITIONS_EXPIRY)]) == list(TRANSITIONS_EXPIRY)
    assert list(failure_transitions(False, (RETIRED,))) == base + [
        ("alive_to_retired", ALIVE, RETIRED)]
    assert list(failure_transitions(False, (RETIRED,), BASE_REASONS)) == base + [
        ("alive_to_retired", ALIVE, RETIRED)]
    assert list(failure_transitions(False, (), ICE_REASONS)) == base
    # the run's set
    stats, init = hand(tmp_path / "run", FAILURES, [4.1], [4.1], [0], modules=ICE_LIKE,
                       track_reason=True)
    item = stats.item("f")
    names = item.coords()["transition"].tolist()
    assert names == [t[0] for t in TRANSITIONS] + ["alive_to_retired", "beached_to_retired"]
    drive_steps(stats, init, [
        {"lon": [4.1], "lat": [4.1], "status": [BEACHED], "reason": [LANDFAST]},
        {"lon": [4.1], "lat": [4.1], "status": [RETIRED], "reason": [ICE_ABSENT]}])
    dense = _dense(stats, "f")
    count = dense["count"]
    assert int(count[_cell(4.1, 4.1), names.index("beached_to_retired"), 5]) == 1
    assert int(count[_cell(4.1, 4.1), names.index("alive_to_beached"), 6]) == 1
    assert int(count.sum()) == 2
    # kelp info of the same section: the run's bins and bytes
    cfg = _case2d(tmp_path / "info", statistics=FAILURES)
    rc, out, err = _info(cfg)
    assert rc == 0, err
    bins, nbytes = _info_item_line(out)
    assert bins == count.size == 64 * 5 * 7
    assert nbytes == sum(int(a.nbytes) for a in dense.values())
    # a surface outcome to RETIRED (reason SURFACE_HIT): the earlier list
    stats, _ = hand(tmp_path / "buoy", FAILURES, [4.1], [4.1], [0], modules=RETIRED_ONLY,
                    track_reason=True)
    assert stats.item("f").coords()["transition"].tolist() == (
        [t[0] for t in TRANSITIONS] + ["alive_to_retired"])
    assert stats.item("f").coords()["reason"].tolist() == list(BASE_REASONS)


def test_run_without_ice_keeps_reason_coordinate(tmp_path, sandbox):
    """A run with the statuses SURFACED, SETTLED, RETIRED (reasons 0-4) and a
    maximum age, one with modules declaring none, and one without modules:
    the ``reason`` coordinate is ``0 ... 4`` (int32), the transitions are
    those of earlier versions in their order, and ``kelp info`` prints the
    bins of earlier versions (64 x 4 x 5 without module statuses).

    Mutant: ``beached_to_retired`` appended whenever RETIRED is declared (the
    reason ignored) -> red (the first case)."""
    from kelp.statistics.items import TRANSITIONS_EXPIRY
    want_all = [t[0] for t in TRANSITIONS_EXPIRY] + [
        "alive_to_surfaced", "surfaced_to_alive", "surfaced_to_beached", "surfaced_to_outside",
        "surfaced_to_expired", "alive_to_settled", "surfaced_to_settled", "alive_to_retired",
        "surfaced_to_retired"]
    stats, _ = hand(tmp_path / "a", FAILURES, [4.1], [4.1], [0], modules=ALL_THREE,
                    max_age_steps=3, track_reason=True)
    co = stats.item("f").coords()
    assert co["transition"].tolist() == want_all
    assert co["reason"].tolist() == list(BASE_REASONS)
    assert co["reason"].dtype == np.int32
    for i, modules in enumerate(({"outcomes": {}}, None)):
        stats, _ = hand(tmp_path / f"b{i}", FAILURES, [4.1], [4.1], [0], modules=modules,
                        track_reason=True)
        co = stats.item("f").coords()
        assert co["transition"].tolist() == ["alive_to_beached", "alive_to_outside",
                                             "beached_to_alive"]
        assert co["reason"].tolist() == list(BASE_REASONS)
        cfg = _case2d(tmp_path / f"info{i}", modules=modules, statistics=FAILURES)
        rc, out, err = _info(cfg)
        assert rc == 0, err
        assert _info_item_line(out) == (64 * 3 * 5, 64 * 3 * 5 * 8 + 8)


# ---------------------------------------------------------------------------
# the writer
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_declare_reasons_writer(tmp_path, ext):
    """``TrajectoryWriter.declare_reasons`` before the ``failure_reason``
    variable exists (it is created at the first record with reasons) and
    after it: ``flag_values`` 0 1 2 3 4 5 9 (int8 in NetCDF, a list in Zarr),
    ``flag_meanings`` from ``failure_reason_to_string``; unsorted input and
    duplicates write the same; a writer that never calls it writes the
    attributes of earlier versions; codes without one of 0-4, a code that is
    no reason and a ``bool`` are refused before anything is written.

    Red on the old source (``AttributeError``: no ``declare_reasons``).
    Mutant: the codes kept by the backend but not used when the variable is
    created later -> the first case red."""
    def state(k):
        st = make_state(np.linspace(5.0, 5.2, 3) + 0.01 * k, np.full(3, 50.0))
        return st.replace(failure_reason=np.array([0, 9, 5], dtype=np.int8))

    for when in ("before", "after", "none"):
        p = tmp_path / f"{when}{ext}"
        w = TrajectoryWriter(str(p), 3, metadata={}).open()
        w.set_time_units("seconds since 2000-01-01 00:00:00", "standard")
        if when == "before":
            w.declare_reasons((9, 5, 4, 3, 2, 1, 0, 9))
        for k in range(2):
            w.append(state(k), 3600.0 * (k + 1))
        if when == "after":
            w.declare_reasons(np.array([0, 1, 2, 3, 4, 5, 9]))
        w.close()
        _assert_reason_flags(_reason_attrs(p), BASE_REASONS if when == "none" else ICE_REASONS,
                             ext)
    w = TrajectoryWriter(str(tmp_path / f"bad{ext}"), 3, metadata={}).open()
    for bad, text in (((0, 1, 2, 3, 5), "missing: 4"), ((0, 1, 2, 3, 4, 13), "13"),
                      ((0, 1, 2, 3, 4, True), "integers")):
        with pytest.raises(ValueError, match=text):
            w.declare_reasons(bad)
    w.close()


def _flags_after_run(tmp, modules, ext, *, resume=False):
    cfg = _case2d(tmp, modules=modules, ext=ext)
    if resume:
        rcs = rh.jobs(cfg, [3])
        assert rcs == [75, 0], rcs
    else:
        _run(cfg)
    return _reason_attrs(Path(tmp) / f"out{ext}")


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_writer_reason_flags(tmp_path, sandbox, ext):
    """A configured run declaring the reasons 5 and 9 writes ``failure_reason``
    with ``flag_values`` 0 1 2 3 4 5 9 and their meanings; a resumed run cut
    after step 3 (two jobs on one store) keeps them; a run with the module
    statuses SURFACED, SETTLED, RETIRED (reasons 0-4) and a run with modules
    declaring nothing keep the flags of earlier versions.

    Red on the old source (the flags list 0-4).  Mutant: ``declare_reasons``
    not called by the loop -> red."""
    declared = "reason of the particle's status"             # a run with module statuses
    _assert_reason_flags(_flags_after_run(tmp_path / "ice", ICE_LIKE, ext), ICE_REASONS, ext,
                         declared)
    _assert_reason_flags(_flags_after_run(tmp_path / "ice_resumed", ICE_LIKE, ext,
                                          resume=True), ICE_REASONS, ext, declared)
    _assert_reason_flags(_flags_after_run(tmp_path / "three", ALL_THREE, ext), BASE_REASONS,
                         ext, declared)
    _assert_reason_flags(_flags_after_run(tmp_path / "plain", {"outcomes": {}}, ext),
                         BASE_REASONS, ext)


# ---------------------------------------------------------------------------
# statistics refused with pure ice
# ---------------------------------------------------------------------------

_PURE = "u and v are the unmasked primary velocity, not the pure-ice velocity"


def _ice_case(tmp, statistics, *, modules=None):
    """The 2-D case on node velocities (``unod`` / ``vnod``, barycentric),
    with a masked primary velocity and ``statistics``."""
    return _case2d(tmp, modules=modules or {"masked": {}}, statistics=statistics,
                   node_velocity=True, ext=".zarr")


_REFS = {"r": {"grid": "g", "file": "ref.nc", "u": "u", "v": "v"}}

#: (statistics section, the path of the refusal)
_REFUSED = {
    "sums_u": ({"grids": GRID, "items": [{"name": "s", "type": "sums", "by": ["cell"],
                                          "grid": "g", "quantities": ["age", "u"]}]},
               "statistics.items[0].quantities: u: "),
    "crossings_log_u": ({"grids": GRID, "items": [
        {"name": "c", "type": "crossings", "by": ["line"],
         "lines": {"inline": [{"name": "m", "coords": [[4.5, 3.0], [4.5, 7.0]]}]},
         "log": True, "log_properties": ["v"]}]},
        "statistics.items[0].log_properties: v: "),
    "along_path_u": ({"items": [{"name": "p", "type": "along_path", "extrema": ["u"]}]},
                     "statistics.items[0].extrema: u: "),
    "age_moments_velocity": ({"items": [{"name": "m", "type": "age_moments",
                                         "ages_days": [0.25], "velocity": True}]},
                             "statistics.items[0].velocity: "),
}


@pytest.mark.parametrize("case", sorted(_REFUSED))
def test_statistics_velocity_refused_with_pure_ice(tmp_path, sandbox, case):
    """With a masked primary velocity (the test module ``masked``, or the
    local ``quiet_masked`` for ``age_moments``, which ``masked`` may not take
    once it proposes RETIRED) each statistic that reads the unmasked primary
    velocity is refused, naming the item and the key (``along_path`` also with
    ``quiet_masked``, for the same reason): loading the YAML,
    ``kelp info`` (exit 1, the message on stderr), a run of the
    configuration built in Python (``run_tracking``) before any output, and
    the direct entry ``build_statistics_set``.  The same section without the
    mask is accepted by ``load_config``.

    Red on the old source (nothing refused: the run writes its stores).
    Mutants: the check not given the run's mask at the run's early statistics
    check and in ``_config_refusals`` -> the direct entry red; ``load_config``
    without the mask -> the load and ``kelp info`` red."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking

    section, where = _REFUSED[case]
    # age_moments and along_path are refused next to a module status first
    modules = ({"quiet_masked": {}} if case in ("age_moments_velocity", "along_path_u")
               else None)
    cfg = _ice_case(tmp_path / "a", section, modules=modules)
    with pytest.raises(ValueError) as exc:
        load_config(str(cfg))
    msg = str(exc.value)
    assert msg.startswith(where), msg
    assert _PURE in msg
    rc, _out, err = _info(cfg)
    assert rc == 1 and where in err and _PURE in err
    # a configuration built in Python: the run refuses before any output
    doc = yaml.safe_load(Path(cfg).read_text())
    plain = Path(cfg).with_name("plain.yaml")
    doc.pop("statistics")
    plain.write_text(yaml.safe_dump(doc, sort_keys=False))
    from kelp.statistics.config import parse_statistics
    config = dataclasses.replace(load_config(str(plain)),
                                 statistics=parse_statistics(section, Path(cfg).parent))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match=where.replace("[", r"\[").replace("]", r"\]")):
            run_tracking(config)
    assert not (Path(cfg).parent / "out.zarr").exists()
    assert not (Path(cfg).parent / "out_stats.zarr").exists()
    # the direct entry
    from kelp.statistics.collection import build_statistics_set
    from tests import _stats_synth as synth
    case2d = synth.case_2d(n_time=4)
    with pytest.raises(ValueError, match=_PURE):
        build_statistics_set(config, case2d.mesh, case2d.ds, n_particles=6, planned_steps=4,
                             particle_offset=0)
    # without the mask the section loads
    unmasked = _case2d(tmp_path / "b", modules=None, statistics=section, node_velocity=True)
    load_config(str(unmasked))


def test_references_and_flow_sampler_refused_with_pure_ice(tmp_path, sandbox):
    """``statistics.references`` (with a ``sums`` item of ``u_eddy``) is
    refused with a masked primary velocity, naming the reference; and
    ``FlowSampler`` / ``sample_velocity`` refuse the configuration (with or
    without statistics) before opening any data.

    Red on the old source (the reference section loads; the sampler opens
    the data).  Mutant: the ``FlowSampler`` check removed -> red."""
    import xarray as xr
    from kelp.core.config import load_config
    from kelp.statistics import FlowSampler, sample_velocity

    tmp = tmp_path / "refs"
    tmp.mkdir()
    xr.Dataset({"u": (("lat", "lon"), np.zeros((8, 8))), "v": (("lat", "lon"), np.zeros((8, 8)))},
               coords={"lat": np.arange(8) * 0.5 + 3.25,
                       "lon": np.arange(8) * 0.5 + 3.25}).to_netcdf(tmp / "ref.nc")
    section = {"grids": GRID, "references": _REFS,
               "items": [{"name": "s", "type": "sums", "by": ["cell"], "grid": "g",
                          "quantities": ["u_eddy"], "reference": "r"}]}
    cfg = _ice_case(tmp, section)
    with pytest.raises(ValueError) as exc:
        load_config(str(cfg))
    msg = str(exc.value)
    assert msg.startswith("statistics.items[0].quantities: u_eddy: ") or \
        msg.startswith("statistics.references.r: "), msg
    assert _PURE in msg
    # the sampler: a configuration without statistics
    plain = _ice_case(tmp_path / "plain", None)
    for call in (lambda: FlowSampler(str(plain)),
                 lambda: sample_velocity(str(plain), [4.0], [4.0])):
        with pytest.raises(ValueError, match="FlowSampler: modules.masked"):
            call()


# ---------------------------------------------------------------------------
# statistics merges
# ---------------------------------------------------------------------------

def _shard_store(tmp, name, modules, *, offset):
    """A failures store of a hand-driven set of 3 particles at the global
    offset ``offset``, reasons tracked, one step ALIVE -> BEACHED."""
    from kelp.core.config import DataConfig, NumericsConfig
    from tests import _stats_synth as synth
    case = synth.case_2d(n_time=4)
    case = dataclasses.replace(case, mode=dataclasses.replace(case.mode,
                                                              track_failure_reason=True))
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    path = Path(tmp) / name
    section = dict(FAILURES, headroom={"particles": 100, "steps": 10})
    stats = synth.stats_for(section, case, tmp, n_particles=3, planned_steps=2, numerics=num,
                            output_path=str(path), particle_offset=offset, modules=modules,
                            data=DataConfig(particle_offset=offset))
    st = make_state(np.full(3, 4.1), np.full(3, 4.1))
    st = st.replace(failure_reason=np.zeros(3, dtype=np.int8))
    stats.begin(mesh=case.mesh, state=st, mode=case.mode, numerics=num, t_g0=0.0,
                on_axis=True, epoch=None, dt=3600.0, direction=1, start_step_i=0, n_steps=2,
                particle_offset=offset, realization_id=0)
    s1 = st.replace(status=np.full(3, BEACHED, dtype=st.status.dtype))
    stats.update(st, s1, 0)
    stats.update(s1, s1, 1)
    stats.commit(1)
    return path


def test_concat_statistics_reason_mismatch(tmp_path, sandbox):
    """Two shards whose ``failures`` items have the reason coordinates
    ``(0, 1, 2, 3, 4, 5, 9)`` and ``(0 ... 4)`` (the second store's
    compatibility record set to the first's, so only the coordinate differs)
    are refused by the merge, naming the item and the coordinate; two shards
    of the same declared reasons merge.  A regression pin of the existing
    coordinate check.

    Red on the old source (both coordinates are ``0 ... 4``, so the merge
    accepts the pair).  Mutant: the coordinate comparison of the merge
    removed -> red (the merge refuses later, on the sizes of the ``reason``
    dim, without naming the coordinate)."""
    import zarr
    from kelp.statistics.merge import concat_statistics

    ice = {"outcomes": {"proposals": [["beached", "landfast"], ["alive", "ice_absent"]]}}
    a = _shard_store(tmp_path, "a.zarr", ice, offset=0)
    b = _shard_store(tmp_path, "b.zarr", {"outcomes": {}}, offset=3)
    c = _shard_store(tmp_path, "c.zarr", ice, offset=3)
    ga, gb = zarr.open_group(str(a), mode="r"), zarr.open_group(str(b), mode="r+")
    gb.attrs["compat"] = dict(ga.attrs["compat"])
    with pytest.raises(ValueError, match=r"item 'f': the coordinate reason of .*b\.zarr "
                                         r"differs from .*a\.zarr"):
        concat_statistics([str(a), str(b)], str(tmp_path / "m.zarr"), kind="shards",
                          expected_particles=6)
    assert not (tmp_path / "m.zarr").exists()
    out = concat_statistics([str(a), str(c)], str(tmp_path / "ok.zarr"), kind="shards",
                            expected_particles=6)
    from kelp.statistics.read import open_statistics
    res = open_statistics(str(out))
    assert res.items["f"]["reason"].values.tolist() == list(ICE_REASONS)
