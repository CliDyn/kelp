"""The status flags of a trajectory store, and the presence filters.

``TrajectoryWriter.declare_statuses`` (and the same method of the NetCDF and
Zarr backends) sets the ``flag_values`` and ``flag_meanings`` attributes of
``status`` to exactly the codes a run declares, through one helper that sorts
the codes, drops duplicates and refuses anything that is not a status code.
``run_single_realization`` calls it, after ``declare_expired_status``, only
when the run's modules declare a status 6-8; every other run keeps the flags
of KELP 1.3.1.  The presence statistics of ``kelp.visualization.stats`` count
the particles still drifting: ALIVE and SURFACED.

Each test names in its docstring the faulty implementation (mutant) that
turns it red.
"""
from __future__ import annotations

import numpy as np
import pytest

from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import make_state
from kelp.engine import registry
from kelp.engine.capabilities import RunFacts
import kelp.writers as writers
from kelp.writers import TrajectoryWriter
from tests import _stats_synth as synth
from tests._module_probe import Probe, outcomes_resolved

RUN = '{"run": {"flags": 1}}'
ALL8 = [1, 2, 3, 4, 5, 6, 7, 8]
FOUR = "alive beached outside not_released"


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with no runtime module; restored after the test."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    return monkeypatch


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _store_ext(ext):
    if ext == ".zarr":
        pytest.importorskip("zarr")
    return ext


def _status_attrs(path) -> dict:
    """The raw attributes of the ``status`` variable (NetCDF or Zarr)."""
    path = str(path)
    if path.endswith(".zarr"):
        import zarr
        return dict(zarr.open_group(path, mode="r")["status"].attrs)
    import netCDF4 as nc4
    with nc4.Dataset(path, "r") as ds:
        sv = ds.variables["status"]
        return {k: sv.getncattr(k) for k in sv.ncattrs()}


def _records(path) -> dict:
    """Every ``(trajectory, time)`` and coordinate array of a store, raw."""
    path = str(path)
    if path.endswith(".zarr"):
        import zarr
        g = zarr.open_group(path, mode="r")
        return {k: np.asarray(g[k][...]) for k in g.array_keys()}
    import netCDF4 as nc4
    with nc4.Dataset(path, "r") as ds:
        ds.set_auto_mask(False)
        return {k: np.asarray(ds.variables[k][...]) for k in ds.variables}


def _state(k=0, P=3):
    st = make_state(np.linspace(5.0, 5.2, P) + 0.01 * k, np.full(P, 50.0))
    return st.replace(status=np.array([1, 6, 2][:P], dtype=np.int32))


def _write(path, codes=None, *, n_rec=3, meta=None, **kw):
    """A store of ``n_rec`` records; ``codes`` given: ``declare_statuses(codes)``."""
    w = TrajectoryWriter(str(path), 3, metadata=dict(meta or {}), **kw).open()
    w.set_time_units("seconds since 2000-01-01 00:00:00", "standard")
    if codes is not None:
        w.declare_statuses(codes)
    for k in range(n_rec):
        w.append(_state(k), 3600.0 * (k + 1))
    w.close()


def _assert_flags(attrs, codes, ext):
    assert list(attrs["flag_values"]) == list(codes)
    if ext == ".nc":
        assert np.asarray(attrs["flag_values"]).dtype == np.int32
    else:
        assert isinstance(attrs["flag_values"], list)
    names = {1: "alive", 2: "beached", 3: "outside", 4: "not_released", 5: "expired",
             6: "surfaced", 7: "settled", 8: "retired"}
    assert attrs["flag_meanings"] == " ".join(names[c] for c in codes)
    assert attrs["long_name"] == "particle status"
    assert attrs["coordinates"] == "lat lon z"


# ---------------------------------------------------------------------------
# the writer
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_declare_statuses_backends(tmp_path, ext):
    """``declare_statuses((1, 2, 3, 4, 6))`` writes ``flag_values`` 1 2 3 4 6
    (int32 in NetCDF, a list in Zarr) and ``flag_meanings`` "alive beached
    outside not_released surfaced"; an unsorted input, an input with a
    duplicate and a generator write exactly the same two attributes; all eight
    codes are written in order; ``long_name`` and ``coordinates`` unchanged;
    flushed through the buffered NetCDF mode too.

    Red on the old source (``AttributeError``: no ``declare_statuses``).
    Mutants: ``flag_values`` from the input and not from the helper's result
    (the unsorted input writes 4 3 2 1 6 against sorted meanings): red; the
    helper returns the codes unsorted: red."""
    _store_ext(ext)
    want = [1, 2, 3, 4, 6]
    inputs = {"sorted": (1, 2, 3, 4, 6), "unsorted": (4, 3, 2, 1, 6),
              "duplicate": (1, 2, 3, 4, 6, 6), "generator": (c for c in (6, 4, 3, 2, 1)),
              "numpy": np.array([6, 1, 2, 3, 4], dtype=np.int64)}
    first = None
    for name, codes in inputs.items():
        p = tmp_path / f"{name}{ext}"
        _write(p, codes)
        attrs = _status_attrs(p)
        _assert_flags(attrs, want, ext)
        if first is None:
            first = attrs
        else:
            assert np.asarray(attrs["flag_values"]).tolist() == \
                np.asarray(first["flag_values"]).tolist(), name
            assert attrs["flag_meanings"] == first["flag_meanings"], name
    p = tmp_path / f"all{ext}"
    _write(p, tuple(reversed(ALL8)))
    _assert_flags(_status_attrs(p), ALL8, ext)
    if ext == ".nc":
        p = tmp_path / "buffered.nc"
        _write(p, (4, 3, 2, 1, 6), flush_every=2)
        _assert_flags(_status_attrs(p), want, ext)
    # through the backend itself
    p = tmp_path / f"backend{ext}"
    w = TrajectoryWriter(str(p), 3).open()
    w._backend.declare_statuses((7, 4, 3, 2, 1, 7))
    w.append(_state(), 3600.0)
    w.close()
    _assert_flags(_status_attrs(p), [1, 2, 3, 4, 7], ext)


def test_checked_status_codes():
    """The helper alone: ``numpy.int64(6)`` and ``ParticleStatus.SURFACED`` are
    accepted as 6 (a plain ``int`` in the result); refused with ``ValueError``:
    ``True`` among the codes, ``numpy.bool_(True)``, ``6.0``, ``"6"``, 9, 0, and
    codes without 3 or without 1.

    Mutant: the ``bool`` test removed (``True`` accepted as 1, so
    ``(True, 2, 3, 4)`` passes): red."""
    for six in (np.int64(6), S.SURFACED, np.int8(6)):
        got = writers._checked_status_codes((1, 2, 3, 4, six))
        assert got == (1, 2, 3, 4, 6)
        assert all(type(c) is int for c in got)
    assert writers._checked_status_codes(iter([4, 3, 2, 1])) == (1, 2, 3, 4)
    refused = {"true": ((True, 2, 3, 4), "integers"),
               "np_bool": ((1, 2, 3, 4, np.bool_(True)), "integers"),
               "float": ((1, 2, 3, 4, 6.0), "integers"),
               "str": ((1, 2, 3, 4, "6"), "integers"),
               "nine": ((1, 2, 3, 4, 9), "not a ParticleStatus code"),
               "zero": ((0, 1, 2, 3, 4), "not a ParticleStatus code"),
               "no_three": ((1, 2, 4, 6), r"missing: 3"),
               "no_one": ((2, 3, 4), r"missing: 1"),
               "empty": ((), r"missing: 1, 2, 3, 4")}
    for name, (codes, msg) in refused.items():
        with pytest.raises(ValueError, match=msg):
            writers._checked_status_codes(codes)


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_declare_statuses_equals_expired(tmp_path, ext):
    """``declare_statuses((1, 2, 3, 4, 5))`` writes byte for byte the status
    attributes of ``declare_expired_status()`` (one spelling of the meanings,
    the same value types).

    Mutant: the meanings spelled from another table (e.g. upper-case names)
    or ``flag_values`` as int64 in NetCDF: red."""
    _store_ext(ext)
    a, b = tmp_path / f"a{ext}", tmp_path / f"b{ext}"
    _write(a, (5, 4, 3, 2, 1))
    w = TrajectoryWriter(str(b), 3, metadata={}).open()
    w.set_time_units("seconds since 2000-01-01 00:00:00", "standard")
    w.declare_expired_status()
    for k in range(3):
        w.append(_state(k), 3600.0 * (k + 1))
    w.close()
    ra, rb = _status_attrs(a), _status_attrs(b)
    assert sorted(ra) == sorted(rb)
    for key in rb:
        va, vb = np.asarray(ra[key]), np.asarray(rb[key])
        assert va.dtype == vb.dtype, key
        assert va.tobytes() == vb.tobytes(), key
        assert type(ra[key]) is type(rb[key]), key


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_declare_statuses_refusals(tmp_path, ext):
    """Codes without 3, with 9 and with a ``bool`` are refused (``ValueError``)
    on both backends and on the facade before any attribute is written: the
    store keeps the four-code flags of 1.3.1; a closed writer is refused with
    ``RuntimeError``.

    Mutant: a backend method that writes the input without the helper (the
    backend call with 9 writes ``unknown(9)``): red."""
    _store_ext(ext)
    bad = [(1, 2, 4, 6), (1, 2, 3, 4, 9), (True, 2, 3, 4, 6)]
    for i, codes in enumerate(bad):
        for via in ("facade", "backend"):
            p = tmp_path / f"r{i}_{via}{ext}"
            w = TrajectoryWriter(str(p), 3).open()
            target = w if via == "facade" else w._backend
            with pytest.raises(ValueError, match="declare_statuses"):
                target.declare_statuses(codes)
            w.append(_state(), 3600.0)
            w.close()
            attrs = _status_attrs(p)
            assert list(attrs["flag_values"]) == [1, 2, 3, 4], (codes, via)
            assert attrs["flag_meanings"] == FOUR, (codes, via)
    w = TrajectoryWriter(str(tmp_path / f"closed{ext}"), 3)
    with pytest.raises(RuntimeError, match="not open"):
        w.declare_statuses((1, 2, 3, 4, 6))


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_declare_statuses_on_reopen(tmp_path, ext):
    """A store written with the flags 1 2 3 4 6, reopened with
    ``TrajectoryWriter.reopen`` at its last record and the call repeated with
    the same codes: the status attributes are equal and every record and
    coordinate array is untouched.

    Mutants: the Zarr method replaces the attributes (``attrs.put``: the
    ``long_name`` and ``coordinates`` of the reopened store lost): red; the
    NetCDF method drops ``coordinates``: red."""
    _store_ext(ext)
    p = tmp_path / f"s{ext}"
    meta = {"kelp_run_record": RUN}
    _write(p, (1, 2, 3, 4, 6), meta=meta)
    attrs0, recs0 = _status_attrs(p), _records(p)
    w = TrajectoryWriter(str(p), 3, metadata=dict(meta)).reopen(
        3, run_record=RUN, last_time=3 * 3600.0)
    w.set_time_units("seconds since 2000-01-01 00:00:00", "standard")
    w.declare_statuses((6, 4, 3, 2, 1))
    w.close()
    attrs1, recs1 = _status_attrs(p), _records(p)
    _assert_flags(attrs1, [1, 2, 3, 4, 6], ext)
    assert sorted(attrs0) == sorted(attrs1)
    for key in attrs0:
        assert np.asarray(attrs0[key]).tolist() == np.asarray(attrs1[key]).tolist(), key
    assert sorted(recs0) == sorted(recs1)
    for key in recs0:
        np.testing.assert_array_equal(recs0[key], recs1[key], err_msg=key)
    assert recs1["status"][1].tolist() == [6, 6, 6]     # (trajectory, time)


# ---------------------------------------------------------------------------
# the call in the run
# ---------------------------------------------------------------------------

def _init(case, status, *, reasons=True):
    from kelp.core.mesh import find_nearest_nodes
    lon = np.array([4.2, 4.6, 5.0])[:len(status)]
    lat = np.full(len(status), 4.4)
    st = make_state(lon, lat)
    st = st.replace(status=np.asarray([int(s) for s in status], dtype=np.int32),
                    nearest_node=find_nearest_nodes(case.mesh, st.lon, st.lat))
    if reasons:
        st = st.replace(failure_reason=np.zeros(st.n_particles, dtype=np.int8))
    return st


def _numerics():
    from kelp.core.config import NumericsConfig
    return NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True)


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_flags_with_module_statuses(sandbox, tmp_path, ext):
    """A direct run whose module declares SURFACED (``surface: to_surfaced``)
    with ``max_age_steps`` writes the flags 1 2 3 4 5 6; a module that
    declares SETTLED alone (``bottom: to_settled``) writes 1 2 3 4 7; the
    module statuses are in the records.

    Red on the old source (no call: 1 2 3 4 5 and 1 2 3 4).  Mutant: the call
    placed before ``declare_expired_status`` (the ``max_age`` case reads
    1 2 3 4 5): red."""
    _store_ext(ext)
    case = synth.case_2d(n_time=8)
    p = tmp_path / f"surfaced{ext}"
    synth.run(case, _init(case, [S.SURFACED, S.ALIVE]), _numerics(), n_steps=3, path=p,
              max_age_steps=50, modules=outcomes_resolved(surface="to_surfaced", max_age=True))
    _assert_flags(_status_attrs(p), [1, 2, 3, 4, 5, 6], ext)
    assert np.all(_records(p)["status"][0] == S.SURFACED)
    p = tmp_path / f"settled{ext}"
    synth.run(case, _init(case, [S.SETTLED, S.ALIVE]), _numerics(), n_steps=3, path=p,
              modules=outcomes_resolved(bottom="to_settled"))
    _assert_flags(_status_attrs(p), [1, 2, 3, 4, 7], ext)
    assert np.all(_records(p)["status"][0] == S.SETTLED)


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_flags_without_module_statuses(sandbox, tmp_path, ext):
    """Module runs that declare no status 6-8 keep the flags of 1.3.1: the
    Probe module (no reasons) writes 1 2 3 4, and 1 2 3 4 5 with
    ``max_age_steps``; a module that proposes only ``(alive, none)`` writes the
    same.

    Mutant: the call made for every module run (``if modules is not None``:
    the flags equal but written through ``declare_statuses``, caught by
    replacing it with a function that raises): red."""
    _store_ext(ext)

    def boom(self, codes):
        raise AssertionError("declare_statuses called")

    sandbox.setattr(TrajectoryWriter, "declare_statuses", boom)
    registry.register_module(Probe)
    facts = RunFacts(backend="numba", mesh="fesom2", vertical="2d", integrator="rk2",
                     diffusion="off", composition=None, time_dir=1.0)
    probe = registry.resolve_modules({"probe": {"level": 0.5}}, facts)
    alive_only = outcomes_resolved(proposals=[("alive", "none")])
    assert alive_only.declared.statuses == (1, 2, 3, 4)
    case = synth.case_2d(n_time=8)
    runs = {"probe": (probe, False, None, [1, 2, 3, 4]),
            "probe_age": (probe, False, 50, [1, 2, 3, 4, 5]),
            "alive": (alive_only, True, None, [1, 2, 3, 4]),
            "alive_age": (alive_only, True, 50, [1, 2, 3, 4, 5])}
    for name, (mods, reasons, age, want) in runs.items():
        p = tmp_path / f"{name}{ext}"
        synth.run(case, _init(case, [S.ALIVE, S.ALIVE], reasons=reasons), _numerics(),
                  n_steps=2, path=p, modules=mods, max_age_steps=age)
        _assert_flags(_status_attrs(p), want, ext)


# ---------------------------------------------------------------------------
# the presence filters
# ---------------------------------------------------------------------------

def test_presence_filters_mobile():
    """``compute_presence_probability`` (its filter always on) and
    ``compute_presence_density_mesh`` (``alive_only=True``) on a dataset with
    the statuses 1, 2 and 6 count the SURFACED points and not the BEACHED ones;
    ``alive_only=False`` counts every point.

    Mutant: the old filter ``status == ALIVE`` (the SURFACED points dropped):
    red."""
    from kelp.visualization.core import TrajectoryDataset
    from kelp.visualization.stats import (compute_presence_density_mesh,
                                          compute_presence_probability)
    from tests.test_beaching import _grid_mesh

    mesh = _grid_mesh(synth.GRID_AXIS, synth.GRID_AXIS)
    # three particles, two records; each in its own lon band
    lon = np.array([[3.3, 3.4], [5.3, 5.4], [6.3, 6.4]])
    lat = np.full((3, 2), 5.1)
    status = np.array([[1, 1], [6, 6], [2, 2]], dtype=np.int32)
    ds = TrajectoryDataset(mesh, {"lon": lon, "lat": lat, "status": status,
                                  "time": np.array([0.0, 3600.0])})
    edges = np.array([3.0, 4.0, 5.0, 6.0, 7.0])
    prob = compute_presence_probability(ds, edges, np.array([4.0, 6.0]))
    np.testing.assert_array_equal(prob[:, 0], [0.5, 0.0, 0.5, 0.0])

    counts, info = compute_presence_density_mesh(ds, mesh, normalize="count",
                                                 return_stats=True)
    assert info["total_valid"] == 4 and info["in_mesh"] == 4
    assert counts.sum() == 4.0
    from kelp.core.mesh import find_containing_elements, find_nearest_nodes
    pts = (lon[:2].ravel(), lat[:2].ravel())
    el, _ = find_containing_elements(mesh, *pts, find_nearest_nodes(mesh, *pts))
    want = np.bincount(el, minlength=mesh.n_elements).astype(np.float64)
    np.testing.assert_array_equal(counts, want)
    every = compute_presence_density_mesh(ds, mesh, normalize="count", alive_only=False)
    assert every.sum() == 6.0
