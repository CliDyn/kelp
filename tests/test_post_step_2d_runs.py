"""The ``post_step`` hook in 2-D runs, property writes under masks, and the
geographic, depth and calendar inputs of a ``post_step`` kernel.

A 2-D run whose module has a ``post_step`` kernel calls it in every step
after the beaching hook, for every particle the resolver does not ignore.
The kernel returns its status proposal and then the values of its module's
properties, some under a write mask ``mask.<name>``: the generated driver
stores a value where the mask is non-zero (everywhere without a mask),
cast to the property's dtype, and leaves the stored value elsewhere, so a
NaN initial value survives until the first masked write.  The calendar
inputs ``cal_md0``, ``cal_md`` (``100·month + day + seconds of the day /
86400`` at the step start and end) and ``cal_dyear`` (calendar year at the
end minus at the start) come from the time axis' own calendar and need a
time axis with a calendar epoch.

The runs use the flat 2-D FESOM2 case of ``tests/_stats_synth.py`` (a 9 x 9
node grid from 3 to 7 degrees, ``u = 0.3`` m/s east, hourly records,
``dt = 3600`` s, RK2 in time-interpolated mode).  The kernels are in
``tests/_physics_post2d.py``.  Only synthetic data written into
``tmp_path``; the generated drivers go beside each run.
"""
from __future__ import annotations

import dataclasses
import hashlib
import re
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from kelp.api import KernelSpec, ParticleStatus, PropertySpec
from kelp.engine import registry
from tests import _physics_post2d as phys
from tests._module_post2d import make_post2d

#: a status proposal no kernel here fires: ALIVE with the reason NONE
ALIVE_NONE = ((int(ParticleStatus.ALIVE), 0),)
#: the count kernel and its properties: an int32 counter written everywhere, the first step
#: (from 1) under the mask ``n_seen == 0``, NaN until then
COUNT_PROPS = (PropertySpec("n_seen", "int32", initial=0, scope="trajectory"),
               PropertySpec("first_g", "float64", initial=float("nan"), scope="trajectory"))
COUNT_OUTPUTS = ("status", "reason", "n_seen", "first_g", "mask.first")


@pytest.fixture
def sandbox(monkeypatch):
    """A registry without runtime modules, restored after the test; no
    ``KELP_GENERATED_DIR`` (the drivers go beside the run)."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    return monkeypatch


def _count_module(*, write_when=(("first_g", "mask.first"),), name="count2d", module_id=62):
    return make_post2d(name=name, module_id=module_id, function=phys.post_count,
                       inputs=("g", "n_seen"), outputs=COUNT_OUTPUTS, write_when=write_when,
                       props=COUNT_PROPS, proposals=ALIVE_NONE)


def _record_module(function, inputs, names, *, needs_geo_pos=False, name="rec2d"):
    """A module whose kernel writes the float64 record properties ``names`` (no mask)."""
    props = tuple(PropertySpec(n, "float64", initial=0.0) for n in names)
    return make_post2d(name=name, function=function, inputs=inputs,
                       outputs=("status", "reason") + tuple(names), props=props,
                       needs_geo_pos=needs_geo_pos, proposals=ALIVE_NONE)


def _yaml(tmp_path: Path, modules: dict, *, units: str = "seconds since 2001-01-31 00:00:00",
          calendar=None, rotation=None, **kw) -> Path:
    """The 2-D case on disk with ``modules``; the data file's time axis gets ``units`` (and
    ``calendar`` when given; numeric units without ``since``: no calendar attribute)."""
    import xarray as xr
    from tests._stats_synth import case_2d_yaml
    tmp = Path(tmp_path)
    path = case_2d_yaml(tmp, **kw)
    doc = yaml.safe_load(path.read_text())
    doc["modules"] = modules
    doc["time"].pop("start_date", None)
    doc["time"]["start_time_idx"] = 0
    if rotation is not None:
        doc["mesh"]["rotation"] = rotation
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    nc = Path(doc["data"]["ncinput"])
    with xr.open_dataset(nc, decode_times=False) as ds:
        data = ds.load()
    attrs = {"units": units}
    if " since " in units:
        attrs["calendar"] = calendar or "proleptic_gregorian"
    data["time"].attrs = attrs
    data.to_netcdf(nc)
    return path


def _run(cfg: Path) -> None:
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(load_config(str(cfg)))


def _store(path: Path) -> dict:
    import xarray as xr
    with xr.open_dataset(str(path), decode_times=False) as ds:
        out = {k: np.asarray(ds[k].values) for k in ds.variables}
        out["attrs"] = dict(ds.attrs)
    return out


def _info(cfg, capsys):
    from kelp.cli.main import main
    capsys.readouterr()
    rc = main(["info", str(cfg)])
    captured = capsys.readouterr()
    return rc, captured.out, captured.err


# ---------------------------------------------------------------------------
# 1. calendar_md
# ---------------------------------------------------------------------------

def _seconds(date: str, calendar: str, epoch: str = "2000-01-01 00:00:00") -> float:
    import cftime
    y, m, d = (int(x) for x in date[:10].split("-"))
    hh, mm = (int(x) for x in date[11:16].split(":")) if len(date) > 10 else (0, 0)
    return float(cftime.date2num(cftime.datetime(y, m, d, hh, mm, calendar=calendar),
                                 f"seconds since {epoch}", calendar=calendar))


def test_calendar_md_values():
    """``calendar_md`` gives ``(100·month + day + seconds of the day / 86400, year)`` in the
    axis' own calendar: standard 2005-09-15T00:00 -> (915.0, 2005), 2005-03-14T12:00 ->
    (314.5, 2005); ``noleap`` and ``360_day`` epochs give the labels of that calendar
    (``360_day`` 2005-02-30 -> 230.0; ``noleap`` 2004-12-31 is 365 days after 2004-01-01, a
    ``standard`` axis lands on 2004-12-31 only after 366); ``julian`` works; ``None``, an
    unknown calendar and units other than ``seconds since`` raise naming them.  A fraction of
    a second carries into the next day exactly at midnight.

    Mutant: the date of ``t`` read in the proleptic Gregorian calendar whatever the axis says
    -> red (``360_day`` 2005-02-30 does not exist there)."""
    from kelp.engine.solar_time import calendar_md
    units = "seconds since 2000-01-01 00:00:00"
    assert calendar_md(_seconds("2005-09-15", "standard"), units, "standard") == (915.0, 2005)
    assert calendar_md(_seconds("2005-03-14T12:00", "standard"), units,
                       "standard") == (314.5, 2005)
    assert calendar_md(_seconds("2005-02-30", "360_day"), units, "360_day") == (230.0, 2005)
    assert calendar_md(_seconds("2005-02-28T06:00", "noleap"), units, "noleap") == (228.25, 2005)
    assert calendar_md(_seconds("2005-03-01", "julian"), units, "julian") == (301.0, 2005)
    year = 365 * 86400.0
    assert calendar_md(year, "seconds since 2004-01-01 00:00:00", "noleap") == (101.0, 2005)
    assert calendar_md(year, "seconds since 2004-01-01 00:00:00", "standard") == (1231.0, 2004)
    assert calendar_md(year, "seconds since 2004-01-01 00:00:00", "NOLEAP") == (101.0, 2005)
    # the epoch's 0.5 s plus 86399.5 s: exactly the next midnight
    assert calendar_md(86399.5, "seconds since 2004-12-31 00:00:00.5",
                       "standard") == (101.0, 2005)
    md, yr = calendar_md(43200.5, units, "proleptic_gregorian")
    assert yr == 2000 and md == 101.0 + 43200.5 / 86400.0
    for cal in (None, "none", "julian_ish"):
        with pytest.raises(ValueError) as exc:
            calendar_md(0.0, units, cal)
        assert str(exc.value) == (
            f"time axis calendar {cal!r}: the calendar inputs cal_md0, cal_md, cal_dyear "
            "support standard, gregorian, proleptic_gregorian, noleap, 365_day, 360_day, "
            "all_leap, 366_day, julian")
    with pytest.raises(ValueError, match="'days since 2000-01-01'"):
        calendar_md(0.0, "days since 2000-01-01", "standard")


# ---------------------------------------------------------------------------
# 2. the Phase 2 drivers keep their texts
# ---------------------------------------------------------------------------

#: sha256 of the post_step driver texts of the test modules of ``tests/_module_post.py``,
#: rendered before property writes, calendar and geographic inputs existed
POST_TEXT_SHA256 = {
    "reenter reenter": "17a3e4d449faeefa5a9e5e5257d7c1b21095134fed078710f4d1ab40bba9a242",
    "reenter reenter_g": "39f248162c79a02465d92ad1bcb5a9f305049a7e71162a115e1fc41acd20ad94",
    "reenter undeclared": "c60986cd9be55676f9d001f66dcf7ffcea06091ce19c5a3845177489bb7be8ac",
    "post_only const": "17a3e4d449faeefa5a9e5e5257d7c1b21095134fed078710f4d1ab40bba9a242",
    "post_only draw": "e6e7b9d1c54eda21ce9381267709ebb5fdad870bd42e20cccff3b600eab12c05",
    "post_only fixed": "4f67f48b89b572f4162789c410a97ef6363fe0b2fa8fa6f64175cd0b89bc0e4f",
    "post_only negative_both": "040adb9401d3622b7d49b31b5dca528bc96046ef9f4854bb6e59b5c0020beba1",
    "post_only negative_reason":
        "b30c1b6231f463a223fbb0e2cf6ed01ac131c873e1082715ba52bae14a1438a5",
    "post_only retire": "bfe139689881cde3fec24fe8f26c303a79c50dcee7dd368457db6fecbfa0ccfa",
    "post_only settle": "5740f476001fee2c777fa41f30872c7b2e6319838eea9058de48b904b331f403",
    "post_only settle_bare": "098f21e458e91ba2b8347fb14e5896036c2e20553954ac5ded6f998ceb285e59",
    "post_only settle_high": "9dccd4a6191a04e4f9dfe194c3facb1152ce0541a3f8ce4ad74356c220681708",
    "post_only surface": "445ba26a9abf6ba14048421a94906475e3632fabeecd7d77eef90b284fcc4566",
    "post_only surface_bare": "c72c50a78f5b2894fb498c97c0dfb33a50d471cb929f5972dc33233cdd1d0908",
    "post_only surface_deep": "aaa2871210e18c05f8d61ff31665bb95bd1b250af870f316ad5bd6fa6a56cec8",
}


def test_phase2_driver_texts_unchanged():
    """The post_step drivers of every kernel of the test modules ``reenter`` and ``post_only``
    have the texts of before property writes and the new inputs existed (sha256 pinned), no
    written property and no calendar argument; the fingerprint is that of the text, the code
    walk of the kernels and the (empty) template roots, so the file name is unchanged too.
    The buoyancy drivers are pinned in ``tests/test_column_solar_inputs.py``.

    Mutant: the calendar arguments rendered for every driver -> red (other texts)."""
    from kelp.backends.numba import hook_drivers as hd
    from kelp.backends.numba.driver_gen import bind_kernel
    from kelp.backends.numba.fingerprint import fingerprint
    from kelp.engine.preflight import _render
    from tests._module_post import PostOnly, Reenter
    seen = set()
    for cls in (Reenter, PostOnly):
        for kernel in cls._KERNELS:
            module = cls.parse_config({"kernel": kernel})
            module.properties()
            kernels = tuple(bind_kernel(s, module.module_id) for s in module.kernels()
                            if s.hook == "post_step")
            source, fp, layout, _ = _render(kernels, "post_step", "post",
                                            tuple(module.properties()))
            key = f"{cls.name} {kernel}"
            seen.add(key)
            assert hashlib.sha256(source.encode("utf-8")).hexdigest() == POST_TEXT_SHA256[key], key
            assert layout.written == () and "cal_md" not in source, key
            assert fp == fingerprint(source, [k.spec.function for k in kernels],
                                     hd.TEMPLATE_ROOTS["post"]), key
    assert seen == set(POST_TEXT_SHA256)


# ---------------------------------------------------------------------------
# 3. a 2-D run writes properties under masks
# ---------------------------------------------------------------------------

def test_post_step_2d_run_writes_masked_properties(sandbox, tmp_path):
    """A 2-D configured run of 5 steps, 4 seeds in three pulses 3 h apart, with a kernel
    that writes the int32 counter ``n_seen + 1`` in every step it runs and the float64
    ``first_g = g + 1`` (NaN initial) under ``mask.first = (n_seen == 0)``: the first pulse
    ends with ``n_seen = 5``, ``first_g = 1``; the second (released at step 3) with
    ``n_seen = 2``, ``first_g = 4``; the third (step 6, after the run) is never released and
    keeps ``n_seen = 0`` and NaN.  Both are 1-D per-trajectory variables of the store in
    their own dtype.

    Mutants: the store ignores the mask -> red (``first_g == 5`` for the first pulse); the
    integer value stored without the cast to the property dtype -> red at the build (a float
    into an int32 array)."""
    registry.register_module(_count_module())
    cfg = _yaml(tmp_path / "run", {"count2d": {}}, n_particles=4, n_steps=5, n_pulses=3,
                pulse_interval=3 * 3600.0, n_time=12)
    _run(cfg)
    out = _store(tmp_path / "run" / "out.nc")
    assert out["n_seen"].dtype == np.int32 and out["first_g"].dtype == np.float64
    assert out["n_seen"].shape == (12,)
    np.testing.assert_array_equal(out["n_seen"], [5] * 4 + [2] * 4 + [0] * 4)
    np.testing.assert_array_equal(out["first_g"][:8], [1.0] * 4 + [4.0] * 4)
    assert np.isnan(out["first_g"][8:]).all()


def test_post_step_2d_run_unmasked_write_and_property_inputs(sandbox, tmp_path):
    """Without the mask the float64 ``first_g`` is written in every step: it ends at the last
    step's ``g + 1`` (5 for the first pulse).  The kernel reads its own int32 property as a
    float64 copy of the step start, so the count is the same.

    Mutant: a property without a mask stored only under some mask -> red (``first_g`` NaN,
    ``n_seen`` 0)."""
    module = make_post2d(name="count2d", function=phys.post_count_all, inputs=("g", "n_seen"),
                         outputs=("status", "reason", "n_seen", "first_g"),
                         props=COUNT_PROPS, proposals=ALIVE_NONE)
    registry.register_module(module)
    cfg = _yaml(tmp_path / "run", {"count2d": {}}, n_particles=2, n_steps=5)
    _run(cfg)
    out = _store(tmp_path / "run" / "out.nc")
    np.testing.assert_array_equal(out["n_seen"], [5, 5])
    np.testing.assert_array_equal(out["first_g"], [5.0, 5.0])


# ---------------------------------------------------------------------------
# 4. integer outputs: the range rule and the driver's cast
# ---------------------------------------------------------------------------

def _post_value_driver(tmp_path, dtype, *, outputs=("status", "reason", "p", "mask.m"),
                       write_when=(("p", "mask.m"),)):
    from kelp.backends.numba import hook_drivers as hd
    from kelp.backends.numba.driver_gen import bind_kernel
    spec = KernelSpec("post_step", phys.post_value, ("x",), outputs, write_when=write_when)
    kernels = (bind_kernel(spec, 62),)
    layout = hd.layout_of(kernels, "post_step", properties=(PropertySpec("p", dtype, initial=0),))
    return hd.PostDriver(kernels, layout, folder=tmp_path / "gen"), spec


def _call(driver, n, x, *, written=None, calendar=None, mask=None):
    zero8 = np.zeros(n, dtype=np.int8)
    return driver(np.ones(n, dtype=bool) if mask is None else mask, status0=zero8,
                  reason0=zero8, status=zero8, reason=zero8, z_top=0.0,
                  z_bot=np.zeros(n), release_g=np.zeros(n, dtype=np.uint64), pid_offset=0,
                  seeds=None, g=0, real_id=0, t=0.0, dt=60.0, time_dir=1.0,
                  particle={"x": x}, written=written, calendar=calendar)


def test_integer_output_cast_and_range(tmp_path, monkeypatch):
    """An int8 output of 130.0 breaks the integer-output rule of the kernels (outside
    [-128, 127]); the driver casts -3.0 to -3 in an int8 property and 200.0 to 200 in a
    uint8 one, where the kernel runs, and leaves the other particles' values.

    The explicit cast is kept although it is equivalent with the installed Numba, which
    casts a float stored into an int8 or uint8 array without complaint: a mutant without
    it survives (measured 2026-12-21, with and without the JIT)."""
    from tests.test_physics_ast import check_integer_outputs, integer_output_positions
    driver, spec = _post_value_driver(tmp_path, "int8")
    positions = integer_output_positions(spec, (PropertySpec("p", "int8", initial=0,
                                                             scope="trajectory"),))
    assert positions == {2: "int8"}
    with pytest.raises(AssertionError, match=re.escape("outside [-128, 127]")):
        check_integer_outputs(phys.post_value, [(130.0,)], positions)
    check_integer_outputs(phys.post_value, [(-3.0,)], positions)
    p = np.array([7, 7, 7], dtype=np.int8)
    _call(driver, 3, np.array([-3.0, -3.0, -3.0]), written={"p": p},
          mask=np.array([True, False, True]))
    assert p.dtype == np.int8 and p.tolist() == [-3, 7, -3]
    driver8, _spec = _post_value_driver(tmp_path, "uint8")
    q = np.zeros(2, dtype=np.uint8)
    _call(driver8, 2, np.array([200.0, 1.0]), written={"p": q})
    assert q.tolist() == [200, 1] and type(q[0]) is np.uint8



def test_post_driver_written_and_calendar_keywords(tmp_path):
    """``written`` is required exactly when the layout writes a property, with one array per
    written property in its own dtype and length; ``calendar`` exactly when a kernel reads a
    calendar input; each refusal names the keyword.

    Mutant: the dtype check of a written array dropped -> red (a float64 array accepted)."""
    driver, _spec = _post_value_driver(tmp_path, "int32")
    x = np.zeros(2)
    with pytest.raises(ValueError) as exc:
        _call(driver, 2, x)
    assert str(exc.value) == ("kelp: written: missing; the kernels write the properties p, "
                              "give one array per property")
    with pytest.raises(ValueError) as exc:
        _call(driver, 2, x, written={"p": np.zeros(2)})
    assert str(exc.value) == ("kelp: written['p'] must be a 1-D int32 array, got a float64 "
                              "array of 1 dimensions")
    with pytest.raises(ValueError) as exc:
        _call(driver, 2, x, written={"p": np.zeros(3, dtype=np.int32)})
    assert "written['p'] has length 3" in str(exc.value)
    with pytest.raises(ValueError) as exc:
        _call(driver, 2, x, written={"p": np.zeros(2, dtype=np.int32), "q": x})
    assert str(exc.value) == "kelp: written: unknown array 'q'; valid: p"
    with pytest.raises(ValueError) as exc:
        _call(driver, 2, x, written={"p": np.zeros(2, dtype=np.int32)}, calendar=(1.0, 1.0, 0.0))
    assert str(exc.value) == ("kelp: calendar: no kernel of this driver reads cal_md0, cal_md "
                              "or cal_dyear; valid: None")
    from kelp.backends.numba import hook_drivers as hd
    from kelp.backends.numba.driver_gen import bind_kernel
    cal = bind_kernel(KernelSpec("post_step", phys.post_calendar,
                                 ("cal_md0", "cal_md", "cal_dyear"),
                                 ("status", "reason", "a", "b", "c")), 62)
    props = tuple(PropertySpec(n, "float64", initial=0.0) for n in "abc")
    layout = hd.layout_of((cal,), "post_step", properties=props)
    assert layout.particle == () and layout.written == (("a", "float64"), ("b", "float64"),
                                                         ("c", "float64"))
    cdriver = hd.PostDriver((cal,), layout, folder=tmp_path / "gen")
    assert "consts, cal_md0, cal_md, cal_dyear, out_status_0" in cdriver.source
    arrays = {n: np.zeros(2) for n in "abc"}
    zero8 = np.zeros(2, dtype=np.int8)
    common = dict(status0=zero8, reason0=zero8, status=zero8, reason=zero8, z_top=0.0,
                  z_bot=np.zeros(2), release_g=np.zeros(2, dtype=np.uint64), pid_offset=0,
                  seeds=None, g=0, real_id=0, t=0.0, dt=60.0, time_dir=1.0)
    with pytest.raises(ValueError) as exc:
        cdriver(np.ones(2, dtype=bool), written=arrays, **common)
    assert str(exc.value) == ("kelp: calendar: missing; a kernel reads cal_md0, cal_md or "
                              "cal_dyear, give (cal_md0, cal_md, cal_dyear)")
    cdriver(np.ones(2, dtype=bool), written=arrays, calendar=(1231.5, 101.25, 1.0), **common)
    assert arrays["a"].tolist() == [1231.5] * 2 and arrays["b"].tolist() == [101.25] * 2
    assert arrays["c"].tolist() == [1.0] * 2
    with pytest.raises(ValueError) as exc:
        hd.PostDriver(_post_value_driver(tmp_path, "int32")[0].kernels,
                      hd.HookLayout(particle=("x",), constants=()), folder=tmp_path / "gen")
    assert str(exc.value) == ("kelp: the layout's written properties () are not the properties "
                              "the kernels write, in output order: ('p',)")


# ---------------------------------------------------------------------------
# 5. the geographic position under a rotated frame
# ---------------------------------------------------------------------------

def test_post_geo_inputs_rotated(sandbox, tmp_path):
    """With ``mesh.rotation: fesom2`` a 2-D run's kernel reads ``lon_geo``, ``lat_geo``: the
    values it writes to two record properties equal the geographic positions of the same
    records (record ``n`` is the state after step ``n``) to 1e-12 degrees; without the
    rotation they are the positions bit for bit.

    Mutant: ``lon_geo`` from the rotated ``state.lon`` -> red (tens of degrees off)."""
    registry.register_module(_record_module(phys.post_geo, ("lon_geo", "lat_geo"),
                                            ("glon", "glat"), needs_geo_pos=True))
    for name, rotation in (("plain", None), ("rotated", "fesom2")):
        cfg = _yaml(tmp_path / name, {"rec2d": {}}, n_particles=3, n_steps=4, rotation=rotation)
        _run(cfg)
        out = _store(tmp_path / name / "out.nc")
        finite = np.isfinite(out["glon"])
        assert finite.all() and out["glon"].shape == (3, 4), out["glon"]
        if rotation is None:
            assert (out["glon"][finite] == out["lon"][finite]).all()
            assert (out["glat"][finite] == out["lat"][finite]).all()
        else:
            assert list(out["attrs"]["rotation_angles"]) == [50.0, 15.0, -90.0]
            np.testing.assert_allclose(out["glon"][finite], out["lon"][finite], rtol=0,
                                       atol=1e-12)
            np.testing.assert_allclose(out["glat"][finite], out["lat"][finite], rtol=0,
                                       atol=1e-12)


# ---------------------------------------------------------------------------
# 6. the calendar inputs need a calendar epoch; their values in a run
# ---------------------------------------------------------------------------

CAL_REFUSAL = ("modules.rec2d: kernel post_calendar: the calendar inputs cal_md0, cal_md and "
               "cal_dyear need a time axis with a calendar epoch (units 'seconds since …')")


def test_calendar_inputs_need_epoch(sandbox, tmp_path, capsys):
    """A 2-D run whose kernel reads ``cal_md`` on a time axis without an epoch (units
    ``seconds``) is refused before any file exists (no store, no driver folder) and by
    ``kelp info`` (exit 1); the preflight refuses a calendar ``calendar_md`` does not handle;
    ``make_post_step(..., epoch=None)`` refuses as well; on an axis with an epoch the run
    writes the calendar of each step: from 2001-12-31T22:00, hourly, step 1 crosses the
    year (``cal_md0 = 1231 + 23/24``, ``cal_md = 101``, ``cal_dyear = 1``).

    Mutants: the check in ``preflight_modules`` dropped -> red (the run starts, the folder
    holds a store); ``cal_dyear`` as start minus end -> red (-1)."""
    module = _record_module(phys.post_calendar, ("cal_md0", "cal_md", "cal_dyear"),
                            ("c0", "c1", "cy"))
    registry.register_module(module)
    run = tmp_path / "noepoch"
    cfg = _yaml(run, {"rec2d": {}}, n_particles=2, n_steps=3, units="seconds")
    before = sorted(p.name for p in run.iterdir())
    with pytest.raises(ValueError) as exc:
        _run(cfg)
    assert str(exc.value) == CAL_REFUSAL
    assert sorted(p.name for p in run.iterdir()) == before
    rc, _out, err = _info(cfg, capsys)
    assert rc == 1 and err.strip() == f"error: {CAL_REFUSAL}"

    from kelp.core.config import load_config
    from kelp.engine.column import make_post_step
    from kelp.engine.preflight import preflight_modules
    from kelp.engine.registry import resolve_config
    from kelp.readers import get_reader
    good = _yaml(tmp_path / "epoch", {"rec2d": {}}, n_particles=2, n_steps=3,
                 units="seconds since 2001-12-31 22:00:00")
    config = load_config(str(good))
    mesh = get_reader("fesom2").load_mesh(config.mesh)
    resolved = resolve_config(config)
    context = _context(config, mesh)
    with pytest.raises(ValueError) as exc:
        preflight_modules(resolved, dataclasses.replace(context, calendar="none"),
                          diffusion=config.numerics.diffusion)
    assert str(exc.value) == (
        "modules.rec2d: kernel post_calendar: time axis calendar 'none': the calendar inputs "
        "cal_md0, cal_md, cal_dyear support standard, gregorian, proleptic_gregorian, noleap, "
        "365_day, 360_day, all_leap, 366_day, julian")
    plan = preflight_modules(resolved, context, diffusion=config.numerics.diffusion)
    with pytest.raises(ValueError) as exc:
        make_post_step(plan, mesh, config.numerics, tmp_path / "gen")
    assert str(exc.value) == CAL_REFUSAL
    _run(good)
    out = _store(tmp_path / "epoch" / "out.nc")
    want0 = [1231.0 + 22.0 / 24.0, 1231.0 + 23.0 / 24.0, 101.0]
    want1 = [1231.0 + 23.0 / 24.0, 101.0, 101.0 + 1.0 / 24.0]
    for p in range(2):
        np.testing.assert_array_equal(out["c0"][p], want0)
        np.testing.assert_array_equal(out["c1"][p], want1)
        np.testing.assert_array_equal(out["cy"][p], [0.0, 1.0, 0.0])


def _context(config, mesh):
    """The preflight context of ``config``'s first realization on its own data file."""
    import xarray as xr
    from kelp.engine.preflight import build_context
    from kelp.readers import time_axis_epoch
    with xr.open_dataset(config.data.ncinput) as ds:
        units, calendar = time_axis_epoch(ds)
    return build_context(config, mesh, dt=3600.0, time_dir=1.0, integrator="rk2", time_units=units,
                         calendar=calendar, t_first=0.0, t_last=3 * 3600.0, n_particles=0,
                         particle_offset=0, release_step=None, seed_path=None,
                         first_record=None)


# ---------------------------------------------------------------------------
# 7. the written properties in the layout
# ---------------------------------------------------------------------------

def test_written_dtypes_in_layout():
    """``layout_of(..., properties=...)`` lists the written properties with their dtypes in
    output order (masks are not properties); a written property ``properties`` does not give
    is refused naming it; the init, column and Phase 2 post layouts have none, and the
    ``lon_geo``, ``lat_geo``, ``depth_nn`` and ``ice_*`` inputs of ``post_step`` are
    per-particle arrays, the calendar inputs scalars.

    Mutant: ``lon_geo`` left out of the post_step arrays -> red (an empty layout)."""
    from kelp.backends.numba import hook_drivers as hd
    from kelp.backends.numba.driver_gen import bind_kernel
    count = bind_kernel(KernelSpec("post_step", phys.post_count, ("g", "n_seen"), COUNT_OUTPUTS,
                                   write_when=(("first_g", "mask.first"),)), 62)
    layout = hd.layout_of((count,), "post_step", properties=COUNT_PROPS)
    assert layout.written == (("n_seen", "int32"), ("first_g", "float64"))
    assert layout.particle == ("n_seen",)
    with pytest.raises(ValueError) as exc:
        hd.layout_of((count,), "post_step")
    assert str(exc.value) == ("kelp: kernel tests._physics_post2d.post_count writes the property "
                              "'n_seen', which properties does not give; valid: the run's "
                              "property specs")
    geo = bind_kernel(KernelSpec("post_step", phys.post_geo, ("lon_geo", "lat_geo"),
                                 ("status", "reason", "a", "b"), needs_geo_pos=True), 62)
    props = (PropertySpec("a", "float32", initial=0.0), PropertySpec("b", "uint8", initial=0))
    layout = hd.layout_of((geo,), "post_step", properties=props)
    assert layout.particle == ("lon_geo", "lat_geo")
    assert layout.written == (("a", "float32"), ("b", "uint8"))
    depth = bind_kernel(KernelSpec("post_step", phys.post_depth,
                                   ("depth_nn", "ice_conc", "coastal"),
                                   ("status", "reason", "a", "b", "c")), 62)
    props3 = tuple(PropertySpec(n, "float64", initial=0.0) for n in "abc")
    assert hd.layout_of((depth,), "post_step", properties=props3).particle == (
        "depth_nn", "ice_conc", "coastal")
    assert tuple(hd._ARRAY_INPUTS["post_step"]) == (
        "z", "lon", "lat", "lon_geo", "lat_geo", "ice_conc", "ice_conc_ok", "ice_conc0",
        "ice_conc0_ok", "ice_speed", "ice_all_masked", "ice_outside", "coastal", "depth_nn",
        "bed_layer_dz", "bed_layer_share", "ice_end_all_masked", "ice_thick", "ice_thick_ok", "ice_thick0",
        "ice_thick0_ok", "u_start", "v_start", "eta_nn", "held", "slid", "depth_map_ok")
    from kelp.engine.preflight import _render
    from kelp.modules.buoyancy import Buoyancy
    reen = Buoyancy.parse_config({"w_sink": {"source": "lognormal", "median": 1e-3,
                                             "sigma_ln": 0.5},
                                  "surface_outcome": "to_surfaced", "bed_outcome": "to_settled",
                                  "reentrain": {"tau": 3600.0, "depth": [2.0, 3.2]}})
    from tests.test_column_solar_inputs import TEXT_SHA256
    for hook, kind, key in (("post_step", "post", "buoyancy reentrain post"),
                            ("init_particles", "init", "buoyancy reentrain init"),
                            ("vertical_velocity", "column", None)):
        kernels = tuple(bind_kernel(k, reen.module_id) for k in reen.kernels() if k.hook == hook)
        source, _fp, layout, _ = _render(kernels, hook, kind, tuple(reen.properties()))
        assert layout.written == ()
        if key is not None:
            assert hashlib.sha256(source.encode("utf-8")).hexdigest() == TEXT_SHA256[key]


# ---------------------------------------------------------------------------
# 8. PostStep in 2-D: depth_nn, the ice arrays, property inputs of every dtype
# ---------------------------------------------------------------------------

def _post_step(tmp_path, kernel_spec, props, **kw):
    from kelp.core.config import NumericsConfig
    from kelp.backends.numba.driver_gen import bind_kernel
    from kelp.engine.column import PostStep
    from kelp.engine.preflight import _render
    from tests.test_beaching import _grid_mesh
    mesh = _grid_mesh(np.array([4.0, 5.0, 6.0]), np.array([4.0, 5.0, 6.0]))
    mesh.depth[:] = np.arange(mesh.n_nodes, dtype=np.float64) * 10.0 + 5.0
    plan = SimpleNamespace(post=_render((bind_kernel(kernel_spec, 62),), "post_step", "post",
                                        props), tops=False)
    post = PostStep(plan, mesh, NumericsConfig(dt=60.0), tmp_path / "gen",
                    constants=np.zeros(0), seeds=(), proposals=(("m", ALIVE_NONE),),
                    two_d=True, **kw)
    return post, mesh


def _state2d(mesh, props, **extras):
    from kelp.core.particles import make_state
    from kelp.core.properties import build_extras
    from kelp.tracking import find_nearest_nodes
    lon, lat = np.array([4.1, 5.9, 5.0]), np.array([4.1, 5.9, 5.4])
    state = make_state(lon, lat, np.zeros(3)).replace(
        status=np.array([int(ParticleStatus.ALIVE), int(ParticleStatus.BEACHED),
                         int(ParticleStatus.OUTSIDE)], dtype=np.int32),
        nearest_node=find_nearest_nodes(mesh, lon, lat),
        extras=build_extras(props, 3, given={}, resumed=False))
    return state.with_extras(**extras) if extras else state


def _step(post, state, **kw):
    return post.step(state, state.status, None, vel=None, vel_next=None, dt_to_next=None,
                     recon=None, step_len=60.0, sigma_eta_start=None, sigma_eta_end=None,
                     t_n=0.0, g=0, time_dir=1.0, real_id=0, particle_offset=0, **kw)


def test_post_step_2d_depth_and_ice_arrays(tmp_path):
    """``PostStep`` of a 2-D run on a mesh without levels: ``depth_nn`` is the depth of each
    particle's nearest node, ``ice_conc`` and ``coastal`` come from the ``ice`` mapping, the
    values are written for the ALIVE and BEACHED particles and not for the OUTSIDE one;
    without the ``ice`` mapping the step is refused naming it; ``step`` returns the proposals
    and the writes.

    Mutant: ``depth_nn`` from the particle index in place of its nearest node -> red."""
    spec = KernelSpec("post_step", phys.post_depth, ("depth_nn", "ice_conc", "coastal"),
                      ("status", "reason", "a", "b", "c"))
    props = tuple(PropertySpec(n, "float64", initial=-1.0, to_write=False) for n in "abc")
    post, mesh = _post_step(tmp_path, spec, props)
    assert np.size(mesh.z_levels) == 0
    state = _state2d(mesh, props)
    with pytest.raises(ValueError) as exc:
        _step(post, state)
    assert str(exc.value) == ("ice: the post_step kernels read ice_conc, coastal; valid: the "
                              "mapping of the pure-ice inputs of the step")
    ice = {"ice_conc": np.array([0.5, 0.25, 0.75]), "coastal": np.array([1.0, 0.0, 1.0])}
    proposals, writes = _step(post, state, ice=ice)
    assert len(proposals) == 1 and sorted(writes) == ["a", "b", "c"]
    nn = np.asarray(state.nearest_node)
    np.testing.assert_array_equal(writes["a"][:2], mesh.depth[nn[:2]])
    assert writes["a"][2] == -1.0
    np.testing.assert_array_equal(writes["b"], [0.5, 0.25, -1.0])
    np.testing.assert_array_equal(writes["c"], [1.0, 0.0, -1.0])
    assert state.extras["a"].tolist() == [-1.0] * 3   # the state itself is left unchanged


def test_post_step_property_inputs_of_every_dtype(tmp_path):
    """A kernel reads properties of the dtypes int8, uint8, int32 and float32 as float64
    copies, in ``PostStep`` and in the init and column steps' arrays alike.

    Mutant: the property arrays passed as stored -> red (the driver refuses an int8 array)."""
    from kelp.engine.column import _particle_arrays
    spec = KernelSpec("post_step", phys.post_value, ("x",), ("status", "reason", "y", "mask.m"),
                      write_when=(("y", "mask.m"),))
    for dtype, value in (("int8", -3), ("uint8", 200), ("int32", 70000), ("float32", 0.5)):
        props = (PropertySpec("x", dtype, initial=0, to_write=False),
                 PropertySpec("y", "float64", initial=0.0, to_write=False))
        post, mesh = _post_step(tmp_path / dtype, spec, props)
        state = _state2d(mesh, props, x=np.full(3, value, dtype=dtype))
        _proposals, writes = _step(post, state)
        np.testing.assert_array_equal(writes["y"], [float(value)] * 2 + [0.0])
        arrays = _particle_arrays(("x",), state, {})
        assert arrays["x"].dtype == np.float64 and arrays["x"].tolist() == [float(value)] * 3
