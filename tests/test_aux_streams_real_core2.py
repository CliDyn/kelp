"""An auxiliary wind stream on real output: the native CORE2 FESOM2 wind read
by the ``fesom2`` stream reader against its HEALPix z7 remap read by the
``healpix`` stream reader (the pattern of ``tests/test_healpix_native_twin.py``
and ``tests/test_sea_ice_real_core2.py``).

Data (the file names as the native and the twin directories name them):

- ``KELP_TEST_NATIVE_DATA``: the native CORE2 output directory with
  ``fesom.mesh.diag.nc``, the daily node velocities ``unod.fesom.2005.nc``,
  ``vnod.fesom.2005.nc`` and the daily wind ``uwind.fesom.2005.nc``,
  ``vwind.fesom.2005.nc`` (365 means of 2005 on the surface nodes,
  end-stamped, without a ``units`` attribute);
- ``KELP_TEST_DATA``: the HEALPix twin directory with the ocean twin store
  of 2005 at z7 (the file the HEALPix twin tests use) and the wind remapped
  to z7, ``uwind.fesom.2005.hpz7.nc`` and ``vwind.fesom.2005.hpz7.nc`` (one
  variable each).

Unset or incomplete: every test is skipped (``@slow``).

**The probe.** :class:`WindProbe` (``wind_probe``, test module id 98) asks
for the vector ``u10`` (east), ``v10`` (north) of the stream ``wind`` as a
``passive_step`` field in the units class ``m s-1`` and copies the held
step-start sample into the record properties ``wind_u``, ``wind_v`` (m/s)
and ``wind_ok`` (1 where the sample is valid).  A run of one step therefore
writes, in its first output record, the wind each run's stream gives at the
release position and the run's start.

**Reader check** (native files only): the ``fesom2`` stream with
``time_averaging: mean`` returns, at five nodes and three records, the file
values exactly; its placed instants are the midpoints of the file stamps
(365 daily stamps); a run whose stream has no ``units:`` entry is refused by
``kelp info`` (the files carry no ``units`` attribute) and accepted with
``units: m s-1``; opening the stream passes each wind file's global
attributes to the FESOM2 frame rule, and they say the vectors are
geographic.

**Twin runs.** 1 000 points of a regular lattice in the open North Atlantic
(40 longitudes from 40 W by 0.5 degrees, 25 latitudes from 30 N by 0.8
degrees), kept where an element of both meshes contains them; one daily RK2
step from the first record on each mesh (the native run on ``unod``,
``vnod``; the HEALPix run on the ocean twin store), ``data.time_averaging:
mean`` for the ocean and the wind.  **Checks:** (1) the wind stream's placed
instants are the same in both runs and so are the output time axes; (2) the
wind sample is valid at nearly every point in both runs; (3) the median of
``hypot(du, dv)`` between the two samples stays below 1.5 times its first
measurement (:data:`FIRST_MEDIAN_M_S`).

**Honesty pass.** Each perturbation of the twin run makes at least one check
fail (a refused run counts as caught): the twin stream's placed instants
moved one day early (the run then reads the next day's wind), ``vwind``
with its sign flipped (on the records the HEALPix stream reader returns),
``uwind`` and ``vwind`` swapped (the roles mapped to each other's
variable).  The honesty tests need the frozen bound.
"""
from __future__ import annotations

import dataclasses
import io
import os
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.api import BackwardPolicy, FieldRequirement, KernelSpec, PropertySpec, Resources, ops

from tests import test_healpix_real_core2 as _healpix_twin_names

_NATIVE = os.environ.get("KELP_TEST_NATIVE_DATA", "")
_DATA = os.environ.get("KELP_TEST_DATA", "")
NATIVE_MESH = "fesom.mesh.diag.nc"
NATIVE_OCEAN = {"unod": "unod.fesom.2005.nc", "vnod": "vnod.fesom.2005.nc"}
NATIVE_WIND = {"uwind": "uwind.fesom.2005.nc", "vwind": "vwind.fesom.2005.nc"}
TWIN_WIND = {"uwind": "uwind.fesom.2005.hpz7.nc", "vwind": "vwind.fesom.2005.hpz7.nc"}
#: the ocean twin store of 2005 at z7: the file name the HEALPix twin tests use
TWIN_OCEAN = Path(_healpix_twin_names._Z7).name


def _have_data() -> bool:
    if not (_NATIVE and _DATA):
        return False
    native = [NATIVE_MESH, *NATIVE_OCEAN.values(), *NATIVE_WIND.values()]
    twin = [TWIN_OCEAN, *TWIN_WIND.values()]
    return (all((Path(_NATIVE) / f).exists() for f in native)
            and all((Path(_DATA) / f).exists() for f in twin))


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not _have_data(),
        reason="native CORE2 wind output and its z7 HEALPix wind twin not available "
               "(set KELP_TEST_NATIVE_DATA and KELP_TEST_DATA)"),
]

DT = 86400.0
STREAM = "wind"
#: the first measurement of the median vector difference of the two wind samples (m/s),
#: written with its date and commit by the first run with data; None: not yet
FIRST_MEDIAN_M_S = 0.0289  # measured 2026-12-21 on the 3b branch (60a2b4e): 0.0289 m/s over 1000 points
#: the share of contained lattice points with a valid sample in both runs
MIN_VALID_SHARE = 0.95
FRAME_ATTRS = ("FESOM_autorotate_back_to_geo", "FESOM_force_rotation")


# ---------------------------------------------------------------------------
# the probe module
# ---------------------------------------------------------------------------

def wind_sample(fu, fv, ok_u, ok_v):
    """The held wind sample and its validity (1 where both components are valid)."""
    ok = ops.select(ok_u > 0.5, ops.select(ok_v > 0.5, 1.0, 0.0), 0.0)
    return (fu + 0.0, fv + 0.0, ok)


KERNEL_FUNCTIONS = (wind_sample,)


class WindProbe:
    """Copies the passive wind sample into record properties (see the module).
    Settings: ``units`` (the units class asked for, default ``m s-1``)."""
    name = "wind_probe"
    version = "1.0"
    module_id = 98

    def __init__(self, settings):
        self.settings = settings

    @classmethod
    def parse_config(cls, raw):
        raw = dict(raw or {})
        unknown = sorted(set(raw) - {"units"})
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: units")
        return cls({"units": raw.get("units", "m s-1")})

    def canonical_config(self):
        return dict(self.settings)

    def properties(self):
        return tuple(PropertySpec(n, "float64", initial=0.0)
                     for n in ("wind_u", "wind_v", "wind_ok"))

    def required_fields(self):
        return (FieldRequirement(STREAM, "u10", "passive_step", north="v10",
                                 units=self.settings["units"]),)

    def resources(self):
        return Resources()

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def kernels(self):
        return (KernelSpec("update_state", wind_sample,
                           ("field.u10", "field.v10", "field_ok.u10", "field_ok.v10"),
                           ("wind_u", "wind_v", "wind_ok")),)


def _register(mp):
    from kelp.engine import registry
    mp.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(WindProbe)


# ---------------------------------------------------------------------------
# configurations and runs
# ---------------------------------------------------------------------------

def _native_dir(base: Path) -> Path:
    """Links to ONLY the 2005 files and the mesh, so the yearly-layout glob stays cheap."""
    nd = base / "native2005"
    nd.mkdir(parents=True, exist_ok=True)
    for f in (NATIVE_MESH, *NATIVE_OCEAN.values(), *NATIVE_WIND.values()):
        dst = nd / f
        if not dst.exists():
            dst.symlink_to(Path(_NATIVE) / f)
    return nd


def _variables(units: bool = True, swapped: bool = False) -> dict:
    names = ("vwind", "uwind") if swapped else ("uwind", "vwind")
    out = {}
    for role, name in zip(("u10", "v10"), names):
        out[role] = {"name": name, "units": "m s-1"} if units else name
    return out


def _common(seeds: Path, out: Path) -> dict:
    return {
        "mode": {"Fdrift2D": True, "Fdrift3D": False, "time_dir": 1.0},
        "numerics": {"integrator": "rk2", "dt": DT, "uv_interp": "barycentric",
                     "temporal_interp": True},
        "time": {"start_time_idx": 0, "n_steps": 1},
        "modules": {"wind_probe": {}},
        "data": {"inicloud": str(seeds), "output_path": str(out), "time_averaging": "mean"},
    }


def _native_config(work: Path, seeds: Path, *, units: bool = True) -> Path:
    nd = _native_dir(work.parent)
    doc = _common(seeds, work / "out.nc")
    doc["mesh"] = {"type": "fesom2", "meshpath": str(nd / NATIVE_MESH)}
    doc["mode"].update({"var_u": "unod", "var_v": "vnod"})
    doc["data"]["ncinput"] = str(nd)
    doc["data"]["aux_streams"] = {STREAM: {
        "reader": "fesom2", "path": [str(nd / f) for f in NATIVE_WIND.values()],
        "variables": _variables(units), "time_averaging": "mean"}}
    return _write(work, doc)


def _twin_config(work: Path, seeds: Path, *, swapped: bool = False) -> Path:
    d = Path(_DATA)
    doc = _common(seeds, work / "out.nc")
    doc["mesh"] = {"type": "healpix", "meshpath": str(d / TWIN_OCEAN)}
    doc["data"]["ncinput"] = str(d / TWIN_OCEAN)
    doc["data"]["aux_streams"] = {STREAM: {
        "reader": "healpix", "path": [str(d / f) for f in TWIN_WIND.values()],
        "variables": _variables(swapped=swapped), "time_averaging": "mean",
        "healpix_zoom": 7}}
    return _write(work, doc)


def _write(work: Path, doc: dict) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    path = work / "config.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return path


def _placed_spy(mp, placed: dict, shift_s: float = 0.0):
    """Record the placed instants of every stream the run places (``placed[name]``);
    ``shift_s`` moves them by that many seconds (the time-shift perturbation)."""
    import kelp.engine.streams as st
    real = st.place_stream

    def spy(name, *a, **k):
        axis = real(name, *a, **k)
        if shift_s:
            axis = dataclasses.replace(axis, seconds=axis.seconds + shift_s)
        placed[name] = np.asarray(axis.seconds, dtype=np.float64).copy()
        return axis
    mp.setattr(st, "place_stream", spy)


def _run(cfg: Path, mp, *, shift_s: float = 0.0) -> dict:
    """Run a configuration (the probe registered); the output's ``time`` and the first
    record's ``wind_u``, ``wind_v``, ``wind_ok``, and the wind stream's placed instants."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    placed: dict = {}
    _placed_spy(mp, placed, shift_s)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            run_tracking(load_config(str(cfg)))
    doc = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    with xr.open_dataset(doc["data"]["output_path"]) as ds:
        got = {"time": np.asarray(ds["time"].values)}
        for k in ("wind_u", "wind_v", "wind_ok"):
            got[k] = np.asarray(ds[k].values, dtype=np.float64)[:, 0]
    got["placed"] = placed[STREAM]
    return got


def _load_mesh(cfg: Path):
    import inspect

    from kelp.core.config import load_config
    from kelp.readers import get_reader
    config = load_config(str(cfg))
    reader = get_reader(config.mesh.type)
    if "mode_cfg" in inspect.signature(reader.load_mesh).parameters:
        return reader.load_mesh(config.mesh, mode_cfg=config.mode)
    return reader.load_mesh(config.mesh)


def _contained(mesh, lon, lat):
    """Whether an element of ``mesh`` (unrotated) contains each point."""
    from kelp.core.mesh import find_containing_elements, find_nearest_nodes
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    nn = np.asarray(find_nearest_nodes(mesh, lon, lat))
    elem, _inside = find_containing_elements(mesh, lon, lat, nn)
    return np.asarray(elem) >= 0


def _lattice():
    """The 1 000 lattice points (lon, lat)."""
    lon, lat = np.meshgrid(-40.0 + 0.5 * np.arange(40), 30.0 + 0.8 * np.arange(25))
    return lon.ravel(), lat.ravel()


def _info(cfg: Path):
    """``kelp info <cfg>``: ``(exit status, standard output + standard error)``."""
    from kelp.cli.main import main
    out, err = io.StringIO(), io.StringIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(["info", str(cfg)])
    return rc, out.getvalue() + err.getvalue()


@pytest.fixture(scope="module")
def core2(tmp_path_factory):
    """The seeds, the native run and the twin run."""
    base = tmp_path_factory.mktemp("aux_streams_core2")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KELP_GENERATED_DIR", str(base / "kelp_generated"))
        _register(mp)
        seeds = base / "seeds.dat"
        seeds.write_text("-30.0 40.0\n")
        nat_cfg = _native_config(base / "native", seeds)
        twin_cfg = _twin_config(base / "twin", seeds)
        lon, lat = _lattice()
        keep = _contained(_load_mesh(nat_cfg), lon, lat) & _contained(_load_mesh(twin_cfg),
                                                                       lon, lat)
        lon, lat = lon[keep], lat[keep]
        assert lon.size >= 900, f"only {lon.size} lattice points in both meshes"
        seeds.write_text("".join(f"{float(x)!r} {float(y)!r}\n" for x, y in zip(lon, lat)))
        native = _run(nat_cfg, mp)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KELP_GENERATED_DIR", str(base / "kelp_generated"))
        _register(mp)
        twin = _run(twin_cfg, mp)
    return {"base": base, "seeds": seeds, "native": native, "twin": twin, "n": int(lon.size)}


def _checks(c: dict, twin: dict, bound=None) -> dict:
    """The three checks of the twin run ``twin`` against the native run; ``bound`` None
    leaves the difference check out (True)."""
    native = c["native"]
    axes = (np.array_equal(native["placed"], twin["placed"])
            and np.array_equal(native["time"], twin["time"]))
    ok = ((native["wind_ok"] == 1.0) & (twin["wind_ok"] == 1.0)
          & np.isfinite(native["wind_u"]) & np.isfinite(twin["wind_u"]))
    valid = bool(ok.sum() >= MIN_VALID_SHARE * c["n"])
    diff = np.hypot(twin["wind_u"][ok] - native["wind_u"][ok],
                    twin["wind_v"][ok] - native["wind_v"][ok])
    median = float(np.median(diff)) if diff.size else float("inf")
    speed = float(np.median(np.hypot(native["wind_u"][ok], native["wind_v"][ok]))
                  ) if diff.size else float("nan")
    small = True if bound is None else bool(median < bound)
    return {"axes": bool(axes), "valid": valid, "difference": small, "median_m_s": median,
            "median_speed_m_s": speed, "n_valid": int(ok.sum()), "n": c["n"]}


# ---------------------------------------------------------------------------
# the reader check
# ---------------------------------------------------------------------------

def _native_stream(tmp_path):
    from kelp.core.config import AuxStreamConfig, AuxVariable, MeshConfig, ModeConfig
    from kelp.readers.fesom2 import Fesom2Reader
    nd = _native_dir(tmp_path)
    mesh = Fesom2Reader.load_mesh(MeshConfig(type="fesom2", meshpath=str(nd / NATIVE_MESH)))
    spec = AuxStreamConfig(
        name=STREAM, reader="fesom2", path=tuple(str(nd / f) for f in NATIVE_WIND.values()),
        variables=(AuxVariable(role="u10", names=("uwind",)),
                   AuxVariable(role="v10", names=("vwind",))),
        time_averaging="mean")
    return nd, mesh, spec, ModeConfig()


def test_reader_values_exact(tmp_path):
    """At five nodes and three records the ``fesom2`` stream returns the file values
    (float32 widened to float64) exactly."""
    from kelp.readers.fesom2 import Fesom2Reader
    nd, mesh, spec, mode = _native_stream(tmp_path)
    ds = Fesom2Reader.open_stream(spec, mesh, mode, vector_roles=("u10", "v10"))
    grid = Fesom2Reader.stream_grid(ds, spec, mesh, mode)
    n = int(mesh.n_nodes)
    nodes = np.array([0, n // 4, n // 2, (3 * n) // 4, n - 1])
    for k in (0, 180, 364):
        rec = Fesom2Reader.read_stream_record(ds, k, grid, {"u10": ["uwind"],
                                                            "v10": ["vwind"]}, None, mode)
        for role, var in (("u10", "uwind"), ("v10", "vwind")):
            with xr.open_dataset(nd / NATIVE_WIND[var], decode_times=False) as raw:
                want = np.asarray(raw[var].isel(time=k).values)[nodes].astype(np.float64)
            assert rec[role].dtype == np.float64 and rec[role].shape == (n,)
            assert np.array_equal(rec[role][nodes], want), (k, role)


def test_reader_midpoint_instants(tmp_path):
    """The stream's 365 daily stamps are placed at the midpoints of the stamps (the first
    half a day before its stamp), with the run clock taken from the first stamp."""
    from kelp.engine.streams import _fields_text, place_stream
    from kelp.readers.fesom2 import Fesom2Reader
    from kelp.readers.streams import source_vars
    _nd, mesh, spec, mode = _native_stream(tmp_path)
    ds = Fesom2Reader.open_stream(spec, mesh, mode, vector_roles=("u10", "v10"))
    sv = source_vars(ds)[0]
    origin = f"seconds since {_fields_text(sv.source_stamps[0])}"
    axis = place_stream(STREAM, spec, sv, origin, sv.calendar)
    src = axis.source_seconds
    assert src.size == 365
    assert np.all(np.diff(src) == DT)
    assert np.array_equal(axis.seconds[1:], 0.5 * (src[:-1] + src[1:]))
    assert axis.seconds[0] == src[0] - 0.5 * DT


def test_reader_units_spelling_accepted(tmp_path):
    """The wind files carry ``units = "m/s"`` (measured 2026-12-21), a spelling of ``m s-1``:
    ``kelp info`` accepts the run without a ``units:`` entry, and also with ``units: m s-1``."""
    from kelp.readers.fesom2 import Fesom2Reader
    from kelp.readers.streams import source_vars
    nd, mesh, spec, mode = _native_stream(tmp_path)
    ds = Fesom2Reader.open_stream(spec, mesh, mode, vector_roles=("u10", "v10"))
    assert [v.units_attr for v in source_vars(ds)] == ["m/s", "m/s"]
    seeds = tmp_path / "seeds.dat"
    seeds.write_text("-30.0 40.0\n")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))
        _register(mp)
        rc, text = _info(_native_config(tmp_path / "bare", seeds, units=False))
        assert rc == 0, text
        rc, text = _info(_native_config(tmp_path / "with_units", seeds))
        assert rc == 0, text


def test_reader_frame_attributes(tmp_path, monkeypatch):
    """Opening the stream with ``u10``, ``v10`` as a vector passes the global attributes of
    each wind file to the FESOM2 frame rule; they hold both ``FESOM_*`` flags and say the
    vectors are geographic (back-rotated, or a run without rotation)."""
    import kelp.readers.fesom2 as f2
    seen = []
    real = f2.check_fesom_frame

    def spy(attrs, where):
        seen.append((Path(where).name, dict(attrs)))
        return real(attrs, where)

    monkeypatch.setattr(f2, "check_fesom_frame", spy)
    _nd, mesh, spec, mode = _native_stream(tmp_path)
    f2.Fesom2Reader.open_stream(spec, mesh, mode, vector_roles=("u10", "v10"))
    assert sorted(name for name, _ in seen) == sorted(NATIVE_WIND.values())
    for name, attrs in seen:
        assert all(a in attrs for a in FRAME_ATTRS), (name, sorted(attrs))
        auto, force = (int(attrs[a]) for a in FRAME_ATTRS)
        assert auto != 0 or force == 0, (name, auto, force)


# ---------------------------------------------------------------------------
# the twin checks
# ---------------------------------------------------------------------------

def test_axes_equal(core2):
    """(1) The wind stream's placed instants and the output time axes are the same in the
    native and the twin run."""
    got = _checks(core2, core2["twin"])
    assert got["axes"], got


def test_samples_valid(core2):
    """(2) The wind sample is valid at no fewer than 95 % of the lattice points in both
    runs."""
    got = _checks(core2, core2["twin"])
    assert got["valid"], got


def test_median_vector_difference_bounded(core2):
    """(3) The median vector difference of the two wind samples stays below 1.5 times its
    first measurement."""
    got = _checks(core2, core2["twin"])
    assert got["n_valid"] > 0, got
    if FIRST_MEDIAN_M_S is None:
        pytest.fail(f"no frozen bound yet: the measured median vector difference is "
                    f"{got['median_m_s']:.4f} m/s over {got['n_valid']} points (median wind "
                    f"speed {got['median_speed_m_s']:.2f} m/s); write it into "
                    "FIRST_MEDIAN_M_S with its date and commit")
    assert got["median_m_s"] < 1.5 * FIRST_MEDIAN_M_S, got


# ---------------------------------------------------------------------------
# the honesty pass
# ---------------------------------------------------------------------------

def _flipped_read(real):
    """A HEALPix ``read_stream_record`` that returns ``v10`` with its sign flipped."""
    def read(ds, index, grid, names, level, mode_cfg):
        rec = dict(real(ds, index, grid, names, level, mode_cfg))
        if "v10" in rec:
            rec["v10"] = -np.asarray(rec["v10"])
        return rec
    return read


PERTURBATIONS = ("one_day_early", "vwind_flipped", "uwind_vwind_swapped")


@pytest.mark.parametrize("kind", PERTURBATIONS)
def test_honesty_each_perturbation_fails_a_check(core2, kind):
    """Each perturbation of the twin run makes at least one check fail (a refusal of the
    perturbed run counts as caught)."""
    if FIRST_MEDIAN_M_S is None:
        pytest.skip("the difference bound is not frozen yet (FIRST_MEDIAN_M_S)")
    from kelp.readers.healpix import HealpixReader
    work = core2["base"] / f"honesty_{kind}"
    cfg = _twin_config(work, core2["seeds"], swapped=kind == "uwind_vwind_swapped")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KELP_GENERATED_DIR", str(work / "kelp_generated"))
        _register(mp)
        if kind == "vwind_flipped":
            mp.setattr(HealpixReader, "read_stream_record",
                       staticmethod(_flipped_read(HealpixReader.read_stream_record)))
        try:
            twin = _run(cfg, mp, shift_s=-DT if kind == "one_day_early" else 0.0)
        except ValueError as exc:            # the perturbed run refused: caught before output
            assert str(exc), kind
            return
    got = _checks(core2, twin, bound=1.5 * FIRST_MEDIAN_M_S)
    assert not (got["axes"] and got["valid"] and got["difference"]), (kind, got)
