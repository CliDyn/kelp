"""The settings of ``modules.tides``, what a run with it is refused for, and its declarations.

Atlases are made up in ``tmp_path`` (``tests/_tides_files.py``).  The numbers of the tide itself are those
of ``tests/test_tides_arguments.py`` and ``tests/test_tides_sampling.py``."""
import math

import numpy as np
import pytest

from kelp.engine import registry
from kelp.engine.capabilities import RunFacts
from kelp.modules import tides
from kelp.modules.tides import Tides

RAW = {"atlas": "fes2014", "path": "/atlas"}


def _facts(mesh="fesom2", vertical="2d", integrator="rk4", diffusion="off", **kw):
    return RunFacts(backend="numba", mesh=mesh, vertical=vertical, integrator=integrator, diffusion=diffusion,
                    composition=kw.pop("composition", None), time_dir=kw.pop("time_dir", 1.0), **kw)


def _resolve(raw=RAW, others=None, **kw):
    return registry.resolve_modules({"tides": dict(raw), **(others or {})}, _facts(**kw))


# --- the settings --------------------------------------------------------------------------

def test_settings():
    """The defaults; names in any case; the folder is no part of the record (a run may go on with the
    atlas in another place).  Mutant: ``path`` in the canonical configuration -> red."""
    m = Tides.parse_config(RAW)
    assert m.canonical_config() == {"atlas": "fes2014", "constituents": "all", "on_missing": "zero"}
    assert m.harmonics() == ("fes2014", "/atlas", None, "zero")
    m = Tides.parse_config({**RAW, "constituents": ["M2", "k1"], "on_missing": "nearest"})
    assert m.canonical_config()["constituents"] == ["m2", "k1"]
    assert m.canonical_config()["on_missing"] == "nearest"
    assert m.harmonics() == ("fes2014", "/atlas", ("m2", "k1"), "nearest")
    assert Tides.PATH_KEYS == ("path",)


@pytest.mark.parametrize("raw,text", [
    ({"path": "/a"}, "atlas is required"),
    ({"atlas": "fes2014"}, "path is required"),
    ({**RAW, "atlas": 3}, "atlas: 3"),
    ({**RAW, "constituents": []}, "constituents: []"),
    ({**RAW, "constituents": "m2"}, "constituents: 'm2'"),
    ({**RAW, "constituents": ["m2", "M2"]}, "'m2' is given twice"),
    ({**RAW, "on_missing": "fail"}, "on_missing: 'fail'; valid: zero, nearest"),
    ({**RAW, "amplitude": 1.0}, "unknown key amplitude"),
])
def test_settings_refused(raw, text):
    with pytest.raises(ValueError) as exc:
        Tides.parse_config(raw)
    assert text in str(exc.value)


# --- the resolution ------------------------------------------------------------------------

@pytest.mark.parametrize("raw,text", [
    ({**RAW, "atlas": "atlas9"}, "modules.tides: atlas: 'atlas9'; valid: fes2014, tpxo9_atlas, tpxo10"),
    ({**RAW, "constituents": ["m2", "zz9"]}, "modules.tides: constituents: 'zz9' is not known; valid: "),
])
def test_names_refused(raw, text):
    with pytest.raises(ValueError) as exc:
        _resolve(raw)
    assert text in str(exc.value)


def test_declaration():
    """What the resolution holds: the use of the atlas, its fields apart from those of the streams, one
    counter per trajectory, a vertical term in 3-D only."""
    for mesh, vertical, writes in (("fesom2", "z_level", {"velocity.add", "velocity.vertical"}),
                                   ("fvcom", "sigma", {"velocity.add"}), ("side", "terrain", {"velocity.add"}),
                                   ("fesom2", "2d", {"velocity.add"})):
        r = _resolve(mesh=mesh, vertical=vertical)
        assert r.stream_fields == ()
        assert [(f.stream, f.role, f.north, f.kind) for f in r.harmonic_fields] == [
            ("harmonic constants", "u_tide", "v_tide", "active_stage"), ("harmonic constants", "tide_own", None, "passive_step"),
            ("harmonic constants", "tide_stretch", None, "passive_step"),
            ("harmonic constants", "tide_sink", None, "passive_step")][:4 if vertical == "z_level" else 2]
        use = r.harmonics
        assert (use.module, use.atlas, use.path, use.constituents, use.on_missing) == (
            "tides", "fes2014", "/atlas", None, "zero")
        assert {w for w in r.modules[0].writes if not w.startswith("extras.")} == writes
        assert [(p.name, p.dtype, p.scope) for p in r.properties] == [
            ("tides_missing_steps", "int32", "trajectory")]
        assert registry.column_active(r) is (vertical == "z_level")
    assert "fields:" in "\n".join(registry.info_lines(r)) and "harmonic constants u_tide/v_tide" in "\n".join(
        registry.info_lines(r))
    assert "tidal current" in registry.velocity_long_names(r)["vel_u"]
    assert _resolve(time_dir=-1.0).velocity_writers == ("tides",)


@pytest.mark.parametrize("kw,text", [
    (dict(mesh="nemo"), "tides_other"),
    (dict(integrator="rk45"), "rk45")])
def test_runs_refused(kw, text):
    with pytest.raises(ValueError) as exc:
        _resolve(**kw)
    assert text in str(exc.value)


def test_bodies_in_the_tide():
    """Icebergs, grains that are lifted off the bed and an oil slick run with a tide."""
    from tests.test_iceberg_config import resolve, section
    assert "tides" in {m.name for m in resolve(section(), others={"tides": dict(RAW)}).modules}
    from tests.test_oil_config import resolve as resolve_oil, section as slick
    assert "tides" in {m.name for m in resolve_oil(slick(), others={"tides": dict(RAW)}).modules}
    from tests.test_buoyancy_resuspend import _resuspend, _section as sand
    assert "tides" in {m.name for m in _resolve(others={"buoyancy": sand(resuspend=_resuspend())}, vertical="z_level").modules}


def _others(name):
    """A small valid section of another module."""
    return {"dvm": {"rule": "fixed_band", "band": [20.0, 40.0], "w_down": 0.02, "w_up": 0.02},
            "buoyancy": {"w_sink": {"source": "constant", "value": 1e-4}, "surface_outcome": "clamp_alive",
                         "bed_outcome": "clamp_alive"},
            "bgc_traits": {"m0": 0.1, "rate_units": "d-1"},
            "stokes": {"source": "wind_fraction", "wind_fraction": 0.015, "stream": "atmos"},
            "biofouling": {"r_pl": 1e-5, "rho_pl": 1000.0, "algae_vars": ["phy"], "npp_vars": ["npp"], "temp_var": "temp",
                           "salt_var": "salt", "surface_outcome": "clamp_alive", "bed_outcome": "to_settled"},
            "regulated_sinking": {"law": "relax", "k_n": 0.5, "w_min": 0.1, "w_max": 1.0, "tau": 24.0,
                                  "din_var": "DIN", "surface_outcome": "clamp_alive", "bed_outcome": "to_settled"},
            "sea_ice": {"mode": "pure", "conc_var": "a_ice"}}[name]


@pytest.mark.parametrize("name", ["dvm", "buoyancy", "biofouling", "regulated_sinking"])
def test_runs_with(name):
    """The vertical speeds of the two modules add up."""
    r = _resolve(others={name: _others(name)}, vertical="z_level")
    assert {"tides", name} == {m.name for m in r.modules}


@pytest.mark.parametrize("name,vertical,text", [
    ("sea_ice", "2d", "velocity")])
def test_modules_refused(name, vertical, text):
    """Particles that are ice."""
    with pytest.raises(ValueError) as exc:
        _resolve(others={name: _others(name)}, vertical=vertical, uv_interp="barycentric",
                 sample_interp="barycentric", var_uv_set=True, clock_declared=True)
    assert "tides" in str(exc.value) and text in str(exc.value), str(exc.value)


@pytest.mark.parametrize("sinking", ["biofouling", "regulated_sinking"])
def test_the_tide_hides_no_second_sinking_speed(sinking):
    """The exception for the tide is for the tide alone."""
    with pytest.raises(ValueError, match="buoyancy"):
        _resolve(others={k: _others(k) for k in (sinking, "buoyancy")}, vertical="z_level", uv_interp="barycentric",
                 sample_interp="barycentric", var_uv_set=True, clock_declared=True)


def test_fields_without_an_atlas_refused(monkeypatch):
    """A module that reads harmonic fields and names no atlas."""
    monkeypatch.setattr(Tides, "harmonics", lambda self: None)
    with pytest.raises(ValueError, match="modules.tides: .*harmonics"):
        _resolve()


# --- the kernels ---------------------------------------------------------------------------

def test_kernels_as_functions():
    """The tide turns with time, is 0 without a value and never fails; the depth changes with the water:
    whatever the number of parts of the step, the whole change is the ratio of the depths."""
    assert tides.add_tide(-1.0, 0.2, -0.1, 1.0, 1.0) == (-0.2, 0.1)
    assert tides.add_tide(1.0, 0.0, 0.0, 0.0, 0.0) == (0.0, 0.0)
    rate = math.log(1.2) / 600.0
    for parts in (1, 7):
        z = 50.0
        for _ in range(parts):
            z += tides.keep_share(z, 600.0 / parts, 1.0, rate, 0.0, 1.0, 1.0) * 600.0 / parts
        assert z == pytest.approx(60.0, rel=1e-13)
    # below the ice: the base goes from 100 to 130 m, the water below it from 200 to 240 m, or stays as deep
    for grown in (math.log(1.2), 0.0):
        sink = (130.0 - 100.0 * math.exp(grown)) * (grown / math.expm1(grown) if grown else 1.0) / 600.0
        for parts in (1, 7):
            for way, z, end in ((1.0, 150.0, 130.0 + 50.0 * math.exp(grown)), (-1.0, 130.0 + 50.0 * math.exp(grown), 150.0)):
                for _ in range(parts):
                    z += tides.keep_share(z, 600.0 / parts, way, grown / 600.0, sink, 1.0, 1.0) * 600.0 / parts
                assert z == pytest.approx(end, rel=1e-12)
    assert tides.keep_share(0.0, 600.0, 1.0, rate, 0.0, 1.0, 1.0) == 0.0
    assert tides.keep_share(50.0, 600.0, 1.0, 0.0, 0.0, 1.0, 1.0) == 0.0
    assert tides.keep_share(50.0, 600.0, -1.0, rate, 0.0, 1.0, 1.0) == pytest.approx(50.0 * (1 / 1.2 - 1) / 600.0)
    assert [tides.count_missing(3.0, s, r, ok) for s, r, ok in (
        (1.0, 0.0, 1.0), (1.0, 0.0, 0.0), (6.0, float(tides.FROZEN_IN), 0.0), (6.0, 0.0, 0.0))] == [3, 4, 3, 4]
    assert np.isfinite(tides.keep_share(1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0))
