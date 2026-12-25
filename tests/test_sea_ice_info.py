"""The texts of a pure-ice run: the ``kelp info`` block, the global
attributes of the trajectory store and the step-length warning.

- ``kelp info`` prints, after the ``Modules:`` block, one block for a run
  whose primary velocity is the sea-ice velocity (``modules.sea_ice``): the
  velocity and its mask, the units decided from the values (and whether the
  ``units`` attribute agrees), the FESOM2 vector frame, the declared clock and
  the time mode, the record cadence on the source stamps, the HEALPix wet
  mask, the ice end, LANDFAST and the year class; warnings print as
  ``warning: ...`` and refusals as ``error: modules...`` with exit 1.  A
  run without ``sea_ice`` prints what it printed before.
- The core writes the ``ice_*`` global attributes (NetCDF and Zarr; the
  meaning of the ice end per time direction); each is a core attribute name,
  so a module cannot take it.
- The step-length warning: ``q = |u_ice| |dt| / h`` over the ice nodes, with
  ``h`` the node's shortest incident edge; a warning when the 99th
  percentile of ``q`` exceeds 0.5.

Synthetic FESOM2 node files (daily means stamped at 23:15) and HEALPix stores
(nside 16) in ``tmp_path`` only.
"""
from __future__ import annotations

import io
import re
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from tests._sea_ice_meshes import lonlat_mesh
from tests._sea_ice_synth import (healpix_ice_seeds, healpix_ice_set, sea_ice_yaml,
                                  write_fesom2_mesh, write_fesom2_yearly, write_seeds)

DAY = 86400.0
#: the FESOM2 vector-frame attributes of output written in the geographic frame
GEO = {"FESOM_autorotate_back_to_geo": -1, "FESOM_force_rotation": -1}
GEO_TEXT = "geographic (FESOM_autorotate_back_to_geo = -1, FESOM_force_rotation = -1)"
FORWARD = ("concentration below conc_min at the particle (melt, divergence or drift into "
           "open water), or no ice node in the element")
BACKWARD = "concentration below conc_min going back in time: formation"


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _patch():
    """A 5 x 5 node patch, 0-2 E, 70-72 N (0.5 degree spacing)."""
    return lonlat_mesh(0.0, 2.0, 70.0, 72.0, 0.5)


def _set_units(path, var, units):
    """Give ``var`` of the NetCDF file ``path`` the ``units`` attribute."""
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    ds[var].attrs["units"] = units
    Path(path).unlink()
    ds.to_netcdf(path)


def _fesom2_case(tmp_path, *, n_records=40, a_ice=0.9, uice=0.02, units="%", attrs=None,
                 names=("uice", "vice", "a_ice"), **sections):
    """A FESOM2 pure-ice case: the mesh diagnostic, yearly 2005 files of
    ``uice`` (``uice`` m/s east), ``vice`` (0) and ``a_ice`` (``a_ice``, with
    the ``units`` attribute ``units`` unless None), one seed at 1 E 71 N,
    and the configuration."""
    tmp = Path(tmp_path)
    mesh = _patch()
    mesh_path = write_fesom2_mesh(tmp / "mesh", mesh)
    values = {"uice": uice, "vice": 0.0, "a_ice": a_ice, "unod": uice, "vnod": 0.0}
    for nm in names:
        write_fesom2_yearly(tmp / "data", nm, {2005: n_records}, values[nm],
                            n_nodes=mesh.n_nodes, attrs=GEO if attrs is None else attrs)
    a_path = tmp / "data" / "a_ice.fesom.2005.nc"
    if units is not None and "a_ice" in names:
        _set_units(a_path, "a_ice", units)
    seeds = write_seeds(tmp / "seeds.dat", [(1.0, 71.0)])
    sec = {"mesh": {"type": "fesom2", "meshpath": str(mesh_path)},
           "data": {"ncinput": str(tmp / "data"), "inicloud": str(seeds)}}
    for key, value in sections.items():
        if key in sec and isinstance(value, dict):
            merged = dict(sec[key])
            merged.update(value)
            sec[key] = merged
        else:
            sec[key] = value
    return sea_ice_yaml(tmp, **sec), a_path


def _healpix_case(tmp_path, **sections):
    hp = Path(tmp_path)
    hp.mkdir(parents=True, exist_ok=True)
    st = healpix_ice_set(hp)
    seeds = write_seeds(hp / "seeds.dat", healpix_ice_seeds())
    sec = {"mesh": {"type": "healpix", "meshpath": str(st.ocean), "wet_mask_vars": ["uo", "vo"]},
           "data": {"ncinput": str(st.uice), "ncinput_v": str(st.vice),
                    "ncinput_scalars": [str(st.a_ice)], "inicloud": str(seeds)}}
    sec.update(sections)
    return sea_ice_yaml(hp, **sec), st


def _info(cfg_path):
    """``kelp info`` of a configuration: (exit code, stdout, stderr)."""
    from kelp.cli.main import main
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rc = main(["info", str(cfg_path)])
    return rc, out.getvalue(), err.getvalue()


def _block(stdout):
    """The lines of the pure-ice block of ``kelp info`` (header to the last
    indented line)."""
    lines = stdout.splitlines()
    heads = [i for i, ln in enumerate(lines) if ln.startswith("Sea ice (pure-ice mode")]
    assert len(heads) == 1, stdout
    i = heads[0]
    out = [lines[i]]
    for ln in lines[i + 1:]:
        if not ln.startswith("  ") or ln.startswith("  Modules:"):
            break
        out.append(ln)
    return out, i, lines


def _run(cfg_path):
    from kelp.core.config import load_config
    import kelp.tracking as tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return tracking.run_tracking(load_config(str(cfg_path)))


# ---------------------------------------------------------------------------
# 1-3: the kelp info block
# ---------------------------------------------------------------------------

def test_kelp_info_block_fesom2(tmp_path):
    """FESOM2, 40 daily records of 2005, ``a_ice`` 0.9 everywhere with the
    units attribute ``%`` (the values are a fraction: the attribute
    disagrees), geographic frame attributes, ``uice`` 0.02 m/s (``q`` about
    0.1 on 17 km edges: no step-length warning), RK2 with interpolation, 30
    daily steps from record 0 (records 0 to 30: 31 records), ``landfast:
    true`` with the defaults (``n_fast`` = ceil(7 d / 1 d) = 7).  The block
    follows the ``Modules:`` block, labels padded to column 17; the units
    warning prints once as ``warning: ...`` on stderr.  Discrete mode prints
    ``discrete mode``.

    Red on the source without the block (no ``Sea ice`` header).  Mutants:
    the time mode text inverted -> red (``discrete mode``); ``n_fast`` printed
    as configured (null) -> red."""
    cfg, a_path = _fesom2_case(
        tmp_path, time={"start_time_idx": 0, "n_steps": 30},
        modules={"sea_ice": {"mode": "pure", "conc_var": "a_ice", "landfast": True}})
    rc, out, err = _info(cfg)
    assert rc == 0, err
    block, i, lines = _block(out)
    assert block == [
        "Sea ice (pure-ice mode, modules.sea_ice):",
        "  velocity:      uice, vice (primary 2-D field), stencil masked where a_ice < 0.01 "
        "(masked_barycentric)",
        f"  concentration: a_ice, decided fraction (max 0.9 at record 0 of {a_path}); "
        "units attribute \"%\" disagrees",
        f"  vector frame:  {GEO_TEXT}",
        "  clock:         time_averaging: mean (end-stamped means at window midpoints); "
        "interpolation mode",
        "  cadence:       86400 s over the 31 records the run reads",
        "  end:           RETIRED/ICE_ABSENT after 1 step end with A < 0.15, or at once when "
        "a stage has no ice node",
        "  landfast:      on (u_fast 0.01 m/s, A_fast 0.85, n_fast 7 steps, release 1 step, "
        "gate coastal_element)",
        "  year class:    off",
    ]
    # after the Modules: block, at the end of the output (no statistics section)
    modules = [k for k, ln in enumerate(lines) if ln.startswith("  Modules:")]
    assert modules and modules[0] < i and i + len(block) == len(lines)
    assert err.splitlines() == [
        f"warning: the units attribute '%' of a_ice disagrees with the values; using "
        f"fraction (max 0.9 at record 0 of {a_path}) (the units are decided from the values)"]

    # discrete mode, two ice-free step ends, the year class on, landfast off
    disc = tmp_path / "discrete"
    cfg, a_path = _fesom2_case(
        disc, units="1", time={"start_time_idx": 0, "n_steps": 30},
        numerics={"temporal_interp": False},
        modules={"sea_ice": {"mode": "pure", "conc_var": "a_ice", "min_ice_free_steps": 2,
                             "conc_min": 0.2, "year_class": True}})
    rc, out, err = _info(disc / "config.yaml")
    assert rc == 0, err
    block, _i, _lines = _block(out)
    assert block[2] == (f"  concentration: a_ice, decided fraction (max 0.9 at record 0 of "
                        f"{a_path}); units attribute \"1\" agrees")
    assert block[4].endswith("; discrete mode")
    assert block[6:] == [
        "  end:           RETIRED/ICE_ABSENT after 2 step ends with A < 0.2, or at once when "
        "a stage has no ice node",
        "  landfast:      off",
        "  year class:    on",
    ]
    assert err == ""


def test_kelp_info_block_healpix(tmp_path):
    """HEALPix (nside 16): ``uice`` in its main store, ``vice`` and ``a_ice``
    in separate stores, the wet mask from ``uo``, ``vo`` of the ocean store
    (``mesh.wet_mask_vars``); ``a_ice`` 0.9 on the ice without a ``units``
    attribute; no FESOM attributes; 2 RK2 steps from record 0 (3 records).
    The block has the ``wet mask:`` line (the FESOM2 block has none).

    Red on the source without the block.  Mutant: the wet mask line without
    the record -> red."""
    cfg, st = _healpix_case(tmp_path)
    rc, out, err = _info(cfg)
    assert rc == 0, err
    block, _i, _lines = _block(out)
    assert block[2:7] == [
        f"  concentration: a_ice, decided fraction (max 0.9 at record 0 of {st.a_ice}); "
        "no units attribute",
        "  vector frame:  no FESOM attributes",
        "  clock:         time_averaging: mean (end-stamped means at window midpoints); "
        "interpolation mode",
        "  cadence:       86400 s over the 3 records the run reads",
        f"  wet mask:      uo, vo at record 0 of {st.ocean}",
    ]
    assert block[7].startswith("  end:")
    fesom = tmp_path / "fesom2"
    cfg, _a = _fesom2_case(fesom, n_records=6)
    rc, out, err = _info(cfg)
    assert rc == 0, err
    block, _i, _lines = _block(out)
    assert not any(ln.startswith("  wet mask:") for ln in block)


#: ``kelp info`` of the ocean configuration of the next test, as the code
#: before pure ice printed it (paths under ``{tmp}``, timings as ``(Xs)``)
OCEAN_INFO = """\
Config: {tmp}/config.yaml
  Mesh type: fesom2
  Mesh path: {tmp}/mesh/fesom.mesh.diag.nc
  Data path: {tmp}/data
  Reading mesh from fesom.mesh.diag.nc ...
    25 nodes  (Xs)
    32 elements  (Xs)
    node_to_elems precomputed (max_conn=6)  (Xs)
    element areas: from file (elem_area)
    element bottoms: not declared (no nlevels or zbar_e_bottom in the file, or no levels)
    Computing element centres ...
    done  (Xs)
    Building spatial index for 25 nodes ...
    Spatial index ready  (Xs)
  Mesh stats:
    nodes:    25
    elements: 32
    sigma:    3 interfaces (zlevel)
    grid hash: cell 0.8 deg by occupancy/exact (legacy 0.8): window median 16 / p95 20 nodes \
(legacy 16 / 20), empty 0.0 %, widening 0.0 % (legacy 0.0 %), scan cost 44 vs 44 nodes/query, \
far_rows 4, 32 centres \u2014 keep the legacy cell: the cheapest eligible candidate 0.5657 deg \
predicts only 1.17x (< 2.75x) on the scan cost (38.0 vs 44.5 nodes/query)
  Velocity:          u = unod (unod.fesom.2005.nc in data/), v = vnod (vnod.fesom.2005.nc in data/)
  Time range: 12 steps
    2005-01-01T23:15:00.000000000  \u2192  2005-01-12T23:15:00.000000000
  Seeds:             1, of them 0 outside the mesh
  Run:               2005-01-01 11:15:00 -> 2005-01-09 11:15:00, 8 steps; records at the centres \
of their windows, half an interval before the stamps (mean)
"""


def test_kelp_info_without_ice_unchanged(tmp_path):
    """A FESOM2 ocean configuration (node ``unod``, ``vnod`` of 2005 with the
    geographic frame attributes, no ``modules:`` section) prints exactly the
    text of the code before pure ice, with the lines ``Velocity:``, ``Seeds:`` and
    ``Run:`` of every run:
    no block, no ``ice`` line, nothing on stderr.

    Mutant: the block printed for every run with a modules section or the
    frame summary printed for every FESOM2 run -> red (an extra line)."""
    cfg, _a = _fesom2_case(tmp_path, n_records=12, names=("unod", "vnod"), units=None,
                           mode={"var_u": "unod", "var_v": "vnod"},
                           time={"start_time_idx": 0, "n_steps": 8}, modules={})
    rc, out, err = _info(cfg)
    assert rc == 0 and err == "", err
    got = re.sub(r"\(\d+\.\d+s\)", "(Xs)", out)
    assert got == OCEAN_INFO.format(tmp=str(tmp_path))


# ---------------------------------------------------------------------------
# 4: global attributes
# ---------------------------------------------------------------------------

def _attrs(path):
    if str(path).endswith(".zarr"):
        import zarr
        return dict(zarr.open_group(str(path), mode="r").attrs)
    with xr.open_dataset(path) as ds:
        return dict(ds.attrs)


@pytest.mark.parametrize("store", ["nc", "zarr"])
@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_global_attributes(tmp_path, store, direction):
    """A FESOM2 pure-ice run (6 daily records of 2005, ``a_ice`` 0.9 with the
    units attribute ``%``, geographic frame, 2 RK2 steps) writes the core's
    ``ice_*`` attributes, NetCDF and Zarr: forward from record 0 (the units
    decided at record 0, the ice end means melt, divergence or drift into
    open water), backward from record 5 (decided at record 5, the end means
    formation).  No ``ice_wet_mask_source`` on FESOM2.

    Red on the source without the attributes (``KeyError``/missing keys).
    Mutant: the backward meaning on forward runs -> red."""
    out_path = tmp_path / f"out.{store}"
    start = 0 if direction == "forward" else 5
    cfg, a_path = _fesom2_case(
        tmp_path, n_records=6, data={"output_path": str(out_path)},
        mode={"time_dir": 1.0 if direction == "forward" else -1.0},
        time={"start_time_idx": start, "n_steps": 2})
    _run(cfg)
    attrs = _attrs(out_path)
    ice = {k: v for k, v in attrs.items() if k.startswith("ice_")}
    assert ice == {
        "ice_conc_var": "a_ice",
        "ice_conc_min": 0.15,
        "ice_conc_floor": 0.01,
        "ice_conc_units_decision": f"fraction (max 0.9 at record {start} of {a_path})",
        "ice_conc_units_attribute": "%",
        "ice_conc_interp": "masked_barycentric",
        "ice_vector_frame": GEO_TEXT,
        "ice_clock": "time_averaging: mean (end-stamped means at window midpoints)",
        "ice_end_meaning": FORWARD if direction == "forward" else BACKWARD,
    }
    # the module's own attributes stay beside them
    assert attrs["sea_ice_conc_min"] == 0.15


def test_global_attributes_healpix(tmp_path):
    """A HEALPix pure-ice run writes ``ice_wet_mask_source`` (the variables
    and the ocean store) and no ``ice_conc_units_attribute`` (the store has no
    ``units``); the frame is ``no FESOM attributes``.

    Red on the source without the attributes."""
    cfg, st = _healpix_case(tmp_path)
    _run(cfg)
    attrs = _attrs(tmp_path / "out.nc")
    assert attrs["ice_wet_mask_source"] == f"uo, vo at record 0 of {st.ocean}"
    assert attrs["ice_vector_frame"] == "no FESOM attributes"
    assert "ice_conc_units_attribute" not in attrs
    assert attrs["ice_conc_units_decision"] == f"fraction (max 0.9 at record 0 of {st.a_ice})"


# ---------------------------------------------------------------------------
# 5: the step-length warning
# ---------------------------------------------------------------------------

def _shortest_edges(mesh):
    """Each node's shortest incident edge (m): the haversine length on
    ``mesh.r_earth`` of every triangle side, independent of the code."""
    lon = np.radians(np.asarray(mesh.nodes_lon, dtype=np.float64))
    lat = np.radians(np.asarray(mesh.nodes_lat, dtype=np.float64))
    h = np.full(lon.size, np.inf)
    for tri in np.asarray(mesh.elem_nodes)[:, :3]:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            s = (np.sin((lat[b] - lat[a]) / 2) ** 2
                 + np.cos(lat[a]) * np.cos(lat[b]) * np.sin((lon[b] - lon[a]) / 2) ** 2)
            d = 2.0 * float(mesh.r_earth) * np.arcsin(np.sqrt(s))
            h[a] = min(h[a], d)
            h[b] = min(h[b], d)
    return h


def test_speed_warning(tmp_path):
    """A 11 x 11 node patch (0.1 degree, 70-71 N), ``dt`` = 3600 s, ice
    (0.9) on every node but ten: ``|u| dt / h`` = 0.1 on the ice nodes but
    three (2.5 % of the 111 ice nodes, 99th percentile 0.6), where it is 0.6
    -> the warning; 0.4 at those three -> none; 0.6 at one node only (0.9 %:
    the 99th percentile interpolates below 0.5) -> none.  The ten nodes below
    the floor (0.005) move at ``q`` = 5 and do not count.  The same in
    percent (90, scale 0.01) and backward (``dt`` = -3600).

    Mutants: the 50th percentile, or the maximum -> red; the longest edge
    for ``h`` -> red; the non-ice nodes counted -> red; ``dt`` without its
    absolute value -> red (backward)."""
    from kelp.engine.primary_ice import speed_warning
    mesh = lonlat_mesh(0.0, 1.0, 70.0, 71.0, 0.1)
    n = mesh.n_nodes
    h = _shortest_edges(mesh)
    dt = 3600.0
    water = np.arange(0, n, 12)[:10]
    fast3 = np.array([5, 50, 95])
    for wet in fast3:
        assert wet not in water

    def field(q_fast, fast):
        q = np.full(n, 0.1)
        q[fast] = q_fast
        q[water] = 5.0
        a = np.full(n, 0.9)
        a[water] = 0.005
        return q * h / dt, a

    text = ("the ice moves more than half the shortest incident edge in one step at more "
            "than 1 % of the ice nodes (99th percentile 0.6); consider a smaller numerics.dt")
    speed, a = field(0.6, fast3)
    u, v = speed * 0.6, speed * 0.8                 # |u| = speed, in any direction
    assert speed_warning(mesh, u, v, a, 1.0, 0.01, dt) == text
    assert speed_warning(mesh, u, v, a * 100.0, 0.01, 0.01, dt) == text
    assert speed_warning(mesh, u, v, a, 1.0, 0.01, -dt) == text
    speed, a = field(0.4, fast3)
    assert speed_warning(mesh, speed, 0.0 * speed, a, 1.0, 0.01, dt) is None
    assert speed_warning(mesh, speed, 0.0 * speed, a, 1.0, 0.01, -dt) is None
    speed, a = field(0.6, fast3[:1])
    assert speed_warning(mesh, speed, 0.0 * speed, a, 1.0, 0.01, dt) is None


# ---------------------------------------------------------------------------
# 6: refusals in kelp info
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case, a_ice, every, gist", [
    ("ambiguous", 5.0, 1, "cannot be decided from the values"),
    ("too_large", 150.0, 1, "150"),
    ("no_ice", 0.0, 1, "no record with ice"),
])
def test_info_refusal_exit_code(tmp_path, case, a_ice, every, gist):
    """Each data refusal of a pure-ice run prints ``error: modules.sea_ice:
    modules.sea_ice: <message>`` on stderr, no block on stdout, and ``kelp
    info`` exits 1: concentration maxima of 5 (neither a fraction nor surely
    percent), of 150 (above 101 %), and no ice in any record.

    Mutant: the ice preflight dropped from ``kelp info`` -> red (exit 0)."""
    tmp = Path(tmp_path)
    mesh = _patch()
    mesh_path = write_fesom2_mesh(tmp / "mesh", mesh)
    for nm, value in (("uice", 0.02), ("vice", 0.0), ("a_ice", a_ice)):
        write_fesom2_yearly(tmp / "data", nm, {2005: 10}, value, n_nodes=mesh.n_nodes,
                            attrs=GEO)
    if every > 1:
        for nm in ("uice", "vice", "a_ice"):
            p = tmp / "data" / f"{nm}.fesom.2005.nc"
            with xr.open_dataset(p, decode_times=False) as ds:
                ds = ds.load()
            ds = ds.isel(time=slice(None, None, every))
            p.unlink()
            ds.to_netcdf(p)
    seeds = write_seeds(tmp / "seeds.dat", [(1.0, 71.0)])
    cfg = sea_ice_yaml(tmp, mesh={"type": "fesom2", "meshpath": str(mesh_path)},
                       data={"ncinput": str(tmp / "data"), "inicloud": str(seeds)},
                       numerics={"integrator": "euler"})
    rc, out, err = _info(cfg)
    assert rc == 1, out + err
    assert "Sea ice (pure-ice mode" not in out
    errors = [ln for ln in err.splitlines() if ln.startswith("error:")]
    assert len(errors) == 1 and errors[0].startswith("error: modules.sea_ice: "), err
    assert gist in errors[0], err


# ---------------------------------------------------------------------------
# 7: the ice attribute names are core names
# ---------------------------------------------------------------------------

def _decision(mesh_type, *, units_attribute="%"):
    from kelp.engine.primary_ice import IceDecision
    return IceDecision(
        module="sea_ice", conc_var="a_ice", floor=0.01, scale=1.0,
        units_text="fraction (max 0.9 at record 0 of a_ice.nc)", units_warning=None,
        units_attribute=units_attribute, frame_text="no FESOM attributes",
        clock_text="time_averaging: mean (end-stamped means at window midpoints)",
        cadence_s=DAY, n_records=3, discrete=False,
        wet_mask_text=("uo, vo at record 0 of ocean.nc" if mesh_type == "healpix" else None))


def test_core_attributes_hold_ice_names():
    """Every name ``ice_attributes`` returns (FESOM2 and HEALPix, with and
    without a units attribute, both directions) is in ``CORE_ATTRIBUTES``, so
    a module attribute of that name is refused like the other core names;
    together they are exactly ``ICE_ATTRIBUTE_NAMES``.  A module without the
    sea-ice settings (only a concentration and a floor) gets neither
    ``ice_conc_min`` nor ``ice_end_meaning``, and its block has no ``end``,
    ``landfast`` or ``year class`` line.

    Red on the source without the names in ``CORE_ATTRIBUTES``.  Mutant: one
    name left out of ``CORE_ATTRIBUTES`` -> red."""
    from types import SimpleNamespace
    from kelp.engine.preflight import CORE_ATTRIBUTES
    from kelp.engine.primary_ice import ICE_ATTRIBUTE_NAMES, ice_attributes, info_block
    from kelp.modules.sea_ice import SeaIce
    module = SeaIce.parse_config({"conc_var": "a_ice"})
    seen = set()
    for mesh_type in ("fesom2", "healpix"):
        for units in ("%", None):
            for time_dir in (1.0, -1.0):
                keys = set(ice_attributes(_decision(mesh_type, units_attribute=units), None,
                                          module, time_dir))
                assert keys <= CORE_ATTRIBUTES, sorted(keys - CORE_ATTRIBUTES)
                seen |= keys
    assert seen == set(ICE_ATTRIBUTE_NAMES)
    other = {"conc_var": "a_ice", "floor": 0.01}
    keys = set(ice_attributes(_decision("fesom2"), None, other, 1.0))
    assert "ice_conc_min" not in keys and "ice_end_meaning" not in keys
    config = SimpleNamespace(mode=SimpleNamespace(var_u="uice", var_v="vice"),
                             numerics=SimpleNamespace(dt=DAY))
    block = info_block(_decision("fesom2"), config, other)
    assert [ln.split(":")[0].strip() for ln in block[1:]] == [
        "velocity", "concentration", "vector frame", "clock", "cadence"]
