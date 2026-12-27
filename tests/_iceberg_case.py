"""Synthetic icebergs for configured runs: a box around 65 S, its ocean, wind and sea ice, and seeds
with sizes.

Everything is written into the folder a test gives (``tmp_path``); no model output is read.

- :func:`ocean`: the mesh and the ocean output around (50 W, 65 S) in one of three layouts, node
  or element velocities of FESOM2 on nodes every ``step`` degrees, or a regional HEALPix extract
  (nside 64); in 3-D with the interfaces :data:`LEVELS`, in 2-D the top layer only;
- the 10-m wind as a ``cf_latlon`` file, the sea ice as a stream on the run's own mesh;
- :func:`berg_config`: the YAML of a run with ``modules.iceberg``; :func:`run` runs it and checks
  what holds in every record of every run (:func:`check_every_record`).

A field is a number, one value per layer, or a function ``f(day, z, lon, lat)`` of the time in
days, the depth of the middle of the layer (m, a column) and the position (degrees).
"""
from __future__ import annotations

import contextlib
import io
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, NamedTuple, Optional, Sequence, Union

import numpy as np
import pytest
import xarray as xr
import yaml

from tests import _surface_drift_synth as sd

DAY, HOUR = 86400.0, 3600.0
LON0, LAT0 = -50.0, -65.0
#: metres per degree of latitude (the metric of the run)
M = 111120.0
LEVELS = (0.0, 10.0, 25.0, 50.0, 100.0, 200.0, 400.0)
MIDS = 0.5 * (np.asarray(LEVELS[:-1]) + np.asarray(LEVELS[1:]))
RATIO = 850.0 / 1025.0
NSIDE = 64
BEACHED, OUTSIDE, NOT_RELEASED, EXPIRED, SURFACED, SETTLED, RETIRED = 2, 3, 4, 5, 6, 7, 8
MELTED, GROUNDED, ICEBERG = 6, 10, 12
COUNTERS = ("berg_n_grounded", "berg_n_refloated", "berg_n_capsized", "berg_n_held",
            "berg_n_slid", "berg_n_locked", "berg_n_no_wind", "berg_n_no_water", "berg_n_no_ice",
            "berg_n_no_bed")
MELTS = ("berg_melt_basal", "berg_melt_side", "berg_melt_erosion")
SIZE_COLUMNS = {key: {"source": "seed_column", "column": k} for key, k in
                (("length_m", 7), ("width_m", 8), ("thickness_m", 9), ("scale", 10))}

#: the section of a run whose bergs break up, and the settings of the module a whole-run test is
#: made with
BREAK = {"breakup": "england2020", "seed": 7}
BREAKS = [pytest.param(None, id="none"), pytest.param(BREAK, id="england2020"),
          pytest.param({"breakup": "huth2022"}, id="huth2022")]


class Ocean(NamedTuple):
    """The files of a case, the positions of the mesh nodes and the bed at them (m)."""

    layout: str
    mesh: Path
    data: Path
    three_d: bool
    lon: np.ndarray
    lat: np.ndarray
    bed: np.ndarray
    cells: Optional[np.ndarray]


def _rows(f, days, z, lon, lat) -> np.ndarray:
    """``(records, layers, points)`` of a field at the depths ``z``."""
    out = np.empty((len(days), len(z), lon.size))
    for i, day in enumerate(days):
        a = np.asarray(f(day, np.asarray(z)[:, None], lon, lat) if callable(f) else f, float)
        out[i] = a[:len(z), None] if a.ndim == 1 and a.size == len(MIDS) else a
    return out


def _time(days) -> dict:
    return {"time": ("time", np.asarray(days, float) * DAY,
                     {"units": sd.EPOCH, "calendar": "standard"})}


def _healpix_patch(half: float):
    """The NEST pixels within ``half`` degrees of latitude of the centre, longitudes and
    latitudes; skips the test without healpy."""
    import pytest
    healpy = pytest.importorskip("healpy")
    radius = np.radians(half)
    cells = np.sort(healpy.query_disc(NSIDE, healpy.ang2vec(LON0, LAT0, lonlat=True), radius,
                                      nest=True))
    lon, lat = healpy.pix2ang(NSIDE, cells, nest=True, lonlat=True)
    return cells, (lon + 180.0) % 360.0 - 180.0, lat


def _crs():
    return ((), np.int32(0), {"grid_mapping_name": "healpix", "healpix_nside": NSIDE,
                              "healpix_order": "nest"})


def ocean(folder, layout: str = "node", *, days, three_d: bool = True, u=0.0, v=0.0, temp=1.0,
          salt=34.0, ssh=0.0, bed=400.0, half: float = 4.0, step: float = 1.0, rows: int = 0,
          nan_below: Optional[int] = None, depth_variable: bool = True, ulevels=None,
          units: str = "degC", land=None) -> Ocean:
    """Write the mesh and the ocean output of the records at ``days`` (days since the epoch).

    ``layout``: ``node``, ``element`` or ``healpix``.  ``bed`` is a number or a function of the
    position; on HEALPix the values below it are missing, and ``depth_variable`` says whether the
    file has the bed too.  ``nan_below``: temperature and salinity are NaN in the layers from this
    one on.  ``land(lon, lat)`` is True in the triangles (by their centre) or pixels of land, which
    are left out or dry.  ``ulevels``: the first layer (from 1) of each element, as a function of
    the longitudes of its nodes."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    layers = MIDS if three_d else MIDS[:1]
    cells = None
    if layout == "healpix":
        cells, lon, lat = _healpix_patch(half)
        if land is not None:
            bed = np.where(land(lon, lat), 0.0, bed(lon, lat) if callable(bed) else bed)
        space = "cell"
        x, y = lon, lat
    else:
        from tests._fesom2_synth import grid_geometry
        n = int(round(2 * half / step)) + 1
        lon, lat, tri = grid_geometry(n, rows or n, LON0 - half,
                                      LAT0 - (half if not rows else 0.5 * (rows - 1) * step), step)
        if land is not None:
            tri = tri[~land(lon[tri - 1].mean(axis=1), lat[tri - 1].mean(axis=1))]
            used, tri = np.unique(tri, return_inverse=True)
            lon, lat, tri = lon[used - 1], lat[used - 1], tri.reshape(-1, 3) + 1
        space = "nod2"
        x, y = ((lon, lat) if layout == "node" else
                (lon[tri - 1].mean(axis=1), lat[tri - 1].mean(axis=1)))
    depth = np.broadcast_to(np.asarray(bed(lon, lat) if callable(bed) else bed, float),
                            lon.shape).copy()
    vel_space = "elem" if layout == "element" else space
    wet = np.ones((len(LEVELS) - 1, lon.size), bool)
    if layout == "healpix":
        wet = np.asarray(LEVELS[:-1])[:, None] < depth[None, :]

    def var(f, dims, px, py, at, attrs=None, mask=None):
        a = _rows(f, days, at, px, py)
        if mask is not None:
            a = np.where(mask[None, :len(at)], a, np.nan)
        return (("time", *dims), a if len(dims) == 2 else a[:, 0], attrs or {})
    lay, levels = ("level", "level_w") if layout == "healpix" else ("nz1", "nz")
    lay = (lay,) if three_d else ()
    water = wet if layout == "healpix" else None
    data = {"u": var(u, (*lay, vel_space), x, y, layers, mask=water),
            "v": var(v, (*lay, vel_space), x, y, layers, mask=water),
            "ssh": var(ssh, (space,), lon, lat, [0.0])}
    for name, f, unit in (("temp", temp, units), ("salt", salt, "psu")):
        good = wet.copy()
        if nan_below is not None:
            good[nan_below:] = False
        data[name] = var(f, (*lay, space), lon, lat, layers, {"units": unit}, good)
    if three_d:
        data["w"] = (("time", levels, space), np.zeros((len(days), len(LEVELS), lon.size)))
    ds = xr.Dataset(data, coords=_time(days))
    path = folder / "ocean.nc"
    mesh = path
    if layout == "healpix":
        ds["crs"] = _crs()
        ds["healpix_index"] = (("cell",), cells)
        ds["level_interfaces_m"] = (("nz_i",), np.asarray(LEVELS))
        if depth_variable:
            ds["deptho"] = (("cell",), depth, {"units": "m"})
    else:
        from tests._fesom2_synth import node_ulevels, write_meshdiag
        kw: Dict[str, Any] = {}
        if ulevels is not None:
            up = np.asarray(ulevels(lon[tri - 1]))
            kw = {"ulevels": up, "ulevels_nod2D": node_ulevels(tri, up),
                  "nlevels": np.full(up.size, len(LEVELS))}
        mesh = write_meshdiag(folder / "fesom.mesh.diag.nc", "ugrid", geometry=(lon, lat, tri),
                              zbar=-np.asarray(LEVELS), zbar_n_bottom=-depth, **kw)
    ds.to_netcdf(path)
    return Ocean(layout, mesh, path, three_d, lon, lat, depth, cells)


def wind(folder, days, u10=0.0, v10=0.0, *, half: float = 9.0, step: float = 1.0,
         missing=None) -> dict:
    """Write the 10-m wind at ``days`` around the box; the entry of the stream.  ``u10``, ``v10``
    are numbers or ``f(day, lon, lat)``; ``missing`` ``f(day, lon, lat)`` is True where the file
    has no value."""
    def seconds(f):
        return (lambda t, lon, lat: f(t / DAY, lon, lat)) if callable(f) else f
    path = sd.wind_file(Path(folder) / "wind.nc", np.asarray(days, float) * DAY, seconds(u10),
                        seconds(v10), lon=np.arange(LON0 - 2 * half, LON0 + 2 * half + 0.1, step),
                        lat=np.arange(LAT0 - half, LAT0 + half + 0.1, step),
                        nan_box=None if missing is None else seconds(missing))
    return sd.stream(path, sd.WIND_ROLES)


def ice(folder, sea: Ocean, days, conc=0.0, u=0.0, v=0.0, volume=0.0) -> dict:
    """Write the sea ice at ``days`` on the mesh of ``sea``; the entry of the stream.  The fields
    are numbers or ``f(day, lon, lat)``."""
    space = "cell" if sea.layout == "healpix" else "nod2"
    fields = {"a_ice": conc, "uice": u, "vice": v, "m_ice": volume}
    data = {name: (("time", space), np.stack([np.broadcast_to(np.asarray(
        f(day, sea.lon, sea.lat) if callable(f) else f, float), sea.lon.shape) for day in days]))
        for name, f in fields.items()}
    ds = xr.Dataset(data, coords=_time(days))
    if sea.layout == "healpix":
        ds["crs"] = _crs()
        ds["healpix_index"] = (("cell",), sea.cells)
    path = Path(folder) / "ice.nc"
    ds.to_netcdf(path)
    return sd.stream(path, {"conc": {"name": "a_ice", "units": "1"}, "u": "uice", "v": "vice",
                            "volume": "m_ice"},
                     reader="healpix" if sea.layout == "healpix" else "fesom2")


def row(lon, lat, length, width, thickness, *, scale=1.0, release=0.0, weight=0.0) -> tuple:
    """A row of the seed file: position, depth 0, release (s), the two columns of the statistics
    and the sizes (columns 7 to 10)."""
    return (lon, lat, 0.0, release, weight, 0, length, width, thickness, scale)


def berg_config(folder, sea: Ocean, seeds: Union[Path, Sequence[tuple]],
                streams: Mapping[str, dict], *, dt: float, n_steps: int,
                berg: Optional[Mapping[str, Any]] = None,
                integrator: str = "rk2", output: str = "out.nc",
                mode: Optional[Mapping[str, Any]] = None,
                numerics: Optional[Mapping[str, Any]] = None,
                mesh: Optional[Mapping[str, Any]] = None,
                data: Optional[Mapping[str, Any]] = None,
                time: Optional[Mapping[str, Any]] = None,
                statistics: Optional[Mapping[str, Any]] = None,
                change: Optional[Callable[[dict], None]] = None) -> Path:
    """The YAML ``<folder>/config.yaml`` of a run.  ``seeds`` are rows (:func:`row`) or a file
    written before; ``streams`` holds the entries ``atmos`` and, for a run with sea ice, ``ice``.
    ``berg`` updates the section of the module; without an ice stream the lock is off.  The other
    sections update theirs; ``change(doc)`` edits the document."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if not isinstance(seeds, Path):
        seeds = sd.seeds_file(folder / "seeds.dat", seeds)
    node = sea.layout != "element"
    how = "barycentric" if node else "leastsq"
    md = {"Fdrift2D": not sea.three_d, "Fdrift3D": sea.three_d, "time_dir": 1.0, "var_u": "u",
          "var_v": "v", "var_eta": "ssh"}
    num = {"integrator": integrator, "dt": float(dt), "temporal_interp": True, "output_freq": 1,
           "uv_interp": how, "sample_interp": "barycentric"}
    if sea.three_d:
        md["var_w"], num["w_interp"] = "w", how
    section = {**SIZE_COLUMNS, "temp_var": "temp", "salt_var": "salt", "atmos_stream": "atmos",
               "boundaries_as_coast": True}
    if "ice" in streams:
        section["ice_stream"] = "ice"
    else:
        section["lock"] = False
    if not sea.three_d:
        section.update(SURFACE)
    section.update(berg or {})
    doc = {"mode": {**md, **(mode or {})}, "numerics": {**num, **(numerics or {})},
           "mesh": {"type": "healpix" if sea.layout == "healpix" else "fesom2",
                    "meshpath": str(sea.mesh), **(mesh or {})},
           "data": {"ncinput": str(sea.data), "inicloud": str(seeds),
                    "output_path": str(folder / output), "time_averaging": "instant",
                    "aux_streams": dict(streams), **(data or {})},
           "time": {"start_time_idx": 0, "n_steps": int(n_steps), **(time or {})},
           "modules": {"iceberg": section}}
    if statistics is not None:
        doc["statistics"] = dict(statistics)
    if change is not None:
        change(doc)
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(sd._plain(doc), sort_keys=False))
    return path


#: the settings of a run on the surface layer alone
SURFACE = {"current": "surface", "side_melt": "neshyba_josberger1980", "basal_level": "surface",
           "slip_ref": "current"}


# ---------------------------------------------------------------------------
# running and reading
# ---------------------------------------------------------------------------

def read(path) -> Dict[str, np.ndarray]:
    """The variables of a trajectory store (NetCDF or Zarr) as written; record ``g`` is the end of
    step ``g``."""
    from tests import _resume_helpers as rh
    return {name: value[1] for name, value in rh.read_store(path)[1].items()}


def attrs(path) -> Dict[str, Any]:
    """The global attributes of a trajectory store in NetCDF."""
    return sd.attrs(path)


def launch(cfg: Path):
    """Run ``cfg``: ``(path of the store, printed text, texts of the warnings)``."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    config, log = load_config(str(cfg)), io.StringIO()
    with contextlib.redirect_stdout(log), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_tracking(config)
    return config.data.output_path, log.getvalue(), [str(w.message) for w in caught]


def run(cfg: Path) -> Dict[str, Any]:
    """Run ``cfg``: the variables of its store, checked by :func:`check_every_record`, and
    ``log`` and ``warnings``."""
    path, log, caught = launch(cfg)
    t: Dict[str, Any] = read(path)
    check_every_record(t, quantum(cfg))
    t["log"], t["warnings"] = log, caught
    return t


def quantum(cfg: Path) -> float:
    return yaml.safe_load(Path(cfg).read_text())["modules"]["iceberg"].get("mass_quantum_kg",
                                                                          1000.0)


def check_every_record(t: Mapping[str, np.ndarray], q: float = 1000.0) -> None:
    """What holds in every record of a released berg: the released quanta are the present mass
    plus the three melts (and, where the store has ``berg_calved``, the mass broken off), exactly;
    the depth is +0.0; a berg aground does not move; the melt of the step (and the mass broken off
    in it) is the change of the mass; the draft belongs to the thickness; a berg is never
    ``BEACHED``."""
    status = t["status"]
    on = np.isin(status, (SURFACED, SETTLED, RETIRED))
    mass = t["berg_mass"][on] / q
    assert np.array_equal(mass, np.rint(mass))
    total = np.where(on, np.nan_to_num(t["berg_mass"]) / q, 0.0).astype(np.int64)
    for name in MELTS:
        assert t[name].dtype == np.int64
        total = total + np.where(on, t[name], 0)
    calved = np.zeros_like(total)
    if "berg_calved" in t:
        assert t["berg_calved"].dtype == np.int64
        calved = np.where(on, t["berg_calved"], 0)
        total = total + calved
    want = np.where(on, t["berg_q0"][:, None], 0)
    np.testing.assert_array_equal(total, want, err_msg="mass and melts against the release")
    assert not t["z"][on].any() and not np.signbit(t["z"][on]).any()
    assert not (status == BEACHED).any()
    pair = {SURFACED: ICEBERG, SETTLED: GROUNDED, RETIRED: MELTED}
    for code, reason in pair.items():
        assert (t["failure_reason"][status == code] == reason).all()
    rest = np.isin(status[:, :-1], (SETTLED, RETIRED)) & on[:, 1:] & (status[:, 1:] != EXPIRED)
    for name in ("lon", "lat"):
        assert np.array_equal(t[name][:, 1:][rest], t[name][:, :-1][rest])
    both = on[:, 1:] & on[:, :-1]
    np.testing.assert_array_equal((t["berg_mass"][:, :-1] - t["berg_mass"][:, 1:])[both],
                                  (t["berg_dmelt"][:, 1:] + q * np.diff(calved, axis=1))[both])
    np.testing.assert_allclose(t["berg_draft"][on], RATIO * t["berg_thickness"][on], rtol=1e-14)
    # aground: the draft is larger than the water is deep
    assert (t["berg_draft"] > t["berg_water_depth"])[status == SETTLED].all()
    assert np.isfinite(t["berg_water_depth"][on]).all()


# ---------------------------------------------------------------------------
# one case with every event
# ---------------------------------------------------------------------------

#: the time step (s) and the steps of :func:`fleet`: eight days
FLEET_DT, FLEET_STEPS = 6 * HOUR, 32
#: the bergs of :func:`fleet`: large in open water, in the ice, aground at low tide, aground from
#: the start, small and melted within days, rolling, against the eastern edge, released after two
#: days
FLEET = [row(-50.6, -65.0, 1500, 1000, 250), row(-53.2, -64.5, 900, 700, 120),
         row(-49.6, -65.6, 800, 600, 200.6 / RATIO), row(-48.9, -65.9, 700, 600, 360),
         row(-50.4, -64.4, 14, 11, 10, scale=500), row(-50.9, -65.5, 300, 201, 214, scale=3),
         row(-46.2, -64.2, 900, 800, 90), row(-50.2, -66.2, 300, 200, 60, release=2 * DAY)]
#: two bergs large enough to lose many pieces, the second in the ice of 0.95
BIG = [row(-49.9, -64.8, 9000, 4000, 250), row(-53.5, -65.2, 6000, 5000, 200)]


def fleet(folder, sea: Optional[Ocean] = None, streams: Optional[Mapping[str, dict]] = None, *,
          seeds=FLEET, days: int = 8, **kw):
    """Eight bergs (:data:`FLEET`) over eight days: ``(configuration, ocean, streams)``.  A
    sheared current to the east, a bank of 200 m in the south-east under a tide, wind that turns,
    ice in the west.  ``sea`` and ``streams`` of an earlier call are used again."""
    folder = Path(folder)
    if sea is None:
        recs = np.arange(0.0, days + 1.1, 0.25)
        sea = ocean(
            folder, days=recs,
            u=lambda d, z, lon, lat: 0.25 * np.exp(-z / 200.0) + 0.02 * (lat + 65),
            v=lambda d, z, lon, lat: 0.03 * np.sin(d + lon) * np.exp(-z / 100.0),
            temp=lambda d, z, lon, lat: 1.5 - 0.004 * z + 0.05 * (lon - LON0) + 0.0 * lat,
            salt=lambda d, z, lon, lat: 33.8 + 0.002 * z + 0.0 * lon,
            ssh=lambda d, z, lon, lat: 1.1 * np.sin(np.pi * d) + 0.01 * (lon - LON0),
            bed=lambda lon, lat: np.where((lon > -50.0) & (lat < -65.0), 200.0, 400.0))
        streams = {
            "atmos": wind(folder, recs, lambda d, lon, lat: 8.0 * np.cos(0.5 * d) + 0.1 * lat + 6.5,
                          lambda d, lon, lat: 6.0 * np.sin(0.5 * d) + 0.05 * lon),
            "ice": ice(folder, sea, recs, lambda d, lon, lat: np.where(lon < -51.5, 0.95, 0.1),
                       lambda d, lon, lat: 0.1 + 0.02 * np.sin(d), 0.05, 2.5)}
    cfg = berg_config(folder, sea, seeds, streams, dt=FLEET_DT, n_steps=FLEET_STEPS, **kw)
    return cfg, sea, streams
