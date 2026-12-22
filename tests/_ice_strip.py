"""An equatorial strip for the two-state sea-ice runs: ocean on the run's mesh, ice as a stream.

Only files in ``tmp_path``.  The strip is a triangulated grid along the
equator, by default with a node every 2 km in ``x``; the run's metric there is
111.12 km per degree, so ``x = lon * 111 120 m`` and a uniform velocity ``u``
moves a particle by exactly ``u dt``.  :func:`strip_case` writes the mesh, the
ocean file (the run's primary field), the ice file (the ``data.aux_streams``
entry ``ice`` with the roles ``u``, ``v``, ``conc`` and, when given,
``thickness`` or ``volume``), the seeds and the YAML; :func:`run` runs it and
returns a :class:`Run`.

**Fields.**  Every field argument is a number, or a callable ``f(t, x, y)`` of
the record time ``t`` (s since the epoch) and the node coordinates ``x``, ``y``
(m, arrays; element centres for ``layout='elem'``) that returns a number or an
array.  Records are instantaneous and daily unless told otherwise.

**Worlds.**  :func:`world_a`, :func:`world_b` and :func:`world_g` return the
keyword arguments of :func:`strip_case` for one idealised world; any argument
is replaced by passing it (``world_a(ice_v=0.01)``), and the run's own ones
(``x0``, ``module``, ``n_steps``, ``time_dir`` ...) are passed the same way.

**Reference.**  :func:`reference` is a plain Python stepper of the switch
rules, written from their definition: exact positions ``x += u dt``, the
concentration from its formula at the particle, and no code of the package.
It is exact for uniform velocities, and the strip reproduces a concentration
that is linear in ``x`` around the thresholds to rounding.
"""
from __future__ import annotations

import io
import math
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
import xarray as xr

#: metres per degree of latitude (the run's metric)
M = 111120.0
KM = 1000.0
DAY = 86400.0
HOUR = 3600.0
EPOCH = "2005-01-01 00:00:00"
#: node rows of the default strip (km); y = 0 lies inside the middle row of cells, whose
#: elements have no edge on the boundary
ROWS = (-3.0, -1.0, 1.0, 3.0)

#: status and reason codes of the trajectory store
ALIVE, BEACHED, OUTSIDE, NOT_RELEASED, EXPIRED, SURFACED = 1, 2, 3, 4, 5, 6
NONE, LANDFAST, FROZEN_IN = 0, 9, 11
#: the ice state of a (status, reason) pair
WATER, ICE, OTHER = 0, 1, 2

Value = Union[float, Callable[..., Any]]


def ice_state(status, reason) -> np.ndarray:
    """``WATER``, ``ICE`` or ``OTHER`` of every pair: in ice as ``SURFACED`` / ``FROZEN_IN`` or
    ``BEACHED`` / ``LANDFAST``, in the water as ``ALIVE`` or ``SURFACED`` for another reason."""
    s, r = np.asarray(status), np.asarray(reason)
    ice = ((s == SURFACED) & (r == FROZEN_IN)) | ((s == BEACHED) & (r == LANDFAST))
    water = (s == ALIVE) | ((s == SURFACED) & (r != FROZEN_IN))
    return np.where(ice, ICE, np.where(water, WATER, OTHER))


# ---------------------------------------------------------------------------
# the rotated sphere (FESOM's Euler angles 50, 15, -90), written out here
# ---------------------------------------------------------------------------

def _euler() -> np.ndarray:
    a, b, g = (math.radians(v) for v in (50.0, 15.0, -90.0))
    turn = lambda p: np.array([[math.cos(p), math.sin(p), 0.0], [-math.sin(p), math.cos(p), 0.0],
                               [0.0, 0.0, 1.0]])
    tilt = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(b), math.sin(b)],
                     [0.0, -math.sin(b), math.cos(b)]])
    return turn(g) @ tilt @ turn(a)


def _xyz(lon, lat):
    lo, la = np.deg2rad(np.asarray(lon, dtype=np.float64)), np.deg2rad(np.asarray(lat, dtype=np.float64))
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def _lonlat(v):
    return (np.rad2deg(np.arctan2(v[..., 1], v[..., 0])),
            np.rad2deg(np.arcsin(np.clip(v[..., 2], -1.0, 1.0))))


def to_geographic(lon_r, lat_r):
    """Geographic ``(lon, lat)`` of the rotated-frame coordinates."""
    return _lonlat(_xyz(lon_r, lat_r) @ _euler())


def to_rotated(lon, lat):
    """Rotated-frame ``(lon, lat)`` of the geographic coordinates."""
    return _lonlat(_xyz(lon, lat) @ _euler().T)


def _vectors_to_geographic(u, v, lon_r, lat_r):
    """East and north components on the geographic sphere of a rotated-frame vector."""
    def basis(lon, lat):
        lo, la = np.deg2rad(lon), np.deg2rad(lat)
        east = np.stack([-np.sin(lo), np.cos(lo), np.zeros_like(lo)], axis=-1)
        north = np.stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)], axis=-1)
        return east, north

    east_r, north_r = basis(np.asarray(lon_r), np.asarray(lat_r))
    east, north = basis(*to_geographic(lon_r, lat_r))
    vec = (u[..., None] * east_r + v[..., None] * north_r) @ _euler()
    return (vec * east).sum(axis=-1), (vec * north).sum(axis=-1)


# ---------------------------------------------------------------------------
# mesh and files
# ---------------------------------------------------------------------------

class Strip(NamedTuple):
    """A written mesh: its path and the grid-frame coordinates (m) the fields are given in."""

    path: Path
    x: np.ndarray            # node coordinates, m
    y: np.ndarray
    tri: np.ndarray          # (E, 3), 0-based
    levels: Optional[np.ndarray]
    rotated: bool


def strip_mesh(tmp, *, x_km: Tuple[float, float] = (0.0, 1200.0), dx_km: float = 2.0,
               rows_km: Sequence[float] = ROWS, levels: Optional[Sequence[float]] = None,
               bed: Optional[Value] = None, rotated: bool = False) -> Strip:
    """``<tmp>/mesh/fesom.mesh.diag.nc``: node columns every ``dx_km`` over ``x_km``, node rows
    at ``rows_km``, each cell split from its south-west to its north-east corner.

    ``levels`` are the interfaces (m, positive down, first 0) of a 3-D run; ``bed`` the depth
    of the nodes (m, a number or ``f(x, y)``; default the deepest level).  ``rotated``: the
    grid is regular in the rotated frame and the file holds its geographic coordinates (the
    run then sets ``mesh.rotation: fesom2``)."""
    from tests._fesom2_synth import write_meshdiag
    nx = int(round((x_km[1] - x_km[0]) / dx_km)) + 1
    xs = (x_km[0] + dx_km * np.arange(nx)) * KM
    ys = np.asarray(rows_km, dtype=np.float64) * KM
    gx, gy = np.meshgrid(xs, ys)
    x, y = gx.ravel(), gy.ravel()
    sw = (np.arange(ys.size - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).ravel()
    tri = np.concatenate([np.stack([sw, sw + 1, sw + nx + 1], axis=1),
                          np.stack([sw, sw + nx + 1, sw + nx], axis=1)])
    lon, lat = x / M, y / M
    if rotated:
        lon, lat = to_geographic(lon, lat)
    lev = np.asarray(levels if levels is not None else (0.0, 10.0, 100.0), dtype=np.float64)
    depth = lev[-1] if bed is None else (bed(x, y) if callable(bed) else bed)
    folder = Path(tmp) / "mesh"
    folder.mkdir(parents=True, exist_ok=True)
    path = write_meshdiag(folder / "fesom.mesh.diag.nc", "ugrid",
                          geometry=(lon, lat, (tri + 1).astype(np.int32)), zbar=-lev,
                          zbar_n_bottom=-np.broadcast_to(np.asarray(depth, dtype=np.float64),
                                                         x.shape))
    return Strip(path, x, y, tri, None if levels is None else lev, rotated)


def daily(n: int, first: float = 0.0) -> np.ndarray:
    """``n`` daily record times (s since the epoch) from day ``first``."""
    return (np.arange(n, dtype=np.float64) + first) * DAY


def _rows(value: Value, times, x, y) -> np.ndarray:
    out = np.empty((len(times), x.size))
    for k, t in enumerate(times):
        out[k] = value(float(t), x, y) if callable(value) else value
    return out


def _velocity(strip: Strip, times, u: Value, v: Value, x, y):
    ur, vr = _rows(u, times, x, y), _rows(v, times, x, y)
    if strip.rotated:
        ur, vr = _vectors_to_geographic(ur, vr, x / M, y / M)
    return ur, vr


def _write(path: Path, times, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    attrs = {"units": f"seconds since {EPOCH}", "calendar": "standard"}
    xr.Dataset(data, coords={"time": ("time", np.asarray(times, dtype=np.float64), attrs)}
               ).to_netcdf(path)
    return path


def ocean_file(path, strip: Strip, times, u: Value, v: Value = 0.0, w: float = 0.0, *,
               layout: str = "node") -> Path:
    """The run's primary field: 2-D ``u``, ``v`` on the nodes (``layout='elem'``: on the
    elements); on a mesh with levels ``unod``, ``vnod`` (the same in every layer), ``w``
    (``w`` m/s positive DOWN here, written positive up as FESOM2 does) and ``ssh`` = 0."""
    x, y = strip.x, strip.y
    if layout == "elem":
        x, y = x[strip.tri].mean(axis=1), y[strip.tri].mean(axis=1)
    uu, vv = _velocity(strip, times, u, v, x, y)
    if strip.levels is None:
        space = "nod2" if layout == "node" else "elem"
        return _write(Path(path), times, {"u": (("time", space), uu), "v": (("time", space), vv)})
    k = strip.levels.size
    layers = lambda a: np.repeat(a[:, None, :], k - 1, axis=1)
    return _write(Path(path), times, {
        "unod": (("time", "nz1", "nod2"), layers(uu)), "vnod": (("time", "nz1", "nod2"), layers(vv)),
        "w": (("time", "nz", "nod2"), np.full((len(times), k, x.size), -float(w))),
        "ssh": (("time", "nod2"), np.zeros((len(times), x.size)))})


def ice_file(path, strip: Strip, times, u: Value, conc: Value, v: Value = 0.0, *,
             thickness: Optional[Value] = None, volume: Optional[Value] = None) -> Path:
    """The ice stream on the nodes: ``uice``, ``vice``, ``a_ice`` and, when given, ``h_ice``
    (thickness, m) and ``m_ice`` (volume per area, m)."""
    uu, vv = _velocity(strip, times, u, v, strip.x, strip.y)
    data = {"uice": (("time", "nod2"), uu), "vice": (("time", "nod2"), vv)}
    for name, value in (("a_ice", conc), ("h_ice", thickness), ("m_ice", volume)):
        if value is not None:
            data[name] = (("time", "nod2"), _rows(value, times, strip.x, strip.y))
    return _write(Path(path), times, data)


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------

def _merge(doc: Dict[str, Any], more: Mapping[str, Any]) -> None:
    for key, value in more.items():
        if isinstance(value, Mapping) and isinstance(doc.get(key), dict):
            _merge(doc[key], value)
        else:
            doc[key] = value


def strip_case(tmp, *, x0: Union[float, Sequence[Sequence[float]]], n_steps: int,
               ocean_u: Value = 0.0, ocean_v: Value = 0.0, ocean_w: float = 0.0,
               ice_u: Value = 0.0, ice_v: Value = 0.0, conc: Value = 0.0,
               thickness: Optional[Value] = None, volume: Optional[Value] = None,
               times: Optional[Sequence[float]] = None,
               ice_times: Optional[Sequence[float]] = None,
               clock: Optional[Mapping[str, Any]] = None,
               ice_clock: Optional[Mapping[str, Any]] = None,
               module: Optional[Mapping[str, Any]] = None, sea_ice: bool = True,
               dt: float = 6 * HOUR, time_dir: int = 1, start: Optional[int] = None,
               integrator: str = "rk2", layout: str = "node", uv_interp: Optional[str] = None,
               kh: float = 0.0, mesh: Optional[Mapping[str, Any]] = None,
               streams: Optional[Mapping[str, Any]] = None,
               modules: Optional[Mapping[str, Any]] = None,
               sections: Optional[Mapping[str, Any]] = None) -> Path:
    """Write one run below ``tmp`` and return the path of its ``config.yaml``.

    Parameters
    ----------
    x0 : float or rows
        The seed's ``x`` in km (``y = 0``), or rows ``(x km, y km[, z m[, release s]])``, all
        of one length, in the grid's frame.
    ocean_u, ocean_v, ocean_w, ice_u, ice_v, conc, thickness, volume
        The fields (module docstring); ``ocean_w`` a number, m/s positive down, 3-D only.
    times, ice_times : seconds since the epoch
        The records (default: daily, one more than the run needs; ``ice_times`` as ``times``).
    clock, ice_clock : dict
        The time options of ``data`` and of the stream (default ``time_averaging: instant``).
    module : dict
        Keys of ``modules.sea_ice`` beside ``mode: two_state`` and ``stream: ice``;
        ``sea_ice=False`` leaves the module and its stream out.
    start : int
        ``time.start_time_idx`` (default the first record, backward the last).
    layout, uv_interp
        ``node`` with ``barycentric`` (default) or ``elem`` with ``edge_leastsq``.
    kh : float
        Uniform horizontal diffusivity (m2/s); 0: no diffusion section.
    mesh : dict
        Arguments of :func:`strip_mesh`; with ``levels`` the run is 3-D.
    streams, modules : dict
        Further ``data.aux_streams`` entries and ``modules`` sections.
    sections : dict
        Merged into the YAML document last (``statistics``, ``time``, ``numerics`` ...).
    """
    import yaml
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    strip = strip_mesh(tmp, **dict(mesh or {}))
    if times is None:
        times = daily(int(math.ceil(n_steps * dt / DAY)) + 1)
    ocean = ocean_file(tmp / "ocean.nc", strip, times, ocean_u, ocean_v, ocean_w, layout=layout)
    rows = [(float(x0), 0.0)] if np.ndim(x0) == 0 else [tuple(r) for r in x0]
    lines = []
    for row in rows:
        lon, lat = row[0] * KM / M, row[1] * KM / M
        if strip.rotated:
            lon, lat = to_geographic(lon, lat)
        lines.append(" ".join(repr(float(v)) for v in (lon, lat, *row[2:])))
    (tmp / "seeds.dat").write_text("\n".join(lines) + "\n")

    three_d = strip.levels is not None
    mode: Dict[str, Any] = {"Fdrift2D": not three_d, "Fdrift3D": three_d,
                            "time_dir": float(time_dir), "track_failure_reason": True}
    mode.update({"var_u": "unod", "var_v": "vnod", "var_w": "w", "var_eta": "ssh"} if three_d
                else {"var_u": "u", "var_v": "v"})
    numerics: Dict[str, Any] = {
        "integrator": integrator, "dt": float(dt), "temporal_interp": True, "output_freq": 1,
        "uv_interp": uv_interp or ("barycentric" if layout == "node" else "edge_leastsq")}
    if three_d:
        numerics["w_interp"] = "barycentric"
    if kh:
        numerics["diffusion"] = {"enabled": True, "scheme": "uniform", "kh_zonal": float(kh),
                                 "kh_meridional": float(kh), "seed": 7}
    data: Dict[str, Any] = {"ncinput": str(ocean), "inicloud": str(tmp / "seeds.dat"),
                            "output_path": str(tmp / "out.nc"),
                            **dict(clock or {"time_averaging": "instant"})}
    aux = dict(streams or {})
    mods = dict(modules or {})
    if sea_ice:
        ice = ice_file(tmp / "ice.nc", strip, times if ice_times is None else ice_times, ice_u,
                       conc, ice_v, thickness=thickness, volume=volume)
        roles = {"u": "uice", "v": "vice", "conc": "a_ice"}
        roles.update({k: n for k, n, f in (("thickness", "h_ice", thickness),
                                           ("volume", "m_ice", volume)) if f is not None})
        aux["ice"] = {"reader": "fesom2", "path": str(ice), "variables": roles,
                      **dict(ice_clock or {"time_averaging": "instant"})}
        mods["sea_ice"] = {"mode": "two_state", "stream": "ice", **dict(module or {})}
    if aux:
        data["aux_streams"] = aux
    first = start if start is not None else (0 if time_dir > 0 else len(times) - 1)
    doc: Dict[str, Any] = {
        "mesh": {"type": "fesom2", "meshpath": str(strip.path)}, "data": data, "mode": mode,
        "numerics": numerics, "time": {"start_time_idx": int(first), "n_steps": int(n_steps)}}
    if strip.rotated:
        doc["mesh"]["rotation"] = "fesom2"
    if mods:
        doc["modules"] = mods
    _merge(doc, sections or {})
    path = tmp / "config.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


class Run:
    """The outputs of one run: ``t`` every variable of the trajectory store (``out.nc``, else
    ``out.zarr``), ``attrs`` its global attributes, ``log`` the standard output, ``folder``.

    ``x_km``, ``y_km`` (positions along the strip), ``status``, ``reason`` and ``state``
    (:func:`ice_state`) are ``(trajectory, record)``; record ``n - 1`` is the end of step
    ``n``."""

    def __init__(self, folder: Path, log: str = ""):
        self.folder, self.log = Path(folder), log
        nc = self.folder / "out.nc"
        with (xr.open_dataset(nc, decode_times=False) if nc.exists() else
              xr.open_zarr(self.folder / "out.zarr", decode_times=False, consolidated=False)) as ds:
            self.t = {k: np.asarray(ds[k].values) for k in ds.variables}
            self.attrs = dict(ds.attrs)
        self.x_km, self.y_km = self.t["lon"] * M / KM, self.t["lat"] * M / KM
        self.status, self.reason = self.t["status"], self.t["failure_reason"]
        self.state = ice_state(self.status, self.reason)

    def events(self, p: int = 0, first: int = WATER) -> List[Tuple[str, int]]:
        """``("in" | "out", step)`` of every change of the ice state of particle ``p`` between
        water and ice, from the written statuses; ``first`` the state before step 1."""
        out, before = [], first
        for n, s in enumerate(self.state[p], start=1):
            if s != before and OTHER not in (s, before):
                out.append(("in" if s == ICE else "out", n))
            before = s
        return out

    def total(self, name: str) -> int:
        """The sum of a per-particle count over the particles."""
        return int(self.t[name].sum(dtype=np.int64))

    def statistics(self):
        """The statistics store of the run."""
        from kelp.statistics.read import open_statistics
        return open_statistics(str(self.folder / "out_stats.zarr"))


def run(cfg) -> Run:
    """Run the configuration through ``run_tracking``."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    out = io.StringIO()
    with warnings.catch_warnings(), redirect_stdout(out):
        warnings.simplefilter("ignore")
        run_tracking(load_config(str(cfg)))
    return Run(Path(cfg).parent, out.getvalue())


# ---------------------------------------------------------------------------
# the worlds
# ---------------------------------------------------------------------------

def edge_a(t: float) -> float:
    """World A's ice edge (m): ``300 + 10 d`` km to day 30, then ``1500 - 30 d`` km."""
    d = t / DAY
    return (300.0 + 10.0 * d if d <= 30.0 else 1500.0 - 30.0 * d) * KM


def edge_b(t: float) -> float:
    """World B's ice edge (m): 515 km on even days, 485 km on odd days, linear between."""
    k = math.floor(t / DAY)
    a = t / DAY - k
    e0, e1 = (515.0, 485.0) if k % 2 == 0 else (485.0, 515.0)
    return ((1.0 - a) * e0 + a * e1) * KM


def ramp(edge: Callable[[float], float]) -> Callable[..., Any]:
    """The concentration ``clip(0.5 + (edge(t) - x) / 400 km, 0, 1)``."""
    return lambda t, x, y=0.0: np.clip(0.5 + (edge(t) - x) / (400.0 * KM), 0.0, 1.0)


def world_a(**over) -> Dict[str, Any]:
    """The moving ice edge: ocean +0.05 m/s, ice -0.10 m/s, :func:`edge_a`; RK2, 240 steps of
    6 h from day 0, daily records to day 60; the strip is 0-1200 km."""
    kw: Dict[str, Any] = dict(x0=400.0, n_steps=240, ocean_u=0.05, ice_u=-0.10, conc=ramp(edge_a),
                              times=daily(61))
    kw.update(over)
    return kw


def world_b(**over) -> Dict[str, Any]:
    """The zig-zag edge over a particle at rest at 541 km: ``A >= 0.40`` at the step ends
    ``Y N N N N N Y Y`` of every two days; as :func:`world_a` else."""
    kw = world_a(x0=541.0, ocean_u=0.0, ice_u=0.0, conc=ramp(edge_b))
    kw.update(over)
    return kw


def hashed_seeds(n: int, x_km: Tuple[float, float], y_km: Tuple[float, float], *, key: int,
                 salt: int, draws: Tuple[int, int]) -> List[Tuple[float, float]]:
    """``n`` rows ``(x km, y km)`` spread over the box by a counter hash, so a run and the
    reference model start from the same positions: the uniform number of particle ``i`` is a
    chain of splitmix64 over ``(key, salt, i, 0, draw)``, ``draws`` those of ``x`` and ``y``."""
    mask = (1 << 64) - 1

    def u01(i, draw):
        h = key
        for k in (salt, i, 0, draw):
            v = ((h ^ k) + 0x9E3779B97F4A7C15) & mask
            v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & mask
            v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & mask
            h = v ^ (v >> 31)
        return (h >> 11) * 2.0 ** -53

    return [(x_km[0] + (x_km[1] - x_km[0]) * u01(i, draws[0]),
             y_km[0] + (y_km[1] - y_km[0]) * u01(i, draws[1])) for i in range(n)]


def pure_case(tmp, *, u: Value, conc: Value, thickness: Optional[Value] = None,
              volume: Optional[Value] = None, module: Optional[Mapping[str, Any]] = None,
              **kw) -> Path:
    """A run in ``mode: pure``: the ice is the run's primary field (``uice``, ``vice``,
    ``a_ice`` and, when given, ``h_ice`` or ``m_ice``), no stream.  ``module``: further keys of
    ``modules.sea_ice``; ``kw``: arguments of :func:`strip_case` (``x0``, ``n_steps``,
    ``times`` ...)."""
    names = {"thickness_var": "h_ice"} if thickness is not None else {}
    names.update({"volume_var": "m_ice"} if volume is not None else {})
    kw.setdefault("times", daily(int(math.ceil(kw["n_steps"] * kw.get("dt", 6 * HOUR) / DAY)) + 1))
    sections = {"mode": {"var_u": "uice", "var_v": "vice"}}
    _merge(sections, kw.pop("sections", None) or {})
    cfg = strip_case(tmp, sea_ice=False, sections=sections, modules={"sea_ice": {
        "mode": "pure", "conc_var": "a_ice", **names, **dict(module or {})}}, **kw)
    ice_file(Path(tmp) / "ocean.nc", strip_mesh(tmp, **dict(kw.get("mesh") or {})), kw["times"], u,
             conc, thickness=thickness, volume=volume)
    return cfg


def by_day(values: Sequence[float]) -> Callable[..., float]:
    """A field uniform in space with ``values[d]`` at day ``d``."""
    return lambda t, x, y=0.0: float(values[int(round(t / DAY))])


def world_g(ice_u: Sequence[float], conc: Sequence[float], **over) -> Dict[str, Any]:
    """Uniform fields given by day (:func:`by_day`), the ocean at rest, one particle at 100 km
    released in ice, daily steps of RK2; the strip is 0-300 km."""
    n = len(conc)
    kw: Dict[str, Any] = dict(x0=100.0, n_steps=n - 1, ice_u=by_day(ice_u), conc=by_day(conc),
                              times=daily(n), dt=DAY, mesh={"x_km": (0.0, 300.0)})
    kw.update(over)
    kw["module"] = {"initial_state": "ice", "counts": True, **dict(over.get("module") or {})}
    return kw


# ---------------------------------------------------------------------------
# the reference
# ---------------------------------------------------------------------------

class Reference(NamedTuple):
    """The result of :func:`reference`: per step the position (m) and the state, the events
    ``("in" | "out", step)`` and the deferred entries and releases."""

    x: np.ndarray
    state: np.ndarray
    events: List[Tuple[str, int]]
    deferred_in: int
    deferred_out: int


def reference(conc: Callable[[float, float], float], *, x0: float, u_ocean: float, u_ice: float,
              n_steps: int, dt: float = 6 * HOUR, t0: float = 0.0, time_dir: int = 1,
              a_in: float = 0.40, a_out: float = 0.15, n_in: int = 1, n_out: int = 1,
              res_water: int = 1, res_ice: int = 1, state: int = WATER) -> Reference:
    """One particle from ``x0`` (m) under uniform velocities: it moves with its state's
    velocity for a whole step; at the step end the concentration ``conc(t, x)`` is compared
    with the thresholds, a wanted switch waits for the streak and then for the residence
    (counted in step ends since the last switch)."""
    x, res, s_in, s_out = float(x0), 0, 0, 0
    xs, states, events, deferred = [], [], [], [0, 0]
    for n in range(1, n_steps + 1):
        res += 1
        x += time_dir * (u_ice if state == ICE else u_ocean) * dt
        a = float(conc(t0 + time_dir * n * dt, x))
        s_in = s_in + 1 if state == WATER and a >= a_in else 0
        s_out = s_out + 1 if state == ICE and not a >= a_out else 0
        if state == WATER and s_in >= n_in:
            if res >= res_water:
                state, res, s_in = ICE, 0, 0
                events.append(("in", n))
            else:
                deferred[0] += 1
        elif state == ICE and s_out >= n_out:
            if res >= res_ice:
                state, res, s_out = WATER, 0, 0
                events.append(("out", n))
            else:
                deferred[1] += 1
        xs.append(x)
        states.append(state)
    return Reference(np.asarray(xs), np.asarray(states), events, deferred[0], deferred[1])
