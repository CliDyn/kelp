"""Reference runs of the exact Arakawa C-grid path (``mesh.nemo_grid: cgrid``).

Each case writes a small synthetic NEMO experiment (mesh file, grid_T / grid_U
/ grid_V files, seeds, YAML), runs it through the public entry points
(``load_config``, ``run_tracking``, ``load_trajectories``, ``open_statistics``,
``FlowSampler``) and returns everything it wrote as arrays.
``tests/test_golden_cgrid_runs.py`` re-runs every case and compares it with the
stored ``tests/data/golden_cgrid/<case>.npz``.

The file imports nothing private and nothing from the other NEMO tests: the
grids, the copies at the seam and the fold, the partial-step thicknesses and
the face velocities are built here, from the format rules, so that a mistake
in the reader cannot cancel against the same mistake in the files.

Grids (all fields random but seeded, every column with its own depth):

* ``box``: 0.1-degree cells in a closed basin with islands;
* ``crop``: the same without its outer rows and columns; water reaches the
  raster edges, which are open;
* ``fold``: an elliptic (tripolar-like) raster closed by the east-west seam and
  a T- or F-point-pivot north fold, written with or without the halo.

Faces that the land mask closes hold NaN or non-zero values in the files.

What a case returns: every variable of :func:`kelp.writers.load_trajectories`,
``attr__<name>`` (global) and ``attr__<variable>__<name>`` as 0-d strings, and
with statistics ``stats__<item>__<variable>``, ``rows__<item>__<column>``,
``table__<item>__<variable>`` and ``statsattr__<name>``.  Attributes that hold a
path, a run record or the version are left out (:data:`SKIP_ATTRS`).

**Regenerate** only for a change that is MEANT to move existing runs, with one
command from the repository root (it replaces every file of the directory,
``ENV.json`` of ``tests/_bitwise.py`` included)::

    python tests/_gen_golden_cgrid.py --write tests/data/golden_cgrid
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

if __name__ == "__main__":
    # this checkout's kelp and the thread cap of tests/conftest.py, before
    # numba loads; imported by pytest, this module changes neither
    _ROOT = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(_ROOT / "src"), str(_ROOT)]
    os.environ.setdefault("NUMBA_NUM_THREADS",
                          str(min(8, os.cpu_count() or 8)))

import numpy as np  # noqa: E402

#: metres per degree of latitude (the integrators' plane)
M = 111120.0
#: thicknesses of the reference layers (m) and the interfaces
E3 = np.array([10.0, 15.0, 22.0, 30.0, 45.0])
ZW = np.r_[0.0, np.cumsum(E3)]
K = E3.size
#: step, record interval (s) and steps of a run: 5 records, 3 steps in each interval
DT, DT_FILE, N_STEPS = 3600, 10800, 12
#: attributes left out of the reference: paths, run records, the version
SKIP_ATTRS = ("kelp_version", "kelp_run_record", "config_yaml", "statistics_store")

OFFSET = {"T": (0, 0), "U": (0, 1), "V": (1, 0), "F": (1, 1)}   # (y, x) in half cells


# ---------------------------------------------------------------------------
# grids
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Raster:
    """One grid in the form with all copies (halo columns, halo row) present."""
    flon: np.ndarray                 # F points (ny, nx)
    flat: np.ndarray
    tlon: np.ndarray                 # T points
    tlat: np.ndarray
    fold: Optional[str]              # None, "T", "F"
    halo: bool                       # the files carry the halo
    e2u: np.ndarray                  # face widths, cell sizes (m)
    e1v: np.ndarray
    e1t: np.ndarray
    nlev: np.ndarray                 # wet levels (0 = land)
    e3t: np.ndarray                  # thicknesses (K, ny, nx)
    e3u: np.ndarray
    e3v: np.ndarray

    @property
    def wet(self) -> np.ndarray:
        return self.nlev > 0

    @property
    def own(self) -> np.ndarray:
        """Points that are a cell of their own: no copy, no first row / column."""
        jj, ii = np.mgrid[0:self.nlev.shape[0], 0:self.nlev.shape[1]]
        cell = (jj >= 1) & (ii >= 1)
        if self.fold:
            cj, ci, _, _ = _copies(self.nlev.shape, "T", self.fold)
            cell &= (cj == jj) & (ci == ii)
        return cell

    def strip(self, a: np.ndarray) -> np.ndarray:
        """The raster as the files hold it."""
        return a if self.fold is None or self.halo else a[..., :-1, 1:-1]


def _copies(shape, kind: str, fold: str):
    """Source point ``(j, i)``, vector sign and self-image flag of every point.

    On the lattice of half cells a point sits at ``(2 j + oy, 2 i + ox)``; the
    fold turns the plane by 180 degrees about a T point (T pivot) or an F point
    (F pivot) of the last real row ``ny - 2``."""
    ny, nx = shape
    ni, f = nx - 2, int(fold == "F")
    oy, ox = OFFSET[kind]
    yc, xc = 2 * (ny - 2) + f, 2 + ni - f
    jj, ii = np.mgrid[0:ny, 0:nx]
    ii = 1 + (ii - 1) % ni
    mj, mi = yc - jj - oy, 1 + (xc - ii - ox - 1) % ni
    y2 = 2 * jj + oy
    turn = (y2 > yc) | ((y2 == yc) & (mi < ii))
    return (np.where(turn, mj, jj), np.where(turn, mi, ii),
            np.where(turn, -1.0, 1.0), (mj == jj) & (mi == ii))


def _fill(a, kind: str, fold: Optional[str], *, vector: bool = False) -> np.ndarray:
    """``a`` with every seam and fold copy written from its source point."""
    if fold is None:
        return a
    cj, ci, sign, _ = _copies(a.shape[-2:], kind, fold)
    out = a[..., cj, ci]
    return out * sign if vector else out


def _edges(flon, flat):
    """East and north components (m) of the west-to-east cell edges (north
    faces) and of the south-to-north ones (east faces); row / column 0 NaN."""
    def vec(axis):
        d = np.full((2,) + flon.shape, np.nan)
        hi = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
        lo = (slice(-1), slice(None)) if axis == 0 else (slice(None), slice(-1))
        mid = np.deg2rad(0.5 * (flat[hi] + flat[lo]))
        d[(0,) + hi] = ((flon[hi] - flon[lo] + 180.0) % 360.0 - 180.0) * np.cos(mid) * M
        d[(1,) + hi] = (flat[hi] - flat[lo]) * M
        return d
    return vec(1), vec(0)


def _finish(flon, flat, tlon, tlat, wet, rng, *, fold=None, halo=True,
            shallow=False) -> Raster:
    """Widths, cell sizes, depths and thicknesses of a grid.

    Widths and cell sizes differ by a few per cent from the plane lengths, so
    that one taken from a neighbour, or not used at all, shows.  ``shallow``:
    every third column is one thin level deep."""
    ny, nx = flon.shape
    fill = lambda a, kind: _fill(a, kind, fold)
    e_n, e_e = _edges(flon, flat)                              # north faces, east faces
    wide = lambda e: np.hypot(*e) * (1.0 + 0.04 * rng.random((ny, nx)))
    e2u, e1v = fill(wide(e_e), "U"), fill(wide(e_n), "V")
    size = np.sqrt(np.nan_to_num(np.hypot(*e_n) * np.hypot(*e_e), nan=1e8))
    e1t = fill(np.maximum(size, 1e3) * (1.0 + 0.04 * rng.random((ny, nx))), "T")
    nlev = rng.integers(1, K + 1, (ny, nx))
    if shallow:
        nlev[rng.random((ny, nx)) < 0.33] = 1
    nlev = fill(np.where(wet, nlev, 0), "T")
    part = fill(0.2 + 0.7 * rng.random((ny, nx)), "T")         # share of the bottom layer in water
    lev = np.arange(K)[:, None, None]
    e3t = np.where(lev == nlev - 1, part, 1.0) * E3[:, None, None]
    e3u, e3v = e3t.copy(), e3t.copy()                          # the smaller of the two cells
    e3u[:, :, :-1] = np.minimum(e3t[:, :, :-1], e3t[:, :, 1:])
    e3v[:, :-1] = np.minimum(e3t[:, :-1], e3t[:, 1:])
    return Raster(flon, flat, tlon, tlat, fold, halo, e2u, e1v, e1t, nlev,
                  e3t, fill(e3u, "U"), fill(e3v, "V"))


def _box(rng, *, ny=11, nx=13, theta=0.0, lat0=0.0, lon0=0.0, shallow=False,
         crop=False) -> Raster:
    """Closed basin (land on the outer rows and columns, some islands) of
    0.1-degree cells turned by ``theta`` degrees; ``crop``: without the land
    margin, so that water reaches the raster edges."""
    th, d = np.deg2rad(theta), 0.1

    def pos(jj, ii):
        x, y = d * (ii - 0.5 * nx), d * (jj - 0.5 * ny)
        lat = lat0 + x * np.sin(th) + y * np.cos(th)
        lon = lon0 + (x * np.cos(th) - y * np.sin(th)) / np.cos(np.deg2rad(lat0))
        return (lon + 180.0) % 360.0 - 180.0, lat
    jj, ii = np.mgrid[0:ny, 0:nx].astype(float)
    wet = rng.random((ny, nx)) > (0.08 if crop else 0.15)
    if not crop:
        wet[[0, -1]] = False
        wet[:, [0, 1, -1]] = False
    else:                        # land in a column that is no cell closes the faces of the next
        wet[3:6, 1], wet[3:6, 2] = False, True
    r = _finish(*pos(jj, ii), *pos(jj - 0.5, ii - 0.5), wet, rng, shallow=shallow)
    if not crop:
        return r
    cut = {k: getattr(r, k)[..., 1:-1, 1:-1] for k in Raster.__dataclass_fields__
           if isinstance(getattr(r, k), np.ndarray)}
    return replace(r, **cut)


def _fold_grid(rng, fold: str, halo: bool, *, lon0=0.0) -> Raster:
    """Elliptic raster of 24 columns: rows are ellipses around the segment
    between the two poles ``lon0 +- 1`` on the equator; the fold closes the
    segment, the seam the axis west of it."""
    ny, ni, dmu, f = 11, 24, 0.15, int(fold == "F")
    jj, ii = np.mgrid[0:ny, 0:ni + 2]
    xy = {}
    for kind in "TF":
        oy, ox = OFFSET[kind]
        mu = 0.5 * dmu * (2 * (ny - 2) + f - 2 * jj - oy)
        nu = np.pi * (2 * ii + ox - (2 + ni - f)) / ni
        xy[kind] = (_fill((lon0 + np.cosh(mu) * np.cos(nu) + 180.0) % 360.0 - 180.0, kind, fold),
                    _fill(np.sinh(mu) * np.sin(nu), kind, fold))
    wet = rng.random(jj.shape) > 0.12
    pole = _copies(jj.shape, fold, fold)[3]                    # cells at a pole are land
    wet &= ~pole
    if fold == "F":
        wet[:, 1:] &= ~pole[:, :-1]
    return _finish(*xy["F"], *xy["T"], _fill(wet, "T", fold), rng, fold=fold, halo=halo)


# ---------------------------------------------------------------------------
# fields and files
# ---------------------------------------------------------------------------

def _velocities(r: Raster, rng, flow, noise, n_rec, levels):
    """Face velocities ``(record, level, ny, nx)``: a geographic flow ``(east,
    north)`` that changes with time and depth, plus noise on every face."""
    ny, nx = r.nlev.shape
    e_n, e_e = _edges(r.flon, r.flat)
    amp = (1.0 + 0.5 * np.sin(1.3 * np.arange(n_rec)))[:, None] * (1.0 - 0.15 * np.arange(levels))
    out = []
    for kind, e, sign in (("U", e_e, 1.0), ("V", e_n, -1.0)):
        normal = np.nan_to_num(sign * (flow[0] * e[1] - flow[1] * e[0]) / np.hypot(*e))
        a = amp[..., None, None] * normal + noise * rng.normal(size=(n_rec, levels, ny, nx))
        out.append(_fill(a, kind, r.fold, vector=True))
    # no water on either side of the face: missing value, as in model output
    lev = np.arange(levels)[:, None, None]
    deep = np.maximum(r.nlev[:, :-1], r.nlev[:, 1:]), np.maximum(r.nlev[:-1], r.nlev[1:])
    out[0][:, :, :, :-1][:, lev >= deep[0]] = np.nan
    out[1][:, :, :-1][:, lev >= deep[1]] = np.nan
    return tuple(_fill(a, k, r.fold, vector=True) for a, k in zip(out, "UV"))


def _write_mesh(path: Path, r: Raster, *, three_d: bool, widths=True, partial=True,
                domain_cfg=False, attrs=None) -> None:
    import xarray as xr
    s, d2 = r.strip, ("y", "x")
    ds = {"nav_lon": (d2, s(r.tlon)), "nav_lat": (d2, s(r.tlat)),
          "glamf": (d2, s(r.flon)), "gphif": (d2, s(r.flat))}
    if widths:
        ds.update(e2u=(d2, s(r.e2u)), e1v=(d2, s(r.e1v)))
    if three_d:
        d3 = ("t", "z", "y", "x")
        ds.update(e3t_1d=(("z",), E3), e1t=(d2, s(r.e1t)), e2t=(d2, s(r.e1t)))
        if partial:
            ds.update({f"e3{k}_0": (d3, s(getattr(r, f"e3{k}"))[None]) for k in "tuv"})
    if domain_cfg:
        ds.update(bottom_level=(d2, s(r.nlev)), top_level=(d2, s(r.wet).astype("i4")))
    else:
        lev = np.arange(K if three_d else 1)[:, None, None]
        ds["tmask"] = (("t", "z", "y", "x"), s((lev < r.nlev).astype("i1"))[None])
    at = dict(attrs or {})
    if r.fold and not r.halo:
        at.update(Iperio=1, Jperio=0, NFold=1, NFtype=r.fold)
    xr.Dataset(ds, attrs=at).to_netcdf(path)


def _write_output(d: Path, r: Raster, u, v, theta, *, dt_file, split=False, ssh=False) -> dict:
    """grid_T / grid_U / grid_V files; returns the ``data`` keys that name them.
    ``split``: names without the grid token, two files per grid, found by a glob;
    ``ssh``: grid_T also holds a field without a depth axis."""
    import pandas as pd
    import xarray as xr
    s, n_rec = r.strip, u.shape[0]
    t = pd.date_range("2020-01-01", periods=n_rec, freq=f"{dt_file}s")
    fields = {"T": {"thetao": ("deptht", theta), "so": ("deptht", 35.0 + 0.1 * theta)},
              "U": {"uo": ("depthu", u)}, "V": {"vo": ("depthv", v)}}
    for g, dv in fields.items():
        ds = xr.Dataset({n: (("time_counter", z, "y", "x"), s(a)) for n, (z, a) in dv.items()},
                        coords={"time_counter": t})
        if ssh and g == "T":
            ds["zos"] = ("time_counter", "y", "x"), s(0.02 * theta[:, 0])
        if split:
            for part, sel in (("a", slice(0, 2)), ("b", slice(2, None))):
                ds.isel(time_counter=sel).to_netcdf(d / f"exp_{part}_{g.lower()}file.nc")
        else:
            ds.to_netcdf(d / f"EXP_grid_{g}.nc")
    if split:
        return {"ncinput": "exp_*_tfile.nc", "ncinput_u": "exp_*_ufile.nc",
                "ncinput_v": "exp_*_vfile.nc"}
    return {"ncinput": "EXP_grid_T.nc"}


# ---------------------------------------------------------------------------
# seeds
# ---------------------------------------------------------------------------

def _corners(r: Raster, j, i):
    """Longitudes and latitudes ``(4, n)`` of the corners SW, SE, NE, NW."""
    lon = np.stack([r.flon[j - 1, i - 1], r.flon[j - 1, i], r.flon[j, i], r.flon[j, i - 1]])
    lat = np.stack([r.flat[j - 1, i - 1], r.flat[j - 1, i], r.flat[j, i], r.flat[j, i - 1]])
    return lon[0] + (lon - lon[0] + 180.0) % 360.0 - 180.0, lat


def _neighbour_dry(r: Raster) -> np.ndarray:
    """Cells with land among their eight neighbours (raster neighbours)."""
    pad = np.pad(~r.wet, 1, mode="edge")
    ny, nx = r.wet.shape
    return np.any([pad[a:a + ny, b:b + nx] for a in range(3) for b in range(3)], axis=0)


def _seeds(r: Raster, rng, n: int, *, three_d: bool, porous=False, full=False,
           below=0) -> np.ndarray:
    """``n`` seeds ``(lon, lat[, z])``: a third in shore cells, a third at the
    raster edges, or half of it at the fold and half at the seam, three in dry
    cells beside the water and the rest anywhere in the water.  In 3-D every second one starts in the
    bottom cell of its column and the last ``below`` ones below its floor."""
    ny, nx = r.wet.shape
    jj, ii = np.mgrid[0:ny, 0:nx]
    cell = r.wet & r.own
    third = n // 3
    if r.fold:
        half = third // 2
        special = ((cell & (jj >= ny - 3), half),
                   (cell & ((ii == 1) | (ii == nx - 2)) & (jj >= 3), third - half))
    else:
        special = ((cell & ((jj <= 2) | (ii <= 2) | (jj >= ny - 2) | (ii >= nx - 2)), third),)
    dry = ~r.wet & r.own & _neighbour_dry(replace(r, nlev=(~r.wet).astype(int)))
    if r.fold:
        dry &= jj < ny - 3                                     # away from the poles
    pick = []
    for mask, m in ((cell & _neighbour_dry(r), third), *special,
                    (dry, 3), (cell, n - 2 * third - 3)):
        pick.append(rng.choice(np.flatnonzero(mask), m))
    j, i = np.divmod(np.concatenate(pick), nx)
    xi, eta = 0.05 + 0.9 * rng.random((2, n))
    lon, lat = _corners(r, j, i)
    w = np.stack([(1 - xi) * (1 - eta), xi * (1 - eta), xi * eta, (1 - xi) * eta])
    out = [((w * lon).sum(0) + 180.0) % 360.0 - 180.0, (w * lat).sum(0)]
    if three_d:
        nl = np.maximum(r.nlev[j, i], 1)
        k = np.where(np.arange(n) % 2 == 0, nl - 1, (nl * rng.random(n)).astype(int))
        if below:
            k[-below:] = nl[-below:] - 1
        thick = E3[k] if porous or full else np.where(r.wet[j, i], r.e3t[k, j, i], E3[k])
        z = ZW[k] + thick * (0.05 + 0.9 * rng.random(n))
        if below:
            z[-below:] = (ZW[k] + 1.02 * thick)[-below:]
        out.append(z)
    return np.stack(out, axis=1)


# ---------------------------------------------------------------------------
# running a case
# ---------------------------------------------------------------------------

def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in extra.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _config(d: Path, name: str, raw: dict) -> Path:
    import yaml
    path = d / f"{name}.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def _attr_text(v) -> np.ndarray:
    return np.array(str(v.tolist() if isinstance(v, (np.ndarray, np.generic)) else v))


def _read_trajectories(path: Path) -> Dict[str, np.ndarray]:
    import zarr
    from kelp.writers import load_trajectories
    out = dict(load_trajectories(str(path)))
    group = zarr.open_group(str(path), mode="r")
    for name, v in dict(group.attrs).items():
        if name not in SKIP_ATTRS:
            out[f"attr__{name}"] = _attr_text(v)
    for var in group.array_keys():
        for name, v in dict(group[var].attrs).items():
            out[f"attr__{var}__{name}"] = _attr_text(v)
    return out


def _read_statistics(path: Path) -> Dict[str, np.ndarray]:
    from kelp.statistics import open_statistics
    res = open_statistics(str(path))
    out = {}
    for item, ds in res.items.items():
        for name in ds.variables:
            out[f"stats__{item}__{name}"] = ds[name].values
    for name, a in res.table("_set").variables.items():
        out[f"table___set__{name}"] = a.values
    blocks = list(res.rows("sections"))
    for c in blocks[0]:
        out[f"rows__sections__{c}"] = np.concatenate([b[c] for b in blocks])
    out["statsattr__covered_steps"] = _attr_text(list(res.attrs["covered_steps"]))
    return out


def _run(path: Path) -> Dict[str, np.ndarray]:
    """Run the configuration file; the trajectories and the statistics."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    cfg = load_config(str(path))
    with contextlib.redirect_stdout(io.StringIO()):
        run_tracking(cfg)
    out = _read_trajectories(Path(cfg.data.output_path))
    if cfg.statistics is not None:
        out.update(_read_statistics(path.with_name(f"{path.stem}_stats.zarr")))
    return out


@dataclass(frozen=True)
class Setup:
    """The grid and the files of one case."""
    raster: Raster
    seeds: np.ndarray
    raw: dict                        # the YAML content
    three_d: bool
    porous: bool
    partial: bool


def _setup(d: Path, seed: int, grid: Callable, *, three_d=False, flow=(0.35, 0.8), noise=0.45,
           widths=True, partial=True, mesh_3d=None, domain_cfg=False, mesh_attrs=None,
           split=False, ssh=False, n=42, below=0, dt_file=DT_FILE, extra: Optional[dict] = None) -> Setup:
    """Write the files of a case below ``d`` and its configuration as a dict."""
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    r = grid(rng)
    mesh_3d = three_d if mesh_3d is None else mesh_3d
    levels = K if mesh_3d else 1
    n_rec = N_STEPS * DT // dt_file + 1
    u, v = _velocities(r, rng, flow, noise, n_rec, levels)
    lev = np.arange(levels)[:, None, None]
    theta = 20.0 - 3.0 * lev + rng.random((n_rec, levels) + r.wet.shape)
    theta = _fill(np.where(lev < r.nlev, theta, 0.0), "T", r.fold)
    _write_mesh(d / "mesh_mask.nc", r, three_d=mesh_3d, widths=widths, partial=partial,
                domain_cfg=domain_cfg, attrs=mesh_attrs)
    data = _write_output(d, r, u, v, theta, dt_file=dt_file, split=split, ssh=ssh)
    porous = (extra or {}).get("mesh", {}).get("nemo_partial_cells") == "porous"
    seeds = _seeds(r, rng, n, three_d=three_d, porous=porous, full=not partial, below=below)
    (d / "seeds.dat").write_text(
        "".join(" ".join(repr(float(c)) for c in s) + "\n" for s in seeds))
    raw = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d, "track_failure_reason": True},
           "numerics": {"dt": DT, "integrator": "rk4", "temporal_interp": True, "elem_search": "local",
                        "sample_interp": "nearest"},          # the rule of the stored runs
           "mesh": {"type": "nemo", "meshpath": "mesh_mask.nc", "nemo_grid": "cgrid"},
           "data": {**data, "inicloud": "seeds.dat", "output_path": "run.zarr",
                    "time_averaging": "instant"},
           "time": {"start_time_idx": 0, "n_steps": N_STEPS}}
    return Setup(r, seeds, _merge(raw, extra or {}), three_d, porous, partial)


SETUPS: Dict[str, Callable[[Path], Setup]] = {}
CASES: Dict[str, Callable[[Path], Dict[str, np.ndarray]]] = {}


def _case(name: str, seed: int, grid: Callable, run: Optional[Callable] = None, **kw) -> None:
    """Register a case: its files (``SETUPS``) and its run (``CASES``)."""
    SETUPS[name] = lambda d: _setup(d, seed, grid, **kw)

    def go(tmp_path: Path) -> Dict[str, np.ndarray]:
        s = SETUPS[name](Path(tmp_path))
        return (_run(_config(Path(tmp_path), "run", s.raw)) if run is None
                else run(Path(tmp_path), s))
    CASES[name] = go


# -- 2-D -------------------------------------------------------------------
_fold = lambda fold, halo, **kw: lambda rng: _fold_grid(rng, fold, halo, **kw)
_back = {"mode": {"time_dir": -1.0}}

_case("2d_box_rk4", 1, _box, extra={"numerics": {"uv_interp": "nemo_cgrid"}})
_case("2d_box_euler_back", 2, _box, dt_file=DT,                # one record per step
      extra=_merge(_back, {"numerics": {"integrator": "euler", "temporal_interp": False},
                           "time": {"start_time_idx": N_STEPS}}))
_case("2d_no_widths_rk2", 3, lambda rng: _box(rng, theta=20.0, lon0=180.0), widths=False,
      extra={"numerics": {"integrator": "rk2"}})
_case("2d_rotated", 4, lambda rng: _box(rng, theta=30.0, lat0=75.0),
      extra={"mesh": {"rotation": "fesom2"}})
_case("2d_open_crop", 5, lambda rng: _box(rng, crop=True), flow=(1.1, 0.7),
      mesh_attrs=dict(Iperio=1, NFold=1, NFtype="T"))
_case("2d_foldT_halo", 16, _fold("T", True))
_case("2d_foldT_nohalo", 7, _fold("T", False), extra={"mode": {"sample_vars": ["thetao"]}})
_case("2d_foldF_halo", 8, _fold("F", True))
_case("2d_foldF_nohalo", 9, _fold("F", False, lon0=180.0))
_case("2d_walk", 10, _fold("F", True), extra={"numerics": {"elem_search": "walk"}})
_case("2d_diffusion_uniform", 11, _box, extra={"numerics": {
    "integrator": "rk2", "diffusion": {"enabled": True, "scheme": "uniform", "kh_zonal": 900.0,
                                       "kh_meridional": 600.0, "seed": 42}}})
_case("2d_on_3d_mesh", 12, lambda rng: _box(rng, shallow=True), mesh_3d=True)


# -- 3-D -------------------------------------------------------------------
_case("3d_full_rk4", 21, _box, three_d=True, partial=False, domain_cfg=True, below=3)
_case("3d_zps_shrunk_rk4", 22, _box, three_d=True, below=3)
_case("3d_zps_porous_rk2", 23, _box, three_d=True, below=3,
      extra={"numerics": {"integrator": "rk2"}, "mesh": {"nemo_partial_cells": "porous"}})
_case("3d_zps_euler_back", 24, _box, three_d=True,
      extra=_merge(_back, {"numerics": {"integrator": "euler"},
                           "time": {"start_time_idx": N_STEPS * DT // DT_FILE}}))
_case("3d_foldT_zps", 25, _fold("T", True), three_d=True, flow=(0.2, 1.2))
_case("3d_foldF_zps", 26, _fold("F", False), three_d=True, flow=(0.2, 1.2))
_case("3d_open_crop", 27, lambda rng: _box(rng, crop=True), three_d=True, flow=(-0.9, -0.9),
      split=True)
_case("3d_float32", 28, _box, three_d=True, extra={"numerics": {"velocity_float32": True}})
_case("3d_sampled", 39, _fold("T", False), three_d=True, flow=(0.2, 1.2), below=3,
      extra={"mode": {"sample_vars": ["thetao", "so"]}})


_STATISTICS = {
    "variables": ["thetao"],
    "quantities": {"thetao": {"quantum": 0.001, "max": 50.0}, "w": {"quantum": 1e-6, "max": 0.1}},
    "grids": {"map": {"lonlat": {"lon": [-2.0, 2.0, 0.5], "lat": [-1.5, 1.5, 0.5]}}},
    "items": [
        {"name": "presence", "type": "counts", "by": ["cell"], "grid": "map"},
        {"name": "sections", "type": "crossings", "by": ["line", "direction"], "log": True,
         "lines": {"inline": [{"name": "fold", "coords": [[-0.9, 0.01], [0.9, 0.01]]},
                              {"name": "seam", "coords": [[-1.9, 0.01], [-1.02, 0.01]]}]}},
        {"name": "flow", "type": "sums", "by": ["cell"], "grid": "map",
         "quantities": ["u", "v", "w", "thetao"],
         "products": [["u", "v"], ["w", "thetao"]]}]}


def _assert_same(got: dict, want: dict, what: str) -> None:
    """Every array of two runs equal (dtype, shape, values); attributes aside."""
    arrays = lambda res: {k: np.asarray(v) for k, v in res.items()
                          if not k.startswith(("attr__", "statsattr__"))}
    a, b = arrays(got), arrays(want)
    if sorted(a) != sorted(b):
        raise RuntimeError(f"{what}: different variables {sorted(set(a) ^ set(b))}")
    for k in b:
        if a[k].dtype != b[k].dtype or not np.array_equal(
                a[k], b[k], equal_nan=b[k].dtype.kind == "f"):
            raise RuntimeError(f"{what}: {k} differs")


def _run_resumed(d: Path, s: Setup) -> Dict[str, np.ndarray]:
    """The run cut by a checkpoint after 5 and after 10 steps, each time
    continued from the restart file by a new call; its trajectories and its
    statistics must equal those of the uncut run."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    whole = _run(_config(d, "whole", _merge(s.raw, {"data": {"output_path": "whole.zarr"}})))
    path = _config(d, "run", _merge(s.raw, {"numerics": {"resume": "auto", "stop_every": 5}}))
    restart, stops, stamps = d / "run_stats_restart.nc", [], []
    for _ in range(3):
        cfg = load_config(str(path))
        with contextlib.redirect_stdout(io.StringIO()):
            stops.append([bool(rec.stopped_by_budget) for rec in run_tracking(cfg)])
        stamps.append(hashlib.sha256(restart.read_bytes()).digest())   # raises without a checkpoint
    if stops != [[True], [True], [False]] or len(set(stamps)) != 3:
        raise RuntimeError(f"the run was not cut twice: {stops}, checkpoints {stamps}")
    out = {**_read_trajectories(d / "run.zarr"), **_read_statistics(d / "run_stats.zarr")}
    _assert_same(out, whole, "resumed and uncut run")
    return out


_case("3d_statistics", 40, _fold("F", True), three_d=True, flow=(0.1, 1.2), n=54, extra={"statistics": _STATISTICS})
_case("3d_restart", 40, _fold("F", True), run=_run_resumed, three_d=True, flow=(0.1, 1.2), n=54,
      extra={"statistics": _STATISTICS})


_case("3d_surface_field", 41, _fold("F", True), three_d=True, flow=(0.1, 1.2), n=54, below=3, ssh=True,
      extra={"mode": {"sample_vars": ["thetao", "zos"]},
             "statistics": {
                 **_STATISTICS, "variables": ["thetao", "zos"],
                 "quantities": {**_STATISTICS["quantities"], "zos": {"quantum": 1e-4, "max": 1.0}},
                 "items": [*_STATISTICS["items"], {"name": "level", "type": "sums", "by": ["cell"],
                                                   "grid": "map", "quantities": ["zos"]}]}})


def _run_shared(d: Path, s: Setup) -> Dict[str, np.ndarray]:
    """Two runs with one shared snapshot cache: the first publishes, the second
    reads what the first published.  That it does read it is shown by a third
    run after every published number was changed: its trajectories differ."""
    cache = d / "cache"
    num = {"numerics": {"shared_fields_dir": str(cache), "shared_fields_generation": "g1"}}

    def go(tag):
        return _run(_config(d, tag, _merge(s.raw, _merge(
            num, {"data": {"output_path": f"{tag}.zarr"}}))))

    def published():
        return {p: (p.stat().st_ino, p.stat().st_mtime_ns) for p in cache.rglob("*.npy")}
    first = go("first")
    files = published()
    if not files:
        raise RuntimeError("the first run published nothing")
    out = go("second")
    if published() != files:
        raise RuntimeError("the second run wrote snapshots of its own")
    _assert_same(out, first, "publisher and reader of the shared cache")
    for p in files:
        a = np.load(p)
        if a.dtype.kind == "f":
            p.chmod(0o644)
            np.save(p, 1.25 * a)
    third = go("third")
    for k in ("lon", "thetao"):
        if np.array_equal(third[k], out[k], equal_nan=True):
            raise RuntimeError(f"{k} does not depend on the published snapshots")
    return out


_case("3d_prefetch", 31, _box, three_d=True,
      extra={"numerics": {"prefetch_size": 2}, "mode": {"sample_vars": ["thetao"]}})
# four records: a longer run removes the first one before the second run starts
_case("3d_shared", 31, _box, run=_run_shared, three_d=True, dt_file=4 * DT,
      extra={"mode": {"sample_vars": ["thetao"]}})


def _run_sampler(d: Path, s: Setup) -> Dict[str, np.ndarray]:
    """The velocity a run reads at 200 points, released at a record, between
    two records and late, and the depth of the floor there."""
    from kelp.statistics import FlowSampler
    lon, lat, z = s.seeds.T
    out = {"lon": lon, "lat": lat, "z": z}
    raw = {**s.raw, "time": {"start_date": "2020-01-01T00:00", "duration_days": 0.5}}
    with contextlib.redirect_stdout(io.StringIO()):
        sampler = FlowSampler(str(_config(d, "run", raw)))
        for sec in (0, 4 * DT, 11 * DT):
            out[f"u__{sec}"], out[f"v__{sec}"] = sampler.velocity(lon, lat, z, release_sec=sec)
        out["bed_depth"] = sampler.bed_depth(lon, lat)
        sampler.close()
    return out


_case("flow_sampler_3d", 32, _fold("T", False), run=_run_sampler, three_d=True, n=200, below=10)


# ---------------------------------------------------------------------------
# what a case exercises
# ---------------------------------------------------------------------------

def coverage(name: str, res: Dict[str, np.ndarray], tmp_path: Path) -> Dict[str, int]:
    """How many particles of the result ``res`` meet each feature of the grid.

    The positions are placed in the cells of the generator's own rasters, so
    the counts do not rest on the tracker.  ``fold``, ``seam``: crossed it;
    ``shore``: spent a step in a cell with land beside it; ``thin``: spent a
    step in a column of one level; ``dry``: released in a dry
    cell; ``left``: ended OUTSIDE (those of ``dry`` too); ``cells``: changed the cell; ``depths``:
    changed to a column of another depth; ``layers``: changed the layer;
    ``bottom``: entered the bottom layer of a column during the run;
    ``floor``: at or below the floor of its column."""
    s = SETUPS[name](Path(tmp_path))
    r, three_d = s.raster, "z" in res and s.three_d
    lon = np.column_stack([res["release_lon"], res["lon"]])
    lat = np.column_stack([res["release_lat"], res["lat"]])
    alive = np.column_stack([np.ones(len(lon), bool), res["status"] == 1])
    wrap = lambda d: (d + 180.0) % 360.0 - 180.0
    # containing cell: left of (or right of, on a left-handed cell) all sides
    jc, ic = np.nonzero(r.own)
    clon, clat = _corners(r, jc, ic)
    cell = np.full(lon.shape, -1)
    for p, t in zip(*np.nonzero(alive & np.isfinite(lon))):
        x, y = wrap(clon - lon[p, t]), clat - lat[p, t]
        side = x * np.roll(y, -1, 0) - np.roll(x, -1, 0) * y
        hit = np.flatnonzero((side >= -1e-12).all(0) | (side <= 1e-12).all(0))
        cell[p, t] = hit[0] if hit.size else -1
    nl = np.where(cell >= 0, r.nlev[jc, ic][cell], -1)
    a, b = (slice(None), slice(-1)), (slice(None), slice(1, None))
    ok = alive[a] & alive[b]
    moved = ok & (cell[a] != cell[b]) & (cell[a] >= 0) & (cell[b] >= 0)
    count = lambda m: int(np.count_nonzero(m.any(axis=1)))
    out = {"cells": count(moved),
           "shore": count(alive & (nl > 0) & _neighbour_dry(r)[jc, ic][cell]),
           "thin": count(alive & (nl == 1)),
           "dry": int(np.count_nonzero(nl[:, 0] == 0)),
           "left": int(np.count_nonzero(res["status"][:, -1] == 3))}
    if r.fold:
        x = wrap(lon - (180.0 if np.abs(r.flon).min() > 90.0 else 0.0))
        cross = ok & (np.sign(lat[a]) != np.sign(lat[b]))
        out["fold"] = count(cross & (np.abs(x[a]) < 0.95) & (np.abs(x[b]) < 0.95))
        out["seam"] = count(cross & (x[a] < -1.02) & (x[b] < -1.02))
    if three_d:
        z = np.column_stack([res["release_z"], res["z"]])
        lay = np.searchsorted(ZW, z, side="right") - 1
        thick = np.where(s.porous or not s.partial, E3[:, None], r.e3t[:, jc, ic])
        kb = np.maximum(nl - 1, 0)
        floor = ZW[kb] + thick[kb, cell]
        wet = alive & (nl > 0)
        bottom = wet & (lay == nl - 1) & (z < floor)
        out["depths"] = count(moved & (nl[a] != nl[b]) & (nl[a] > 0) & (nl[b] > 0))
        out["layers"] = count(ok & (lay[a] != lay[b]))
        out["bottom"] = count(ok & bottom[b] & ~(bottom[a] & (cell[a] == cell[b])))
        out["floor"] = count(wet & (z >= floor))
    return out


# ---------------------------------------------------------------------------
# entry points
# ---------------------------------------------------------------------------

def run_case(name: str, tmp_path: Path) -> Dict[str, np.ndarray]:
    """Run one case with its files below ``tmp_path``; every value an array."""
    out = {k: np.asarray(v) for k, v in CASES[name](Path(tmp_path)).items()}
    bad = [k for k, a in out.items() if a.dtype == object]
    if bad:
        raise TypeError(f"{name}: object arrays {bad}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", required=True, metavar="DIR", help="directory for <case>.npz")
    ap.add_argument("--case", action="append", choices=sorted(CASES),
                    help="case to run (repeatable; default: all)")
    ap.add_argument("--workdir", metavar="DIR", default=None,
                    help="parent of the scratch files (default: $TMPDIR)")
    args = ap.parse_args(argv)
    outdir = Path(args.write)
    outdir.mkdir(parents=True, exist_ok=True)
    if not args.case:
        for old in outdir.glob("*.npz"):
            old.unlink()
    for name in args.case or sorted(CASES):
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="kelp_cgrid_", dir=args.workdir) as d:
            res = run_case(name, Path(d))
        path = outdir / f"{name}.npz"
        np.savez_compressed(path, **res)
        print(f"{name:24s} {time.perf_counter() - t0:7.2f} s {path.stat().st_size / 1024:7.1f} kB",
              flush=True)
    if not args.case:
        from tests._bitwise import write_env_fingerprint
        write_env_fingerprint(outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
