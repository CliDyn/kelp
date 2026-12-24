"""The maps of a run (``data.maps``) as its physics modules use them.

A module names a map of the sea bed by its method ``bed_map()``
(:class:`kelp.engine.registry.BedMapUse`).  :func:`load_run_map` reads the part of it over the
mesh, once per run, and the ``post_step`` kernels get the depth of the map in ``depth_nn``
where it has a value (:meth:`BedMap.depth`).

Depths of a map are taken at the geographic position of a particle, never at a node or in a
cell of the mesh, so nothing here asks where a mesh keeps its bed.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import List, NamedTuple, Optional, Tuple

import numpy as np

from ..core.geometry import DEG2RAD, METERS_PER_DEG_LAT
from ..readers.maps import LonLatMap, box_of, load_bed

__all__ = ["LEAST_DEPTH", "BedMap", "info_lines", "load_run_map", "map_text", "node_distance"]

#: Ground above this depth (m), land too, counts as water of this depth: a depth of 0 means
#: that the bed is not known.
LEAST_DEPTH = 1.0
#: What ``under: footprint`` may ask for beside the mesh, m: half of the longest iceberg.
REACH = 250_000.0
#: The most cells of a mesh whose edges :func:`node_distance` measures.
_SAMPLE = 200_000


class BedMap(NamedTuple):
    """The bed of a run from a map: the part it holds, the rule and the length property."""
    lonlat: LonLatMap
    under: str
    length: str
    spacing: float                              # the median distance of the mesh nodes, m

    def depth(self, lon: np.ndarray, lat: np.ndarray, length: np.ndarray) -> np.ndarray:
        """The depth of the bed (m, positive down, at least :data:`LEAST_DEPTH`) at geographic
        positions; NaN where the map has no value.

        ``under: centre`` is the bilinear value at the position; ``footprint`` the least of it
        and of the cells whose centre lies within half of ``length``.
        """
        from ..numerics.map_sampling import map_centre, map_least
        found = (map_centre(self.lonlat, lon, lat) if self.under == "centre"
                 else map_least(self.lonlat, lon, lat, 0.5 * np.asarray(length)))
        # to the precision of the map: the blend of four equal depths is then that depth; NaN stays
        return np.maximum(found.astype(np.float32).astype(np.float64), LEAST_DEPTH)

    @property
    def cell(self) -> Tuple[float, float]:
        """The median spacing of the cells, m: ``(east-west, north-south)``."""
        m = self.lonlat
        east = float(np.median(np.diff(m.lon))) * np.cos(float(np.median(m.lat)) * DEG2RAD)
        return east * METERS_PER_DEG_LAT, float(np.median(np.diff(m.lat))) * METERS_PER_DEG_LAT


def map_text(spec) -> str:
    """``"<file>, <variable>"`` of a map, without its folder."""
    return f"{Path(str(spec.path).rstrip('/')).name}, {spec.variable}"


def node_distance(mesh) -> float:
    """The median length of the cell edges of a mesh, m (great circles)."""
    cells = np.asarray(mesh.elem_nodes)
    cells = cells[::max(cells.shape[0] // _SAMPLE, 1)]
    lon, lat = (np.asarray(a, dtype=np.float64) * DEG2RAD
                for a in (mesh.nodes_lon, mesh.nodes_lat))
    a, b = cells.ravel(), np.roll(cells, -1, axis=1).ravel()
    edge = (a >= 0) & (b >= 0) & (a != b)
    a, b = a[edge], b[edge]
    h = (np.sin(0.5 * (lat[a] - lat[b])) ** 2
         + np.cos(lat[a]) * np.cos(lat[b]) * np.sin(0.5 * (lon[a] - lon[b])) ** 2)
    return float(np.median(2.0 * np.arcsin(np.sqrt(h)))) / DEG2RAD * METERS_PER_DEG_LAT


def load_run_map(config, mesh, resolved) -> Optional[BedMap]:
    """Read the map the modules of a run ask for; None when they ask for none.

    Parameters
    ----------
    config : AppConfig
        ``data.maps``.
    mesh : Mesh
        Its nodes, in geographic coordinates, give the part of the map that is read.
    resolved : ResolvedModules or None

    Raises
    ------
    ValueError
        ``data.maps.<name>: ...`` (:func:`kelp.readers.maps.load_bed`).
    """
    use = getattr(resolved, "bed_map", None)
    if use is None:
        return None
    lon, lat = np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat)
    if getattr(mesh, "rotation_angles", None) is not None:
        from ..core.rotation import euler_matrix, unrotate_lonlat
        lon, lat = unrotate_lonlat(lon, lat, euler_matrix(*mesh.rotation_angles))
    box = box_of(lon, lat, reach=REACH if use.under == "footprint" else 0.0)
    found = load_bed(config.data.maps[use.map], box, box_of(lon, lat, margin=0.0))
    return BedMap(found, use.under, use.length, node_distance(mesh))


def _coarse(bed: BedMap) -> Optional[str]:
    """The warning about a map with larger cells than the mesh, or None."""
    cell = max(bed.cell)
    if cell <= bed.spacing:
        return None
    return (f"data.maps.{bed.lonlat.name}: the cells of the map ({cell / 1e3:.3g} km) are larger "
            f"than the median distance of the mesh nodes ({bed.spacing / 1e3:.3g} km); the bed of "
            "the mesh may be the better one")


def info_lines(bed: Optional[BedMap], particles=None, *, warn: bool) -> List[str]:
    """The ``Maps`` block of ``kelp info`` and of the run summary (empty without a map).

    ``particles``: the geographic ``(lon, lat)`` of the release, for the number of points
    without a value (None: not said).  The warning about large cells is a ``UserWarning``
    with ``warn``, else a line of the block.
    """
    if bed is None:
        return []
    m = bed.lonlat
    east, north = bed.cell
    known = m.data[np.isfinite(m.data)]
    lines = ["Maps (data.maps):", f"  {m.name}: {map_text(m)}",
             f"    box:      {m.box}, {m.lon.size} x {m.lat.size} cells of "
             f"{east / 1e3:.3g} x {north / 1e3:.3g} km, {m.data.nbytes / 1e6:.1f} MB",
             "    depth:    " + (f"{known.min():.10g} to {known.max():.10g} m (land is negative)"
                                 if known.size else "no value in the box")]
    if particles is not None and len(particles[0]):
        from ..numerics.map_sampling import map_centre
        without = int(np.count_nonzero(np.isnan(map_centre(m, *particles))))
        lines.append(f"    release:  {without} of {len(particles[0])} points without a value")
    text = _coarse(bed)
    if text is not None and warn:
        warnings.warn(text, UserWarning, stacklevel=2)
    elif text is not None:
        lines.append(f"    warning: {text}")
    return lines
