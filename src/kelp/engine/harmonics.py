"""The tidal current of an atlas as a source of the velocity terms.

An auxiliary stream has records in time; the constants of an atlas have none, their sum is
known at every instant.  :class:`HarmonicSource` therefore stands beside the streams: it gives the
fields ``u_tide``, ``v_tide`` at the position and the time of an integrator stage
(:meth:`HarmonicSource.sample`, called by :mod:`kelp.engine.velocity_terms`), once per step how
fast the depth of the water changes along the way of the tide (:meth:`HarmonicSource.sample_step`), and it
adds the tide to the currents that lift grains and melt icebergs (:meth:`HarmonicSource.add_to_columns`).

A module asks for an atlas by its method ``harmonics()``
(:class:`kelp.engine.registry.HarmonicUse`); :func:`load_run_harmonics` reads the part over the
mesh once per run.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from ..core.geometry import METERS_PER_DEG_LAT, wrap_lon
from ..core.rotation import euler_matrix, rotate_lonlat, unrotate_lonlat
from ..numerics.ceiling import ceiling_of, node_tops
from ..numerics.tides import (CONSTITUENTS, harmonic_vector_stage, nearest_with_value, power_law_share,
                              time_factors)
from .ceiling import points_under_ice
from .registry import HARMONIC
from .solar_time import CALENDAR_MAPPINGS, days_since_j2000
from .streams import STAGE_C

__all__ = ["HarmonicSource", "harmonic_attributes", "info_lines", "load_run_harmonics"]

#: a step longer than this share of the shortest period gets a warning
_SHARE_OF_PERIOD = 1.0 / 12.0
#: a constituent counts for it from this share of the strongest one on
_COUNTS = 0.1
#: no node stands for one without a value
_NONE = np.zeros((0, 0), dtype=np.int32)
#: the weights of the stages of an integrator, at the instants ``streams.STAGE_C``
_WEIGHTS = {"euler": (1.0,), "rk2": (0.0, 1.0), "rk4": (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0)}
#: the instants whose factors are kept: a step of RK4 has three, the start of the next is the last of them
_KEEP = 4


class HarmonicSource:
    """The constants of an atlas over the mesh, on the clock of the run.

    Parameters
    ----------
    use : HarmonicUse
        The module, the atlas and the constituents.
    atlas : kelp.readers.tides.HarmonicAtlas
    epoch : (str, str)
        Units and calendar of the clock of the run (``kelp.readers.time_axis_epoch``).
    fields : sequence of StreamField
        ``ResolvedModules.harmonic_fields``.
    """
    stream = HARMONIC

    def __init__(self, use, atlas, epoch: Tuple[str, str], fields) -> None:
        self.use = use
        self.atlas = atlas
        self.epoch = epoch
        #: (module id, role, north role) of the fields of a stage
        self.fields = tuple((int(f.module_id), f.role, f.north) for f in fields
                            if f.kind == "active_stage")
        #: (module id, role) of the fields of a step
        self.step_fields = tuple((int(f.module_id), f.role) for f in fields
                                 if f.kind == "passive_step")
        #: per component the node that stands for one without a value (``on_missing: nearest``), else of size 0
        self.near = (_NONE, _NONE)
        if use.on_missing == "nearest":
            self.near = tuple(nearest_with_value(g.z, g.lon, g.lat) for g in (atlas.east, atlas.north))
        self._bed_share: Optional[np.ndarray] = None
        self._factors: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}
        #: the base of the ice at every node, m, 0 in the open sea (3-D runs with cavities, else None)
        self.node_top: Optional[np.ndarray] = None
        #: the bed at every node, m, where it is not ``mesh.depth`` (:func:`node_beds`), else None
        self.node_bed: Optional[np.ndarray] = None
        #: ``(lon, lat)`` geographic -> which points lie below an ice shelf (as above)
        self.below_ice: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None

    def factors(self, t: float) -> Tuple[np.ndarray, np.ndarray]:
        """Real and imaginary part of the factors in time at ``t`` (s, the clock of the run)."""
        t = float(t)
        if t not in self._factors:
            while len(self._factors) >= _KEEP:
                self._factors.pop(next(iter(self._factors)))
            f = time_factors(self.atlas.constituents, float(days_since_j2000([t], *self.epoch)[0]))
            self._factors[t] = (np.ascontiguousarray(f.real), np.ascontiguousarray(f.imag))
        return self._factors[t]

    def _grids(self) -> tuple:
        return tuple(x for g in (self.atlas.east, self.atlas.north) for x in (g.z, g.lon, g.lat, g.periodic))

    def current(self, t: float, lon, lat, sel, angles) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(u, v, ok)`` at the positions ``sel`` selects, in the tracking frame (its Euler angles
        ``angles``, or None); 0 in all three elsewhere and where the atlas has no value (with
        ``on_missing: nearest`` that of its nearest node with one)."""
        return harmonic_vector_stage(*self._grids(), *self.factors(t), *_points(lon, lat, sel), *_frame(angles),
                                     *self.near)

    def has_value(self, lon, lat, sel=None, angles=None, near=(_NONE, _NONE)) -> np.ndarray:
        """Where the atlas itself has a value, or with ``near`` = ``self.near`` where a particle gets a tide (``sel``
        None: at all points): the verdict of a sum over no constituent."""
        sel = np.ones(np.size(lon), dtype=bool) if sel is None else sel
        return harmonic_vector_stage(*self._grids(), np.zeros(0), np.zeros(0), *_points(lon, lat, sel), *_frame(angles),
                                     *near)[2]

    def borrowed_from(self, lon, lat) -> np.ndarray:
        """How far away (m) the farthest node lies that gives each geographic point its tide where the atlas has none of
        its own; 0 where it has one, and with ``on_missing: zero``."""
        lon, lat = (np.ravel(np.asarray(a, dtype=np.float64)) for a in (lon, lat))
        out = np.zeros(lon.size)
        for g, near in zip((self.atlas.east, self.atlas.north), self.near):
            if not near.size:
                continue
            nlat, nlon = near.shape
            x = (lon - g.lon[0]) % 360.0 / (g.lon[1] - g.lon[0])
            y = (lat - g.lat[0]) / (g.lat[1] - g.lat[0])
            i, j = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
            far, dry = np.zeros(lon.size), np.ones(lon.size, dtype=bool)
            for dj, di in ((0, 0), (0, 1), (1, 0), (1, 1)):
                used = np.abs(1 - di - (x - i)) * np.abs(1 - dj - (y - j)) > 1e-9
                jj = np.clip(j + dj, 0, nlat - 1)
                ii = (i + di) % nlon if g.periodic else np.clip(i + di, 0, nlon - 1)
                k = near[jj, ii]
                dry &= ~used | (k != jj * nlon + ii)
                a, b = np.radians(lat), np.radians(g.lat[k // nlon])
                turn = np.radians(g.lon[k % nlon] - lon)
                chord = np.sin(0.5 * (b - a)) ** 2 + np.cos(a) * np.cos(b) * np.sin(0.5 * turn) ** 2
                way = np.degrees(2.0 * np.arcsin(np.sqrt(np.minimum(chord, 1.0)))) * METERS_PER_DEG_LAT
                far = np.where(used, np.maximum(far, way), far)
            out = np.maximum(out, np.where(dry, far, 0.0))
        return out

    def sample(self, t: float, lon, lat, sel, angles) -> Dict[Tuple[str, Optional[str]], tuple]:
        """The fields of a stage, as ``velocity_terms._sample_source`` gives those of a stream."""
        got = self.current(t, lon, lat, sel, angles)
        return {(role, north): got for _mid, role, north in self.fields}

    def sample_step(self, mesh, state, t_start: float, dt: float, time_dir: float, *, least: float,
                    integrator: str) -> Dict[Tuple[str, int, str], Tuple[np.ndarray, np.ndarray]]:
        """The fields of a step.  ``tide_own``: whether the atlas itself has a value at the start.

        ``tide_stretch`` is the rate ``r`` (1/s) at which ``ln H`` grows along the way of the tide, ``H`` the
        water from the base of the ice (or the surface) to the bed: both linear in the element between
        their values at the nodes, ``H`` at least ``least`` metres.  ``tide_sink`` is the speed ``a`` (m/s) with
        which ``dz/dt = a + r z`` leads the base ``B`` of the start to that of the end, 0 in the open sea.
        The way is that of the tide alone in one step of ``integrator``, the scheme that moves the
        particles.  Both are 0 where the way ends outside the mesh, and not worked out where the module
        does not ask for them (in 2-D and on layers that move with the water).
        """
        from .velocity_terms import passive_mask
        sel = passive_mask(state.status)
        angles = getattr(mesh, "rotation_angles", None)
        lon, lat = (np.ascontiguousarray(a, dtype=np.float64) for a in (state.lon, state.lat))
        rate = np.zeros(lon.size)
        sink = np.zeros(lon.size)
        ok = self.has_value(lon, lat, sel, angles)
        if any(role == "tide_stretch" for _mid, role in self.step_fields) and sel.any():
            u = v = mean_u = mean_v = np.zeros(lon.size)
            for c, weight in zip(STAGE_C[integrator], _WEIGHTS[integrator]):
                ahead = c * time_dir * dt
                u, v, _ = self.current(t_start + ahead, *_moved(lon, lat, u, v, ahead), sel, angles)
                mean_u, mean_v = mean_u + weight * u, mean_v + weight * v
            (top0, h0), (top1, h1) = (
                _column(mesh, x, y, sel, least, self.node_top, self.node_bed)
                for x, y in ((lon, lat), _moved(lon, lat, mean_u, mean_v, time_dir * dt)))
            grown = np.log(h1 / h0)
            on = sel & np.isfinite(grown)
            rate = np.where(on, grown * (time_dir / dt), 0.0)
            if self.node_top is not None:
                small = np.abs(grown) < 1e-9
                part = np.where(small, 1.0, grown / np.where(small, 1.0, np.expm1(grown)))
                sink = np.where(on, (top1 - top0 * np.exp(grown)) * part * (time_dir / dt), 0.0)
        given = sel.astype(np.float64)              # without a tide at the start the way is none, and both are 0
        got = {"tide_own": (ok, ok), "tide_stretch": (rate, given), "tide_sink": (sink, given)}
        return {(HARMONIC, mid, role): got[role] for mid, role in self.step_fields}

    def add_to_columns(self, samples, fields, mesh, state, t_start: float) -> None:
        """Add the tide to the velocities of the model in ``samples`` that a module computes a force or a melt
        from (:func:`kelp.engine.velocity_terms.sample_columns`; new arrays, same keys).

        The tide is the same at every depth, but at the bed, which a field asks for by the lowest layer
        (``column_bottom``) or by a depth below every bed: there
        it is weaker by :func:`kelp.numerics.tides.power_law_share` at the middle of the lowest wet layer of the
        nearest node, or of the cell with velocities on the cell sides.  Nothing is added where the model or the atlas has no value."""
        from ..numerics.stream_sampling import _BELOW_EVERY_BED
        from .velocity_terms import passive_mask
        fields = [f for f in fields if f.source_var is None]
        sel = passive_mask(state.status)
        if not fields or not sel.any():
            return
        u, v, _ok = self.current(t_start, state.lon, state.lat, sel, getattr(mesh, "rotation_angles", None))
        for f in fields:
            share = 1.0
            if f.depth_from is None:
                at_bed = sel & (f.evaluator == "column_bottom")
            else:
                at_bed = sel & (np.asarray(state.extras[f.depth_from]) >= _BELOW_EVERY_BED)
            if at_bed.any():
                share = np.ones(sel.size)
                share[at_bed] = self._share_at_bed(mesh, state.lon[at_bed], state.lat[at_bed])
            for role, tide in ((f.role, u), (f.north, v)):
                key = ("primary", int(f.module_id), role)
                value, ok = samples[key]
                samples[key] = (np.where(ok != 0, value + share * tide, value), ok)

    def _share_at_bed(self, mesh, lon, lat) -> np.ndarray:
        """:func:`~kelp.numerics.tides.power_law_share` in the lowest wet layer of the column at each point: that of
        the nearest node, or of the cell that holds the point with velocities on the cell sides; 1 outside."""
        from ..core.mesh import find_nearest_nodes
        if self._bed_share is None:
            if mesh.sides is not None:
                cells, levels = np.arange(mesh.n_elements), mesh.sides.cell_levels
                wet, bed = levels > 0, mesh.sides.vertical.floor(cells, levels)
                top = mesh.sides.vertical.top(np.maximum(levels - 1, 0), cells)
            elif mesh.sigma_nodes is not None:
                wet, bed, top = np.ones(mesh.n_nodes, dtype=bool), 1.0, 1.0 - mesh.sigma_nodes[-2]
            else:
                from ..numerics.column_mean import column_table
                table = column_table(mesh, "node", mesh.sigma.size - 1)
                wet, bed = table.last >= 0, table.bed
                top = table.z[np.maximum(table.last, 0)]
            above = 0.5 * (bed - top)
            water = bed - (0.0 if self.node_top is None else self.node_top)
            wet = wet & (above > 0.0) & (water > 0.0)
            self._bed_share = np.where(wet, power_law_share(np.where(wet, above, 1.0), np.where(wet, water, 1.0)), 1.0)
        if mesh.sides is None:
            return self._bed_share[find_nearest_nodes(mesh, lon, lat)]
        from ..numerics.side_velocity import locate_cells
        cell, found, _ = locate_cells(mesh, np.ascontiguousarray(lon), np.ascontiguousarray(lat))
        return np.where(found, self._bed_share[np.where(found, cell, 0)], 1.0)


def _points(lon, lat, sel) -> tuple:
    return (np.ascontiguousarray(lon, dtype=np.float64), np.ascontiguousarray(lat, dtype=np.float64),
            np.ascontiguousarray(sel, dtype=bool))


def _frame(angles) -> tuple:
    if angles is None:
        return np.zeros((3, 3)), False
    return np.ascontiguousarray(euler_matrix(*angles), dtype=np.float64), True


def _moved(lon, lat, u, v, seconds: float) -> Tuple[np.ndarray, np.ndarray]:
    """The positions after ``seconds`` with ``(u, v)``, by the metric of the integrators."""
    east = np.maximum(np.cos(np.radians(lat)) * METERS_PER_DEG_LAT, 1.0)
    return wrap_lon(lon + seconds * u / east), lat + seconds * v / METERS_PER_DEG_LAT


def node_beds(mesh) -> Optional[np.ndarray]:
    """The bed (m) at the corners of cells with velocities on their sides, the mean of the floors of the wet cells
    around each: between them it is linear, where the floors of the cells are steps.  None on every other mesh,
    whose ``mesh.depth`` is the bed of the nodes."""
    if mesh.sides is None:
        return None
    wet = mesh.sides.n_wet
    corners = np.asarray(mesh.elem_nodes)[:wet]
    floor = mesh.sides.vertical.floor(np.arange(wet), mesh.sides.cell_levels[:wet])
    total, count = (np.bincount(corners.ravel(), weights=np.repeat(a, corners.shape[1]), minlength=mesh.n_nodes)
                    for a in (floor, np.ones(wet)))
    return total / np.maximum(count, 1.0)


def _column(mesh, lon, lat, sel, least: float, node_top, node_bed=None) -> Tuple[np.ndarray, np.ndarray]:
    """The base of the ice (``node_top``; None: 0) and the water below it down to ``node_bed`` (None:
    ``mesh.depth``), m, at the selected points: linear in the element that holds a point, the water of a node at
    least ``least``; NaN outside the mesh.  The sampler
    of scalars will not do: it knows the triangles around the nearest node only, and beside the long side of an
    obtuse triangle the nearest node is no corner of it."""
    from ..core.mesh import find_containing_elements, find_nearest_nodes
    from ..numerics.vertical_sigma import sigma_column_height
    tops, water = np.full(lon.size, np.nan), np.full(lon.size, np.nan)
    at = np.flatnonzero(sel)
    lon, lat = lon[at], lat[at]
    near = find_nearest_nodes(mesh, lon, lat)
    _, inside = find_containing_elements(mesh, lon, lat, near)
    # the kernel adds what it is given to mesh.depth
    more = np.zeros(mesh.depth.size) if node_bed is None else node_bed - np.asarray(mesh.depth, dtype=np.float64)

    def linear(eta, least):
        height = sigma_column_height(mesh, lon, lat, near, eta, inside, "barycentric", least)
        return np.where(inside, height, np.nan)
    water[at] = linear(more if node_top is None else more - node_top, least)
    tops[at] = 0.0 if node_top is None else linear(node_top - np.asarray(mesh.depth, dtype=np.float64), 0.0)
    return tops, water


def _to_the_edge(box, lon, lat) -> np.ndarray:
    """The distance (m) from geographic points in a box to its nearest edge; the poles and the full circle have none."""
    lon, lat = np.ravel(lon), np.ravel(lat)
    out = np.full(lon.size, np.inf)
    if box.south > -90.0:
        out = np.minimum(out, lat - box.south)
    if box.north < 90.0:
        out = np.minimum(out, box.north - lat)
    if box.width < 360.0:
        east = (lon - box.west) % 360.0
        turn = np.radians(np.minimum(np.minimum(east, box.width - east), 90.0))
        out = np.minimum(out, np.degrees(np.arcsin(np.cos(np.radians(lat)) * np.sin(turn))))
    return out * METERS_PER_DEG_LAT


def load_run_harmonics(config, mesh, resolved, epoch) -> Optional[HarmonicSource]:
    """Read the atlas the modules of a run ask for; None when they ask for none.

    Parameters
    ----------
    config : AppConfig
    mesh : Mesh
        Its nodes give the part of the atlas that is read.
    resolved : ResolvedModules or None
    epoch : (str, str) or None
        Units and calendar of the clock of the run (``kelp.readers.time_axis_epoch``).

    Raises
    ------
    ValueError
        ``modules.<name>: ...``: a clock without dates or with a calendar whose days are not those
        of the sky, a 3-D run without the depth of the nodes, an atlas without a value at any node, and the
        refusals of :func:`kelp.readers.tides.read_atlas`.
    """
    use = getattr(resolved, "harmonics", None)
    if use is None:
        return None
    from ..readers.maps import box_of
    from ..readers.tides import read_atlas
    head = f"modules.{use.module}: "
    valid = ", ".join(c for c, how in CALENDAR_MAPPINGS.items() if how != "day_of_year")
    if epoch is None:
        raise ValueError(f"{head}the tide needs the date of every record, and the time axis of the data "
                         f"has no epoch; valid: a time axis with units 'seconds since <date>' and one of "
                         f"the calendars {valid}")
    if CALENDAR_MAPPINGS.get(str(epoch[1]).lower(), "day_of_year") == "day_of_year":
        raise ValueError(f"{head}the tide needs real dates, and the time axis of the data has the calendar "
                         f"{epoch[1]}; valid: {valid}")
    beds = node_beds(mesh) if config.mode.Fdrift3D else None
    if config.mode.Fdrift3D and not np.any((mesh.depth if beds is None else beds) > 0.0):
        raise ValueError(f"{head}a 3-D run needs the depth of the water, which the mesh file does not "
                         "give; valid: a mesh file with it (FESOM2: a mesh diagnostic with zbar_n_bottom), or "
                         "mode.Fdrift3D: false")
    lon, lat = np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat)
    if getattr(mesh, "rotation_angles", None) is not None:
        lon, lat = unrotate_lonlat(lon, lat, euler_matrix(*mesh.rotation_angles))

    def read(box):
        return HarmonicSource(use, read_atlas(use.atlas, use.path, use.constituents, box), epoch,
                              resolved.harmonic_fields)
    nearest = use.on_missing == "nearest"
    box = box_of(lon, lat, reach=METERS_PER_DEG_LAT if nearest else 0.0)
    source = read(box)
    if nearest:
        # where the water found is farther away than the edge of the part that was read, nearer water may lie beyond it
        far = source.borrowed_from(lon, lat)
        beyond = far > _to_the_edge(box, lon, lat)
        if beyond.any():
            source = None                       # its memory, before the larger part is read
            source = read(box_of(lon, lat, reach=float(far[beyond].max()) + METERS_PER_DEG_LAT))
    if not source.has_value(np.ravel(lon), np.ravel(lat), near=source.near).any():
        raise ValueError(f"{head}path: the atlas {use.atlas} has no value at any node of the mesh (land there, or "
                         "waters it does not resolve); valid: an atlas with currents there"
                         + ("" if nearest else ", or on_missing: nearest"))
    source.node_bed = beds
    ceiling = ceiling_of(mesh) if config.mode.Fdrift3D else None
    if ceiling is not None:
        def below_ice(lon, lat):
            if getattr(mesh, "rotation_angles", None) is not None:
                lon, lat = rotate_lonlat(lon, lat, euler_matrix(*mesh.rotation_angles))
            return points_under_ice(mesh, ceiling, lon, lat)
        source.below_ice, source.node_top = below_ice, node_tops(mesh)
    return source


def _sizes(atlas) -> np.ndarray:
    """The root mean square of the current of every constituent over the part of the atlas that is held."""
    total = 0.0
    for grid in (atlas.east, atlas.north):
        by = tuple(slice(None, None, max(1, n // 200)) for n in grid.z.shape[:2])
        z = grid.z[by].astype(np.float64).reshape(-1, len(atlas.constituents), 2)
        z = z[np.isfinite(z[:, 0, 0])]
        total = total + (z ** 2).sum(axis=(0, 2)) / max(1, len(z))
    return np.sqrt(total)


def _long_step(source: HarmonicSource, dt: Optional[float]) -> Optional[str]:
    """The warning about a step that follows the shortest tide badly, or None.  A constituent counts when its
    current over the mesh is at least a tenth of that of the strongest: an atlas has tides of three hours
    that are nearly nothing."""
    size = _sizes(source.atlas)
    name = max((c for c, s in zip(source.atlas.constituents, size) if s >= _COUNTS * size.max()),
               key=lambda c: CONSTITUENTS[c].speed)
    period = 360.0 / CONSTITUENTS[name].speed * 3600.0
    # in full minutes: 1/12 of the period of K2 is 3590 s
    most = 60.0 * round(_SHARE_OF_PERIOD * period / 60.0)
    if not dt or abs(dt) <= most:
        return None
    return (f"modules.{source.use.module}: the step of {abs(dt):.10g} s is longer than 1/12 of the period "
            f"of {name} ({period / 3600.0:.2f} h); a step of {most:.0f} s or less "
            "follows the tide well")


def _own_tides(source: HarmonicSource, record_dt: Optional[float]) -> Optional[str]:
    """The warning about files whose records are close enough to hold the tide of the model itself, or None."""
    if not record_dt or abs(record_dt) >= 86400.0:
        return None
    return (f"modules.{source.use.module}: the files have a record every {abs(record_dt) / 3600.0:.3g} h, so a tide of "
            "the model itself would be in them and count twice here; look at the sea level or the current of the "
            "files at a place on the shelf over two days: with two highs a day, or one, leave the section out")


def info_lines(source: Optional[HarmonicSource], particles=None, *, dt: Optional[float],
               record_dt: Optional[float], warn: bool) -> List[str]:
    """The ``Tides`` block of ``kelp info`` and of the run summary (empty without an atlas).

    ``particles``: the geographic ``(lon, lat)`` of the release (None: not said); ``record_dt``: the
    seconds between two records of the files (None: unknown).  The warnings (files that can hold the tide
    of the model, a long step) are ``UserWarning`` with ``warn``, else lines of the block.
    """
    if source is None:
        return []
    from ..readers.tides import ATLASES
    info, a = ATLASES[source.atlas.name], source.atlas
    size = (a.east.z.nbytes + a.north.z.nbytes + sum(k.nbytes for k in source.near)) / 1e6
    lines = [f"Tides (modules.{source.use.module}):",
             f"  atlas:         {info.TITLE}, folder {Path(source.use.path).name}, {size:.1f} MB over the mesh",
             f"  constituents:  {' '.join(a.constituents)}"
             + (" (all of the folder)" if source.use.constituents is None else ""),
             *([f"  left out:      {' '.join(a.unknown)} (KELP does not know them)"] if a.unknown else []),
             "  note:          the model must not contain tides of its own; the permission to use the "
             "atlas and its terms are the user's matter",
             f"  cite:          {info.CITATION}"]
    if particles is not None and len(particles[0]):
        lon, lat = (np.asarray(x, dtype=np.float64) for x in particles)
        none = int(np.count_nonzero(source.has_value(lon, lat) == 0))
        ice = 0 if source.below_ice is None else int(np.count_nonzero(source.below_ice(lon, lat)))
        lines.append(f"  release:       {none} of {lon.size} points without a value ("
                     + ("no tide there)" if source.use.on_missing == "zero" else
                        "there the tide of the nearest one, up to "
                        f"{source.borrowed_from(lon, lat).max() / 1e3:.0f} km away)")
                     + (f", {ice} below an ice shelf" if ice else ""))
    for text in (_own_tides(source, record_dt), _long_step(source, dt)):
        if text is not None and warn:
            warnings.warn(text, UserWarning, stacklevel=2)
        elif text is not None:
            lines.append(f"  warning: {text}")
    return lines


def harmonic_attributes(source: Optional[HarmonicSource]) -> Mapping[str, Any]:
    """The global attributes of the output that name the source of the constants."""
    if source is None:
        return {}
    from ..readers.tides import ATLASES
    return {f"{source.use.module}_constituents": " ".join(source.atlas.constituents),
            f"{source.use.module}_reference": ATLASES[source.atlas.name].CITATION}
