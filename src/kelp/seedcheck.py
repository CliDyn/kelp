"""What the release positions of a run are worth, before it starts.

``kelp run`` and ``kelp info`` share these functions: the refusal of a depth
written as a negative number (:func:`negative_depth_text`), the one-line
summary of the seeds against the mesh (:func:`check_seeds`,
:func:`seeds_line`) and its warnings (:func:`seed_warnings`).  Nothing here
changes a seed.  :func:`count_at_rest` asks the same of the particles at the end.
"""
from __future__ import annotations

from typing import List, NamedTuple, Optional, Tuple

import numpy as np

from .core.mesh import Mesh, find_containing_elements, find_nearest_nodes
from .core.particles import ParticleState, ParticleStatus
from .numerics.bed import bed_of, beds_at
from .numerics.ceiling import Ceiling, tops_at

__all__ = ["DEPTH_ROUNDING_M", "INFO_MAX_SEEDS", "SeedCheck", "check_seeds",
           "count_at_rest", "first_record", "first_stretch", "negative_depth_text", "seed_warnings", "seeds_line", "unchecked_seeds_line"]

#: A release depth above minus this value (m) is the rounding of a surface release.
DEPTH_ROUNDING_M = 1e-6
#: A seed deeper than the bed by no more than this (m) lies at the bed.
BED_TOLERANCE_M = 0.01
#: ``kelp info`` does not search the mesh for more seeds than this.
INFO_MAX_SEEDS = 2_000_000


class SeedCheck(NamedTuple):
    """The seeds of a run against its mesh (:func:`check_seeds`)."""
    n: int                            #: seeds (rows of the seed file)
    outside: int                      #: seeds no element contains
    first_outside: int                #: index of the first of them (-1: none)
    three_d: bool
    bed: str                          #: what ``below`` counts: "bed", "still water", "cell floor"
    below: int                        #: seeds in the mesh, below that
    first_below: int                  #: index of the first of them (-1: none)
    excess_m: float                   #: the largest depth below it (m)
    surface: int                      #: seeds at depth 0, without those of ``in_ice``
    depths: Optional[Tuple[float, float]]    #: shallowest and deepest of the others (m)
    nearest: np.ndarray               #: nearest node of every seed (int32)
    moving: bool = False              #: a 3-D run whose layers move
    in_ice: int = 0                   #: a 3-D run: seeds in the mesh that go to the base of the ice
    #: moving layers: how many of ``below`` lie at the floor at rest (``BED_TOLERANCE_M``) or above
    #: it; None: ``below`` is of the floor at rest, the stretch at the start was not at hand
    lowered: Optional[int] = None


def negative_depth_text(z: np.ndarray) -> Optional[str]:
    """What is wrong with the release depths ``z`` of a 3-D run, or ``None``.

    Depth is positive downward, 0 at the surface of the water on every mesh (on
    a sigma mesh the surface moves with the sea surface height and depth is
    counted from it), so no 3-D release depth is negative.  Values above
    ``-DEPTH_ROUNDING_M`` pass.
    """
    z = np.asarray(z, dtype=np.float64)
    bad = np.flatnonzero(z < -DEPTH_ROUNDING_M)
    if bad.size == 0:
        return None
    i = int(bad[0])
    return (f"{bad.size} of {z.size} release depths are negative, the first in row {i + 1} "
            f"({z[i]:g} m); depth is in metres, positive downward, and these particles would "
            "start at the surface: write them without the minus sign (0 is the surface)")


def _in_mesh_frame(mesh: Mesh, lon, lat, periodic_lon, periodic_lat):
    """Geographic seeds as the run takes them: rotated, then folded into the periodic windows."""
    lon = np.array(lon, dtype=np.float64)
    lat = np.array(lat, dtype=np.float64)
    angles = getattr(mesh, "rotation_angles", None)
    if angles is not None:
        from .core.rotation import euler_matrix, rotate_lonlat
        lon, lat = rotate_lonlat(lon, lat, euler_matrix(*angles))
    if periodic_lon is not None:
        lo, hi = (float(v) for v in periodic_lon)
        lon = np.where((lon < lo) | (lon >= hi), lo + np.mod(lon - lo, hi - lo), lon)
    if periodic_lat is not None:
        lo, hi = (float(v) for v in periodic_lat)
        lat = np.where((lat < lo) | (lat >= hi), lo + np.mod(lat - lo, hi - lo), lat)
    return lon, lat


def _cells(mesh: Mesh, lon, lat, z, nearest, three_d: bool, stretch=None):
    """The cells that contain the points, and which points have one.  In 3-D on a mesh with ``sides``
    those in which a step has them (:func:`kelp.numerics.side_velocity._cells_at`)."""
    if three_d and mesh.sides is not None:
        from .numerics.side_velocity import _cells_at
        return _cells_at(mesh, lon, lat, z, nearest, stretch)[:2]
    return find_containing_elements(mesh, lon, lat, nearest)


def _at_rest(mesh: Mesh, elem, inside, z, three_d: bool,
             stretch=None) -> Tuple[np.ndarray, np.ndarray]:
    """On a mesh with ``sides``: how far (m) the points lie below the floor of their cells
    (0 in 2-D), and which have zero velocity, on land or not above that floor.  ``stretch``:
    as for :func:`kelp.numerics.side_velocity.cell_floor`."""
    if three_d:
        from .numerics.side_velocity import cell_floor
        over = z - cell_floor(mesh, elem, inside, stretch=stretch)
        return over, inside & (over >= 0.0)
    return np.zeros(z.size), inside & (mesh.sides.cell_levels[np.where(inside, elem, 0)] == 0)


def count_at_rest(mesh: Mesh, state: ParticleState, *, three_d: bool, stretch=None) -> int:
    """How many ``ALIVE`` particles of ``state``, on a mesh with ``sides``, are below
    the floor of their cell (or on land, where a run leaves none): one containing-element search.  ``stretch``:
    moving layers, ``VelocityField.stretch`` at the instant of ``state``."""
    i = np.flatnonzero(state.status == ParticleStatus.ALIVE)
    if not i.size:
        return 0
    elem, inside = _cells(mesh, state.lon[i], state.lat[i], state.z[i], state.nearest_node[i],
                          three_d, stretch)
    return int(np.count_nonzero(_at_rest(mesh, elem, np.asarray(inside, dtype=bool), state.z[i],
                                         three_d, stretch)[1]))


def first_record(config, reader, mesh: Mesh, ds, *, ice: bool = False):
    """The ``VelocityField`` of the first record the run uses, None when it cannot be found or
    read; the run says why when it gets there.  ``ice``: the velocity of the run is that of the
    sea ice."""
    from .readers import ice_read_kwargs, start_records
    try:
        return reader.read_velocities(ds, start_records(config, ds)[0], mesh, config.mode,
                                      **(ice_read_kwargs(reader, mesh) if ice else {}))
    except ValueError:
        return None


def first_stretch(config, reader, mesh: Mesh, ds) -> Optional[np.ndarray]:
    """Moving layers: ``VelocityField.stretch`` of :func:`first_record`, from which the seeds take
    their place among the layers.  None in 2-D, for layers at rest and without the record."""
    if not config.mode.Fdrift3D or getattr(mesh.sides, "moving", None) is None:
        return None
    return getattr(first_record(config, reader, mesh, ds), "stretch", None)


def check_seeds(mesh: Mesh, lon: np.ndarray, lat: np.ndarray, z: np.ndarray, *,
                three_d: bool, dmin: float = 0.5, periodic_lon=None,
                periodic_lat=None, ceiling: Optional[Ceiling] = None, stretch=None) -> SeedCheck:
    """Count the seeds outside the mesh, below the bed, in the ice, at the surface and deeper.

    Parameters
    ----------
    mesh : Mesh
        The mesh of the run, its search flags set.
    lon, lat, z : np.ndarray
        The seeds as in the file: geographic degrees, metres positive down.
    three_d : bool
        A 3-D run; a 2-D run has no bed count.
    dmin : float
        ``numerics.Dmin``, the smallest water depth of a sigma mesh.
    periodic_lon, periodic_lat : (lo, hi) or None
        The periodic windows of the run.
    ceiling : Ceiling, optional
        The base of the ice that a 3-D run keeps its particles below
        (:func:`kelp.side_checks.particle_ceiling`).
    stretch : np.ndarray (E,), optional
        Moving layers: :func:`first_stretch`.

    Returns
    -------
    SeedCheck
        One nearest-node and one containing-element search over the seeds.
    """
    z = np.asarray(z, dtype=np.float64)
    lon, lat = _in_mesh_frame(mesh, lon, lat, periodic_lon, periodic_lat)
    nearest = find_nearest_nodes(mesh, lon, lat)
    elem, inside = _cells(mesh, lon, lat, z, nearest, three_d, stretch)
    inside = np.asarray(inside, dtype=bool)
    out = np.flatnonzero(~inside)
    lowered = None
    if mesh.sides is not None:
        kind = "cell floor"
        over, hit = _at_rest(mesh, elem, inside, z, three_d, stretch)
        if stretch is not None:
            # the tolerance: seeds written at the depth at rest, rounded up or down
            rest, _ = _at_rest(mesh, elem, inside, z, three_d)
            water = mesh.sides.cell_levels[np.where(inside, elem, 0)] > 0
            lowered = int(np.count_nonzero(hit & water & (rest <= BED_TOLERANCE_M) & (rest < over)))
    else:
        # z-levels: the bed of the cell that holds the seed; sigma: the column of
        # the nearest node plus the sea surface height, which is not known here
        sigma = getattr(mesh, "vertical_coord", "zlevel") == "sigma"
        kind = "still water" if sigma else "bed"
        cell_bed = bed_of(mesh) if three_d else None
        if cell_bed is None:
            bed = np.asarray(mesh.depth, dtype=np.float64)[nearest]
        else:
            bed = beds_at(mesh, cell_bed, lon, lat, nearest, inside, z=z, elem=elem)[0]
        over = z - (np.maximum(bed, float(dmin)) if sigma else bed)
        hit = inside & (over > BED_TOLERANCE_M) if three_d else np.zeros(z.size, dtype=bool)
    below = np.flatnonzero(hit)
    in_ice = np.zeros(z.size, dtype=bool)
    if three_d and ceiling is not None:
        tops, _ = tops_at(mesh, ceiling, lon, lat, nearest, inside, elem=elem)
        # where mode.max_levels keeps no water below the ice a seed is not put anywhere
        in_ice = (z < tops) & np.isfinite(tops)
    n_ice = int(np.count_nonzero(in_ice))
    # a 2-D run takes a depth column of either sign (it does not use it)
    deeper = z[((z if three_d else np.abs(z)) > DEPTH_ROUNDING_M) & ~in_ice]
    return SeedCheck(
        n=int(z.size), outside=int(out.size), first_outside=int(out[0]) if out.size else -1,
        three_d=bool(three_d), bed=kind, below=int(below.size),
        first_below=int(below[0]) if below.size else -1,
        excess_m=float(over[below].max()) if below.size else 0.0,
        surface=int(z.size - n_ice - deeper.size),
        depths=(float(deeper.min()), float(deeper.max())) if deeper.size else None,
        nearest=nearest,
        moving=bool(three_d) and getattr(mesh.sides, "moving", None) is not None,
        in_ice=n_ice, lowered=lowered)


def _count(n: int, n_pulses: int) -> str:
    return f"{n} x {n_pulses} pulses = {n * n_pulses} particles" if n_pulses > 1 else str(n)


_BELOW = {"bed": "below the bed", "still water": "deeper than the still-water depth",
          "cell floor": "on land or below the floor"}


def seeds_line(check: SeedCheck, n_pulses: int = 1) -> str:
    """The ``Seeds:`` line of the run log and of ``kelp info``."""
    text = (f"  {'Seeds:':<19}{_count(check.n, n_pulses)}, of them "
            f"{check.outside} outside the mesh")
    if check.three_d or check.bed == "cell floor":
        text += f", {check.below} " + (_BELOW[check.bed] if check.three_d else "on land")
    if check.in_ice:
        text += f", {check.in_ice} inside the ice, put on its base"
    if check.three_d:
        text += f", {check.surface} at the surface"
        n = check.n - check.in_ice - check.surface
        if n:
            lo, hi = check.depths
            text += (f", {n} under it ({lo:g} m)" if lo == hi
                     else f", {n} under it ({lo:g} to {hi:g} m)")
    elif check.surface < check.n:
        text += " (a 2-D run: the depth column does not choose the layer)"
    if check.moving:
        text += f" (floor of the layers {'at rest' if check.lowered is None else 'in the first record'})"
    return text


def unchecked_seeds_line(n: int, why: str, n_pulses: int = 1) -> str:
    """The ``Seeds:`` line when the seeds are not compared with the mesh, and why."""
    return f"  {'Seeds:':<19}{_count(n, n_pulses)} (not compared with the mesh: {why})"


def seed_warnings(check: SeedCheck, lon: np.ndarray, lat: np.ndarray, z: np.ndarray) -> List[str]:
    """What the user should know about the seeds: one sentence per kind, none for a clean file.

    A seed deeper than the still-water depth of a sigma mesh gives none: the sea
    surface may stand higher.
    """
    out = []
    if check.outside:
        i = check.first_outside
        out.append(
            f"{check.outside} of {check.n} seeds lie outside the mesh (on land or beyond its "
            f"edge), the first in row {i + 1} (lon {float(lon[i]):g}, lat {float(lat[i]):g}); "
            "they get the status outside and never move: take them out of the seed file, or "
            "check that its columns are lon, lat, depth")
    if check.below and check.bed != "still water":
        i = check.first_below
        if check.bed == "bed":
            out.append(
                f"{check.below} of {check.n} seeds lie below the bed of the mesh, by up to "
                f"{check.excess_m:.4g} m, the first in row {i + 1} ({float(z[i]):g} m); they "
                "are moved up to the bed: check the depth column (metres, positive downward)")
        else:
            when = "" if not check.moving else (
                " with the layers at rest" if check.lowered is None else " in the first record")
            at = f"the first in row {i + 1} (lon {float(lon[i]):g}, lat {float(lat[i]):g}"
            if not check.three_d:
                out.append(f"{check.below} of {check.n} seeds lie on land, {at}); they end as "
                           "outside in their first step: take them out of the seed file")
                return out
            text = (
                f"{check.below} of {check.n} seeds lie on land or below the floor of their cell"
                f"{when}, {at}, {float(z[i]):g} m); the "
                "velocity is zero there. Those on land end as outside in their first step; those "
                "below the floor stay alive, and without a physics module and without diffusion "
                "they never move (a module brings them back to the floor or above it when it moves "
                "them): take them out of the seed file, or correct their depth")
            if check.lowered:
                text += (f". {check.lowered} of them lie at the floor at rest or above it: the "
                         "sea surface stands lower in that record")
            out.append(text)
    return out
