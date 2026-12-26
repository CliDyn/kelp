"""The ``face_transports`` item: signed crossings of the faces of a lon-lat grid.

Every eligible step (as for a line crossing: pre-step status ALIVE or SURFACED,
post-hook status ALIVE, BEACHED, EXPIRED, SURFACED, SETTLED or RETIRED, moved) is
walked from its start cell to its end cell one grid line at a time (:func:`~kelp.statistics.face_walk.find_face_crossings`,
from the pre-step to the post-hook geographic position).  Each crossed line
adds ``s = sign of the walk * run direction`` to its face:

- a longitude line to ``east[by..., (vertical,) lat, lon_edge]``,
- a latitude line to ``north[by..., (vertical,) lat_edge, lon]``,
- a depth edge to ``down[by..., depth_edge, lat, lon]``,

so a face holds the crossings toward larger longitude, latitude and depth
minus those the other way, **in physical time**, also in a backward run.  The
transverse indices of a face are those of the walk's current cell, so for
every cell and every set of eligible steps

    inflow - outflow through its faces = step ends in the cell - step starts in the cell

holds exactly in integers.  The vertical bin of a horizontal face is the
walk's depth bin when ``down`` is listed, else the bin of the depth
interpolated at the crossing (``vertical: {depth_bins}``), or the half-open
bin of the scalar interpolated at the crossing between its step-start and
step-end samples (``vertical: {variable, edges}``; a NaN at either end, away
from ``frac`` 0 and 1, has no bin).  A crossing without a face -- a
transverse index outside the grid, a vertical bin outside the axis, a ``by``
key of -1 -- adds 1 to ``outside`` of its family instead (unsigned; the twin
adds ``|q_p|``).  ``weighted: true`` keeps an int64 twin ``<array>_weight``
of each array that adds ``s * q_p`` where the array adds ``s``.

The face geometry is :class:`LonLatFaces`; the item takes the family names,
dims and coordinates from it.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import clock as _clock
from .base import (Accumulator, DenseArray, ResolvedInputs, RunContext, StepView,
                   register_item, scatter_add)
from .clock import StatsClock, Windows
from .config import FACE_FAMILIES, ItemSpec
from .face_walk import FaceEvents, find_face_crossings
from .items import (_EVENT_COORD_DIM, _EventItem, _coord_dims, _crossing_eligible,
                    _require_group, _require_hash_class, _require_weight_q, _strides,
                    event_property)
from .quantities import Quantity

__all__ = ["LonLatFaces", "FaceTransports", "FACE_SIGN_CONVENTION", "FACE_MEASURE"]

#: The kernel's family code of each face family.
_FAMILY_CODE: Mapping[str, int] = {"east": 0, "north": 1, "down": 2}

#: The ``measure`` attribute of a ``face_transports`` item.
FACE_MEASURE = "signed face crossings"
#: The ``sign_convention`` attribute of a ``face_transports`` item.
FACE_SIGN_CONVENTION = (
    "east, north, down: +1 per crossing toward larger longitude, latitude, depth and -1 per "
    "crossing the other way, in physical time, also in a backward run (the weight twins: "
    "the particle's weight with that sign); outside: 1 per crossing without a face, "
    "unsigned (its twin: the absolute weight)")


class LonLatFaces:
    """The faces of a regular lon-lat grid (and its depth edges).

    Parameters
    ----------
    grid
        The lon-lat grid: ``nlon``, ``nlat`` and ``full_turn`` are read here,
        its edges only by :meth:`coords` and :meth:`find` (run time).
    depth_bins
        The depth bins whose edges are the ``down`` faces (``n`` read here,
        the edges at run time); used only with ``down`` listed.
    faces : sequence of str
        The listed families, in the order of ``FACE_FAMILIES``.

    Attributes
    ----------
    families : tuple of str
        The listed families.
    """

    def __init__(self, grid, depth_bins, faces: Sequence[str]) -> None:
        self.families: Tuple[str, ...] = tuple(faces)
        self._grid = grid
        self._nlon = int(grid.nlon)
        self._nlat = int(grid.nlat)
        self._full = bool(grid.full_turn)
        self._m = self._nlon if self._full else self._nlon + 1
        self._down = "down" in self.families
        self._depth = depth_bins if self._down else None
        self._nd = int(depth_bins.n) if self._down else 0

    def own_dims(self, family: str) -> Tuple[Tuple[str, ...], Tuple[int, ...]]:
        """Dims and lengths of a family's faces (without a vertical dim)."""
        if family == "east":
            return ("lat", "lon_edge"), (self._nlat, self._m)
        if family == "north":
            return ("lat_edge", "lon"), (self._nlat + 1, self._nlon)
        if family == "down":
            return ("depth_edge", "lat", "lon"), (self._nd + 1, self._nlat, self._nlon)
        raise ValueError(f"face family {family!r}; valid: {', '.join(FACE_FAMILIES)}")

    def n_lines(self) -> int:
        """The grid lines one step can cross: ``M`` longitude lines per turn,
        ``nlat + 1`` latitude lines and, with ``down``, ``nd + 1`` depth edges."""
        return self._m + self._nlat + 1 + (self._nd + 1 if self._down else 0)

    def coords(self) -> Dict[str, np.ndarray]:
        """``lat``, ``lon`` (cell centres), ``lat_edge`` (all edges),
        ``lon_edge`` (the first ``M`` edges) and, with ``down``, ``depth_edge``."""
        g = self._grid
        out = {"lat": np.asarray(g.lat_centres(), dtype=np.float64).copy(),
               "lon": np.asarray(g.lon_centres(), dtype=np.float64).copy(),
               "lat_edge": np.asarray(g.lat_edges, dtype=np.float64).copy(),
               "lon_edge": np.asarray(g.lon_edges, dtype=np.float64)[:self._m].copy()}
        if self._down:
            out["depth_edge"] = np.asarray(self._depth.edges, dtype=np.float64).copy()
        return out

    def coord_dims(self) -> Dict[str, str]:
        """The dim of each coordinate of :meth:`coords` (its own name)."""
        names = ["lat", "lon", "lat_edge", "lon_edge"] + (["depth_edge"] if self._down else [])
        return {n: n for n in names}

    def find(self, view: StepView, eligible: np.ndarray) -> FaceEvents:
        """The faces the eligible steps of ``view`` cross, in walk order
        (depth edges walked exactly when ``down`` is listed)."""
        g = self._grid
        if self._down:
            return find_face_crossings(g.lon_edges, g.lat_edges, self._full, self._depth.edges,
                                       view.lon0, view.lat0, view.z0, view.lon1, view.lat1,
                                       view.z1, eligible)
        return find_face_crossings(g.lon_edges, g.lat_edges, self._full, None,
                                   view.lon0, view.lat0, None, view.lon1, view.lat1, None,
                                   eligible)


def _weight_name(name: str) -> str:
    return f"{name}_weight"


@register_item("face_transports")
class FaceTransports(_EventItem):
    """Signed particle (and weight) crossings of the faces of a lon-lat grid.

    See the module docstring for the rule.  The ``by`` keys (``window`` of
    the crossing time ``clock.time(g, frac)``, ``cohort``, ``class``,
    ``group``) come first in the dims of ``east``, ``north`` and ``down``;
    ``outside`` has the dim ``face`` (one entry per listed family, in the
    listed order) and no ``by`` dims.  The item keeps no per-particle state.
    """

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        super().__init__(spec, inputs)
        opts = spec.options
        self._families: Tuple[str, ...] = tuple(opts.get("faces", ("east", "north")))
        vertical = opts.get("vertical")
        self._vertical = vertical
        dbins = None
        self._vmode = "none"
        self._var: Optional[str] = None
        self._vedges: Optional[np.ndarray] = None
        if vertical is not None and "depth_bins" in vertical:
            dbins = inputs.depth_bins[vertical["depth_bins"]]
            self._vmode = "walk" if "down" in self._families else "depth"
            self._n_v = int(dbins.n)
        elif vertical is not None:
            self._vmode = "scalar"
            self._var = str(vertical["variable"])
            self._vedges = np.array(vertical["edges"], dtype=np.float64)
            self._n_v = int(self._vedges.size - 1)
        else:
            self._n_v = 1
        self._dbins = dbins
        self._faces = LonLatFaces(inputs.grids[spec.grid], dbins, self._families)
        #: the arrays whose elements are the item's bins
        self.primary_array = tuple(self._families)
        self._arrays: Dict[str, np.ndarray] = {}
        self._by_shape: Tuple[int, ...] = ()

    # -- configuration -------------------------------------------------------

    def sample_needs(self) -> Tuple[FrozenSet[str], bool]:
        """The scalar of ``vertical.variable`` at the step start and end, else none."""
        if self._vmode == "scalar":
            return frozenset({self._var}), True
        return frozenset(), False

    def scratch_bytes(self, n_particles: int) -> int:
        """48 B per particle of per-step event scratch."""
        return 48 * int(n_particles)

    def describe(self) -> str:
        """The grid, the vertical axis and the faces in words (``kelp info``).

        For example ``grid g1 180 x 360 (full turn), vertical 4 depth bins
        (walk), faces east north down``; the grid as ``nlat x nlon``.
        """
        f = self._faces
        turn = "full turn" if f._full else "regional"
        if self._vmode == "walk":
            vert = f"vertical {self._n_v} depth bins (walk)"
        elif self._vmode == "depth":
            vert = f"vertical {self._n_v} depth bins (at the crossing)"
        elif self._vmode == "scalar":
            vert = f"vertical {self._var} {self._n_v} bins (at the crossing)"
        else:
            vert = "no vertical axis"
        return (f"grid {self.spec.grid} {f._nlat} x {f._nlon} ({turn}), {vert}, "
                f"faces {' '.join(self._families)}")

    def _has_vdim(self) -> bool:
        return self._vmode != "none"

    def _family_dims(self, family: str, by_d: Tuple[str, ...], by_s: Tuple[int, ...]
                     ) -> Tuple[Tuple[str, ...], Tuple[int, ...]]:
        own_d, own_s = self._faces.own_dims(family)
        if family != "down" and self._has_vdim():
            return by_d + ("vertical",) + own_d, by_s + (self._n_v,) + own_s
        return by_d + own_d, by_s + own_s

    def shapes(self, *, windows: Mapping[str, Windows],
               cohort_table: Optional[Dict[str, np.ndarray]], three_d: bool,
               track_reason: bool) -> Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]:
        """``east`` ``(by..., [vertical,] lat, lon_edge)``, ``north`` ``(by...,
        [vertical,] lat_edge, lon)``, ``down`` ``(by..., depth_edge, lat, lon)``
        (the listed families), ``outside`` ``(face,)``, and a weighted item's
        twins ``<array>_weight`` after them."""
        by_d, by_s = super().shapes(windows=windows, cohort_table=cohort_table,
                                    three_d=three_d, track_reason=track_reason)["count"]
        out: Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]] = {}
        for fam in self._families:
            out[fam] = self._family_dims(fam, tuple(by_d), tuple(by_s))
        out["outside"] = (("face",), (len(self._families),))
        if self._weighted:
            for name in list(out):
                out[_weight_name(name)] = out[name]
        return out

    def accumulators(self, weight_term: int = 1) -> List[Accumulator]:
        """The face arrays with multiplicity 1, ``outside`` with the item's
        number of grid lines, term 1 (the twins: ``weight_term``); no step bound."""
        return self._accumulators(weight_term, None)

    def accumulators_for(self, weight_term: int, clock: StatsClock, scope_steps: int,
                         quantities: Mapping[str, Quantity]) -> List[Accumulator]:
        """As :meth:`accumulators`, with the window step bound on the face
        arrays (and their twins) when ``window`` is in ``by``."""
        del scope_steps, quantities
        sp = self.spec
        sb = None
        if "window" in sp.by and sp.window is not None:
            sb = _clock.window_step_bound(self.inputs.window_specs[sp.window], clock)
        return self._accumulators(weight_term if self._weighted else 1, sb)

    def _accumulators(self, weight_term: int, step_bound: Optional[int]) -> List[Accumulator]:
        accs = [Accumulator(fam, 1, 1, step_bound=step_bound) for fam in self._families]
        accs.append(Accumulator("outside", int(self._faces.n_lines()), 1))
        if self._weighted:
            accs += [Accumulator(_weight_name(a.name), a.multiplicity, int(weight_term),
                                 step_bound=a.step_bound) for a in list(accs)]
        return accs

    # -- run -------------------------------------------------------------------

    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        """Allocate the leg's arrays (the item keeps no per-particle state)."""
        sh = self.shapes(windows=ctx.windows, cohort_table=ctx.cohort_table,
                         three_d=ctx.three_d, track_reason=ctx.track_reason)
        by_d, by_s = _EventItem.shapes(self, windows=ctx.windows,
                                       cohort_table=ctx.cohort_table, three_d=ctx.three_d,
                                       track_reason=ctx.track_reason)["count"]
        self._ctx = ctx
        self._dims = {name: dims for name, (dims, _shape) in sh.items()}
        self._arrays = {name: np.zeros(shape, dtype=np.int64) for name, (_d, shape) in sh.items()}
        self._by_shape = tuple(int(n) for n in by_s)
        self._stride = dict(zip(by_d, _strides(by_s)))         # the by dims alone
        if "group" in self.spec.by:
            _require_group(self.name, ctx)
        if "class" in self.spec.by:
            _require_hash_class(self.name, ctx)
        if self._weighted:
            _require_weight_q(self.name, ctx)

    def _vertical_bins(self, view: StepView, ev_particle: np.ndarray, ev_frac: np.ndarray,
                       walk_bin: np.ndarray, horizontal: np.ndarray) -> np.ndarray:
        """int64 vertical bin of every event (-1: none; 0 without the axis);
        meaningful for the horizontal events only."""
        n = int(ev_particle.size)
        if self._vmode == "none":
            return np.zeros(n, dtype=np.int64)
        if self._vmode == "walk":
            return walk_bin.astype(np.int64)
        V = np.full(n, -1, dtype=np.int64)
        if not horizontal.any():
            return V
        p = ev_particle[horizontal]
        f = ev_frac[horizontal]
        if self._vmode == "depth":
            x = event_property(view.z0[p], view.z1[p], f)
            V[horizontal] = self._dbins.index(x)
            return V
        mask = np.zeros(view.status0.shape[0], dtype=bool)
        mask[p] = True
        x0 = view.sample(self._var, "start", mask)
        x1 = view.sample(self._var, "end", mask)
        x = event_property(x0[p], x1[p], f)
        b = np.searchsorted(self._vedges, x, side="right") - 1
        V[horizontal] = np.where(np.isfinite(x) & (b >= 0) & (b < self._n_v), b, -1)
        return V

    def update(self, view: StepView) -> None:
        ctx = self._ctx
        ok = _crossing_eligible(view, self.releases_settled)
        if not ok.any():
            return
        ev = self._faces.find(view, ok)
        if ev.particle.size == 0:
            return
        family = ev.family
        listed = np.zeros(family.size, dtype=bool)
        for fam in self._families:                 # unlisted families are dropped first
            listed |= family == _FAMILY_CODE[fam]
        particle, face, frac = ev.particle, ev.face, ev.frac
        walk_bin, sign = ev.walk_bin, ev.sign
        if not listed.all():
            if not listed.any():
                return
            particle, family, face, frac = (particle[listed], family[listed], face[listed],
                                            frac[listed])
            walk_bin, sign = walk_bin[listed], sign[listed]
        horizontal = family < 2
        V = self._vertical_bins(view, particle, frac, walk_bin, horizontal)
        s = sign.astype(np.int64) * np.int64(ctx.clock.direction)
        by, bad = self._by_flat(view.g, particle, frac, {})
        q = ctx.weight_q[particle] if self._weighted else None
        out, out_w = self._arrays["outside"], self._arrays.get("outside_weight")
        n_v = self._n_v if self._has_vdim() else 1
        for k, fam in enumerate(self._families):
            e = np.flatnonzero(family == _FAMILY_CODE[fam])
            if e.size == 0:
                continue
            fe = face[e]
            no_face = bad[e] | (fe < 0)
            n_face = int(np.prod(self._faces.own_dims(fam)[1]))
            if fam == "down":
                index = by[e] * n_face + fe
            else:
                ve = V[e]
                if self._has_vdim():
                    no_face |= ve < 0
                index = (by[e] * n_v + ve) * n_face + fe
            index = np.where(no_face, -1, index).astype(np.int64, copy=False)
            scatter_add(self._arrays[fam], index, s[e])
            oidx = np.where(no_face, k, -1).astype(np.int64)
            scatter_add(out, oidx)
            if q is not None:
                qe = q[e]
                scatter_add(self._arrays[_weight_name(fam)], index, s[e] * qe)
                scatter_add(out_w, oidx, np.abs(qe))

    def commit(self) -> Dict[str, DenseArray]:
        """Copies of every array of this leg, in the order of :meth:`shapes`."""
        self._require()
        return {name: DenseArray(a.copy(), self._dims[name]) for name, a in self._arrays.items()}

    # -- coordinates and attributes ----------------------------------------------

    def _by_coords(self) -> Dict[str, np.ndarray]:
        return _EventItem.coords(self)

    def coords(self) -> Dict[str, np.ndarray]:
        """The ``by`` coordinates as the event items give them, the face
        geometry's (``lat``, ``lon``, ``lat_edge``, ``lon_edge``, with ``down``
        ``depth_edge``), ``vertical_lo`` / ``vertical_hi`` with the key, and
        ``face`` (the listed families)."""
        self._require()
        out = self._by_coords()
        out.update(self._faces.coords())
        if self._vmode in ("walk", "depth"):
            e = np.asarray(self._dbins.edges, dtype=np.float64)
            out["vertical_lo"], out["vertical_hi"] = e[:-1].copy(), e[1:].copy()
        elif self._vmode == "scalar":
            out["vertical_lo"], out["vertical_hi"] = self._vedges[:-1].copy(), \
                self._vedges[1:].copy()
        out["face"] = np.array(self._families, dtype=str)
        return out

    def coord_dims(self) -> Dict[str, str]:
        """The dim of each coordinate of :meth:`coords`."""
        ctx = self._require()
        by_names = list(self._by_coords())
        out = _coord_dims(by_names, ctx.cohort_table, self.spec.by, _EVENT_COORD_DIM)
        out.update(self._faces.coord_dims())
        if self._has_vdim():
            out["vertical_lo"] = out["vertical_hi"] = "vertical"
        out["face"] = "face"
        return out

    def attrs(self) -> Dict[str, object]:
        """``measure``, ``sign_convention``, ``faces``, ``vertical``,
        ``vertical_from``, ``vertical_units`` (with the key only: ``m`` for
        depth bins, the variable's units when the data have them) and
        ``lon_full_turn``."""
        ctx = self._require()
        if self._vmode == "none":
            vertical, vfrom = "none", "none"
        elif self._vmode == "scalar":
            vertical, vfrom = f"variable:{self._var}", "crossing"
        else:
            vertical = f"depth_bins:{self._vertical['depth_bins']}"
            vfrom = "walk" if self._vmode == "walk" else "crossing"
        out: Dict[str, object] = {
            "measure": FACE_MEASURE,
            "sign_convention": FACE_SIGN_CONVENTION,
            "faces": list(self._families),
            "vertical": vertical,
            "vertical_from": vfrom,
        }
        if self._vmode in ("walk", "depth"):
            out["vertical_units"] = "m"
        elif self._vmode == "scalar":
            units = ctx.variable_units.get(self._var)
            if units:
                out["vertical_units"] = str(units)
        out["lon_full_turn"] = 1 if self._faces._full else 0
        return out
