"""Endpoint samples of the in-run statistics: forcing quantities at the start
and at the end of a step, per particle.

A sample is a function of the sampled point and the instant alone:

* **the point** is the state's own position (rotated on a rotated mesh):
  ``start`` the state before the step (after its release activation, so
  the release point at the release instant for a particle released in the
  step), ``end`` the state after the step, the periodic fold and the
  beaching hook;
* **the anchor** of the interpolation is always searched,
  ``core.mesh.find_nearest_nodes`` at the point (and, where the run's
  interpolator takes a containing element, ``find_containing_elements``),
  never the node or element the state carries: those are -1 before a
  particle's first step and stale at the end of a step that strands it;
* **the snapshot value** is what the first stage of the unfused Euler step
  evaluates there, with ``time_dir = +1`` (flow velocity in both run
  directions): ``u``, ``v`` from the run's ``numerics.uv_interp`` (its
  ``edge_leastsq_bc``, the field's ``uv_vertical``, the particle's layer
  or depth; on a sigma mesh the column of the snapshot's own ``eta``),
  ``w`` from ``numerics.w_interp`` (m/s, positive down, the trajectory
  output's sign; refused on a sigma mesh and in 2-D runs), a scalar of the
  snapshots through ``numerics.sampling.sample_field`` with
  ``numerics.sample_interp``;
* **the instant** is the bracket's: the value in each of its two
  snapshots, blended per particle as ``(1 - alpha) * xa + alpha * xb``
  (the expression of the loop's field blend); an ``alpha`` within 1e-12
  of 0 or 1 takes the one snapshot.  A NaN in either value gives NaN.
  With ``numerics.temporal_reconstruction: pchip`` the sample stays this
  linear blend of the two bracketing records;
* **rotated meshes**: ``u``, ``v`` are turned to geographic east and north
  at the point (:func:`~kelp.statistics.grids.geographic_vectors`, after
  the blend).

The cost is one interpolation per quantity, sampled particle and snapshot
of the bracket, never a whole-field blend.  The module imports the
numerical kernels; ``StatisticsSet.begin`` imports it only for a set whose
items sample a forcing quantity.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.mesh import find_containing_elements, find_nearest_nodes
from ..numerics.integrators import (UV_INTERP_USES_ELEMS, _compute_layers, _compute_w,
                                    _interp_uv_at, _scatter, _sigma_col_H, _sigma_frac_for_uv,
                                    get_interpolator)
from ..numerics.sampling import sample_field
from .base import SAMPLE_ENDS, Bracket, StepFields
from .grids import geographic_vectors

__all__ = ["EndpointSampler", "ALPHA_SNAP"]

#: An ``alpha`` within this of 0 or 1 takes one snapshot (the loop's rule).
ALPHA_SNAP = 1e-12


class EndpointSampler:
    """The endpoint sampler of one statistics set (one per realization).

    Parameters
    ----------
    mesh
        The run's mesh (search structures built).
    mode, numerics
        The run's ``mode`` and ``numerics`` sections.
    three_d : bool
        A 3-D run (``mode.Fdrift3D``).
    R : numpy.ndarray, optional
        The Euler matrix of a rotated mesh (``core.rotation.euler_matrix``);
        None on a geographic mesh.
    dump : list, optional
        When given, every computation appends one dict per quantity:
        ``{"g", "where", "quantity", "index", "lon", "lat", "z", "alpha",
        "xa", "xb", "value"}`` — the global step, the end, the quantity, the
        sampled particles (int64 local indices), their points (the state's
        own positions, rotated on a rotated mesh), the bracket's ``alpha``,
        the values in the snapshot(s) used (``xb`` None where one snapshot
        was used; ``u``, ``v`` in the mesh frame) and the result
        (geographic).
    variables : sequence of str
        ``statistics.variables``: the scalars every snapshot must hold.

    Raises
    ------
    NotImplementedError
        A mesh of the NEMO C-grid path.
    """

    def __init__(self, *, mesh: Any, mode: Any, numerics: Any, three_d: bool,
                 R: Optional[np.ndarray] = None, dump: Optional[list] = None,
                 variables: Sequence[str] = ()) -> None:
        if getattr(mesh, "_nemo_cgrid", False):
            raise NotImplementedError(
                "statistics: endpoint samples on the NEMO C-grid path (mesh.nemo_grid: cgrid) "
                "are not available in this version; valid: statistics items that sample no "
                "forcing quantity on this mesh")
        self.mesh = mesh
        self.mode = mode
        self.numerics = numerics
        self.three_d = bool(three_d)
        self.sigma = getattr(mesh, "vertical_coord", "zlevel") == "sigma"
        self.R = None if R is None else np.ascontiguousarray(R, dtype=np.float64)
        self.dump = dump
        self.variables = tuple(str(v) for v in variables)
        self._interp = get_interpolator(numerics.uv_interp,
                                        getattr(numerics, "edge_leastsq_bc", "freeslip"))
        self._uses_elems = numerics.uv_interp in UV_INTERP_USES_ELEMS
        self._g: Optional[int] = None
        self._states: Dict[str, Any] = {}
        self._brackets: Dict[str, Bracket] = {}
        self._nn: Dict[str, np.ndarray] = {}
        self._elems: Dict[str, np.ndarray] = {}

    # -- the step ------------------------------------------------------------

    def bind(self, g: int, prev_state: Any, state: Any, fields: StepFields) -> None:
        """Bind the sampler to global step ``g``: the states before and after
        the step and the step's forcing.  The anchors of an earlier step are
        dropped."""
        self._g = int(g)
        self._states = {"start": prev_state, "end": state}
        self._brackets = {"start": fields.start, "end": fields.end}
        self._nn = {}
        self._elems = {}

    def unbind(self) -> None:
        """Drop every reference to the step's states and snapshots."""
        self._g = None
        self._states = {}
        self._brackets = {}
        self._nn = {}
        self._elems = {}

    def _check(self, where: str, mask: np.ndarray) -> Tuple[Any, np.ndarray]:
        if self._g is None:
            raise RuntimeError("EndpointSampler: sample() outside a bound step")
        if where not in SAMPLE_ENDS:
            raise ValueError(f"EndpointSampler: where={where!r}; valid: start, end")
        st = self._states[where]
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (st.n_particles,):
            raise ValueError(f"EndpointSampler: a mask of the shape {mask.shape} for "
                             f"{st.n_particles} particles; valid: one bool per particle")
        return st, mask

    # -- anchors ---------------------------------------------------------------

    def _anchors(self, where: str, st: Any, idx: np.ndarray
                 ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """``(nn_full, elems)`` of the particles ``idx`` at the end ``where``:
        the nearest nodes searched at their points (0 elsewhere, as the
        unfused step scatters them) and, when the state carries elements and
        the interpolator takes them, the containing elements (-1 elsewhere
        and where none contains the point).  Searched once per step and end
        for each particle (a pure function of the point)."""
        P = st.n_particles
        nn = self._nn.get(where)
        if nn is None:
            nn = np.full(P, -1, dtype=np.int32)
            self._nn[where] = nn
        todo = idx[nn[idx] < 0]
        if todo.size:
            nn[todo] = find_nearest_nodes(self.mesh, st.lon[todo], st.lat[todo])
        nn_full = _scatter(nn[idx], idx, P)
        elems = None
        if self._uses_elems and getattr(st, "elem", None) is not None:
            el = self._elems.get(where)
            if el is None:
                el = np.full(P, -2, dtype=np.int32)          # -2: not searched yet
                self._elems[where] = el
            todo = idx[el[idx] == -2]
            if todo.size:
                e, ok = find_containing_elements(self.mesh, st.lon[todo], st.lat[todo],
                                                 nn[todo])
                el[todo] = np.where(ok, e, -1).astype(np.int32)
            elems = np.full(P, -1, dtype=np.int32)
            elems[idx] = el[idx]
        return nn_full, elems

    # -- one snapshot ----------------------------------------------------------

    def _uv_one(self, snap: Any, st: Any, mask: np.ndarray, nn_full: np.ndarray,
                elems: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """u, v of one snapshot at the state's points (NaN outside ``mask``
        and where the interpolator fails)."""
        mesh, num = self.mesh, self.numerics
        lon, lat, z = st.lon, st.lat, st.z
        layer: Any = 0
        zs = None
        if self.three_d:
            H0 = None
            if self.sigma:
                H0 = _sigma_col_H(mesh, lon, lat, nn_full, snap.eta, mask, num.w_interp,
                                  num.Dmin)
            if getattr(snap, "uv_vertical", "layer") == "layer":
                layer = _compute_layers(mesh, snap, z, nn_full, mask, Dmin=num.Dmin,
                                        z0b_min=num.z0b_min, H_col=H0)
            else:
                zs = _sigma_frac_for_uv(z, H0) if self.sigma else z
        U, V, ok = _interp_uv_at(self._interp, st, mesh, snap, lon, lat, mask, nn_full, 1.0,
                                 layer, elems=elems, zs=zs)
        good = mask & np.asarray(ok, dtype=bool)
        return (np.where(good, np.asarray(U, dtype=np.float64), np.nan),
                np.where(good, np.asarray(V, dtype=np.float64), np.nan))

    def _w_one(self, snap: Any, st: Any, mask: np.ndarray, nn_full: np.ndarray) -> np.ndarray:
        num = self.numerics
        W = _compute_w(snap, self.mesh, st.z, nn_full, mask, 1.0, w_interp=num.w_interp,
                       lons=st.lon, lats=st.lat, Dmin=num.Dmin, z0b_min=num.z0b_min)
        return np.where(mask, np.asarray(W, dtype=np.float64), np.nan)

    def _scalar_one(self, name: str, where: str, snap: Any, st: Any, mask: np.ndarray,
                    nn_full: np.ndarray) -> np.ndarray:
        scalars = getattr(snap, "scalars", None) or {}
        if name not in scalars:
            held = ", ".join(sorted(scalars)) or "none"
            listed = (" (statistics.variables)" if name in self.variables else "")
            raise ValueError(
                f"statistics: a forcing snapshot of step {self._g} ({where} of the step) holds "
                f"no scalar {name!r}{listed}; it holds: {held}; valid: read every snapshot "
                "with the scalars of statistics.variables (run_tracking does; a caller of "
                "run_single_realization appends StatisticsSet.read_vars() to its "
                "sample_vars)")
        values = scalars[name]
        num = self.numerics
        x = sample_field(values, self.mesh, st.lon, st.lat,
                         zs=st.z if np.ndim(values) == 2 else None, nearest=nn_full,
                         alive=mask, eta=getattr(snap, "eta", None),
                         method=getattr(num, "sample_interp", "leastsq"), Dmin=num.Dmin)
        return np.where(mask, np.asarray(x, dtype=np.float64), np.nan)

    # -- the bracket -----------------------------------------------------------

    def _in_bracket(self, where: str, fn) -> Tuple[float, List[np.ndarray],
                                                   Optional[List[np.ndarray]],
                                                   List[np.ndarray]]:
        """``fn(snapshot)`` (a list of arrays) in the bracket of ``where``:
        ``(alpha, xa, xb, blended)``; ``xb`` None where one snapshot was
        used (``xa`` is then that snapshot's values)."""
        br = self._brackets[where]
        alpha = float(br.alpha)
        if br.a is br.b or abs(alpha) < ALPHA_SNAP:
            xa = fn(br.a)
            return alpha, xa, None, xa
        if abs(alpha - 1.0) < ALPHA_SNAP:
            xb = fn(br.b)
            return alpha, xb, None, xb
        xa = fn(br.a)
        xb = fn(br.b)
        beta = 1.0 - alpha
        return alpha, xa, xb, [beta * a + alpha * b for a, b in zip(xa, xb)]

    def _record(self, where: str, names: Sequence[str], idx: np.ndarray, st: Any,
                alpha: float, xa: List[np.ndarray], xb: Optional[List[np.ndarray]],
                values: Sequence[np.ndarray]) -> None:
        if self.dump is None:
            return
        for k, name in enumerate(names):
            self.dump.append({
                "g": self._g, "where": where, "quantity": name,
                "index": idx.astype(np.int64), "lon": np.array(st.lon[idx], dtype=np.float64),
                "lat": np.array(st.lat[idx], dtype=np.float64),
                "z": np.array(st.z[idx], dtype=np.float64), "alpha": alpha,
                "xa": np.array(xa[k][idx]), "xb": None if xb is None else np.array(xb[k][idx]),
                "value": np.array(values[k][idx])})

    # -- the public samples ------------------------------------------------------

    def sample_uv(self, where: str, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``u`` and ``v`` (m/s, geographic east and north, flow sense) at the
        end ``where`` for the particles of ``mask``; float64 ``(P,)`` each,
        NaN outside ``mask`` and where the interpolator fails."""
        st, mask = self._check(where, mask)
        idx = np.flatnonzero(mask)
        P = st.n_particles
        if idx.size == 0:
            return np.full(P, np.nan), np.full(P, np.nan)
        nn_full, elems = self._anchors(where, st, idx)

        def one(snap):
            return list(self._uv_one(snap, st, mask, nn_full, elems))

        alpha, xa, xb, (u, v) = self._in_bracket(where, one)
        if self.R is not None:
            ug, vg = geographic_vectors(u[idx], v[idx], st.lon[idx], st.lat[idx], self.R)
            u = np.full(P, np.nan)
            v = np.full(P, np.nan)
            u[idx], v[idx] = ug, vg
        else:
            u, v = np.array(u, dtype=np.float64), np.array(v, dtype=np.float64)
        self._record(where, ("u", "v"), idx, st, alpha, xa, xb, (u, v))
        return u, v

    def sample(self, quantity: str, where: str, mask: np.ndarray) -> np.ndarray:
        """A forcing quantity at the end ``where`` for the particles of ``mask``.

        Parameters
        ----------
        quantity : str
            ``u``, ``v`` (m/s, geographic east / north), ``w`` (m/s, positive
            down) or the name of a scalar the snapshots hold.
        where : str
            ``"start"`` or ``"end"``.
        mask : numpy.ndarray
            bool ``(P,)``.

        Returns
        -------
        numpy.ndarray
            float64 ``(P,)``; NaN outside ``mask`` and where the sample is
            undefined.

        Raises
        ------
        ValueError
            ``w`` in a 2-D run or on a sigma mesh; a scalar a snapshot of
            the bracket does not hold (named).
        """
        if quantity in ("u", "v"):
            u, v = self.sample_uv(where, mask)
            return u if quantity == "u" else v
        st, mask = self._check(where, mask)
        if quantity == "w":
            if not self.three_d:
                raise ValueError("statistics: w needs a 3-D run (mode.Fdrift3D: true); this "
                                 "run is 2-D; valid: the quantities without w")
            if self.sigma:
                raise ValueError(
                    "statistics: w is refused on a sigma mesh: the vertical velocity there is "
                    "the flux through the sigma surfaces, not the velocity of the trajectory "
                    "output; valid: the quantities without w")
        idx = np.flatnonzero(mask)
        P = st.n_particles
        if idx.size == 0:
            return np.full(P, np.nan)
        nn_full, _elems = self._anchors(where, st, idx)
        if quantity == "w":
            def one(snap):
                return [self._w_one(snap, st, mask, nn_full)]
        else:
            def one(snap):
                return [self._scalar_one(quantity, where, snap, st, mask, nn_full)]
        alpha, xa, xb, (x,) = self._in_bracket(where, one)
        x = np.array(x, dtype=np.float64)
        self._record(where, (quantity,), idx, st, alpha, xa, xb, (x,))
        return x
