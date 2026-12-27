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
  the blend);
* **meshes with velocities on the cell sides** (``mesh.sides``): 2-D ``u``,
  ``v`` from the surface speeds (the interpolator of the run); in 3-D ``u``,
  ``v`` and ``w`` are the first stage of the 3-D step at the point — the
  containing cell, the fractional level of the depth in it, the fluxes
  through the sides at that level, and ``w`` = ds/dt times the cell's own thickness
  (m/s, positive down; a level at or below the column's floor is land,
  zero velocity) — computed on the sampled particles alone; a scalar is
  the value of the containing cell (and level).  A point outside every
  cell samples NaN.  Where the layers move (``VelocityField.stretch``) the level is
  that of the depth at the instant, one for both snapshots, and the transports are
  divided by the stretch of the cell at the instant.
  On a rotated mesh of this kind the interpolated ``u``, ``v``
  are in the rotated frame and turned to geographic like those of every
  rotated mesh; ``w`` and the scalars need no turn.

The cost is one interpolation per quantity, sampled particle and snapshot
of the bracket, never a whole-field blend.  The module imports the
numerical kernels; ``StatisticsSet.begin`` imports it only for a set whose
items sample a forcing quantity.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.io import _blend
from ..core.mesh import find_containing_elements, find_nearest_nodes
from ..numerics.integrators import (UV_INTERP_USES_ELEMS, _compute_layers, _compute_w,
                                    _interp_uv_at, _scatter, _sigma_col_H, _sigma_columns,
                                    _sigma_uv_coord, get_interpolator)
from ..numerics.sampling import sample_field, sample_scalars_bracketed_compact
from ..numerics.side_velocity import (_stretch_of, cell_thickness, interp_side_velocity_3d,
                                      level_coord)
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
    """

    def __init__(self, *, mesh: Any, mode: Any, numerics: Any, three_d: bool,
                 R: Optional[np.ndarray] = None, dump: Optional[list] = None,
                 variables: Sequence[str] = ()) -> None:
        self.on_sides = mesh.sides is not None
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
        self._stretch: Dict[str, Optional[np.ndarray]] = {}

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
        self._stretch = {}

    def unbind(self) -> None:
        """Drop every reference to the step's states and snapshots."""
        self._g = None
        self._states = {}
        self._brackets = {}
        self._nn = {}
        self._elems = {}
        self._stretch = {}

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

    def _nearest(self, where: str, st: Any, idx: np.ndarray) -> np.ndarray:
        """The nearest nodes at the end ``where``, int32 ``(P,)``, valid at
        ``idx`` (searched at the points of the particles not searched yet in
        this step; -1 for particles never searched)."""
        nn = self._nn.get(where)
        if nn is None:
            nn = np.full(st.n_particles, -1, dtype=np.int32)
            self._nn[where] = nn
        todo = idx[nn[idx] < 0]
        if todo.size:
            nn[todo] = find_nearest_nodes(self.mesh, st.lon[todo], st.lat[todo])
        return nn

    def _containing(self, where: str, st: Any, idx: np.ndarray, nn: np.ndarray) -> np.ndarray:
        """The containing elements at the end ``where``, int32 ``(P,)``,
        valid at ``idx``: -1 where no element contains the point (-2 for
        particles never searched)."""
        el = self._elems.get(where)
        if el is None:
            el = np.full(st.n_particles, -2, dtype=np.int32)      # -2: not searched yet
            self._elems[where] = el
        todo = idx[el[idx] == -2]
        if todo.size:
            e, ok = find_containing_elements(self.mesh, st.lon[todo], st.lat[todo], nn[todo])
            el[todo] = np.where(ok, e, -1).astype(np.int32)
        return el

    def _anchors(self, where: str, st: Any, idx: np.ndarray
                 ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """``(nn_full, elems)`` of the particles ``idx`` at the end ``where``:
        the nearest nodes searched at their points (0 elsewhere, as the
        unfused step scatters them) and, when the state carries elements and
        the interpolator takes them, the containing elements (-1 elsewhere
        and where none contains the point).  Searched once per step and end
        for each particle (a pure function of the point)."""
        P = st.n_particles
        nn = self._nearest(where, st, idx)
        nn_full = _scatter(nn[idx], idx, P)
        elems = None
        if self._uses_elems and getattr(st, "elem", None) is not None:
            el = self._containing(where, st, idx, nn)
            elems = np.full(P, -1, dtype=np.int32)
            elems[idx] = el[idx]
        return nn_full, elems

    def _stretch_at(self, where: str) -> Optional[np.ndarray]:
        """Moving layers: ``J`` of all cells at the end ``where``, ``(E,)``, with the weight and
        the rule of :meth:`_in_bracket`, formed once per step; None for layers at rest."""
        if where not in self._stretch:
            br = self._brackets[where]
            a, b = (getattr(s, "stretch", None) for s in (br.a, br.b))
            alpha = float(br.alpha)
            if br.a is not br.b and a is not None and abs(alpha) >= ALPHA_SNAP:
                a = b if abs(alpha - 1.0) < ALPHA_SNAP else _blend(a, b, alpha)
            self._stretch[where] = a
        return self._stretch[where]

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
            H0, z_w = None, z
            if self.sigma:
                H0 = _sigma_col_H(mesh, lon, lat, nn_full, snap.eta, mask, num.w_interp,
                                  num.Dmin)
                columns, z_w = _sigma_columns(mesh, lon, lat, nn_full, mask, z, H0)
            if getattr(snap, "uv_vertical", "layer") == "layer":
                layer = _compute_layers(mesh, snap, z_w, nn_full, mask, Dmin=num.Dmin,
                                        z0b_min=num.z0b_min, H_col=H0)
            else:
                zs = _sigma_uv_coord(mesh, columns, z, H0) if self.sigma else z
        U, V, ok = _interp_uv_at(self._interp, st, mesh, snap, lon, lat, mask, nn_full, 1.0,
                                 layer, elems=elems, zs=zs)
        good = mask & np.asarray(ok, dtype=bool)
        return (np.where(good, np.asarray(U, dtype=np.float64), np.nan),
                np.where(good, np.asarray(V, dtype=np.float64), np.nan))

    def _side3d_one(self, snap: Any, where: str, st: Any, idx: np.ndarray
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """u, v, w of one snapshot on the cell sides at the points of the
        particles ``idx``: the first stage of the 3-D step on sides, call for
        call, on the compact arrays of these particles (every call is per
        particle).  Full length, NaN elsewhere, where no cell contains the
        point and where the depth gives no level.

        Moving layers: the snapshot holds transports.  Both snapshots are divided by the
        same ``J``, that of the instant, so their blend is the speed."""
        mesh = self.mesh
        stretch = self._stretch_at(where)
        P = st.n_particles
        nn_all = self._nearest(where, st, idx)
        nn = nn_all[idx]
        e = self._containing(where, st, idx, nn_all)[idx]
        ok0 = e >= 0
        s = level_coord(mesh, e, ok0, z=st.z[idx], stretch=stretch)
        good = ok0 & np.isfinite(s)
        s = np.where(good, s, 0.0)                     # no NaN reaches the level index
        U, V, W, ok = interp_side_velocity_3d(st.lon[idx], st.lat[idx], s, good, mesh, snap,
                                              nn, 1.0, elems=np.where(good, e, -1))
        if stretch is not None:
            by = _stretch_of(stretch, e, ok0)
            U, V, W = U / by, V / by, W / by
        w = W * cell_thickness(mesh, e, good, np.floor(s).astype(int), stretch)[1]
        out = []
        for x in (U, V, w):
            full = np.full(P, np.nan)
            full[idx] = np.where(ok, np.asarray(x, dtype=np.float64), np.nan)
            out.append(full)
        return out[0], out[1], out[2]

    def _w_one(self, snap: Any, st: Any, mask: np.ndarray, nn_full: np.ndarray) -> np.ndarray:
        num = self.numerics
        W = _compute_w(snap, self.mesh, st.z, nn_full, mask, 1.0, w_interp=num.w_interp,
                       lons=st.lon, lats=st.lat, Dmin=num.Dmin, z0b_min=num.z0b_min)
        return np.where(mask, np.asarray(W, dtype=np.float64), np.nan)

    def _get_scalar_array(self, snap: Any, name: str, where: str) -> np.ndarray:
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
        return scalars[name]

    def _scalar_one(self, name: str, where: str, snap: Any, st: Any, mask: np.ndarray,
                    nn_full: np.ndarray) -> np.ndarray:
        values = self._get_scalar_array(snap, name, where)
        num = self.numerics
        x = sample_field(values, self.mesh, st.lon, st.lat,
                         zs=st.z if np.ndim(values) == 2 else None, nearest=nn_full,
                         alive=mask, eta=getattr(snap, "eta", None),
                         method=getattr(num, "sample_interp", "leastsq"), Dmin=num.Dmin,
                         stretch=self._stretch_at(where))
        return np.where(mask, np.asarray(x, dtype=np.float64), np.nan)

    def sample_scalars(self, quantities: Sequence[str], where: str,
                       mask: np.ndarray) -> List[np.ndarray]:
        """Sample one or more node-based scalars at ``where`` for ``mask``.

        Uses the fused bracketed kernel when neither a mesh with sides nor
        diagnostic ``dump`` recording is active, computing the neighbourhood,
        local projection and vertical brackets once per masked particle across
        all requested scalars and both snapshots of the bracket.
        """
        names = tuple(quantities)
        st, mask = self._check(where, mask)
        P = st.n_particles
        if not names:
            return []
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return [np.full(P, np.nan) for _ in names]

        if self.on_sides or self.dump is not None:
            nn_full = _scatter(self._nearest(where, st, idx)[idx], idx, P)

            def one(snap):
                return [self._scalar_one(q, where, snap, st, mask, nn_full)
                        for q in names]

            alpha, xa, xb, vals = self._in_bracket(where, one)
            out = [np.array(v, dtype=np.float64) for v in vals]
            self._record(where, names, idx, st, alpha, xa, xb, out)
            return out

        br = self._brackets[where]
        alpha = float(br.alpha)
        if br.a is br.b or abs(alpha) < ALPHA_SNAP:
            fa_list = [self._get_scalar_array(br.a, q, where) for q in names]
            fb_list = None
            alpha_eff = 0.0
            eta_a = getattr(br.a, "eta", None)
            eta_b = None
        elif abs(alpha - 1.0) < ALPHA_SNAP:
            fa_list = [self._get_scalar_array(br.b, q, where) for q in names]
            fb_list = None
            alpha_eff = 0.0
            eta_a = getattr(br.b, "eta", None)
            eta_b = None
        else:
            fa_list = [self._get_scalar_array(br.a, q, where) for q in names]
            fb_list = [self._get_scalar_array(br.b, q, where) for q in names]
            alpha_eff = alpha
            eta_a = getattr(br.a, "eta", None)
            eta_b = getattr(br.b, "eta", None)

        nn = self._nearest(where, st, idx)
        num = self.numerics
        method = getattr(num, "sample_interp", "leastsq")
        if fb_list is not None and len(names) > 1:
            same_eta = (self.mesh.vertical_coord != "sigma" or eta_a is eta_b)
            static_i = [i for i, (a, b) in enumerate(zip(fa_list, fb_list))
                        if a is b and same_eta]
            if static_i and len(static_i) < len(names):
                static_set = set(static_i)
                varying_i = [i for i in range(len(names)) if i not in static_set]
                s_fa = [fa_list[i] for i in static_i]
                v_fa = [fa_list[i] for i in varying_i]
                v_fb = [fb_list[i] for i in varying_i]
                s_comp = sample_scalars_bracketed_compact(
                    s_fa, None, 0.0, self.mesh, st.lon, st.lat, idx,
                    zs=st.z if any(np.ndim(a) == 2 for a in s_fa) else None,
                    nearest=nn, eta_a=eta_a, eta_b=None,
                    method=method, Dmin=num.Dmin, alpha_snap=ALPHA_SNAP,
                )
                v_comp = sample_scalars_bracketed_compact(
                    v_fa, v_fb, alpha_eff, self.mesh, st.lon, st.lat, idx,
                    zs=st.z if any(np.ndim(a) == 2 for a in v_fa) else None,
                    nearest=nn, eta_a=eta_a, eta_b=eta_b,
                    method=method, Dmin=num.Dmin, alpha_snap=ALPHA_SNAP,
                )
                compact: List[np.ndarray] = [None] * len(names)  # type: ignore[list-item]
                for i, c in zip(static_i, s_comp):
                    compact[i] = c
                for i, c in zip(varying_i, v_comp):
                    compact[i] = c
            else:
                need_z = any(np.ndim(a) == 2 for a in fa_list)
                compact = sample_scalars_bracketed_compact(
                    fa_list, fb_list, alpha_eff, self.mesh, st.lon, st.lat, idx,
                    zs=st.z if need_z else None,
                    nearest=nn, eta_a=eta_a, eta_b=eta_b,
                    method=method, Dmin=num.Dmin, alpha_snap=ALPHA_SNAP,
                )
        else:
            need_z = any(np.ndim(a) == 2 for a in fa_list)
            compact = sample_scalars_bracketed_compact(
                fa_list, fb_list, alpha_eff, self.mesh, st.lon, st.lat, idx,
                zs=st.z if need_z else None,
                nearest=nn, eta_a=eta_a, eta_b=eta_b,
                method=method, Dmin=num.Dmin, alpha_snap=ALPHA_SNAP,
            )
        if idx.size == P:
            return compact
        out = []
        for c in compact:
            full = np.full(P, np.nan, dtype=np.float64)
            full[idx] = c
            out.append(full)
        return out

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
        if self.on_sides and self.three_d:
            def one(snap):
                return list(self._side3d_one(snap, where, st, idx)[:2])
        else:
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
        if quantity == "w" and self.on_sides:
            def one(snap):
                return [self._side3d_one(snap, where, st, idx)[2]]
        elif quantity == "w":
            nn_full = _scatter(self._nearest(where, st, idx)[idx], idx, P)

            def one(snap):
                return [self._w_one(snap, st, mask, nn_full)]
        else:
            if not self.on_sides and self.dump is None:
                return self.sample_scalars((quantity,), where, mask)[0]
            nn_full = _scatter(self._nearest(where, st, idx)[idx], idx, P)

            def one(snap):
                return [self._scalar_one(quantity, where, snap, st, mask, nn_full)]
        alpha, xa, xb, (x,) = self._in_bracket(where, one)
        x = np.array(x, dtype=np.float64)
        self._record(where, (quantity,), idx, st, alpha, xa, xb, (x,))
        return x
