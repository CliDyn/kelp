# KELP vertical motion: the vertical velocity `W`

> **Covers:** the sign and the meaning of `W` per reader, the sigma and zstar forms, its interpolation to the particle, and runs without it in the files (`mode.w_source: zero` or `continuity`).
> **Index of the guide:** [vertical.md](../vertical.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/numerics/vertical.py:interp_w_spatial`, `src/kelp/numerics/vertical_sigma.py:interp_w_sigma_spatial`, `src/kelp/numerics/vertical_sigma.py:sigma_column_height`, `src/kelp/numerics/sigma_nodes.py:carry`, `src/kelp/readers/__init__.py:resolve_w_sign`, `src/kelp/readers/_w_source.py`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 3. Vertical velocity `W` interpolation

**What `W` means inside KELP, and what the files contain.** The tracker
integrates `z += W·dt` with `z` the positive-down depth, so the internal
`VelocityField.w` is the **positive-down rate of the tracked depth**, on the
`K` interfaces. Ocean models write the opposite sign, and each reader
converts once, at read time (`src/kelp/readers/__init__.py:resolve_w_sign`):

| Producer (reader) | Variable | File convention | Conversion |
|---|---|---|---|
| FESOM2 (`fesom2`) | `w` on `nz` | positive **up**; zstar: the velocity *through* the moving interfaces (`oce_ale.F90:vert_vel_ale`) | negated |
| HEALPix CORE2 twins (`healpix`) | `wo` | positive up (remapped FESOM2 `w`) | negated |
| FESOM 1.4 (`fesom14`) | `wo` on the levels | positive up (published: `standard_name = upward_sea_water_velocity`; raw output: no attribute, the family default) | negated |
| ng5 IFS-FESOM (`healpix`) | `avg_wo` | positive up ("Time-mean upward sea water velocity"; +2·10⁻⁵ m/s at 50 m in the equatorial Pacific) | negated |
| FESOM-C (`fesomc`) | `w` (= `Wvel`) on `sigma` | positive **up**; the flux through the **sigma interfaces** per unit area, zero at the surface and the bottom (`fv_3D_vel.F90:vert_vel_sigma`) | negated; the step integrates the sigma fraction with it (below); `w_cart` is refused |
| FVCOM (`fvcom`) | `omega` on `siglev` | positive **up**, m/s, the flow through the sigma levels, whatever the unit in the files says | as FESOM-C; `ww` is refused |
| Currents at cell centres (`lonlat_centre`) | `wo` | positive up | negated |
| C-grids (`nemo` `cgrid`, `mitgcm`, `oceananigans`, `mom6`, `icon`, `roms`) | none is read | — | computed from the flow through the sides of the cells ([velocity_interpolation.md](../velocity_interpolation.md) §8), positive down from the start |
| `utils/reconstruct_w.py` output | `w` | positive **down** (KELP internal), stamped `positive = "down"` | none |
| `utils/reconstruct_w_healpix.py` output (`healpix`, `data.ncinput_w`) | `avg_wo` on `level_w` | positive up, stamped `positive = "up"` and `standard_name = upward_sea_water_velocity` (`w_reconstruction.md` §6) | negated |

The file's convention is resolved as `mode.w_positive` (`up`/`down`) >
the variable's CF `positive` attribute > its CF `standard_name`
(`upward_…`/`downward_…`) > the reader's producer default. A file that is positive down
and does not say so needs `mode.w_positive: down`. `tests/test_w_sign_contract.py` checks the sign on real output.

*Coastal FESOM (sigma).* FESOM-C writes the sigma-coordinate vertical
velocity `w` (`Wvel`): the flux through the sigma interfaces per unit area,
positive up, zero at the surface and the bottom. With `q = (1 − σ) H` the
depth below the moving surface and `H = d + η`, the particle's sigma level
obeys `dσ/dt = Wvel/H`, i.e. its sigma fraction `s = q/H = 1 − σ` obeys

`ds/dt = −Wvel / H` .

(Written as a depth rate this is `dq/dt = (1 − σ)(η_t + u·∇H) − Wvel`; the
sigma form carries the moving surface and the flow along a sloping bottom
without any derivative of `η` or `H`.) The reader supplies `W = −Wvel` on the
interfaces (sign per `mode.w_positive`, default up). The integrators
(`numerics/integrators.py`, `_euler/_rk2/_rk4_step_unfused`) advance `s` with
`ds/dt = W/H_p` at every RK stage and place the particle at
`z = s·H_p(x_stage, t_stage)`, and at the end at `z = s_new·H_p(x_new, t_end)`;
`H_p = max(d + η, D_min)` is the column height interpolated at the particle
by the same horizontal method as W (`numerics/vertical_sigma.py:
sigma_column_height`; exact for a linear bottom with `leastsq` and
`barycentric`, the nearest node's column with `nearest`), and `η` at each
stage is the step's own temporal interpolant (linear, PCHIP, across the cycle
seam). The surface at the start and at the end of every step comes from
one function of time in the tracking layer (`tracking.py:_eta_at_time`: the
PCHIP value where a 4-snapshot stencil exists and PCHIP is on, else the
linear payload blend; in discrete mode the end is the next record), so the
end of one step and the start of the next are bit-identical — `s` is
continuous across steps even where consecutive steps interpolate `η`
differently (a steady-fallback step, `dt` not fitting the file step, between
PCHIP steps blends the surface linearly between its start and end), and a
resumed run reproduces the continuous one. The layer of the horizontal velocity, the depth clamp and the
diffusion kicks use the same `H_p` (the horizontal kick keeps the depth `z` and is refused where it would end below
`H_p - z0b_min`, the Az kick reflects in the end-of-step column); with `mode.uv_vertical: linear` the
horizontal velocity is read at each stage's `s = clip(z / H_p, 0, 1)` instead
of a layer ([uv_in_depth.md](uv_in_depth.md) §2.1). With a linear time interpolant, a linear
bottom and a uniform `σ̇` the discrete solution is exact
(`tests/test_fesomc_w_contract.py::TestSigmaIntegration`: tide + slope +
flow + flux, Euler/RK2/RK4, forward/backward, uniform and stretched σ, to
1e-9 relative); with a `σ̇` linear in `s` (an exponential exact solution) the
schemes converge at orders 1/2/4 (`TestSigmaStepOrder`).

Where the sigma levels differ from node to node (FVCOM), the continuous layer
number `s` obeys `ds/dt = W / (H · Δp_k)`, with `Δp_k` the share of the water
column that layer `k` occupies at the particle. Within a step it is carried as
a share `q` of the column where the step began: `dq/dt = (W / H) · (Δp_{0,k} /
Δp_k)`, where `Δp_{0,k}` and `Δp_k` are the shares of the stage's layer `k` at
the start of the step and at the stage (`src/kelp/numerics/sigma_nodes.py:carry`).
With `numerics.w_interp: barycentric`, the column height `H` comes from the
same triangle as the blended levels; `nearest` and `idw` let a level jump
between two nodes.

W is sampled **along the sigma surfaces**: every neighbour column of the
horizontal stencil is evaluated at the particle's σ, `z_j = (z/H_p)·H_j`
(`numerics/vertical_sigma.py`), or, where the levels differ from node to node,
at the particle's layer number; sampling at the particle's depth mixes sigma
levels on a sloping bottom. FESOM-C's other diagnostic, `w_cart`
(`vert_vel_cart`), is **refused**: its flux term is `z_mid (Wvel_t − Wvel_b)`
instead of `z_t Wvel_t − z_b Wvel_b`, so it lacks the dia-sigma part of the
Cartesian velocity. On sigma meshes the recorded `vel_w` is `W = −Wvel`, the
dia-sigma flux positive down, not the rate of `z` (the flow value: the same sign in forward and
backward runs, like `vel_u`/`vel_v`). As for every recorded velocity (output format 2,
`io_and_time/output_details.md` §5.4), it is the value evaluated at the start of the step that
ends at the record, NaN wherever the particle was not alive through that step,
and a 2-D run writes no `vel_w` variable at all.

*zstar.* FESOM2's `w` is not the Cartesian vertical velocity: interfaces
sit at fixed zstar coordinate `s` and move with the sea surface, and `w` is
the flow through them. The particle's zstar coordinate obeys
`ds/dt = w·H/(H+η)`; KELP integrates `w` itself on the fixed reference levels
(where the horizontal velocities also live), i.e. it drops the factor
`H/(H+η)` — a relative error `η/H` in the vertical RATE (about 10⁻⁴ in the deep
ocean, 1–2 % on a 50–100 m shelf). Integrated over a trajectory this is at most
`η/H` times the particle's total vertical excursion, and it can accumulate
when `w` and `η` are correlated. Separately, the recorded depth is the zstar
(reference) depth, which differs from the physical depth by `η·(1 − z/H)` at
any instant (at most |η|, under a metre in CORE2).

Interpolating `W` to the particle is a **two-stage** operation: first a vertical
interpolation that collapses the `(K, N)` interface field to one value per node
at the particle's depth, then a horizontal combine that blends those node values
into a single value at the particle's longitude and latitude.

**Stage 1 — vertical, per node.** At each node involved, `W` is linearly
interpolated between the two interfaces that bracket the particle depth (the
layer found in [layers.md](layers.md) §2), with hard clamping to the surface and bottom interface (no
extrapolation past the ends of the column). The z-level kernel is
`interp_w_linear` (`src/kelp/numerics/vertical.py:interp_w_linear`, single
particle `_interp_w_linear_single`); the sigma kernel is `interp_w_sigma_linear`
(`src/kelp/numerics/vertical_sigma.py:interp_w_sigma_linear`), which
reconstructs the interface depths from `H` exactly as in [layers.md](layers.md) §1 before bracketing.
The formula for this linear blend is in `interpolation.md` §2 and is not repeated
here.

**Stage 2 — horizontal combine.** The per-node `W` values from the 1-ring
stencil around the nearest node — the centre node plus the unique nodes of the
elements touching it, built by `_collect_neighbour_nodes`
(`src/kelp/numerics/vertical.py:_collect_neighbour_nodes`) — are combined by
one of four methods, selected with the configuration key `numerics.w_interp`:

- **`nearest`** — use the vertical profile at the nearest node only (it does not
  enter the horizontal stencil at all);
- **`leastsq`** *(the default)* — a least-squares plane fit over the 1-ring node
  values;
- **`barycentric`** — locate the 1-ring element that contains the particle and
  blend its vertex `W` values;
- **`idw`** — inverse-distance-squared weighting over the 1-ring nodes.

These are dispatched by integer flag inside the kernels — the constants are
`W_NEAREST = 0`, `W_LEASTSQ = 1`, `W_BARYCENTRIC = 2`, `W_IDW = 3` — so the hot
loop never branches on a string. The dispatcher is `interp_w_spatial`
(`src/kelp/numerics/vertical.py:interp_w_spatial`) for z-levels and
`interp_w_sigma_spatial`
(`src/kelp/numerics/vertical_sigma.py:interp_w_sigma_spatial`) for sigma; the
per-method formulas are in `interpolation.md` §3 and are not re-derived here.

**Bottom-aware per-neighbour clamping.** When stage 1 samples the vertical
profile at a *neighbour* node, the evaluation depth is clamped to that
neighbour's own bottom: `z_eval = min(z, node_bottom)`. Without this, a particle
near the sea floor could pull a below-bottom `W` from a shallower neighbour into
the horizontal blend. Clamping each neighbour to its own column keeps the
contribution physical. Every method also degrades gracefully — if its stencil is
unusable (too few neighbours, a singular fit matrix, or no containing element),
it falls back to the nearest-node bottom-aware profile value, so finite data
always give a finite `W`.

### 3.1 No vertical motion of the water: `mode.w_source: zero`

Many archives hold `u` and `v` but no vertical velocity. `mode.w_source: zero` runs them in 3-D: the reader looks for no w and
computes none, and the water has **no vertical motion relative to the layers**. It works with every reader. The run and `kelp info`
say `vertical velocity of the water: none (mode.w_source: zero)`, and the output has the attribute `w_source`.

What a particle without own motion then does depends on the mesh:

- On z-levels with velocities at nodes or elements (FESOM2, FESOM 1.4, HEALPix) its depth stays the same, and it is held above a floor that rises.
- With velocities on the cell sides (C-grids, `lonlat_centre`) it keeps its fractional level. In a cell whose lowest layer is thinner
  or thicker, its depth changes with it: metres on a shelf, 100 m and more in thick deep layers. With layers that move, it rises and falls with the sea surface.
- On sigma levels (FESOM-C, FVCOM) it keeps its place among the levels, so it follows the bottom as they do: with one table for all nodes that is its share of the water column.

Everything else still acts: the speeds of the physics modules (settling, swimming), vertical mixing (`diffusion.az_const` or `var_az`) and the rules at
the surface and the floor. The statistic `w` is then 0.

**When it fits:** particles that sink, rise or swim much faster than the water moves up and down; short runs near the surface; a
test of how much w matters. **When it does not fit:** upwelling, fronts, convection, the deep circulation. There, use output with w, or compute it
where KELP can ([w_reconstruction.md](../w_reconstruction.md)). In a report say that w was set to zero.

`file` is the opposite statement: w comes from the files. Readers that compute w from the flow (NEMO `cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS) refuse
it. A resumed run must have the same `w_source` as the first one.

### 3.2 w from u and v: `mode.w_source: continuity`

Water keeps its volume, so u and v of all layers give the flow between them. FVCOM files are run in this way where they lack `omega`: [fvcom.md](../fvcom.md) §3.
The readers named above always do so; there the key changes nothing. FESOM2, FESOM 1.4, FESOM-C, HEALPix and `lonlat_centre` refuse it. For FESOM2 and HEALPix a tool
computes w before the run ([w_reconstruction.md](../w_reconstruction.md)).
