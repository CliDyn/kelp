# KELP stochastic diffusion

> **Covers:** how a random "kick" is added to each particle to represent turbulent (sub-grid) horizontal mixing — the random-walk model, the three schemes (`uniform` / `em` / `m1`), the deterministic drift correction that variable-diffusivity schemes need, the counter-based random-number generator, and how the kick composes with the deterministic integrator.
> **Does not cover:** the deterministic advection step itself (see `time_integration.md`); how the diffusivity field `Kh` and its gradient are sampled in space (see `interpolation.md` §5); the YAML keys that turn diffusion on and configure it (see `configuration/diffusion_and_beaching.md` §3.1).
> **Code:** `src/kelp/numerics/diffusion.py:diffusion_uniform_step_meters`, `src/kelp/numerics/diffusion.py:diffusion_em_step_meters`, `src/kelp/numerics/diffusion.py:_philox_uint64` (authoritative implementation).
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

A Lagrangian particle moved by nothing but the resolved velocity field traces a
single smooth streamline. Real ocean tracers do not: on top of the large-scale
flow there is turbulent stirring at scales the model grid does not resolve.
KELP represents that unresolved stirring as a **random displacement** added
to each particle every step — a random walk superimposed on the deterministic
advection. This document explains the physics of that kick, the three numerical
schemes that produce it, the correction term the spatially-varying schemes need
to stay physically faithful, and the reproducible random-number machinery behind
it. When diffusion is switched off (the default) none of this runs and the output
is byte-for-byte identical to a pure-advection run.


## 1. Why particles get a random kick

The velocity field read from a model output is an *average* over each grid cell
and each output interval. Motions smaller or faster than that — eddies,
filaments, turbulent overturning — are smoothed away. Yet those motions do real
work: they disperse a patch of dye, mix a plume, spread a population of larvae.
The standard way to put that dispersion back into a particle model is to add, at
every step, a small random displacement drawn from a normal distribution. This
turns each trajectory into a *realization* of a random walk.

The justification is a correspondence between the random walk and a partial
differential equation. If a large ensemble of particles is released and each one
is advected by the resolved flow plus an independent random kick of the right
size, then the **density** of those particles evolves according to the
advection-diffusion equation — the same equation a concentration field would
obey. A single particle is one noisy sample; the physically meaningful quantity
is the statistics over many particles. The concentration at a place and time is
recovered by counting how many particles land there across the ensemble.

The kick size is fixed by one requirement: the spread of the particle cloud must
grow at the rate the diffusion coefficient prescribes. For a diffusivity `Kh`
(units of square metres per second), the variance of an initially-point cloud
grows linearly in time,

$$
\sigma^2 = 2\,K_h\,t .
$$

Every scheme below is built so that its per-step random displacement reproduces
exactly this variance growth. The factor of two and the square-root structure of
the kick (next section) both come straight from this relation.


## 2. The displacement

Diffusion is computed as a displacement in **metres** on the local tangent
plane (`dx` east, `dy` north) and applied **along the great circle** with that
initial tangent — the exponential map of the sphere, radius
`R = METERS_PER_DEG_LAT / DEG2RAD` (the tracker's metric), implemented in
`sphere_displace` / `sphere_displace_arrays` (`numerics/diffusion.py`). A pure
northward kick of `dy` metres still moves exactly `dy / METERS_PER_DEG_LAT`
degrees. Until 2026-09-23 the kick was applied on the longitude–latitude chart
(`dx / (cos(lat)·METERS_PER_DEG_LAT)` degrees of longitude, `dy /
METERS_PER_DEG_LAT` of latitude); that walk lacks the metric drift
`−K tan(lat)/R` of the diffusion operator on the sphere (its generator on
`sin(lat)` is half the correct one, its equilibrium is uniform in latitude, not
in area). For an isotropic constant `K` the great-circle kick is rotation-invariant, so it keeps
the uniform area density exactly (it is a weak first-order step in time, not the
exact heat kernel); it does not depend on the coordinate frame and passes through a pole. A diagonal
tensor with `Kx ≠ Ky` gets the extra northward drift `(Kx − Ky) tan(lat)/R · |dt|`
(`anisotropic_metric_drift_m`; latitude capped at 89.9°, where east/north
anisotropy stops being defined). In the combined Euler scheme the diffusive
part moves along the great circle from the start position and the advection
keeps the chart step of the deterministic update; the deterministic
integrators themselves are unchanged (`time_integration.md` §1).

The full per-step horizontal update for a particle is the deterministic move plus
the random kick. Writing the deterministic velocity as `u` and the random
standard-normal draws as `R` (mean zero, variance one):

$$
\Delta x = u\,\Delta t \;+\; R\,\sqrt{2\,K_h\,|\Delta t|} .
$$

The deterministic part scales with `dt`; the random part scales with the *square
root* of `dt` — that is what makes the variance grow linearly in time
(`(\sqrt{2K_h\,\Delta t})^2 = 2K_h\,\Delta t`), matching §1. Diffusion is
**anisotropic**: the zonal and meridional directions carry separate diffusivities
(`kh_zonal`, `kh_meridional`), so the two axes get independent kicks with their
own amplitudes and their own normal draws.

Two sign rules make the kick correct under both forward and backward integration:

- The **advection** (the deterministic velocity term) uses the *signed* `dt` —
  positive when tracking forward in time, negative when tracking backward — so
  advection
  reverses cleanly.
- The **noise** amplitude uses `√|dt|`, the magnitude only. Random spreading is
  irreversible: a cloud spreads going forward *and* going backward, so the kick
  magnitude must not change sign. This is why the schemes below take `|dt|` under
  the square root while the advection keeps the signed `dt`.
- The **diffusivity-gradient drift** (`∂K`, the Itô correction of the
  variable-`Kh` schemes and of the vertical `Az` kick) is part of the diffusion,
  not of the advection, so it also uses `|dt|`. Backward tracking with
  diffusion follows the adjoint of the advection–diffusion equation, which
  for incompressible flow is `dX = (−u + ∇K) dτ + √(2K) dW`: the advection
  reverses, the drift and the spreading do not. (Until 2026-09-23 the drift
  used the signed `dt`; a backward ensemble then drifted into low-diffusivity
  water — stationary density ∝ `K⁻²` in a closed column instead of uniform.)
  This is still backward advection with Fickian spreading, not the
  conditional time reversal of a stochastic process (Thygesen 2011); the
  backward cloud is not a validated source-probability distribution.

The metre-space kernels (`diffusion_uniform_step_meters` and the EM/M1 kernels)
return `(dx, dy)` in metres; the integrator moves the particle along the great circle.


## 3. Three schemes

KELP offers three diffusion schemes, selected by `numerics.diffusion.scheme`
(`configuration/diffusion_and_beaching.md` §3.1). They differ in whether the diffusivity is a single
constant or a spatially-varying field, and — when it varies — in how carefully
they correct for that variation.

### A coast loses particles

A coast is not closed to the random walk on FESOM and HEALPix meshes. A kick that ends
beyond the edge of the mesh ends the particle (`outside`), so **every coast acts as a
sink**. The numbers of a synthetic case, a tracer spread evenly from 0 to 30 km off a
straight coast, `K = 100 m²/s`, no current:

| | alive after 1 day | after 10 days | density 0-5 km off the coast after 10 days |
|---|---|---|---|
| no beaching | 90 % | **66 %** | **0.16** |
| `criteria: [on_failure]`, `resuspension: auto`, `min_wet_steps: 1` | 100 % | 100 % | 0.98 |
| exact, closed coast | 100 % | 100 % | 0.98 |

The loss is that of a perfectly absorbing coast (65 % left after 10 days by hand). It
reaches about `sqrt(4·K·t)` offshore: 6 km after a day and 19 km after ten for this `K`.

What to do:

- **A tracer that must stay in the water** (a dissolved substance, plankton): close the
  coast with the beaching model. A particle whose step crosses the coast goes back to where
  the step began, and into the water again in the same step:

  ```yaml
  numerics:
    diffusion: {enabled: true, scheme: uniform, kh_zonal: 100.0, kh_meridional: 100.0}
    beaching:
      enabled: true
      criteria: [on_failure]
      resuspension: auto
      min_wet_steps: 1
  ```

  On a regional mesh this also holds the particles at the **open boundary**, which the mesh
  does not tell from a coast, and `depth_min` must stay below the depth of the shallowest
  water (a stranded particle is released only where it is wet, `beaching.md` §3).
- **Something that may strand**: `criteria: [on_failure]` with `resuspension: never` or
  `stochastic`; the losses are then counted as `beached`.
- Otherwise leave a margin of a few `sqrt(4·K·t)` between the coast and the region of
  interest, and report the share that ended at the coast.

On side-velocity meshes with a dry ring (such as NEMO with `mesh.nemo_grid: cgrid`, `nemo.md`, and MITgcm, `mitgcm.md`), the coast behaviour differs between 2-D and 3-D. In 2-D without beaching and without a physics module, the first land cell is open to the kick, and in 2-D with physics modules (beaching off) any step ending in a dry cell marks the particle `OUTSIDE` (`OUT_OF_BOUNDS`) at its step-start position (`nemo.md` §5b). With `numerics.beaching` enabled (`criteria: [on_failure]`, `beaching.md` §6), 2-D kicks onto land strand as `BEACHED` (`resuspension: never`) or hold particles at the coast (`resuspension: auto`, `min_wet_steps: 1`), while closed sides distinguish coasts from open crop edges. In 3-D on side-velocity meshes, a horizontal kick that ends in a dry cell, leaves the mesh over a closed border of the raster (`core/side_grid.py:coast_cells`), or ends below the end cell's bed is rejected instead: the particle keeps its projected end-of-flow position and column (`nemo.md` §4b), so 3-D mixing alone strands no particle under `on_failure`, while a kick over an open edge reverts to the step-start position and marks the particle `OUTSIDE` (`OUT_OF_BOUNDS`).

### `uniform` — constant diffusivity, plain Brownian kick

The diffusivity is a single pair of scalars taken from the config
(`kh_zonal`, `kh_meridional`), constant everywhere. The displacement is the pure
Brownian increment with no drift term, implemented by
`diffusion_uniform_step_meters`:

$$
\Delta x = \sqrt{2\,K_x}\,\sqrt{|\Delta t|}\,N_1,
\qquad
\Delta y = \sqrt{2\,K_y}\,\sqrt{|\Delta t|}\,N_2,
$$

where `(N_1, N_2)` is an independent standard-normal pair. Because `Kh` is
constant there is no spatial gradient to worry about, so this scheme adds nothing
but the random kick. It is the only scheme available in 3D.

### `em` — Euler-Maruyama, with the drift correction for varying `Kh`

When the diffusivity varies in space — read from the dataset as a field rather
than a config scalar — a naive random walk produces a physical artefact. A pure
random kick whose *amplitude* depends on the local `Kh` spends more time, and
takes shorter steps, in low-diffusivity regions, so particles spuriously pile up
where `Kh` is small. That is not what real diffusion does: Fick's law moves tracer
*down* the diffusivity gradient, away from the bias, leaving a uniform tracer
field uniform. (A reader whose output holds no Kh fields refuses `em` and `m1`
before the output file exists: FESOM 1.4, `mesh.type: fesom14`, where the
`uniform` scheme works.)

The fix is a deterministic **drift correction** equal to the gradient of the
diffusivity, `∂Kh/∂x`. Added to the advecting velocity, it exactly cancels the
spurious accumulation and restores Fickian behaviour. This is the Euler-Maruyama
discretization of the stochastic differential equation

$$
dx = \bigl(u + \partial_x K_x\bigr)\,dt \;+\; \sqrt{2\,K_x}\;dW,
$$

with the analogous equation in `y`. Here `dW` is the Wiener increment, realized
as `N·√|dt|`. The implementation is `diffusion_em_step_meters`: the
advection `u` multiplies the signed `dt`, the drift `∂Kh/∂x` multiplies `|dt|`,
and the `√(2Kh)·√|dt|·N` noise uses `|dt|`. The value of `Kh` and the gradient `∂Kh/∂x` are sampled from the dataset
field at the particle position — a least-squares plane fit for the value and a
central difference at `±dres_m` for the gradient, with a fallback chain when an
offset point falls off the mesh. Those sampling formulas live in
`interpolation.md` §5.

### `m1` — Milstein, one order higher (with a caveat)

The Milstein scheme (`diffusion_m1_step_meters`) adds the next term in the
stochastic Taylor expansion — a quadratic-variation correction proportional to
`∂Kh · (N² − 1)` — on top of the Euler-Maruyama step:

$$
\Delta x = u\,\Delta t + \partial_x K_x\,|\Delta t|
         + \tfrac{1}{2}\,\partial_x K_x\,|\Delta t|\,(N_1^2 - 1)
         + \sqrt{2\,K_x}\,\sqrt{|\Delta t|}\,N_1 .
$$

When `∂Kh = 0` this reduces exactly to Euler-Maruyama. The extra term is only a
rigorous higher-order improvement for a **separable** diagonal diffusivity
(`Kx = Kx(x)`, `Ky = Ky(y)`): the cross-derivative iterated-integral terms that a
general two-dimensional varying `Kh` would require are not implemented. When `m1`
is used with a genuinely spatially-varying field the code emits a single
`RuntimeWarning` per realization and process (keyed by seed, realization and scheme, so a
fresh blended `Kh` array every step does not repeat it, and a second run in the same
process with the same seed stays silent) to flag the limitation. For general 2-D `Kh`,
`em` is the safer choice.


## 4. Counter-based random numbers (reproducible randomness)

A naive Monte Carlo run pulls draws from a single global generator advanced one
sample at a time. That breaks two things KELP needs: parallel execution
(threads racing for the next draw give run-to-run-different results) and restart
(resuming from a checkpoint cannot replay the exact stream a continuous run would
have produced). KELP sidesteps both by using a **counter-based** generator:
there is no evolving state at all. Every draw is a pure hash of a key tuple

$$
(\text{seed},\ \text{real\_id},\ \text{particle\_i},\ \text{step\_i},\ \text{component}).
$$

The hash is `_philox_uint64` — a five-key, order-sensitive mixer built from
SplitMix64 rounds (swapping any two keys changes the output). Despite the
name, the algorithm is **not** Philox: the function is counter-based in the
spirit of Salmon et al. (2011) — from whom the name stuck — but the mixing
itself is a keyed SplitMix64 chain (Steele, Lea & Flood 2014). Its 64-bit result
is turned into a pair of independent standard normals by `_normal_pair`, which
splits the bits into two uniforms and applies the Box-Muller transform. The
horizontal kick consumes that pair under the `COMP_HORIZONTAL` component slot: one
normal for the zonal axis, one for the meridional, drawn together and pairwise
independent.

Because a draw depends only on its key and not on any history, the stream has two
properties that matter:

- **Bit-identical regardless of thread count and order.** Any thread can compute
  any particle's kick at any step in any order and get the same number, because
  the number is a function of the key alone.
- **Restart-safe.** Resuming at `step_i = N` reproduces exactly the draws a single
  continuous run would have made, because step `N`'s key does not depend on step
  `N−1` ever having run.

**The trap.** `particle_i` in the key must be the particle's **original** index in
the `ParticleState` arrays — not the compacted index it gets after dead particles
are squeezed out of an alive-only loop. Using the compaction index would change a
surviving particle's key the moment any earlier particle died, silently altering
its random stream mid-run. The loop kernels are written to pass the stable
original index.

**Shards.** A run over one contiguous block of a larger release keys its draws by
the GLOBAL index `pid_offset + i` (`DiffusionStepArgs.pid_offset`,
`BeachingStepArgs.pid_offset`; resolved by `run_tracking` from
`data.particle_offset` or the `# kelp particle_offset N` header that
`utils/split_seeds.py` writes into every shard file; `run_single_realization`
and `track_particles` take `particle_offset=`). With one common seed, a sharded
run merged by `utils/concat_trajectories.py` equals the unsharded run bit for
bit (`tests/test_sharding.py::TestStochasticShards`, 2026-10-04). A pulsed
release (`time.n_pulses > 1`, or more than one `time.release_dates`) replicates
the seed set and cannot be sharded: any shard header or `data.particle_offset`
next to it is refused, offset 0 included. The merge refuses shards whose
offsets do not follow the merge order when they draw random numbers (output
attribute `random_draws`, stamped by `run_single_realization`, so chain drivers
carry it too) and only warns for deterministic shards. Shards that are independent by
design — a pulsed run split through its restart, one seed per shard — merge with
`independent_shards=True` / `--independent-shards` (stamped on the merged store).

Two knobs control the ensemble. The `seed` (`numerics.diffusion.seed`) makes a run
reproducible: same seed, same trajectories. The `real_id` distinguishes
realizations: when `num_runs > 1`, each realization gets a different `real_id`, so
the same seed produces a family of **independent** ensembles (different random
kicks, same reproducible recipe).


## 5. Composition with the integrator

Diffusion does not run on its own; its kick has to be combined with the
deterministic step from the integrator (`time_integration.md`). How they combine
is the *composition*, set by `numerics.diffusion.composition` but normally left to
auto-resolution by `resolve_composition` in `core/config.py`. There are three modes,
each matched to a scheme/integrator pairing:

- **`split`** — used for the `uniform` scheme with *any* integrator. The
  integrator runs its full deterministic step first; then the dispatch helper
  `_apply_split_diffusion_kick` adds the Brownian kick on top and re-validates the
  result. This is the simplest composition: deterministic move, then noise.

- **`combined`** — used for `em`/`m1` with the Euler integrator. The SDE step
  *replaces* the deterministic Euler step entirely: `_apply_combined_em_step`
  evaluates velocity, the diffusivity value, and its gradient at the start
  position and assembles the whole drift-plus-noise displacement in one kernel.
  Combined mode is **2D only**: a 3-D run with it is refused before any output and by `kelp info` (the integrator's `NotImplementedError` stays as the guard for direct callers).

- **`split_rk`** — used for `em`/`m1` with RK2 or RK4, and it must be opted into
  explicitly (any other composition for this pairing is rejected). The integrator
  runs its deterministic Runge-Kutta step, then `_apply_split_rk_em_kick` adds the
  SDE kick (drift correction plus noise) afterwards. The `kh_eval_position` key
  chooses whether the diffusivity is sampled at the `start` of the step or at the
  post-RK `end` position. This is a pragmatic extension rather than a rigorous SDE
  scheme, so it emits a one-time `RuntimeWarning` per realization; it is also 2D
  only: a 3-D run with it is refused before any output and by `kelp info`.

`resolve_composition` enforces these pairings automatically: `uniform → split`;
`em`/`m1` + Euler → `combined`; `em`/`m1` + RK → the user must set `split_rk`. The
resolved value (not the raw config value) is what gets recorded in the output
metadata. The configuration keys are documented in `configuration/diffusion_and_beaching.md` §3.1.

The kicks never read `u`/`v`, so a horizontal velocity linear in depth
(`mode.uv_vertical: linear`, `vertical.md` §2.1) composes with the `split`
uniform kick and the Az kick unchanged: the deterministic part of the step is
the depth-linear step, the kicks follow as above; `em`/`m1` stay 2-D only.

On side-velocity meshes (`uv_interp: side`, such as NEMO with `mesh.nemo_grid: cgrid` or MITgcm with `mesh.type: mitgcm`), `uniform` horizontal diffusion runs in both 2-D and 3-D (with `kh_zonal == kh_meridional` and `nemo_partial_cells: shrunk` in 3-D), together with vertical `A_z` mixing in 3-D (`az_const` on every side-velocity reader, and `var_az` on NEMO `cgrid`). `em`/`m1`, unequal `kh_zonal` and `kh_meridional` in 3-D, and 3-D diffusion with `nemo_partial_cells: porous` are refused (`side_checks.py`, `nemo.md` Sections 4b and 6).


## 6. What is called when

With diffusion enabled, each tracking step does the following, in order:

1. The integrator computes the deterministic move (`split` and `split_rk` modes)
   or sets up to fold the SDE drift into the move (`combined` mode).

2. The composition-specific helper runs:
   - `_apply_split_diffusion_kick` for `split`,
   - `_apply_combined_em_step` for `combined`,
   - `_apply_split_rk_em_kick` for `split_rk`.

3. Inside that helper, the random kick is drawn from the counter-based generator
   via `_normal_pair(seed, real_id, particle_i, step_i, COMP_HORIZONTAL)`, keyed
   by the particle's **original** index, and the metre-space kernel from §2/§3
   computes the displacement. For `em`/`m1` the helper first samples the
   diffusivity value and gradient at the relevant position (`interpolation.md` §5).

4. The displaced position is **re-validated** against the mesh. On node and
   element meshes (and in 2-D on side-velocity meshes), a particle that the
   kick pushed off the domain (interpolation failed or it left the mesh) is
   reverted to its position at the start of the step (before the deterministic
   step, not only before the kick) and marked `OUTSIDE` -- the same
   revert-on-failure policy the deterministic step uses
   (`time_integration.md`). On side-velocity meshes in 3-D (`apply_side_kicks`),
   wet alive particles are first projected into their cell's wet column
   `[z_top, bed]` (`into_column`, with `bed = floor - 1e-3 m`): a horizontal
   kick whose end point lands in a dry cell, leaves the mesh from a cell beside
   a closed raster border, or lies below the end cell's bed (`z > end.bed`) is
   rejected so the particle keeps its projected end-of-flow position and column
   (`nemo.md` §4b), whereas a kick that leaves the mesh over an open edge
   reverts to the step-start position and marks the particle `OUTSIDE`
   (`OUT_OF_BOUNDS`).

5. In 3D (only `uniform`/`split`), after the horizontal kick on node and
   element meshes the depth `z` is **re-clamped** against the new local water
   column, because the horizontal move may have carried the particle over a
   different bottom depth. On side-velocity meshes in 3-D, no post-kick bottom
   clamping is needed because any horizontal kick that would place a particle
   below the end cell's bed was already rejected in step 4.

6. When the vertical Az kick is enabled (§7), `_apply_split_az_kick` runs last
   inside the integrator: it moves only `z`, inside the local column, so it
   needs no re-validation — **except** when a 3-D run configures physics
   modules with an active vertical column step (`column_active` /
   `module_plan.active`), in which case `engine/column.py:hand_over_kick` clears
   `az_enabled` on the integrator's diffusion arguments so
   `_apply_split_az_kick` is skipped and the vertical kick runs inside
   `ColumnStep.step` after the integrator instead (§7).

When diffusion is disabled, step 1 is the only thing that runs and the rest of
this document is dormant — the output is identical to a pure-advection run.

## 7. Vertical Az diffusion (`az_*`, 3-D runs)

Vertical turbulent mixing is modelled as a separate split kick applied after
the deterministic step and after the horizontal kick, in positive-down depth
coordinates (split into sub-steps with `az_dt_sub_max`):

```
Δz = ∂Az/∂z · |dt|  +  sqrt(2 · Az · |dt|) · ξ,      ξ ~ N(0, 1)
```

The first term is the **Itô drift correction** and it is not optional: without
it particles artificially accumulate wherever Az is small (Visser 1997) — the
stationary density of the drift-free walk is `p ∝ 1/Az`, while the physical
answer for a passive tracer in a closed column is uniform. The well-mixed
condition test (`tests/test_az_diffusion.py::TestApplySplitAzKick::
test_well_mixed_condition`) pins exactly this. The sign convention is friendly:
under the z-up → depth flip both the derivative and the axis change sign, so
the drift is `+∂Az/∂depth` in KELP's positive-down coordinates too. As in
the horizontal kernels, the drift and the noise both use `|dt|`, so a backward
run keeps the drift and the uniform equilibrium (the well-mixed test runs in
both directions).

**Az sources.** Two, selected per run:

- `az_const` (m²/s): a constant, works with every reader and both vertical
  coordinate systems (the gradient is zero, only the column bounds matter);
- `var_az` (dataset variable name, e.g. FESOM2 `Av`, or NEMO `votkeavt`, `avt`,
  `difvho`): a full 3-D field, supported on **FESOM2 z-level** runs and **NEMO
  `cgrid` 3-D** runs:
  - On **FESOM2**, the reader loads it as a node-based `(K, N)` array on the
    `nz` interfaces -- the same layout and `max_levels` trimming as `w` --
    zero-fills non-finite (below-bottom) entries, and rejects mid-layer
    (`nz1`) variables.
  - On **NEMO `cgrid`**, the reader loads a W-point variable (from `data.ncinput`
    or a `grid_W` file named in `data.ncinput_scalars`) onto cell columns as an
    `(M, E)` float64 array on `SideGrid.az_columns` (`readers/_sides.py:az_at_interfaces`),
    clipping negative values above the sea floor to zero, setting `A_z = 0` at
    each wet cell's actual floor, and continuing that lowest wet layer's linear
    profile through every row at or below the floor so partial bottom cells and
    bottom cells thicker than their reference layer have the exact slope down to
    their floor (`nemo.md` Section 4b). Variables not on the W axis or with
    missing values at wet interfaces above the sea floor in any starting record
    are refused before output.
  - The field is time-blended linearly like the other fields (`VelocityField.az`,
    lazily in temporal-interp runs). Any other reader, NEMO `tpoint`
    (`"diffusion.var_az: mesh.type 'nemo' reads A_z with nemo_grid: cgrid only;
    use the constant az_const"`), MITgcm
    (`"diffusion.var_az: mesh.type 'mitgcm' runs support the constant az_const
    only (the value of its diagnostics at the sea floor is not established)"`),
    or a sigma mesh with `var_az` set fails before any output through
    `readers.check_az_source` (in `kelp run`, `kelp info`, and `FlowSampler`).

**Evaluation at the particle.** Az and its gradient come from the
**nearest-node column** (no horizontal interpolation in v1): the value is
linear in z between interface values with the evaluation depth bottom-clamped
to the node bottom; the gradient is the slope of that same linear segment
(on an interface: the segment above it) — the derivative of the interpolant
whose value sets the noise (`az_column_value_gradient`). The well-mixed
condition needs exactly this identity: the half-layer central difference used
until 2026-09-23 straddled the neighbouring interface (at 0.75 m on
Az = 1, 2, 1 m²/s at 0, 1, 2 m it gave 0.5 instead of 1.0), and the uniform
density was then not stationary even for vanishing dt. With the exact slope
the generator conserves the uniform density; the finite-dt Euler step with
reflection keeps an error that grows with the step and can be large, see
*The step of the vertical kick* below.

**Reflective boundaries.** The kicked depth is folded back into the local
column by specular reflection (`reflect_depth`) — never clamped: clamping
would pile particles onto the boundaries and break the well-mixed
equilibrium. The modulo fold handles kicks of any size (multiple bounces),
and the bounds mirror the deterministic clamps exactly:

| mesh | column |
|---|---|
| z-level (node/element) | `[z_levels[0], depth[nearest node]]` (as `clamp_depth`) |
| z-level (side-velocity, 3-D) | `[z_levels[0], bed]` of the containing wet cell, where `bed = floor - 1e-3 m` (`BED_GAP`); `A_z` is zero at `floor`; surfaced particles (`DiffusionStepArgs.surfaced`) skip the vertical kick (`nemo.md` Section 4b) |
| sigma | `[0, H_p - z0b_min]`, `H_p = max(depth + eta, Dmin)` interpolated at the particle like W with the END-of-step surface (as the step's clamp, `clamp_depth_sigma(H_particle=)`); the nearest node's column when called without the step's column |

**Randomness.** One normal per particle per step from the same counter-based
generator (§4), on its own component slot `COMP_VERTICAL = 1` — independent
of the horizontal pair by construction, keyed by the original particle index
and the global step index, so parallel- and restart-safety carry over
unchanged.

**Configuration** (`numerics.diffusion`, see `configuration/diffusion_and_beaching.md` §3.1):

| key | default | meaning |
|---|---|---|
| `az_enabled` | `false` | master switch for the vertical kick |
| `az_const` | `0.0` | constant Az (m²/s ≥ 0), used when `var_az` is unset |
| `var_az` | `null` | dataset Az variable (FESOM2 z-level and NEMO `cgrid` 3-D runs) |
| `az_dt_sub_max` | `null` | the longest sub-step (s, finite > 0) of the `A_z` kick: `N_sub = ceil(|dt| / az_dt_sub_max)` kicks per step, with and without physics modules |
| `az_guard_f` | `null` (`0.01`) | factor `f` in `(0, 1]` of the bound `dt_sub <= f · min 1/|A_z''|`; a longer step draws a warning |

`az_enabled: false` (default) is byte-identical to the previous behaviour;
`az_enabled: true` with a zero source (`az_const: 0`, no `var_az`) is fully
dormant — no kick, no startup guards, no extra output attributes.
Fail-fasts. Two fire at config LOAD, regardless of source: `az_enabled`
under a disabled diffusion block (`enabled: false` — the block would
silently no-op; for a vertical-only run set `enabled: true` and leave the
Kh values at 0), and `az_enabled` with `scheme: em|m1` (v1 composes with
the `uniform`/split path only). With an actual source, startup
additionally rejects `az_enabled` on a 2-D run, an unsupported reader for `var_az`, and a `var_az`
that is missing from the dataset, fails the reader's layout check (FESOM2 `nz1`
mid-layers; NEMO non-W axis), or lacks finite wet values in a starting record
(NEMO) -- all checked through `readers.check_az_source` before any output file
is created, in `kelp run`, `kelp info`, and `FlowSampler`. A run that configured
`var_az` also refuses to fall back to `az_const` if a velocity payload ever
arrives without the field. Multi-year FESOM2 datasets are supported: the exact
per-variable layout assembles `<var_az>.fesom.<year>.nc` (e.g. `Av`) into
the family alongside u/v/w/ssh; on NEMO `cgrid`, a `grid_W` file can be named in
`data.ncinput_scalars` (`nemo.md` Section 3). Limitations (staged): no horizontal
interpolation of Az, no Az field on sigma meshes or MITgcm, Az is not
PCHIP-reconstructed in time (linear blend only, like Kh).

**The step of the vertical kick.** The kick takes `A_z` and its slope at the start of the
step and holds them. Where the slope changes with depth, at the bottom of a mixed layer
above all, a step that is not short against `τ = min 1/|A_z''|` moves particles out of the
layers of strong mixing by the numerics alone: the surface layer empties, as if water
subducted. An even column must stay even; after 10 days it holds (density relative to the
even one, 1 is right; synthetic profiles, 400 m of water):

| `A_z` | step | step / `τ` | 0-5 m | 5-10 | 10-20 | 20-30 | 30-50 | 50-75 m |
|---|---|---|---|---|---|---|---|---|
| largest `5e-2` m²/s at 10 m, `1e-4` at 50 m (`τ` 1070 s) | 3600 s | 3.4 | 0.16 | 0.17 | 0.19 | 0.22 | 0.38 | 2.40 |
| | 1800 s | 1.7 | 0.37 | 0.47 | 0.50 | 0.55 | 0.79 | 1.79 |
| | 600 s | 0.56 | 0.72 | 0.81 | 0.83 | 0.86 | 0.98 | 1.24 |
| | 120 s | 0.11 | 0.96 | 0.93 | 0.97 | 0.95 | 1.01 | 1.05 |
| | 30 s | 0.03 | 0.98 | 1.00 | 0.99 | 0.98 | 1.02 | 1.01 |
| largest `1e-2` at 20 m, `1e-5` at 50 m (`τ` 7730 s) | 3600 s | 0.47 | 0.56 | 0.70 | 0.70 | 0.69 | 0.69 | 1.64 |
| | 600 s | 0.08 | 0.90 | 0.95 | 0.93 | 0.92 | 0.93 | 1.16 |
| | 120 s | 0.016 | 0.98 | 1.01 | 0.97 | 1.00 | 0.98 | 1.04 |

An ordinary step of one hour is therefore wrong for a mixed layer. The rule:

- keep the step of the kick below **`0.01 τ`** for an error of about 1 % in the mixed layer;
  `0.1 τ` leaves 4 to 10 %, `0.5 τ` 17 to 33 %;
- do it with **`numerics.diffusion.az_dt_sub_max`** (s), which splits the kick alone and
  leaves `numerics.dt`, the velocities and the reads as they are. `A_z` is read again at the
  depth of every sub-step. A sub-step costs a small part of a full step: 360 of them per
  step made the first case above (6000 particles, 240 steps) run for 17 s in place of 7 s,
  start-up included. A shorter `numerics.dt` does the same at a higher cost;
- a constant `az_const` has no curvature and needs none.

**The warning.** With a field `var_az` the run and `kelp info` compare the step of the kick
with `f * tau` (`f = az_guard_f`, default 0.01), `tau` from the slope changes at the wet interior
interfaces of all columns
(`A_z'' = (s_k - s_{k-1}) / (0.5 * (dz_k + dz_{k-1}))`,
`numerics/az_substeps.py:az_curvature_bound`). On 3-D side-velocity meshes
(`AzColumns.partial_bottom = True`), the scan also counts the interface directly
above every partial bottom cell, using that cell's actual wet thickness
`min(z[k+1], floor[e]) - z[k]` in the denominator and the stored linear segment's
slope below it. Because partial bottom cells can be thin, the curvature bound is
often short on real grids (with `A_z` of 0.02 m^2/s and bottom cells of 12 to
36 m, about 126 s), so this warning is common; a user can set
`diffusion.az_dt_sub_max`, choose a smaller `numerics.dt`, or accept the warning
near the bed. A longer step draws **one** warning per run
with the ratio, the share of the interfaces and the `az_dt_sub_max` to set. It comes at the
start when the first records exceed the bound; when only a later record does, it comes at
the end and names the worst record. The line `A_z records:` at the end holds the smallest
bound over all records the run read, its record and the step that keeps it. Nothing is
refused, and the number of sub-steps never changes during a run. Raise `az_guard_f` to
accept a larger error knowingly: with `0.1` only steps above `0.1 tau` warn.

**With physics modules.** When modules move particles vertically (they write
`velocity.vertical`, `boundary.surface` or `boundary.bottom`), the kick is made in the
vertical column step (`engine/column.py:ColumnStep`) with the same sub-steps and the same
random numbers (sub-step `k` draws under `(k << 32) | 1`): a module with speed zero gives the
depths of the run without modules bit for bit. A module may ask for more sub-steps than
`az_dt_sub_max` does. Such a run stores `column_n_sub`, `column_dt_sub_s`,
`column_az_curvature_timescale_s` and `column_az_dt_sub_bound_s` in the trajectory; a run
without the column step stores `diffusion_az_n_sub` when it takes sub-steps. A set
`az_dt_sub_max` is part of the run record wherever the kick runs, so `--resume` refuses
another value; `az_guard_f` is part of it only with an active column step. With an active
column step and the kick off, either key draws a warning (`no effect in this run`).

*Caveat (Gräwe et al. 2012):* the curvature criterion `dt_sub << min 1/|A_z''|`
is a local diagnostic guideline derived from the smooth Euler-Maruyama
expansion, not a sufficient accuracy guarantee on its own. On piecewise-linear
ocean-model profiles with sharp mixed-layer bases or pycnoclines, the discrete
curvature at a kink of `∂A_z/∂z` scales inversely with the vertical grid spacing `Δz`, so the
bound can warn aggressively at isolated thin interfaces while sharp diffusivity
transitions still require smaller sub-steps or convergence checks. Use the
warning as a diagnostic signal, and where the result depends on the mixing repeat the
run with half the `az_dt_sub_max` and compare.

## 8. References

- Gräwe, U., Deleersnijder, E., Shah, S. H. A. M., & Heemink, A. W. (2012). Why the Euler scheme in particle tracking is not enough: the shallow-sea pycnocline test case. *Ocean Dynamics*, 62, 501-514. https://doi.org/10.1007/s10236-012-0523-y
- Salmon, J. K., Moraes, M. A., Dror, R. O., & Shaw, D. E. (2011). Parallel random numbers: as easy as 1, 2, 3. In *Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC'11)*. https://doi.org/10.1145/2063384.2063405
- Steele, G. L., Lea, D., & Flood, C. H. (2014). Fast splittable pseudorandom number generators. In *Proceedings of the 2014 ACM SIGPLAN International Conference on Object Oriented Programming Systems Languages & Applications (OOPSLA '14)*, 453-472. https://doi.org/10.1145/2660193.2660195
- Thygesen, U. H. (2011). How to reverse time in stochastic particle tracking models. *Journal of Marine Systems*, 88(2), 159-168. https://doi.org/10.1016/j.jmarsys.2011.03.009
- Visser, A. W. (1997). Using random walk models to simulate the vertical distribution of particles in a turbulent water column. *Marine Ecology Progress Series*, 158, 275-281. https://doi.org/10.3354/meps158275
