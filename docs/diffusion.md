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
degrees. A kick on the longitude–latitude chart (`dx / (cos(lat)·METERS_PER_DEG_LAT)`
degrees of longitude, `dy / METERS_PER_DEG_LAT` of latitude) would lack the metric drift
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
  horizontal variable-`Kh` schemes) is part of the diffusion, not of the
  advection, so it also uses `|dt|`. Backward tracking with diffusion follows
  the adjoint of the advection-diffusion equation, which for incompressible
  flow is `dX = (-u + ∇K) dτ + √(2K) dW`: the advection reverses, the drift
  and the spreading do not. (The vertical `A_z` kick uses `|dt|` as well, §7.)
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

On every mesh (except a 2-D side-velocity run with diffusion alone, without physics modules and without beaching), KELP also checks the straight line of the step against the coast so a horizontal kick cannot jump over a strip of land into water behind it ([beaching.md](beaching.md) section 7).

**The bed in 3-D.** On every mesh the kick is made at constant depth, and one that
would end below the bed is not made (§6, step 5), from both sides of a slope alike:
evenly filled water stays even. Without `A_z` a random walk is purely horizontal.

On side-velocity meshes with a dry ring (such as NEMO with `mesh.nemo_grid: cgrid`, `nemo.md`, and MITgcm, `mitgcm.md`), the coast behaviour differs between 2-D and 3-D. In 2-D without beaching and without a physics module, the first land cell is open to the kick, and in 2-D with physics modules (beaching off) any step ending in a dry cell or crossing land marks the particle `OUTSIDE` (`OUT_OF_BOUNDS`) at its step-start position (`cgrid_modules.md` section 3). With `numerics.beaching` enabled (`criteria: [on_failure]`, `beaching.md` section 6), 2-D kicks onto or across land strand as `BEACHED` (`resuspension: never`) or hold particles at the coast (`resuspension: auto`, `min_wet_steps: 1`), while closed sides distinguish coasts from open crop edges. In 3-D on side-velocity meshes, a horizontal kick that ends in a dry cell, leads across a closed coast (including a closed border of the raster), or ends below the end cell's bed is rejected instead: the particle keeps its projected end-of-flow position and column (`nemo/vertical_and_mixing.md` section 4b, `beaching.md` section 7), so 3-D mixing alone strands no particle under `on_failure`, while a kick over an open edge reverts to the step-start position and marks the particle `OUTSIDE` (`OUT_OF_BOUNDS`).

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
bit (`tests/test_sharding.py::TestStochasticShards`). A pulsed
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
(`mode.uv_vertical: linear`, `vertical/uv_in_depth.md` §2.1) composes with the `split`
uniform kick and the Az kick unchanged: the deterministic part of the step is
the depth-linear step, the kicks follow as above; `em`/`m1` stay 2-D only.

On side-velocity meshes (`uv_interp: side`, such as NEMO with `mesh.nemo_grid: cgrid` or MITgcm with `mesh.type: mitgcm`), `uniform` horizontal diffusion runs in both 2-D and 3-D (with `kh_zonal == kh_meridional` and `nemo_partial_cells: shrunk` in 3-D), together with vertical `A_z` mixing in 3-D (`az_const` on every side-velocity reader, and `var_az` on NEMO `cgrid` and ROMS). `em`/`m1`, unequal `kh_zonal` and `kh_meridional` in 3-D, and 3-D diffusion with `nemo_partial_cells: porous` are refused (`side_checks.py`, `nemo/vertical_and_mixing.md` §4b and `nemo/refusals.md` §6).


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
   kick pushed off the domain (interpolation failed or it left the mesh) or
   carried across land (checked along the straight line of the step,
   [beaching.md](beaching.md) section 7, except in 2-D side-velocity runs
   without beaching and without physics modules) is reverted to its position at
   the start of the step (before the deterministic step, not only before the
   kick) and marked `OUTSIDE`. On side-velocity meshes in
   3-D (`apply_side_kicks`), wet alive particles are first projected into their
   cell's wet column `[z_top, bed]` (`into_column`, with
   `bed = floor - 1e-3 m`): a horizontal kick that ends in a dry cell, leads
   across land or over a closed raster border (`stopped_on_the_way`), or ends
   below the end cell's bed (`z > end.bed`) is rejected so the particle keeps
   its projected end-of-flow position and column
   (`nemo/vertical_and_mixing.md` section 4b), whereas a kick that leaves the
   mesh over an open edge reverts to the step-start position and marks the
   particle `OUTSIDE` (`OUT_OF_BOUNDS`). A kick into the ice of an ice shelf is
   not made on any mesh (`vertical/ice_shelves.md` §6.4).

5. In 3-D (only `uniform`/`split`) the kick keeps the depth `z`, in metres. On
   node and element meshes a kick that ends below the bed there (z-levels: that
   of the nearest node; sigma: `H_p - z0b_min` at the end of the step) is refused:
   the particle stays `ALIVE` where the deterministic step has left it, also when
   the kick led over a strip of land. Step 6 is made all the same.
   Particles that lie on the surface are kicked there, whatever `w` of the step.

6. When the vertical Az kick is enabled (§7), `_apply_split_az_kick` runs last
   inside the integrator: it moves only `z`, inside the local column, so it
   needs no re-validation. In a 3-D run whose physics modules have an active vertical
   column step, `engine/column.py:hand_over_kick` turns it off in the integrator, and
   the vertical kick runs inside `ColumnStep.step` after it (§7).

When diffusion is disabled, step 1 is the only thing that runs and the rest of
this document is dormant — the output is identical to a pure-advection run.

## 7. Vertical Az diffusion (`az_*`, 3-D runs)

Vertical turbulent mixing is modelled as a separate split kick applied after
the deterministic step and after the horizontal kick, in positive-down depth
coordinates, split into `N_sub` sub-steps of length `h = |dt| / N_sub`
controlled by `az_dt_sub_max`. Both forward (`dt > 0`) and backward (`dt < 0`)
runs use `|dt|`, so mixing and the uniform column equilibrium hold in both
directions.

### Constant `A_z` (`az_const`)

With a constant diffusivity `az_const` (m^2/s, available on every reader and the
only source on HEALPix, FESOM 1.4, MITgcm, Oceananigans, MOM6, ICON-O and `lonlat_centre`), each sub-step adds a Brownian
kick and folds the depth back into the local column by specular reflection
(`diffusion_az_step_meters`, `reflect_depth`):

```text
z_new = reflect_depth(z + sqrt(2 * Az * h) * xi, top, bot),    xi ~ N(0, 1)
```

Specular reflection (never clamping, which would pile particles onto the
boundaries) keeps an evenly distributed column uniform at every step size.

### Spatially varying field `A_z` (`diffusion.var_az`)

When `A_z(z)` varies with depth, a naive Brownian kick piles particles into
quiet water where `A_z` is small. An explicit random walk with a drift term
(Visser 1997) corrects that bias only for very small time steps.

For a field `A_z(z)` (linear in depth between the interfaces `z_levels`), KELP
therefore takes a **Metropolis-adjusted Langevin step** (Roberts and Tweedie
1996; Hastings 1970; Bou-Rabee, Donev and Vanden-Eijnden 2014) in the stretched
coordinate `s = integral of dz / sqrt(2 A_z)` (`numerics/diffusion.py:az_field_kick`).
In the coordinate `s`, the diffusion equation `dc/dt = d/dz(A_z dc/dz)` has unit
noise everywhere and a uniform column in depth has density `p(s) = sqrt(2 A_z)`.
In each sub-step of length `h`:

1. Starting from `s`, the kernel proposes `s' = reflect_depth(s + b + sqrt(h) * xi, 0, L)`,
   where `b = (h / 2) d(ln p)/ds = h * A_z' / (2 * sqrt(2 * A_z))` is capped in
   magnitude at `AZ_DRIFT_MAX * sqrt(h)` (`AZ_DRIFT_MAX = 0.35`) and `L` is the
   length of the mixing interval in `s` (searched out to `AZ_REACH * sqrt(h)`
   with `AZ_REACH = 10.0`).
2. The proposal is accepted with the Hastings probability
   `min(1, p(s') * q(s' -> s) / (p(s) * q(s -> s')))`, where `q` is the folded
   normal proposal density (`_folded_normal`); otherwise the particle stays at
   `z`.

Because the acceptance step enforces detailed balance with respect to `p(s)`,
**particles that are evenly distributed in the water column stay evenly
distributed at any sub-step length and for every profile `A_z(z)`**, including
steep pycnoclines and thin partial bottom cells.

**What is exact at any step and what converges with the step:**

- **Exact at any `h`:** an even column stays even for every profile; nothing
  crosses an interface where `A_z <= 0` (`integral dz / A_z` diverges there, so
  the mixing column is the sub-interval between two such interfaces that holds
  the particle, or the part above the interface when the particle lies on one);
  inside a layer without mixing (`A_z = 0` at both ends), nothing moves.
- **Converges with `h`:** how fast a cloud spreads (Bou-Rabee, Donev and
  Vanden-Eijnden 2014). Where `A_z` changes smoothly, the error of a cloud
  after 6 h is below `0.005` (total variation over layers of 5 m) already at
  `1200 s`. Where `A_z` changes by orders of magnitude from one layer to the
  next, or falls to `0` at an end, the error falls about like `sqrt(h)`: on 60
  columns of a turbulence closure, `0.016`, `0.009`, and `0.006` on average at
  `1200`, `300`, and `75 s` (`0.004` of it counting noise), and in the worst
  column `0.12`, `0.07`, and `0.04`.

**Limits of the kick:**

- A quiet layer of about half a metre or thinner between two mixed layers is
  crossed too slowly even at small sub-steps.
- When settling, rising, or swimming (`modules.buoyancy`, `modules.dvm`,
  `modules.biofouling`, `modules.regulated_sinking`) acts in the same sub-step
  inside the vertical column step, vertical advection is split from the random
  kick; that operator splitting carries an error of first order in the sub-step,
  which also exists with a constant `A_z`.

**Layers that move with the sea surface** ([nemo/moving_layers.md](nemo/moving_layers.md)). The
field `A_z` is given on the layers at rest. For a column stretched by `J` the
kick is therefore made in the column at rest, from the depth `z / J` with the
time `h / J^2`, and its result is multiplied by `J`. In metres the particles
spread as fast as `A_z` says, and an even column stays even. The profile is
that at the start of the step, the column that at its end. A constant `A_z`
needs no scaling: its kick is in metres.

**Sigma layers (FESOM-C)** are such layers too. On the axis `1 - sigma`, from 0
at the surface to 1 at the bed, they are at rest in every column, and the
stretch is the height of the water `H_p` at the particle at the end of the step,
the one from which the bed `H_p - z0b_min` is made. The kick is made at
`z / H_p` with the time `h / H_p^2`. An even column therefore stays even while
the tide moves the surface and the current carries the particles over a sloping
bed, and a cloud spreads by `sqrt(2 A_z t)` metres in shallow and in deep water.

### `A_z` sources and column bounds

Two sources are selected per run:

- `az_const` (m^2/s): a constant, works with every reader and both vertical
  coordinate systems;
- `var_az` (dataset variable name, e.g. FESOM2 `Av`, FESOM-C `snu`, FVCOM `kh`, NEMO `votkeavt`,
  `avt`, `difvho`, or ROMS `AKs`, `AKt`): a full 3-D field, supported on **FESOM2 z-level**, **FESOM-C
  sigma**, **NEMO `cgrid` 3-D** and **ROMS 3-D** runs:
  - On **FESOM2**, the reader loads it as a node-based `(K, N)` array on the
    `nz` interfaces (the same layout and `max_levels` trimming as `w`),
    zero-fills non-finite (below-bottom) entries, and refuses mid-layer (`nz1`)
    variables. A `max_levels` cut above the sea floor makes the last kept
    interface the bottom of the kick: a particle below it is moved up to it, and
    the run and `kelp info` warn. Each particle reads the column of its nearest node (no
    horizontal interpolation).
  - On **FESOM-C**, the variable stands on the nodes and on the interfaces between
    the sigma layers, `(time, sigma, node)` or `(time, node, sigma)`, as the
    vertical velocity `w`, in the files of `data.ncinput` or `data.ncinput_w`. It is the
    eddy viscosity `snu` or the diffusivity of the model's tracers `Kv`, whichever the
    output holds. In the model's code `Kv` is `snu` times the constant `PR_num`, which
    was 0.5 in one copy of the code and 1e-4 in another; some of its mixing schemes
    multiply by a further 0.01. Look it up in the source of
    your run (`fv_var.F90`): with the small value `Kv` hardly mixes the particles, and
    `snu` or a field of your own is the better choice. The viscosity `Av` is on the
    elements. A variable on the layers or on the
    elements is refused with a text that says where it stands. A missing value
    counts as no mixing. `mode.max_levels` cuts it like `w`: the last kept
    interface, a fraction of the depth of the water, is then the bottom of the
    kick, and the run and `kelp info` warn. Each particle reads the column of its
    nearest node.
  - On **NEMO `cgrid`**, the reader loads a W-point variable (from
    `data.ncinput` or a `grid_W` file named in `data.ncinput_scalars`) onto
    the columns of the cells. Negative values above the sea floor count as zero,
    and `A_z` falls to 0 in a straight line at the actual floor of each cell, also
    of a partial or a thicker lowest one (`nemo/vertical_and_mixing.md` §4b).
    Variables not on the W axis or with missing values at wet interfaces above
    the sea floor in any starting record are refused before output.
  - On **ROMS and CROCO**, `AKs` or `AKt` on the interfaces of the layers of the particle's cell, 0 at the bed
    ([roms/mixing.md](roms/mixing.md) §6).
  - The field is time-blended linearly like the other fields
    (`VelocityField.az`, lazily in temporal-interp runs). Any other reader
    (`"diffusion.var_az: the reader of mesh.type 'healpix' reads no field of the
    vertical diffusivity; valid: the constant az_const"`), NEMO `tpoint` (`"diffusion.var_az: mesh.type 'nemo' reads A_z with
    nemo_grid: cgrid only; use the constant az_const"`), MITgcm
    (`"diffusion.var_az: mesh.type 'mitgcm' runs support the constant az_const
    only (the value of its diagnostics at the sea floor is not established)"`)
    with `var_az` set fails before any output through
    `readers.check_az_source` (in `kelp run`, `kelp info`, and `FlowSampler`).

**Reflective column bounds** mirror the deterministic bounds:

| mesh | column |
|---|---|
| z-level (node/element) | `[z_levels[0], depth[nearest node]]` (as `clamp_depth`); from the base of an ice shelf (`vertical/ice_shelves.md` §6.4) |
| cell sides (3-D, also layers that follow the bottom) | `[z_levels[0], bed]` of the containing wet cell, where `bed = floor - 1e-3 m` (`BED_GAP`; with moving layers the floor `J * H0` at the end of the step); `A_z` is zero at `floor`; surfaced particles (`DiffusionStepArgs.surfaced`) skip the vertical kick (`nemo/vertical_and_mixing.md` §4b) |
| sigma | `[0, H_p - z0b_min]`, `H_p = max(depth + eta, Dmin)` interpolated at the particle like `w` with the end-of-step surface (as `clamp_depth_sigma(H_particle=)`); the nearest node's column when called without the step's column |

### The step of the kick (`az_dt_sub_max`) and randomness

The sub-step count is `N_sub = max(1, ceil(|dt| / longest))`
(`numerics/az_substeps.py:az_sub_steps`), where `longest = az_dt_sub_max(dt_sub_max, var_az)`
is:

- **`numerics.diffusion.az_dt_sub_max`** when explicitly set (finite `> 0`, in
  seconds), for either a field or a constant `A_z`;
- **`300 s`** (`AZ_FIELD_DT_SUB_MAX`) by default when `az_dt_sub_max` is `null`
  and `var_az` is set;
- **`null`** (one kick per step, `N_sub = 1`) by default when `az_dt_sub_max`
  is `null` and `az_const` is used.

In a run without a vertical column step, `kelp info` prints
`A_z kick: <n> sub-step(s) of <dt_sub> s in each step` (always with `var_az`,
then followed by `, A_z = <variable>`, and with `az_const` when `N_sub > 1`), the run log appends `in <n> sub-step(s)
of <dt_sub> s` to the `Diffusion:` line, and the trajectory store records
`diffusion_az_n_sub` when `N_sub > 1`.

**Randomness.** Every sub-step `k = 0 .. N_sub - 1` draws from the
counter-based generator (§4) keyed by `(seed, real_id, pid_offset + i, step_i,
component)`:

- the proposal normal uses `(k << 32) | COMP_VERTICAL` (`COMP_VERTICAL = 1`;
  for `k = 0` this equals `1`, matching constant-`A_z` single-step draws);
- for a field `var_az`, the acceptance uniform in `(0, 1)` uses
  `(k << 32) | COMP_VERTICAL_ACCEPT` (`COMP_VERTICAL_ACCEPT = 2`,
  `CORE_COMPONENTS["vertical_accept"] = 2`).

Parallel execution, sharding, and restarts therefore stay bit-identical.

**With physics modules.** When modules move particles vertically (they write
`velocity.vertical`, `boundary.surface`, or `boundary.bottom`), the kick runs
inside the vertical column step (`engine/column.py:ColumnStep`) with the same
sub-steps and random draws: a module with vertical velocity zero gives the
depths of the run without modules bit for bit. A module may request more
sub-steps than `az_dt_sub_max`. Such a run stores `column_n_sub`,
`column_dt_sub_s`, and (when the kick runs and a longest sub-step is in effect)
`column_az_dt_sub_max_s` in the trajectory output. In every 3-D run where the
vertical kick runs, the longest sub-step in effect (`az_dt_sub_max(key, var_az)`)
enters `kelp_run_record` under `numerics.diffusion.az_dt_sub_max`, so `--resume`
refuses a changed value. With an active column step and the kick off, setting
`az_dt_sub_max` emits a warning (`no effect in this run`).

**Configuration** (`numerics.diffusion`, see `configuration/diffusion_and_beaching.md` §3.1):

| key | default | meaning |
|---|---|---|
| `az_enabled` | `false` | master switch for the vertical kick |
| `az_const` | `0.0` | constant `A_z` (m^2/s >= 0), used when `var_az` is unset |
| `var_az` | `null` | dataset `A_z` variable (the runs of §7) |
| `az_dt_sub_max` | `null` (`300.0` s with `var_az`, one kick with `az_const`) | longest sub-step (s, finite `> 0`) of the `A_z` kick: `N_sub = ceil(|dt| / longest)` kicks per step, with and without physics modules |

`az_enabled: false` (default) is byte-identical to runs without vertical
mixing; `az_enabled: true` with a zero source (`az_const: 0`, no `var_az`) is
dormant (no kick, no startup guards, no extra output attributes). At config
load, `az_enabled: true` with `enabled: false` or with `scheme: em|m1` is
refused. With an active source, startup refuses `az_enabled` in 2-D, invalid
`az_dt_sub_max`, an unsupported reader for `var_az`, a missing `var_az`, a
layout mismatch (FESOM2 `nz1` mid-layers; FESOM-C layers or elements; NEMO non-W axis; ROMS not on the interfaces), or missing wet
values in a starting record (NEMO) through `readers.check_az_source` before any
output file is created, in `kelp run`, `kelp info`, and `FlowSampler`. A run
with `var_az` also refuses to fall back to `az_const` if a velocity payload
lacks the field. Multi-year FESOM2 datasets assemble `<var_az>.fesom.<year>.nc`
into the family alongside u/v/w/ssh; on NEMO `cgrid`, a `grid_W` file can be
named in `data.ncinput_scalars` (`nemo/inputs_and_layouts.md` §3). Limitations: no
horizontal interpolation of `A_z`, no `A_z` field on the readers named under "Constant `A_z`",
and `A_z` is blended linearly in time (not PCHIP-reconstructed).

## 8. References

- Bou-Rabee, N., Donev, A., & Vanden-Eijnden, E. (2014). Metropolis integration schemes for self-adjoint diffusions. *Multiscale Modeling & Simulation*, 12(2), 781-831. https://doi.org/10.1137/130937470
- Hastings, W. K. (1970). Monte Carlo sampling methods using Markov chains and their applications. *Biometrika*, 57(1), 97-109. https://doi.org/10.1093/biomet/57.1.97
- Roberts, G. O., & Tweedie, R. L. (1996). Exponential convergence of Langevin distributions and their discrete approximations. *Bernoulli*, 2(4), 341-363. https://doi.org/10.2307/3318418
- Salmon, J. K., Moraes, M. A., Dror, R. O., & Shaw, D. E. (2011). Parallel random numbers: as easy as 1, 2, 3. In *Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC'11)*. https://doi.org/10.1145/2063384.2063405
- Steele, G. L., Lea, D., & Flood, C. H. (2014). Fast splittable pseudorandom number generators. In *Proceedings of the 2014 ACM SIGPLAN International Conference on Object Oriented Programming Systems Languages & Applications (OOPSLA '14)*, 453-472. https://doi.org/10.1145/2660193.2660195
- Thygesen, U. H. (2011). How to reverse time in stochastic particle tracking models. *Journal of Marine Systems*, 88(2), 159-168. https://doi.org/10.1016/j.jmarsys.2011.03.009
- Visser, A. W. (1997). Using random walk models to simulate the vertical distribution of particles in a turbulent water column. *Marine Ecology Progress Series*, 158, 275-281. https://doi.org/10.3354/meps158275
