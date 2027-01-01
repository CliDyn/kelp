# KELP beaching and resuspension

> **Covers:** the beaching model -- how a particle near the shore can strand (become BEACHED) and later re-float, the four stranding criteria, the stochastic stranding and release timescales, how the post-step hook turns those decisions into status changes, side-velocity C-grid beaching, and how steps that cross land are stopped on every mesh.
> **Does not cover:** the YAML keys that switch beaching on and tune it (see `configuration/diffusion_and_beaching.md` §3.2); the deterministic advection step that moves particles before the hook runs (see `time_integration.md`); how a particle's containing element and the coastal-element flags are computed (see `localization.md` and the mesh notes, [dev/mesh.md](dev/mesh.md)).
> **Code:** `src/kelp/numerics/beaching.py:evaluate_beaching`, `src/kelp/numerics/beaching.py:_bernoulli_draws`, `src/kelp/tracking.py:_apply_beaching_hook`, `src/kelp/engine/coast.py:stopped_on_the_way`, `src/kelp/engine/coast.py:crossed_land`, `src/kelp/engine/coast.py:left_the_mesh`, `src/kelp/engine/coast.py:coast_distance` (authoritative implementation).
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

A real floating tracer — a piece of plastic, an oil droplet, a larva — does not
always stay in the water. When the flow carries it close to land it can wash up
on a beach, lodge in a tidal flat, or snag on a coastline and stop moving. Later,
a rising tide or a change in the current can lift it off again and return it to
the water. KELP models this with a **beaching layer**: a set of rules,
applied once per tracking step, that can freeze a particle in place (mark it
*beached*) and later release it (mark it *alive* again). This document explains
what the layer decides and when, leaving the configuration keys to
`configuration/diffusion_and_beaching.md` §3.2.

The beaching layer is **off by default**. When it is disabled the tracking loop
takes a different branch entirely and the output is byte-for-byte identical to a
run with no beaching at all. Everything below applies only when beaching is
switched on in the configuration.


## 1. What beaching is

Every particle carries a **status**, a small integer (`ParticleStatus` in
`src/kelp/core/particles.py`). Three of the core statuses matter directly for
beaching (two more core statuses — `NOT_RELEASED`, for delayed release, and
`EXPIRED`, for `time.max_age_days` — are never produced or consumed by
beaching; in runs with physics modules, `SURFACED` also drifts horizontally and
is eligible for beaching as part of `COASTAL_STATUSES`, whereas `SETTLED` and
`RETIRED` never beach):

- **ALIVE** — the particle is in the water and the integrator moves it each step.
- **BEACHED** — the particle has stranded; the integrator no longer moves it, but
  it is not gone and may re-float later.
- **OUTSIDE** — the particle has left the model domain (for example, it crossed an
  open boundary or the velocity interpolation failed); it is permanently dead.
  A particle in the middle of the ocean gets this status too when it leaves the
  area of a wind or wave file its drift needs; the end of the run log counts
  those (`surface_drift/missing_data.md` §4.1).

OUTSIDE is *sticky*: once a particle goes OUTSIDE it never comes back.
Within the core statuses, **BEACHED is the reversible stranding state** — a
beached particle can return to ALIVE when the water comes back. (NOT_RELEASED,
the waiting state of a delayed release, turns ALIVE once, at its release step;
`io_and_time.md`. In runs with physics modules, `SURFACED` can also return to
`ALIVE` via a `post_step` status proposal such as buoyancy re-entrainment, while
a `SURFACED` particle that strands becomes `BEACHED` and always resuspends to
`ALIVE`.) This reversible stranding transition is the whole point of the
beaching layer.

With `time.max_age_days` a particle that reaches its maximum age becomes
EXPIRED at the start of the next step, for good. A BEACHED particle expires
too when `resuspension` is not `never`, or when its reason is `LANDFAST`
(code 9, set by `modules.sea_ice` with `landfast: true` — clearing its reason
to `0` so the reason reflects the current status); under `never` any other
stranded particle stays BEACHED, so the beached count keeps every coastal
stranding. A `SETTLED` particle likewise expires at its maximum age (clearing its
reason to `0`) when its reason is `GROUNDED` (code 10, `modules.iceberg`) or when a module
of the run can lift it off the bed again (`modules.buoyancy` with `resuspend`). A particle that strands in its last step of motion is
recorded as stranded in that step and expires at the start of the following
one. The beaching hook leaves EXPIRED particles alone, so expiry cannot be
undone (`configuration/time.md` §6).

Beaching is a **post-step decision layer**, not part of the numerical integrator.
The integrator advances every mobile particle (`ALIVE`, and `SURFACED` when
declared by physics modules) by one time step using the resolved
velocity field (and, if enabled, the diffusion kick). Only *after* that motion is
complete does the beaching hook look at where each particle ended up and decide
whether to strand it or release it. Because a BEACHED particle is no longer in the
mobile set that the integrator advances, freezing a particle costs nothing:
it simply stops being moved. Re-floating it is just as cheap — it rejoins the ALIVE
set and the integrator picks it up again on the next step.


## 2. The four stranding criteria

A configuration chooses any subset of four criteria. They are **OR-combined**: a
particle in the coastal set (`COASTAL_STATUSES`: `ALIVE`, and `SURFACED` when
declared by physics modules, but not one frozen into sea ice, reason `FROZEN_IN`, and not an
iceberg, reason `ICEBERG`) strands this step if *any* of the chosen criteria
fires. Three of the criteria (`depth`, `coastal_element`, and `stochastic`) are
evaluated inside `evaluate_beaching`; the fourth (`on_failure`) is applied first
by `_apply_beaching_hook` (§5). `on_failure` leaves icebergs alone too, so
`numerics.beaching` has no effect on them: an iceberg that runs into a coast
stays where the step began and may drift away later (`iceberg/inputs.md` §7).

Throughout, the key quantity is the **raw column height** at the particle's
nearest mesh node (kept at the nearest node on purpose, unlike the 3-D bed wall
of [vertical/bounds.md](vertical/bounds.md) §4):

```
H_raw = mesh.depth[node]                  (when sea-surface height is not used)
H_raw = mesh.depth[node] + eta[node]      (when use_eta is on)
```

Here `mesh.depth` is the still-water bottom depth (positive, in metres) and `eta`
is the sea-surface height for this time step. `H_raw` is therefore how much water
sits over the bottom right now. Two details matter:

- **`H_raw` is left raw and unclamped.** Elsewhere in the code the column geometry
  is clamped to a minimum thickness (`Dmin`) so that vertical interpolation stays
  well-behaved. Beaching deliberately does *not* clamp: a tidal flat that has just
  gone dry has a near-zero or even negative `H_raw`, and that drying is exactly what
  the beaching test needs to see. Clamping would hide it.
- **The sea-surface height `eta` comes only from the per-time-step velocity
  payload, never from the mesh.** Each step brings a fresh `eta`, so the column
  height rises and falls with the tide. A particle can be afloat one step and
  stranded the next purely because the water dropped beneath it. Where the file has
  no elevation, for example under an ice shelf, it counts as 0
  (`vertical/ice_shelves.md` §6.6).

The four criteria (on meshes with velocities on the cell sides, such as NEMO
`cgrid`, MITgcm and ROMS, closed sides mark the coast and drying cells are given
by a dry mask rather than `depth_min`; see §6):

**`depth`** — strand the particle when the water over it is too shallow:
`H_raw < depth_min`. This is the basic "ran aground" test. An optional dry-mask
field can be supplied (a node-based field where a value above 0.5 marks a dry
node); when present it is OR-ed into the depth test, so a particle over an
explicitly dry node strands regardless of `H_raw` — and the same mask vetoes
resuspension (§3): a masked node is never wet, whatever its nominal depth.
On HEALPix the mask variable may come from a store of its own
(`data.ncinput_scalars`, `healpix.md` §2).

**`coastal_element`** — strand the particle when the mesh element it currently sits
in is a *boundary* (coastal) element. The mesh marks an element as coastal if one
of its edges is shared by no other element — that edge lies on the coastline or on
an island shore (see `build_boundary_info` in the mesh code, and `localization.md`).
This criterion captures "drifted into the shore cell" independently of how deep the
water there happens to be.

**`on_failure`** — reinterpret a death as a stranding. When the integrator kills a
particle this step (from `COASTAL_STATUSES` — `ALIVE` or `SURFACED` — to
`OUTSIDE`) because it left the domain or the interpolation
failed, this criterion asks: did it die *at the edge of the mesh* rather than further
inside? If the dead particle's frozen anchor, the point where the step began, sits in
shallow water or in an element that touches the edge of the mesh, with a side or with a
corner only, it is reclassified as BEACHED instead of lost, **whatever the depth**: a
particle that a current or a random kick carries over a steep coast strands there. The
exact context test is described in §5.
A mesh does not say which of its edges are coast: on a regional mesh the cut edge
counts as coast too, so a particle that leaves through an open boundary is
also reported as BEACHED. There, tell the two apart by position afterwards.
A step longer than an element can begin further inside and cross the coast; such a
particle stays OUTSIDE (shorten `numerics.dt`).

**`stochastic`** — strand the particle *probabilistically* while it is anywhere
within a near-shore zone, even if it has not yet run aground. This represents the
fact that wash-up is a chance event, not a hard threshold. Within the zone, each
particle in `COASTAL_STATUSES` (`ALIVE`, and `SURFACED` when declared) strands
this step with probability

$$P_\text{beach} = 1 - \exp\!\left(-\frac{|\Delta t|}{t_\text{beach}}\right)$$

where $\Delta t$ is the time step and $t_\text{beach}$ is a stranding timescale (the
mean time to wash up while in the zone). The probability uses the absolute value of
the step, so backward-in-time runs behave the same as forward ones. The **near-shore
zone** is

```
H_raw < zone_depth        OR        the particle's element is coastal
```

where `zone_depth` defaults to twice `depth_min` if not set. The coastal half of the
zone is active whenever the mesh coastal-flag topology has been built — which means
probabilistic stranding *near the coast* works even if the hard `coastal_element`
criterion is itself switched off.

**With a random walk.** Under `numerics.diffusion` every coast swallows particles: a third of a
tracer within 30 km of a coast after ten days with 100 m²/s (`diffusion.md` §3, *A coast
loses particles*). `criteria: [on_failure]` with `resuspension: never` counts them as
stranded; with `resuspension: auto` and `min_wet_steps: 1` it closes the coast: every
one goes back into the water where its step began, and the density stays even up to the
shore.


## 3. Resuspension (re-floating)

A BEACHED particle may return to the water. The resuspension policy chooses how:

- **`never`** — beaching is permanent; a stranded particle stays put forever.
- **`auto`** — release the particle as soon as it is properly re-wetted and has
  *stayed* wet long enough (the anti-flicker condition below).
- **`stochastic`** — once re-wetted, release the particle with a chance each step.
- **`auto_or_stochastic`** — both of the above can fire; whichever triggers first
  wins.

Whatever the policy, **release is always water-gated**: a particle cannot re-float
without water over it. "Re-wetted" means the column has risen comfortably above the
stranding threshold:

```
H_raw > depth_min + rewet_hysteresis   and   the node is not marked dry
```

(a node the dry mask marks dry, or a particle without a nearest node, is never
wet).

The small extra margin `rewet_hysteresis` is an **anti-flicker** band. Without it, a
particle sitting right at `depth_min` would beach and release on alternate steps as
`H_raw` jittered by a hair across the threshold. By requiring the water to rise a
clear margin *above* `depth_min` before release, while stranding still triggers at
`depth_min`, the two thresholds are separated and the rapid on/off flicker is
suppressed. This is the standard hysteresis pattern: the level that turns something
on differs from the level that turns it off.

To guard against a single transient wet step, automatic release also requires the
water to have *persisted*. A per-particle counter, **`wet_streak`**, counts how many
consecutive steps a beached particle has been re-wetted. Each step the counter is
incremented for beached particles that are currently re-wetted and reset to zero for
those that are not. Automatic release fires only when

```
wet_streak >= min_wet_steps
```

so with `min_wet_steps` greater than one a particle must stay wet for several steps
before it lifts off. When beaching is enabled, `wet_streak` is carried in the
particle state as its core per-particle property (`state.extras["wet_streak"]`,
`int32`, `src/kelp/core/properties.py:WET_STREAK`) and saved in restart
checkpoints as `restart_wet_streak`, so a resumed run continues counting exactly
where it left off. For direct API callers, `load_restart` still returns the
counter under `r["wet_streak"]` rather than in `r["state"].extras`, and
`start_wet_streak=` still works and takes precedence over
`init_state.extras["wet_streak"]`. It is reset to zero whenever a particle is
released or is no longer beached.

Stochastic release applies, to the *re-wetted* beached particles only, the same
kind of memoryless probability as stochastic stranding:

$$P_\text{release} = 1 - \exp\!\left(-\frac{|\Delta t|}{t_\text{resuspend}}\right)$$

with $t_\text{resuspend}$ the mean time to re-float once back in the water. Because
the stochastic branch evaluates draws only on the mask of re-wetted eligible beached
particles, the water gate applies here too: a stranded particle still sitting on a
dry flat draws no release chance at all.

**Landfast exclusion:** when the run tracks failure reasons
(`mode.track_failure_reason`), any `BEACHED` particle whose reason is
`StatusReason.LANDFAST` (code 9) is left out of the entire resuspension block: it
never resuspends under any policy and its `wet_streak` counter stays 0. The
built-in `sea_ice` module (`modules.sea_ice` with `landfast: true`) sets
`LANDFAST` and releases those particles through its own `post_step` kernel
(`sea_ice/pure.md` §5).


**With failure reasons:** the `on_failure` remap turns a
freshly-killed OUTSIDE particle into a *reversible* BEACHED one — when the
run tracks `failure_reason`, the code the integrator just stamped is
CLEARED on the remap, when a `SURFACED` particle beaches (a stranding is not a
surface arrival), and on resuspension, so the field keeps its
cause-of-death/current-status meaning; a later real death re-stamps it.

## 4. Reproducible randomness

The two probabilistic decisions — stochastic stranding and stochastic release — draw
random numbers from the **same counter-based generator** used by the diffusion model
(see `diffusion.md` for the full mechanism). A counter-based generator does not keep
any running state; instead, each draw is computed directly from a tuple of integers
by a hash function (`_philox_uint64` — despite the name a keyed SplitMix64,
not Philox; see `diffusion.md`). The tuple here is

```
(seed, realization id, original particle index, global step index, component id)
```

with a distinct *component id* for each kind of draw — `COMP_BEACH = 10` for
stranding and `COMP_RESUSP = 11` for release — so the two never collide and neither
collides with the diffusion draws.

Two points are essential for correctness:

- **The particle index in the key is the *original* index**, not a compacted
  position among the currently-alive particles. As particles die or beach, the live
  set shrinks, but each particle keeps the index it was born with. Keying on the
  original index pins every particle's random sequence to that particle regardless of
  how the live set is reshuffled — so the result does not depend on thread ordering
  and is identical on replay. A run over one shard of a larger release adds the
  shard's first global index (`data.particle_offset` or the seed file's
  `# kelp particle_offset N` header), so a particle draws the same numbers in the
  shard as in the unsharded run (`diffusion.md` §4).
- **Each draw is turned into a uniform value in `[0, 1)` with a 53-bit
  construction**, `(h >> 11) / 2**53`, rather than the naive `h / 2**64`. The naive
  form can round *up* to exactly `1.0` for the largest hash values, which would break
  the half-open `[0, 1)` contract and, for example, never let a probability-1 event
  fail. The 53-bit form stays strictly below one.

Both stochastic decisions — stranding and resuspension — are evaluated by one
compiled Numba kernel (`_bernoulli_draws`) over all particles, passing all five
keys as `uint64` (forming `pid_offset + i` in `uint64`), computing the same 53-bit
`(h >> 11) / 2**53` uniform value, and making the same strict `u < p` comparison
against `p = 1 - exp(-|dt| / t)` computed in NumPy before the kernel call (the
kernel call is skipped when no particle matches the candidate mask). The resulting
boolean mask is ORed into the decisions of the other criteria. Because each
particle's draw depends only on its own key, the result does not depend on the
number of threads or the evaluation order. The scalar function `_u01` stays as the
reference function.
A probability of a NumPy float type other than float64 (a timescale given as
`numpy.float32` in a configuration built in Python; a YAML configuration always gives
float64) is compared per particle as before, `_u01(...) < p` under NumPy's promotion
rules, so such a run also keeps the decisions of KELP 1.3.0.

The beaching seed is taken from the beaching configuration, falling back to the
diffusion seed when not set. Because the step index in the key is the *global* step
counter, a run resumed from a checkpoint reproduces the same draws it would have made
without the interruption — the randomness is restart-bitwise.


## 5. The post-step hook — what runs when

All of the above is orchestrated by one function, `_apply_beaching_hook`, called once
per tracking step. Its position in the step is fixed: it runs **after** the integrator
has moved the mobile particles (`ALIVE`, and `SURFACED` when declared) (and after
the periodic fold, when `numerics.periodic_lon/lat` is configured — the hook
always sees in-window positions) and **before** any `post_step` module kernels,
status resolution, and the simulation clock advance to the next
step. The deterministic motion is already done; the velocity payload (and its `eta`)
for this step is still in hand. (For the surrounding loop, see `architecture.md` §2.)

The hook does its work in two phases and then applies the results:

**Phase 1 — the `on_failure` remap.** The hook looks for particles the integrator
just killed this step (their status went from `COASTAL_STATUSES` — `ALIVE` or
`SURFACED` — to `OUTSIDE`; the integrator has already
reverted their position to a frozen in-domain anchor). For each such particle it
checks the *context* of that anchor:

```
H_raw < zone_depth        OR        the anchor's containing element touches the edge
                                    of the mesh (a side or a corner on it)
```

If the context is coastal — shallow or in an element at the edge — the particle is
remapped OUTSIDE → BEACHED. Otherwise it stays OUTSIDE. The elements with a corner on the
coast count because half of the water next to a coast lies in them; `coastal_element` and
`stochastic` keep to the elements with a side on it. The test is on anchor
*context*, not on the failure code, because the failure codes are recorded only when the run
asks for them. On a global mesh every edge is a shore; on a regional mesh the elements along
the open boundary are boundary elements as well, and an exit there is remapped too.

**Phase 2 — criteria and resuspension.** The hook then calls `evaluate_beaching` on
the (possibly remapped) state. That function applies the remaining three stranding
criteria of §2 (`depth`, `coastal_element`, and `stochastic`) to the coastal set
(`COASTAL_STATUSES`: `ALIVE`, and `SURFACED` in a run whose modules declare that
status) and the resuspension policy of §3 to the BEACHED ones, and returns two
boolean arrays — `to_beach` (particles to strand) and `to_release` (BEACHED
particles to re-float) — together with the updated `wet_streak` counter.

A clean division of labour runs through both phases: **`evaluate_beaching` only
*decides*** — it computes the boolean arrays and never touches particle status. **The
hook *applies*** the decisions, writing BEACHED into the `to_beach` rows and ALIVE
into the `to_release` rows (and clearing `failure_reason` to `0` on `to_release`
and on any `SURFACED` particle in `to_beach`, as well as on the `on_failure`
remap above). The tracking loop stores the updated `wet_streak` array
back into `state.extras["wet_streak"]` via `state.with_extras(wet_streak=...)`
(leaving earlier states unmutated), and every checkpoint writes it from there as
`restart_wet_streak`. Immediately after the beaching hook, the step loop passes the
state through the status resolver (`resolve_state` in `src/kelp/engine/status.py`)
with the beaching outcome as its base. Physics modules may propose status changes
(the vertical column step's boundary outcomes, `post_step` kernels such as buoyancy
re-entrainment); a particle that became BEACHED in this step stays BEACHED, because
BEACHED outranks ALIVE and SURFACED. Without such modules the resolver returns the
state unchanged (the resolution rules live in [dev/engine.md](dev/engine.md)).

Two practical notes:

- **The coastal-flag topology is built only when it is needed** — that is, when
  `coastal_element`, `stochastic` or `on_failure` is among the chosen criteria. The containing-element
  lookup that the criteria need is, in turn, computed only for the particles that
  actually consume it (the ALIVE, BEACHED, and just-failed ones; with `on_failure` alone
  the just-failed ones), so a run with most
  particles long dead does not pay to re-locate them.
- **Same-step flicker is accepted.** A particle remapped OUTSIDE → BEACHED in Phase 1
  enters Phase 2 already BEACHED, and if its anchor is wet and `min_wet_steps` is 1 it
  may release in the very same step — a grazing contact that beaches and re-floats at
  once. This is intended first-version behaviour, not a bug.


## 6. Meshes with velocities on the cell sides

On an Arakawa C-grid mesh (`mesh.nemo_grid: cgrid`, `mesh.type: mitgcm`, `oceananigans`, `mom6`, `icon`, `roms` or `lonlat_centre`,
`Mesh.sides`), beaching and resuspension run in both 2-D and 3-D. The mesh has
z-levels, or with `roms` layers that follow the bottom; water depth is not
measured against `depth_min` (cells that fall dry, as in ROMS and CROCO with
`WET_DRY`, are marked by `dry_mask_var`), and the reader records which cell
sides are
closed (`SideGrid.closed_sides`: no flow at any level, land behind the side; a
single-cell side that is not closed is an open edge of a regional mesh or crop).

**Who reaches land.** The normal velocity on a closed side is zero, so the exact
streamline of the ocean current never crosses it; a finite Runge-Kutta step can
still overshoot into a dry cell, as on any mesh. Wind (`modules.windage`), waves
(`modules.stokes`), the tide of an atlas (`modules.tides`, [tides.md](tides.md) §4),
and 2-D horizontal diffusion kicks (`numerics.diffusion`) reach land. In 3-D, a horizontal diffusion kick onto or across land is rejected instead
(`nemo/vertical_and_mixing.md` section 4b), so 3-D mixing alone strands no particle under `on_failure`,
whereas 2-D mixing does.

**Criteria and refused options.** `on_failure` is required in `criteria` (the
default `criteria: [depth]` is refused). The four criteria mean:

| Criterion | Behaviour on a side-velocity mesh |
|---|---|
| `on_failure` | **Required.** A step that ends on or crosses land -- entering a dry cell, leaving the mesh over a closed side at the border of the model's arrays, or crossing a strip of land into water behind it (section 7) -- strands as `BEACHED`. |
| `coastal_element` | A wet cell that has a closed side strands at once at any depth of the particle, even without a push toward land. |
| `stochastic` | Strands with probability `1 - exp(-|dt| / t_beach)` per step inside wet cells that have a closed side (the only way to strand from 3-D horizontal mixing alone, because the shallow-water half of the zone does not apply). |
| `depth` | Only with `dry_mask_var`, a variable of the cells that is above 0.5 where they are dry (ROMS and CROCO: `dry_rho`, [roms/layers.md](roms/layers.md) §4): a particle strands while its cell is dry. The water is not measured against `depth_min`, because `mesh.depth` is a corner maximum (and `0` in a 2-D file without bathymetry). |

`side_checks.refuse_run` refuses invalid beaching settings before any output
(and in `kelp info` and `FlowSampler`) with the messages:

```text
velocities on the cell sides (a C-grid) do not support: beaching.criteria <list> (give on_failure, which strands a step that ends on land, alone or with coastal_element or stochastic; the criterion depth is for cells that fall dry and needs beaching.dry_mask_var, a variable of the cells above 0.5 where they are dry)
velocities on the cell sides (a C-grid) do not support: beaching.use_eta and zone_depth (the water is not measured against a depth in these runs; cells that fall dry are told by beaching.dry_mask_var)
```

`depth_min` and `rewet_hysteresis` have default values and have no effect on a
side-velocity mesh.

**The coast rule with beaching on.** A mobile particle (`ALIVE` or `SURFACED`,
in 2-D or 3-D, with or without physics modules) whose step ends in a dry cell
or crosses land into water behind it (section 7) becomes `BEACHED` with reason
`NONE` (`0`) at the position and depth where the step began
(`tracking._end_on_land(..., strand=True)`). Because this runs before the
vertical column step (which moves only `ALIVE` particles), a stranded particle
does not settle. Keep `numerics.dt` short against the scales of the flow and of
the coast: a stopped step reverts to its start position, so the stranding position
lies that far from the coast, and with ocean currents only a step longer than a cell
can pass over a dry cell (section 7). A seed placed on land at release was never in the
water: it ends `OUTSIDE` (`OUT_OF_BOUNDS`) at the start of its first step
("started in a land cell of the mesh") and is never stranded. In the end-of-run summary,
steps that stranded at the coast are reported under `beached`, not `outside`.

**Resuspension.** Every wet cell counts as under water (`H_raw` stays infinite in
`evaluate_beaching`), unless `dry_mask_var` calls it dry at that time, so `never` strands
for good, `auto` releases after `min_wet_steps` steps (with `min_wet_steps: 1`
in the same step, turning the coast into a wall where the particle waits),
`stochastic` releases with probability `1 - exp(-|dt| / t_resuspend)` per step,
and `auto_or_stochastic` applies both. Release returns the particle at its last
wet position as `ALIVE` (reason `NONE`), and `wet_streak` checkpoints as on
every other mesh.

**Two typical setups on a side-velocity mesh.**

Strand for good when a particle reaches land:

```yaml
numerics:
  beaching:
    enabled: true
    criteria: [on_failure]
    resuspension: never
```

Hold particles in the water at the coast (a wall that particles wait at, useful
with 2-D horizontal diffusion or onshore wind):

```yaml
numerics:
  beaching:
    enabled: true
    criteria: [on_failure]
    resuspension: auto
    min_wet_steps: 1
```

**Border cells, stage failures, and cell-side tolerance.**

- **Land at the border of the arrays versus open edges.** Land in the outermost
  row or column of a model raster has no dry cell in the mesh, so a step over it
  leaves the mesh just as a step over an open edge of a regional crop does.
  Which of the two it was is decided by the straight line from the start of the
  step to where it tried to go (the end of the step, wind, waves, ice and kick
  included, or the Runge-Kutta stage that found no water): where it meets an
  open edge before any coast, the particle left the mesh and stays `OUTSIDE`,
  also when the step began in a cell that touches a coast; where it meets a
  coast first, the particle is stranded, wherever the step began. A failed step
  whose line meets neither is stranded when it began in a cell that touches a
  closed side by a side or a corner (`core/side_grid.py:coast_cells`,
  `mesh._elem_touches_coast`).
- **Stage failures without beaching.** Without beaching enabled, a Runge-Kutta
  stage that leaves the model arrays over a closed border reverts the particle
  to its step-start position as `OUTSIDE` and keeps the reason
  `INTERPOLATION_FAILED` ("interpolation failed"), whereas a step ending
  outside the arrays or stopped for crossing land gets `OUT_OF_BOUNDS`. With
  beaching (`on_failure`), both remap to `BEACHED` with reason `NONE` when the
  line meets a closed coast first (or meets neither an open edge nor a coast
  and the step began in a coastal cell).
- **Waiting at the coast (`resuspension: auto`).** A particle that waits at the
  coast under `resuspension: auto` can lie a few centimetres over the side of
  its cell: containment counts a point as inside a cell up to `1e-6` of the
  size of the cell (`_BARY_EPS` in `src/kelp/core/mesh.py`).


## 7. Steps that cross land

Ocean currents follow the mesh and do not cross a closed coast, but wind,
waves, sea ice, icebergs, and horizontal diffusion kicks move particles without
regard to the coastline. A step longer than a narrow peninsula, island, or wall
could end in water on the far side. KELP therefore checks the coast along the
whole step on every mesh (FESOM2, HEALPix, C-grid, and others;
`src/kelp/engine/coast.py`).

**What is followed, and the way round.** For each mobile particle that
may reach land (screened against a per-node lower bound on distance to the
coast, `coast_distance`, so particles far from shore are skipped without
changing any result), KELP follows the straight line in longitude and latitude
from the step start to the step end from element to element
(`stopped_on_the_way`, `crossed_land`). The line may meet a coastal edge: an
edge with no water element behind it, a closed cell side on a C-grid mesh, or an
ice-shelf element for icebergs. The step is then let go only where the water
leads from the start element to the end element over edges that each have a
point inside an ellipse. The two ends of the step are the foci of the ellipse,
and its long axis is 1.5 times the straight line (`WAY_ROUND = 1.5`). Otherwise
the step is stopped.

Each single point of the way may thus be a detour of 1.5 times the line; the
length of the way as a whole is not measured and may be somewhat longer. In
numbers, for steps near the equator:

| Land in the way | The step is stopped when |
|---|---|
| square island, line through its middle | the island is wider than 0.90 of the step (the step is shorter than 1.115 times its width); the way round it is then 1.8 times the line |
| the same island, line a quarter of its width off the middle, or along its diagonal | never |
| long thin island across the line, through its middle | the island is longer than 1.12 of the step |
| thin cape across the line | it reaches more than 0.56 of the step beyond the line (0.47 for a step only slightly longer than the cape is wide) |

These numbers do not depend on how many elements the island has. The answer is
the same with start and end exchanged, so rejecting a diffusion kick keeps a
well-mixed cloud uniform.

**Open edges versus coasts.** On meshes that separate closed coasts from open
boundaries (C-grid meshes via `SideGrid.closed_sides`), a line that meets an
open edge first counts as leaving the mesh (`OUTSIDE`, reason `OUT_OF_BOUNDS`),
never `BEACHED`, even if the step ended over land.

**What happens to a stopped step.**

- **Icebergs (`modules.iceberg`):** the iceberg slides along the first coastal
  or ice-shelf edge it meets, or is held at its step start when no motion along
  the edge remains; a step whose line or slide meets an open edge leaves as
  `OUTSIDE` (`OUT_OF_BOUNDS`) ([iceberg/inputs.md](iceberg/inputs.md) section 7).
- **3-D horizontal diffusion kicks on C-grid meshes (`apply_side_kicks`):**
  the check runs on the horizontal kick alone. A kick over land is not
  performed, so the particle keeps its projected end-of-flow position and
  column; a kick over an open edge reverts to the step start as `OUTSIDE`
  (`OUT_OF_BOUNDS`) ([nemo/vertical_and_mixing.md](nemo/vertical_and_mixing.md) section 4b).
- **3-D horizontal diffusion kicks on node and element meshes:** a kick over a strip of
  land that would end below the bed of the end cell is refused as a kick below
  the bed; the particle stays `ALIVE` at its place ([diffusion.md](diffusion.md) section 3, [vertical/bounds.md](vertical/bounds.md) §4).
- **All other particles:** the particle reverts to its step-start position and
  depth (and step-start element) and ends as at the coast -- `BEACHED` (reason
  `NONE`) when beaching is enabled (directly on C-grid meshes, or via the
  `on_failure` criterion in the beaching hook on node and element meshes), and
  `OUTSIDE` (reason `OUT_OF_BOUNDS`) otherwise. On C-grid meshes with beaching
  off, the end-of-run summary counts these particles under
  `left the water at the coast in this call (pushed onto or across land)`.

**Which runs check the step line.** The check runs on every mesh in runs that
have `modules.iceberg`, `modules.windage`, `modules.stokes`, `modules.oil`,
`modules.sea_ice`, or a horizontal diffusion kick. In 3-D on a C-grid, and with
`hastings1970` on every mesh, the kick itself looks at the coast. Runs with ocean
currents only do not run this check and produce byte-for-byte identical output;
with `on_failure` on a C-grid mesh, only the lines of the
steps that left the mesh are followed (section 6).
On a FESOM2-type mesh with 1e5 nodes and 1e6 particles on 4 threads, the check
adds 1 to 3 % to a step.

**What this rule does not do.**

- It does not replace choosing `numerics.dt` short against the scales of the
  flow and of the coast. A stopped step ends where it began, placing the
  stranding or exit position that far from the coast. In a run with ocean currents
  only, which does not follow the line, a step longer than a cell can pass over a dry cell.
- A line through more than 256 elements is not followed to its end. It counts as
  one that met a coast, so the way round decides. That search looks at up to
  4096 elements from the start and, when these are not enough, at up to 4096
  from the end. Where neither search comes to an answer, the step is let go, as
  is a step without a start element.
- It does not stop a step past a small island or cape as in the table above.
