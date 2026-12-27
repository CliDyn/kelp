# Surface drift: missing wind and waves

> **Covers:** what a missing sample does, the two numbers that count them, and the masked strip along the coast.
> **Index of the guide:** [surface_drift.md](../surface_drift.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/modules/stokes.py:stokes_phillips_fail`, `src/kelp/modules/stokes.py:stokes_exponential_fail`, `src/kelp/modules/stokes.py:stokes_monochromatic_fail`, `src/kelp/modules/stokes.py:stokes_surface_fail`, `src/kelp/modules/stokes.py:count_missing`.

## 4. Missing data, coasts, sea ice, and other modules

### 4.1 Missing data and the two missing-sample numbers

| Situation | Outcome |
|---|---|
| Stream or required role absent from `data.aux_streams` | Refused before any output (and by `kelp info`). |
| `u10`/`v10` missing where `α · w(d) > 0` | Stage fails: particle reverts to step start as `OUTSIDE` (`INTERPOLATION_FAILED`), subject to any configured `beaching.on_failure` remap and resuspension. |
| `u10`/`v10` or `ust0`/`vst0` missing under an ice shelf (3-D) | No added term and no failure: wind and waves are 0 there ([ice_shelves.md](../vertical/ice_shelves.md) §6.5). |
| `u10`/`v10` missing where `α · w(d) = 0` (e.g. `α = 0`, below taper `d >= D`, or `surface_only` at `d > 0`) | No added term and no failure. |
| `ust0`/`vst0` missing, `on_missing: zero` (default) | `Δu_s = +0.0` (exact positive zero, also backward), no failure; step counted in `stokes_missing_steps` when the step-start sample is missing (not for a particle that starts the step frozen in, see below). A stage sample missing while the step-start sample is valid gives zero drift at that stage and is not counted. |
| `ust0`/`vst0` missing, `on_missing: fail` | Stage fails (`OUTSIDE` / `INTERPOLATION_FAILED`, subject to `beaching.on_failure`). |
| Finite `u_s0 != 0` with missing or out-of-range `hs` or period, or `V_s = 0` (3-D) | Stage fails under both `on_missing: zero` and `on_missing: fail`. |
| Calm sea (`u_s0 = 0`) with missing `hs` or period (3-D) | No added term and no failure. |
| `u10`/`v10` missing under `source: wind_fraction` | Stage fails (`c_s > 0` always). |

**Beyond the edge of the wind file.** A wind file smaller than the ocean mesh
has no value outside its area, so a particle that drifts out of it is stopped in
the middle of the ocean, with the status `outside`, the one of a particle that
left the ocean mesh (and `failure_reason` `interpolation_failed` where that is
written). Statistics count it as `outside` too: do not read these particles as
exported. The start of the run and `kelp info` give the area of such a file, the
share of the mesh and the number of seeds outside it (`area:` in the block of
the stream), and warn when seeds lie outside; the end of the run counts them:

    Stream atmos:      12 of 50 particles were stopped because they left the area of the stream (longitude -9 .. -7.5, latitude 50.5 .. 51.5); their status is 'outside' although they are still inside the ocean mesh

A second line counts the particles stopped at a missing value inside the area; for a
stream on the nodes of the run's own mesh (`fesom2`, `healpix` at the run's `nside` and ordering) or on its C-grid it is the only one. A particle counts
for the streams of the module that stopped it: a wave field with `on_missing: zero` stops
none.
The remedy is a forcing file that covers the region the particles can reach. The
same holds for the wind drag of `modules.oil` and for `on_missing: fail`; Stokes
drift with `on_missing: zero` is absent out there and the particle goes on.

**Two missing-sample numbers, two meanings.** With `source: waves` and
`on_missing: zero`, KELP produces two different missing-sample diagnostics:

1. **`stokes_missing_steps` (persisted per-trajectory variable):** a 1-D
   `(trajectory,)` `int32` summary variable written to the trajectory store.
   It counts, for each trajectory over the **whole run** (carried across
   restarts in `restart_extra_stokes_missing_steps`), the steps on which that
   particle was `ALIVE` or `SURFACED` (the particles Stokes drift moves;
   `BEACHED` and `SETTLED` particles are not counted) and its step-start
   surface Stokes sample (`ust0`/`vst0`, one joint validity for both
   components) was missing. A particle that starts the step frozen in
   (`SURFACED` / `FROZEN_IN`, `modules.sea_ice` with `mode: two_state`) moves
   with the ice for the whole step, takes no Stokes drift and is not counted.
   An oil slick (`SURFACED` / `SURFACE_HIT`) is counted wherever its wave
   sample is missing, also in ice that moves it in part or alone
   (`modules.oil` with `ice_ramp: true`). A trajectory store holds the counts of the
   trajectories written to that file (`statistics.trajectories`); with
   `statistics.trajectories: none` no trajectory file is written, while the
   standalone restart file still carries `restart_extra_stokes_missing_steps`
   for every particle slot.
2. **Per-leg passive-field log line (run diagnostic):** the generic
   auxiliary-stream summary printed at the end of a leg counts missing
   step-start samples over all passive statuses (`ALIVE`, `SURFACED`,
   `SETTLED`, `BEACHED`) for **that leg alone**.

In a resumed, thinned, stranding, settling, or two-state sea-ice run, the sum of
`stokes_missing_steps` over a trajectory file and the per-leg log line will
differ because they measure different sets of particles and steps. Use
`stokes_missing_steps` when analysing how many steps each tracked particle
drifted without wave forcing.

### 4.2 Masked coastal band

On `cf_latlon` streams, bilinear interpolation requires all four corners of
the enclosing grid cell to be finite (`ok = 0` whenever any corner is
non-finite; weights are not renormalised over the remaining corners,
[aux_streams.md](../aux_streams.md) §3):

- **Wave products** mask land, so Stokes drift is missing within roughly one
  wave grid cell of the product's coast (about 55 km on a 0.5° grid, 28 km on
  a 0.25° grid). Under `on_missing: zero` (recommended for coastal work),
  each RK stage whose sample is missing receives zero Stokes drift; the other
  velocity terms (the ocean current, windage) continue. `stokes_missing_steps`
  counts the steps whose step-start sample is missing, so a step that enters
  the band part-way is not counted, the next one is. Under `on_missing: fail`,
  a particle fails at the first stage whose sample is missing (and takes any
  `beaching.on_failure` remap).
- **Wind products** from atmospheric reanalyses generally fill 10-m wind over
  land, so they have no coastal missing band. An ocean-only wind product that
  masks land will fail windage particles within one wind grid cell of its
  coast whenever `α · w(d) > 0`; prefer a land-filled wind product for coastal
  runs.

On the ocean side, windage and Stokes drift push particles towards downwind
coasts, and KELP checks the straight line of each step against the coast on
every mesh so a step cannot jump across land ([beaching.md](../beaching.md)
section 7); the core's beaching and resuspension rules apply unchanged. On a
side-velocity C-grid mesh ([cgrid_modules.md](../cgrid_modules.md) section 3) in
both 2-D and 3-D, a particle whose step (in 2-D with the horizontal
diffusion kick) ends in a dry cell or crosses land is marked `OUTSIDE` (`OUT_OF_BOUNDS`)
at its step-start position when beaching is off, or strands as `BEACHED`
(reason `NONE`) at its step-start position when `numerics.beaching` is enabled
with `criteria: [on_failure]` ([beaching.md](../beaching.md) section 6). In 3-D a diffusion kick onto or across
land is not made, and the particle stays where the flow has brought it.
