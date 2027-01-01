# In-run statistics: sampled quantities and sums (`sums`)

> **Covers:** sampling at the step ends, fixed-point quantities, derived scalars, properties of event rows, sums, means and covariances, and changes over a step.
> **Index of the guide:** [statistics.md](../statistics.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/quantities.py:resolve_quantities`, `src/kelp/statistics/sampler.py:EndpointSampler`, `src/kelp/statistics/sums.py:Sums`, `src/kelp/statistics/eos.py:sigma2_teos10`, `src/kelp/statistics/analysis.py:eke`, `src/kelp/statistics/config.py:lock_writer_of`, `src/kelp/statistics/config.py:check_velocity_terms`.

### 6.3 Endpoint samples, quantities and row properties

Items that accumulate velocity or tracer values (`sums`, `age_moments` with
`velocity: true`) or log flow and tracer properties on event rows
(`log_properties`) share one definition of the **endpoint sample** and one
fixed-point **quantities** system.

**The read set (`statistics.variables`).** Any forcing scalar that the statistics
sample — temperature, salinity, or another node-based model variable — is listed
under `statistics.variables` (names must match `[A-Za-z][A-Za-z0-9_]*` without
`__`). Those variables are appended to the run's internal read set (alongside
`mode.sample_vars` and any beaching dry mask), opened through the reader (on HEALPix,
NEMO `cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS and `lonlat_centre` also from the separate
files of `data.ncinput_scalars`), probed before any writer exists (a mistyped name is
refused, by `kelp info` too), and read with every snapshot, without being written to the trajectory file unless also listed in
`mode.sample_vars`. Velocities (`u`, `v`, `w`) need no entry in `variables:`: the
run reads them already. Direct callers of `run_single_realization` (such as a leg
driver) pass `StatisticsSet.read_vars()` in `sample_vars` on every leg.

**The endpoint sample.** Whenever an item requests a forcing quantity at the step
start (`start`) or step end (`end`), the step loop hands `StatisticsSet.update` a
read-only record (`StepFields`) containing the two forcing brackets of the step
(start and end) and the mesh and numerics settings. When no item needs samples the
loop passes nothing and builds nothing. For a masked set of particles the endpoint
sampler evaluates each requested quantity as a pure function of position and
instant alone (returning `NaN` outside the mask):

- **Position and instant.** `start` uses the pre-step position (after delayed
  releases are activated, so a particle released in the step is sampled at its
  release point and release instant) and the step-start forcing bracket; `end`
  uses the post-hook position and the step-end forcing bracket (in temporal mode
  the bracket at the advanced `sim_time`, falling back to the step's field at the
  final boundary of a `stop` run; in discrete mode the next record
  `file_idx + direction`, wrapped under `cycle`, else the step's record). On a
  rotated mesh the interpolation uses the state's mesh-frame coordinates and
  returns geographic east and north velocities via a per-particle rotation kernel
  (independent of batch size, shards and thread count).
- **Anchors.** The sampler always searches `find_nearest_nodes` (and
  `find_containing_elements` where the interpolator requires an element) at the
  sampled point. It never trusts the state's carried `nearest_node` or `elem`,
  which are −1 before a particle's first step and stale at a BEACHED end point.
- **Velocity (`u`, `v`, `w`) and scalars.** `u` and `v` are evaluated with the
  run's `numerics.uv_interp` (including `edge_leastsq_bc`, `mode.uv_vertical` and
  the particle's layer or depth) with `time_dir = +1` (flow velocity in both
  forward and backward runs). `w` uses `numerics.w_interp` in m s⁻¹ **positive
  down** (matching the trajectory output) and is refused at start on sigma meshes
  (where vertical velocity is a dia-sigma flux), where the layers move with the sea
  surface ([limits.md](limits.md)) and in 2-D runs. On side-velocity
  meshes (`uv_interp: side`: NEMO with `mesh.nemo_grid: cgrid`, MITgcm, Oceananigans,
  MOM6, ICON-O, ROMS, `lonlat_centre`), 2-D runs
  evaluate surface side fluxes, 3-D runs evaluate the fractional level coordinate,
  the 3-D side fluxes and `w = (ds/dt)·Δz` (m s⁻¹ positive down, only on the
  masked particles; points outside wet cells return NaN), and scalars use
  `sample_side_cells` (dispatched by `sample_field`): the containing cell, in 3-D linear in
  depth between the centres of its layers, or the value of the layer with
  `numerics.sample_interp: nearest`. Other
  meshes sample scalars via `sample_field` with `numerics.sample_interp` (using
  each snapshot's `eta` on sigma meshes). `z` and `age` come directly from the
  particle state and clock (no snapshot interpolation).
- **Time blend.** Each quantity is interpolated per particle in each snapshot of
  the bracket and blended per particle as `(1 − α)·x_a + α·x_b`; when `α` lies
  within `1e-12` of 0 or 1, only the single snapshot is loaded and evaluated (so
  a step ending on a record never reads the record beyond it). A NaN in either
  snapshot gives NaN. The blend is O(particles), never a whole-field blend, so it
  may differ at roundoff from the trajectory writer's whole-field blend, and even
  when `numerics.temporal_reconstruction: pchip` is enabled the endpoint sample
  stays this linear blend of the two bracketing records.
- **Cost.** One interpolation per requested quantity, masked particle and
  snapshot of the bracket. Event-row properties sample only the particles that
  actually emit a row in that step; `sums` samples every ALIVE particle on
  sampled steps (making `every_steps` its primary cost lever).

**Quantities, quanta and bounds.** Every value that enters a fixed-point integer
sum (`sums`, `age_moments` or `pair_separation`) is converted to an integer `I(x) = rint(x / quantum)`
(half to even) and checked against `I_max = int(rint(max / quantum))` in float64
before the cast to int64 (so out-of-range values that overflow int64 are still
detected; `I_max < 2⁵³` is required, and `I_max < 2³¹ − 1` for velocity
components stored in an int32 reference or in `age_moments` release velocities).
Defaults can be overridden, and scalars from `statistics.variables` or fields
used by `age_moments` configured, under `statistics.quantities: {<name>:
{quantum, max}}`:

| Quantity | Units | Default `quantum` | Default `max` | Notes |
|---|---|---|---|---|
| `u`, `v` | m s⁻¹ | `1e-3` | `6.0` | geographic flow velocity |
| `w` | m s⁻¹, positive down | `2e-6` | `1e-2` | 3-D z-level runs only |
| `z` | m | `2.0` | `12000.0` | 3-D runs only |
| `age` | steps | `1` (exact) | scope steps | integer step count, no rounding |
| `u_eddy`, `v_eddy` | m s⁻¹ | locked to `u` / `v` | twice `u` / `v` (configurable) | exact integer difference `I(u) − I(u_ref)` |
| `dx`, `dy` | m | `100.0` | `5.0e+7` | `age_moments` displacement only (refused in `sums`, `log_properties` and `variables`) |
| `separation` | m | `100.0` | `2.1e+7` | `pair_separation` moments only ([§6.14](pairs.md); refused in `sums`, `log_properties` and `variables`) |
| scalar of `variables:` | dataset's `units` | none | none | **required** in `quantities` for `sums`; not required for `log_properties` |
| `across` / `along` field of `age_moments` | file's units (`units` metadata `None`) | none | none | **both `quantum` and `max` required** in `quantities` under the field's name |
| derived scalar of `derived:` | `kg m-3` | none | none | as a scalar of `variables:` |
| `change_<p>` | units of `p` | locked to `p` | twice the `max` of `p` (configurable) | the change of property `p` across a hold of `change_sums` ([§6.5](field_events.md)); `max` only |
| `delta_<name>` | units of `name` | locked to `name` | twice the `max` of `name` (configurable) | the change of `name` over one step in a `sums` item (§6.4); `max` only |

Rounding adds a variance term of `quantum² / 12` to any mean square of a quantity
rounded once, and `quantum² / 6` to the mean square of a `delta_<name>` change,
the difference of two rounded ends; `sums` and `age_moments` record this per
quantity in the item attribute `rounding_term`, and no reader or helper subtracts
it. A headroom refusal that names a quantum names the key that sets it: the
quantum of `u` for `u_eddy`, of `p` for `change_<p>`, of `name` for
`delta_<name>`.

`statistics.beyond_max` controls what happens when a finite sample exceeds `max`:

- `refuse` (default): stops the run at that step, naming the item, quantity and
  offending value (whether or not the particle fell inside a bin).
- `count`: excludes the sample from every sum of that item (or block in
  `age_moments`) and adds 1 to the `beyond` array per bin, so a long run does not
  abort on an outlier while keeping exclusions visible.

**Properties on event rows (`log_properties`).** `crossings` (with `log: true`),
`horizon_crossings` (with `log: true`), `field_events` (with `log: true` or
`stream`, or `change_sums` alone) and `regions` (with `log: true`) accept
`log_properties: [<names>]` with names drawn from `u`, `v`, `w`,
`statistics.variables` and `statistics.derived`. Each listed name
adds one float64 column `prop_<name>` to the item's row stream (and records
`[name, units]` in the item attribute `log_properties`, which is written only
when the key is set). For an event at `(g, frac)`, the property value is
`X0 + frac·(X1 − X0)` from the particle's step-start sample `X0` and step-end
sample `X1`, with `frac == 0` returning `X0` exactly (used by `regions` entries
by release) and `frac == 1` returning `X1` exactly (used by `regions` exits and
step-end entries; otherwise a NaN at either end gives NaN). Only particles that
emit a row in that step are sampled. Properties are flow quantities and do not
change sign in a backward run; on a crossing row of a `SURFACED` particle,
`log_properties: [w]` carries the flow's vertical velocity `w` from the two
step-end samples, each at the particle's depth (`z = 0` at an end where it is
`SURFACED`, so a step that enters `SURFACED` blends a subsurface and a surface
sample), not the particle's state velocity.

**Derived scalars: sigma2 (`statistics.derived`).** A derived scalar is computed
from the endpoint samples of two variables of `statistics.variables` and is then
taken wherever an item takes a name of `statistics.variables`: `log_properties`,
`sums` quantities (and `delta_<name>`), `extrema` of `along_path`, the
`vertical.variable` of `face_transports`, `statistics.quantities` and the
properties of `change_sums`. It is never read from the dataset: the read set stays
`statistics.variables`. The one formula is `sigma2_teos10`, the potential density
anomaly referenced to 2000 dbar of TEOS-10:

```yaml
statistics:
  variables: [thetao, so]
  derived:
    sigma2: {formula: sigma2_teos10, theta: thetao, salinity: so}
  quantities:
    thetao: {quantum: 0.01, max: 50.0}
    so:     {quantum: 0.001, max: 45.0}
    sigma2: {quantum: 1.0e-5, max: 50.0}     # only where a fixed-point sum needs it
  items:
    - name: sigma2_map
      type: sums
      by: []
      quantities: [sigma2]
```

For each particle and end of a step, with `t` and `S` the endpoint samples of
`theta` and `salinity`, how the inputs enter the polynomial is decided by
`data.ts_convention` ([configuration/data.md](../configuration/data.md) §5):

- Under `data.ts_convention: eos80` (default; potential temperature and practical
  salinity — FESOM2, FESOM 1.4, FESOM-C, ROMS, MITgcm run with an EOS-80 equation of
  state, and NEMO run with `ln_eos80`):

  ```
  pt     = t − 273.15 (theta in kelvin)   or   t (theta in degrees Celsius)
  SR     = S × (35.16504 / 35)                    # Reference Salinity in place of Absolute Salinity
  CT     = gsw_ct_from_pt(SR, pt)                 # Conservative Temperature: potential enthalpy / cp0
  sigma2 = 1 / gsw_specvol(SR, CT, 2000) − 1000   # kg m-3
  ```

- Under `data.ts_convention: teos10` (Conservative Temperature and Absolute
  Salinity — NEMO run with `ln_teos10`, MITgcm or Oceananigans run with TEOS-10):

  ```
  CT     = t − 273.15 (theta in kelvin)   or   t (theta in degrees Celsius)
  sigma2 = 1 / gsw_specvol(S, CT, 2000) − 1000    # kg m-3 (S taken as Absolute Salinity)
  ```

`gsw_specvol` is the 75-term polynomial for the specific volume of seawater of
Roquet et al. (2015). Both polynomials, their constants and the 75 coefficients are
transcribed from the Gibbs SeaWater Oceanographic Toolbox in C, GSW-C 3.05.0-3
(BSD 3-clause licence), operation for operation in the toolbox's evaluation order
(no fused multiply-add, no reassociation): `statistics/eos.py` imports them from
`kelp.api.seawater`, the same library physics modules use for in-situ density, so
the two stay bit-identical. On one platform each path (`sigma2_teos10`
for `eos80`, `sigma2_teos10_ct_sa` for `teos10`) equals the `gsw` toolbox built
without fused multiply-add bit for bit, and a build with it differs by a few units
in the last place (below 1e-12 kg m-3). The compiled kernels and their NumPy
fallbacks give the same bits. What to know before using it:

- **Temperature and salinity convention (`data.ts_convention`).** Set
  `data.ts_convention` from the model run's namelist or documentation: `eos80` for
  FESOM2, FESOM 1.4, FESOM-C, ROMS, MITgcm with an EOS-80 equation of state and NEMO
  with `ln_eos80`, or `teos10` for NEMO with `ln_teos10` and for MITgcm or
  Oceananigans run with TEOS-10. File metadata cannot decide it (some stores call the salinity
  "practical salinity" with units `g/kg` either way). A wrong choice biases sigma2
  by about 0.02 to 0.17 kg m-3 (0.13 kg m-3 at Conservative Temperature 10 °C and
  Absolute Salinity 35 g/kg).
- **Reference Salinity (`eos80` only).** Under `eos80` the Absolute Salinity anomaly
  is set to zero, which shifts sigma2 by up to about 0.007 kg m-3 in the Southern
  Ocean (0.004 to 0.007 kg m-3 between 40° S and 60° S at practical salinity 34.5
  and 2 °C). Under `teos10` Absolute Salinity is taken as given with no conversion.
- **One equation of state for every model.** It is TEOS-10, not the model's own
  equation of state, so a model's own density surfaces differ slightly.
- **The funnel.** The polynomial is fitted inside the oceanographic funnel and is
  evaluated outside it without a warning; warm surface water referenced to
  2000 dbar lies near or outside it.
- **Units of theta.** The `units` attribute of the theta variable decides:
  `K`, `kelvin`, `Kelvin` (the value minus 273.15, applied to potential temperature
  and Conservative Temperature alike) or `degC`, `deg_C`, `degree_C`, `degrees_C`,
  `degree_Celsius`, `degrees_Celsius`, `celsius`, `Celsius`, `C`, `grad C`, `°C` (as is). Any other
  spelling, or no attribute, is refused before any output, and by `kelp info`
  with the dataset, naming the variable and what it found
  (`statistics.derived.<name>.theta: variable <v> has units '<u>'` or
  `has no units attribute`, followed by the valid spellings and
  `(a temperature in kelvin or in degrees Celsius: potential temperature, or Conservative Temperature with data.ts_convention: teos10)`).
- **Units of salinity.** A salinity whose `units` say kg/kg (values near 0.035) is
  refused: multiply it by 1000. Any other text passes: under `eos80` the variable is
  taken as practical salinity (whether `units` is `1e-3`, `psu` or absent), and under
  `teos10` as Absolute Salinity in `g/kg`.
- **NaN.** A temperature or salinity that is not finite gives NaN, and so does any
  negative salinity (practical or Absolute).

A derived scalar is computed once per particle and end of a step from the samples
of its inputs, which are shared with every other item that samples them, so a
particle gives the same bits whether it is sampled alone, in a batch or by
another item. On event rows it enters, like every property, linear in `frac`
between the sigma2 of the two step ends. Its units are `kg m-3` in `prop_<name>`
columns, quantities and item attributes. The section key makes the store format
2.

### 6.4 Fixed-point sums and products: the `sums` item

A `sums` item computes exact, reproducible means, second moments, covariances and
eddy kinetic energy on the same bins as `counts`. At every sampled step end
(`every_steps`, `every_steps_origin`, `min_follow_up_days`), every particle with
post-hook status `ALIVE` is sampled at the step end for each listed quantity
(`quantities`, 1 to 16 names) and binned at its post-hook position (`by` from
`cell` or `label`, `depth`, `window`, `cohort`, `age`). A particle with a
declared module status (`SURFACED`, `SETTLED` or `RETIRED`) is not summed in
this version of KELP ([§12](limits.md)). Optional `products`
lists pairs `[a, b]` of listed quantities whose integer products `I(a)·I(b)` are
summed (a square is `[a, a]`). When `u_eddy` or `v_eddy` is listed, `reference`
must name a velocity reference in `statistics.references` ([§5.6](places.md)).

**Eddy velocities.** `u_eddy` is formed as the exact integer difference
`I(u) − I(u_ref)` (in float64 from `rint(u / q_u)` minus the reference integer
before testing `u_eddy`'s own bound), and likewise `v_eddy` with `q_v`. The bound
of `u` (or `v`) is applied only when `u` (or `v`) is itself listed in `quantities`.
These are deviations from a mean velocity you give. The eddy-induced velocity that a coarse model computes is another thing
(`data.eddy_velocity`, [eddy_velocity.md](../eddy_velocity.md)); with it `u` and `v` are the sum of current and eddy part.

**Matched validity.** Every sum and product of a `sums` item shares one valid
count `n` per bin, so means and covariances always share one denominator by
construction. Precedence for each eligible particle-step is:

1. Under `beyond_max: refuse`, any finite sample of a listed quantity beyond its
   bound stops the run immediately (whether or not the particle falls inside the
   bins).
2. Otherwise, if any `by` key falls outside its bins, the sample adds 1 to
   `outside` (per layer for a label item, else a scalar) regardless of validity.
3. Else if any listed quantity is non-finite (or the reference cell/layer is
   invalid), the sample adds 1 to `invalid`.
4. Else if any listed quantity is finite and beyond its bound (`beyond_max:
   count`), the sample adds 1 to `beyond`.
5. Else the sample adds 1 to `n`, `I(q)` to each `sum_<q>`, and `I(a)·I(b)` to
   each `sum_<a>__<b>`.

**Arrays and weighted twins.** Dense int64 arrays are `n`, `invalid`, `beyond`,
`sum_<q>`, `sum_<a>__<b>` on the `by` dims, plus `outside`. With `weighted: true`
the item adds the count twins `n_weight`, `invalid_weight`, `beyond_weight`,
`outside_weight` (sums of `q_p`) and the signed int64 weighted sums `wsum_<q>`
(sums of `q_p·I(q)`) and `wsum_<a>__<b>` (sums of `q_p·I(a)·I(b)`). Keeping the
`wsum_*` prefix distinct from `*_weight` leaves the count-twin decoding rule
intact. Item attributes record `quantities` (quantum, max and units per
quantity), `rounding_term`, `beyond_max`, `reference`, `every_steps`,
`sample_phase` (when `every_steps > 1`), `min_follow_up_days`, `last_counted_g`
and `measure = "particle-step sums"`.

**Reading, denominators and EKE.** `open_statistics` keeps every raw int64 array
and attaches decoded float64 derived variables (NaN where the denominator is 0):

- `mean_<q> = sum_<q> · q_q / n` (with the quantity's `units` attribute),
- `moment_<a>__<b> = sum_<a>__<b> · q_a · q_b / n` (raw second moment),
- `cov_<a>__<b> = moment_<a>__<b> − mean_<a> · mean_<b>`,
- and with `weighted: true`, `wmean_<q>`, `wmoment_<a>__<b>`, `wcov_<a>__<b>`
  computed from raw int64 `wsum_*` and raw int64 `n_weight` so `weight_quantum`
  cancels exactly.

`steps_in_window` and `steps_in_window_cohort` are attached as for `counts`, so
`n / steps_in_window` is the mean number of valid particles per bin and window.
Eddy kinetic energy is read via `kelp.statistics.analysis.eke(result, item,
about="reference" | "lagrangian_mean")` ([§9](reading.md)), which returns a float64 DataArray
(`units = "m2 s-2"`) using each velocity component's own quantum:
`(sum_u_eddy__u_eddy · q_u² + sum_v_eddy__v_eddy · q_v²) / (2n)` for
`about="reference"`, or `½(var(u) + var(v))` for `about="lagrangian_mean"`. In a
backward run velocities remain flow velocities and `age` still increases in the
run's order of steps.

```yaml
statistics:
  variables: [thetao, so]
  quantities:
    thetao: {quantum: 0.01, max: 50.0}
    so:     {quantum: 0.01, max: 50.0}
  beyond_max: count
  grids:
    hp128: {healpix: 128}
  depth_bins:
    layers: [0.0, 100.0, 500.0, 1000.0, 6000.0]
  windows:
    month: {every: 1M}
  references:
    mean_uv: {grid: hp128, depth_bins: layers, file: mean_uv.nc, u: u_mean, v: v_mean}
  items:
    - name: flow_stats
      type: sums
      grid: hp128
      depth_bins: layers
      window: month
      by: [cell, depth, window]
      quantities: [u, v, u_eddy, v_eddy, thetao, so, age]
      products: [[u_eddy, u_eddy], [v_eddy, v_eddy], [u_eddy, v_eddy]]
      reference: mean_uv
      every_steps: 6
```

**Per-step changes: `delta_<name>`.** A `sums` item whose `quantities` are
`delta_<name>` names sums the change of `<name>` over each sampled step instead of
its value: `<name>` is a scalar of `statistics.variables` or `statistics.derived`
(a quantity with `quantum` and `max`) or, in a 3-D run, `z`. With
`delta_sigma2` this is the diapycnal drift of the particles. For every particle
whose status is ALIVE before **and** after the sampled step `g`:

```
dI = rint(x1 / q) − rint(x0 / q)
```

with `x0`, `x1` the step-start and step-end samples (for `z` the depths of the two
states) and `q` the quantum of `<name>`. The change is the difference of the two
rounded ends, never `rint((x1 − x0) / q)`, so the changes over an uninterrupted
stretch of ALIVE steps add up exactly to `rint(x_last / q) − rint(x_first / q)`.
The sample is binned at the step end by the item's `by`, as every `sums` sample.

- **Which steps count.** The release step counts (the particle is ALIVE from the
  start of the step); the step that strands a particle, every step it rests
  stranded, the resuspension step, the step that ends OUTSIDE or EXPIRED, and
  any step involving a `SURFACED`, `SETTLED` or `RETIRED` particle do
  not; a particle that is ALIVE but does not move adds the change of the field at
  its position. A step with a sample that is not finite at either end (a gap) adds
  to `invalid`.
- **Bounds.** The bound is `statistics.quantities.delta_<name>: {max: m}`
  (`max` only; the quantum is that of `<name>`), by default twice the `max` of
  `<name>`. A change above it, or an end with `|rint(x / q)| >= 2⁵³`, is beyond:
  under `beyond_max: refuse` the run stops naming the item and the physical change
  `x1 − x0`; under `count` it adds to `beyond`.
- **Refused.** `delta_*` and plain quantities in one `sums` item (their steps
  differ: write two items), `reference` with `delta_*`, and `delta_z` in a 2-D
  run.

Arrays and reader are those of every `sums` item: `sum_delta_sigma2`,
`sum_delta_sigma2__delta_sigma2`, the decoded `mean_delta_sigma2` (kg m-3 per
step), `moment_*` and `cov_*`; the item attribute `quantities` lists
`delta_<name>` with the quantum of `<name>`, and `rounding_term` is
`quantum² / 6`. The item samples `<name>` at both ends of the step (24 bytes per
quantity and particle of scratch instead of 8); `kelp info` prints the quantum of
`delta_<name>` in the item's quanta list (`quanta delta_sigma2 1e-05`).

```yaml
statistics:
  variables: [thetao, so]
  derived:
    sigma2: {formula: sigma2_teos10, theta: thetao, salinity: so}
  quantities:
    sigma2:       {quantum: 1.0e-5, max: 50.0}
    delta_sigma2: {max: 0.04}
  grids:
    hp32: {healpix: 32}
  windows:
    month: {every: 1M}
  items:
    - name: drift
      type: sums
      grid: hp32
      window: month
      by: [cell, window]
      quantities: [delta_sigma2]
      products: [[delta_sigma2, delta_sigma2]]
```
