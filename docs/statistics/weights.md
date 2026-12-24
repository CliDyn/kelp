# In-run statistics: particle weights

> **Covers:** weights from the seed file, weights that a module changes on the way, their quantum, and how weighted results are read.
> **Index of the guide:** [statistics.md](../statistics.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/config.py:check_weights_property`, `src/kelp/statistics/weights.py:resolve_weights`, `src/kelp/statistics/weights.py:DynamicWeights`, `src/kelp/statistics/weights.py:check_start_values`, `src/kelp/statistics/weights_kernel.py:quantise_dynamic`.

### 6.2 Particle weights

Section transports, mass budgets and transport-weighted maps need a weight per
particle (Döös 1995; Blanke & Raynaud 1997). With `statistics.weights: {quantum:
q, units: text}` and `weighted: true` on an item, the run sums the particles'
weights exactly, in fixed point.

- **Where the weight comes from.** The weight `w_p` of a particle is the fifth
  column of its seed row: `lon lat depth release_sec weight`. The depth and the
  release offset must then be written (0 allowed). A pulsed release gives every
  pulse's copy of a seed the weight of its row. Without `statistics.weights` a
  fifth column is ignored, as before.
- **Fixed point.** At start the run forms the integer weight `q_p = rint(w_p /
  quantum)` (int64, halves rounded to even) of every particle, once per leg. The
  items add `q_p` where a count adds 1, so weighted sums are exact integers like the
  counts, independent of the thread count, and add exactly across legs, shards and
  jobs. Zero and negative weights are allowed; the sums are signed.
- **Refused at start**, before any output: a seed row without a fifth column (the
  first such line is named), a weight that is not a finite number, a weight with
  `|w_p / quantum| ≥ 2⁵³` (a larger quantum is the way out), and non-zero weights
  that round to 0 (their number and the smallest of them are named; a quantum at
  most that weight keeps them). The headroom check ([§11](memory_and_cost.md)) uses `max(1, max|q_p|)` as
  the largest term of a weighted array. `weighted: true` without
  `statistics.weights`, and `statistics.weights` without a weighted item, are
  refused at load.
- **The twins.** Every count array of a weighted item gets an int64 twin with the
  same dims: `weight` beside `count`, `outside_weight` beside `outside`, and for a
  `snapshots` item `ended_weight` and `no_cohort_weight`. A label item adds `q_p`
  once per layer, like its count; a crossing item once per crossing. The item
  attributes `weight_quantum` and, when `units` is set, `weight_units` record the
  quantum and the unit. `weight / count` is the mean weight of the counted
  particles in a bin.
- **Reading.** `open_statistics` returns the twins decoded, float64 `raw ·
  weight_quantum`, under the same names, with the attribute `units` when
  `statistics.weights.units` is set. The exact int64 sums stay readable with
  `kelp.statistics.store.read_generation(path)["dense"][item]["weight"][0]` (and the
  other twin names; `read_generation` gives each array as a pair `(array, dims)`).
- **The printed line.** The "Statistics:" summary of the run and `kelp info` print
  `weights: quantum <q> <units>, max |q_p| = <n>, largest relative rounding error
  <e>`, where the error is the largest `|q_p·quantum − w_p| / |w_p|` over the
  non-zero weights (0 when every weight is zero).
- **No weight elsewhere.** The trajectory output, the per-particle crossing table
  and the event rows carry no weight; join them to the seed file by the particle id
  (the global index).
- **Shards, legs and the leg driver.** Each shard reads the fifth column of its own
  seed file (`utils/split_seeds.py` and `utils/sort_seeds.py` copy whole rows, so
  the column stays). The weights are never written into a checkpoint: every leg
  reads the column again, and the compatibility record holds the quantum, the
  units, the particle count, the exact sum `Σ q_p` and the SHA-256 of the `q_p`
  bytes, so a resume with another weight column (other values, or the same values
  in another order) is refused ([§7.3](store.md)). The leg driver of the `kelp-experiment`
  skill reads the column on every leg and passes it to `build_statistics_set(...,
  particle_weights=...)`. A run with several realizations forms the integer weights
  once and shares one read-only array between them.

**Dynamic particle weights (`statistics.weights.property` and `max`).** When a
particle's mass or individual count changes during the run — such as
`bgc_n` from `modules.bgc_traits` ([bgc_traits.md](../bgc_traits.md)) — configure
`statistics.weights: {property: <name>, quantum: q, max: M, units: text}`:

- **Configuration and resolution.** `property` must name a `float64` property
  of scope `record` with `restart=True` declared by an active module of the
  run; a run without modules or naming another dtype, scope, or `restart=False`
  property is refused at load, in `kelp info`, and before any output. `max` is
  required with `property` and refused without it (static weights are bounded
  by the seed file's own values). `max` must be finite, `max >= quantum`, and
  `rint(max / quantum) < 2⁵³` (an overflow in `max / quantum` is also refused).
  A dynamic weight does not require a fifth seed column for the statistics (a
  module property declaring `initial_from="seed_weight"`, such as `bgc_n`, uses
  the fifth column when present and falls back to its initial value otherwise).
- **The weight at each step.** Once per step, before any item updates, the set
  reads the property from the **post-step state** (`state.extras[property]`,
  after status resolution and `post_resolve`) for every particle slot and
  quantises `q_p = int64(rint(w_p / quantum))` (half to even) in place into
  `RunContext.weight_q`. Because `rint(max / quantum) < 2⁵³`, every accepted
  value's quotient rounds to an exact float64 integer and casts to int64
  without loss, depending only on the bits of `w_p` and `quantum`: thread
  counts, shards, and restarts produce identical integers. Signed values and
  `q_p = 0` (for example after exponential decay underflows to `+0.0`) are
  accepted on the dynamic path (the static "non-zero weights round to 0"
  refusal does not apply).
- **Bounds and overflow check.** Start values — the seed weight column when the
  property declares `initial_from="seed_weight"` and the file has one, else the
  property's `initial`, or the restart array on resume — are checked finite and
  `|w_p| <= max` before any output and in `kelp info`. During the run, any
  non-finite value or `|w_p| > max` stops the run at that step with a
  `ValueError` naming the smallest failing global particle index (independent
  of thread count), the failing value, the step, and the number of failing
  particles when more than one; earlier checkpoints stay valid.
- **Headroom term.** The int64 overflow check ([§11](memory_and_cost.md)) uses
  `wt = max(1, int(rint(max / quantum)))` from the configuration — never from
  the current or initial values — so every shard, leg, job, and `kelp info`
  check computes the same headroom bound. For example, with `10⁷` particles
  over `8760` hourly steps and `max = 10⁶` individuals: a weighted `budget`
  allows `wt <= 105 289 635` (so `quantum >= 0.0095`), whereas a weighted
  `sums` item on `z` (default `z` quantum `2 m`, `max = 12 000 m`,
  `i_max = 6000`) allows `wt <= 17 548` (so `quantum >= 57`, or `50` with a
  `20 m` depth quantum).
- **Which items accept a dynamic weight.** `counts`, `failures`, `snapshots`,
  `budget`, `crossings` (including `first_of_set` and `log`),
  `horizon_crossings`, `face_transports`, `sums`, and `age_moments` (when no
  module statuses 6–8 are declared) accept `weighted: true` and book each
  particle's step-end `q_p`. The three interval items **`regions`,
  `field_events`, and `field_excursions`** refuse `weighted: true` with a
  dynamic weight, because an interval booked at its end has no single weight
  when the weight changes along the interval.
- **Attributes, printed summary, and float32 precision.** Weighted items of a
  dynamic run carry `weight_property` and `weight_max` beside `weight_quantum`
  and `weight_units`. The run summary and `kelp info` print
  `weights: property <name>, quantum <q> <units>, max <M> (<wt> quanta per
  particle); taken every step from the particle; a value beyond max stops the
  run` (and `kelp info` adds a `start values:` line). Under
  `numerics.output_float32: true`, trajectory records store float module
  properties in float32, whereas the statistics always quantise from the
  float64 state: a float32 trajectory record of `bgc_n` (or another weights
  property) is not the exact weight summed in the statistics store.
- **Compatibility record, resumes, and merges.** For a dynamic weight, the
  `weights` section of the compatibility record holds only the static fields
  `{property, quantum, max, units, particles}` (no live `sum_q` or `sha256`),
  so resumed legs stay compatible as weights change ([§7.3](store.md)). `shards` and `jobs`
  merges compare `quantum`, `units`, `property`, and `max` — refusing to mix a
  static store with a dynamic store or two dynamic stores with different
  `property` or `max` — and sum `particles` in the merged record ([§8](merging.md)).
  `compare_statistics` ([§9](reading.md)) compares `property` alongside `quantum` and
  `units`, and ignores `max`.
- **Weighted oil mass budgets (`modules.oil`).** Setting `statistics.weights:
  {property: oil_mass, quantum: q, max: M, units: kg}` beside `modules.oil`
  and a weighted `budget` item ([§6.9](per_particle.md)) closes the oil mass budget exactly in
  integer quanta at every sampled step end because `budget` includes the
  `surfaced` status bin alongside `not_released`, `alive`, `beached`,
  `outside` (and `expired` when `time.max_age_days` is set). The oil module's
  preflight requires `quantum` and `max` to match `oil`'s effective
  `mass_quantum_kg` and `mass_max_kg` (`kelp info` prints both) and requires
  `units: kg`. Because the store does not record the setup total `M_tot` for
  dynamic weights, compute `M_tot` in quanta from the seed weight column
  (`n_pulses * sum(rint(w / q))`) or from `P * rint(particle_mass_kg / q)`:
  evaporated mass in a window with `S` sampled step ends is then
  `M_tot * q - sum_status(weight / S)` ([oil/mass_budget.md](../oil/mass_budget.md) §3).
- **Weights that hold the amount of one step (`modules.iceberg`).** The weight
  `berg_dmelt` is the mass that melted in the last step (never including calved
  fragments), not a mass that is still there; it starts anew at every step
  (`PropertySpec.reset`). A weighted item with `every_steps` above 1 would miss the
  melt of the steps between, so it is refused. A weighted `snapshots` item is
  accepted, but it sums only the melt of the single steps that end at its ages.
- **Icebergs.** The weight `berg_mass` with a weighted `budget` item gives the mass
  of ice that is left, by status (released mass minus the sum over all statuses is
  melted plus calved mass). The weight `berg_dmelt` with a weighted `counts`
  item over grid cells gives a map of the meltwater; the item needs `status:
  [surfaced, settled, retired]`. `quantum` must equal the module's
  `mass_quantum_kg` and `units` must be `kg`. A run has one weight, so the two need
  two runs. Complete examples: [iceberg/output.md](../iceberg/output.md) §9.
