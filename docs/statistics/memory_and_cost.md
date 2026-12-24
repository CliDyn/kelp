# In-run statistics: memory, cost and `kelp info`

> **Covers:** bytes per bin and per particle, volume on disk, measured cost, and what `kelp info` prints.
> **Index of the guide:** [statistics.md](../statistics.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/config.py:parse_statistics`.

## §11 Memory, cost and `kelp info`

**Memory.** At start the run estimates the memory of its statistics, part by
part: the decoded inputs (grids, labels, lines, fields and references; shared by
every realization, and — when `numerics.shared_fields_dir` opens with a valid
generation — decoded once per node and mapped read-only across co-resident processes
via `_SharedInputs`, with the startup `statistics.variables` size probe shared under
`probe<index>`; static-input fallback to local decoding is independent of the snapshot
cache), every dense array (its bins × 8 bytes; multiplied by the
number of groups whenever `group` is in `by`, and by `K` whenever `class` is), the per-step scratch (including
`8·Q·P` for a `sums` item with `Q` quantities, `8·E·P` plus `4·P + 8·C` for a
`field_events` item's `F1` scratch and pending-buffer lookup, and `20·P` for an
`age_moments` item with `across` to hold `k0`, `c_r` and `a_r`), the pre-step
state the loop already holds, the sampler scratch (`8 × |sample_needs| × P × 2`
when any item samples forcing quantities), the resident snapshots of
`statistics.variables` (two snapshots per variable not already in
`mode.sample_vars` or the beaching dry mask, plus `depth × window` extra snapshots
when `numerics.prefetch_background` is enabled), the event buffers (up to
1,000,000 rows per logged stream: about 62 MiB for `crossings`, 53 MiB for
`horizon_crossings`, 63 MiB for `regions`, 75 MiB for `field_events` `holds`,
plus `8 MiB` per property of `log_properties`), the per-particle state
(crossing summaries, release steps and cohorts, `field_events` band/done arrays
and pending buffer of `C` records at `58 + 8·props` bytes each, `regions`
open-stay arrays `16·P·layers` plus `P·ceil(R / 8)` visited bits with
`first_entries: true` and `50·P·R` with `per_particle: true`, `age_moments`
`turns` `2·P` with `displacement: true` and `u_release`/`v_release` `8·P` with
`velocity: true`, the `along_path` tables (16 bytes per particle for the path
length, 8 in 2-D, 32 per extremum, `8·R·D` for the exposure in `R` regions at `D`
rates, 28 for the contact), the positions tables (25 bytes per particle and age, 17
in 2-D), the end record `38·P` (`37·P` without failure reasons), with
`statistics.weights` the integer weights `q_p` at `8·P`, with `statistics.groups`
the per-particle group index at `4·P`, with `statistics.classes` the class
array at `1·P`, with `statistics.pairs` the pair index at 16 bytes per pair, and
the state of a `pair_separation` item at 28 bytes per pair with 17 bytes per pair
of per-step scratch, the first line reached of a `crossings` item with
`first_of_set` at 21 bytes per particle; a `face_transports` item keeps no
per-particle state and needs 48 bytes per particle of scratch) and one checkpoint copy of the state and the snapshot
(excluding `q_p`, the group index, the class array, the pair index,
item/lookup/sampler scratch and resident snapshots, which are never checkpointed; the release columns of the `_set` table
add nothing, being formed from arrays the run already holds). The integer
accumulation runs in parallel with per-thread partial arrays where they are small;
all threads' partial arrays together stay within 32 MiB, a fixed term
(`parallel partials`) of the estimate. A weighted item's twins are dense arrays like its counts, so
they double its dense bytes; its per-step scratch grows by 8 bytes per particle
(the gathered `q_p`), and a `snapshots` item adds 25 bytes per particle of
scratch for its pass over every particle in a step. The crossing events of one
step are not in the estimate: while they are found and binned they need about
90 bytes each (measured; up to about 140 with window and age keys,
`per_particle` or `log`), which is small unless very many particles cross many
lines in one step (100,000 events: about 9 to 14 MB). The inputs are estimated
from the files' metadata before anything is decoded, then everything in the
preflight. The printed peak is the shared inputs, once, plus the largest working
set of one realization, plus the light plans of all realizations. A run above
`statistics.max_memory_gb` is refused before any output exists; the message lists
the parts (naming the resident snapshots of `statistics.variables` when present).
The summary also prints the write volume: the dense snapshot times the number of
generations (`ceil(n_steps / checkpoint_freq)`, or 1 without checkpoints).

In a run with `time.max_age_days` every dense array that carries an end state is
one entry wider along it: `ended` of `snapshots` and `age_moments` (`end_state`),
`unresolved` of `field_events` and the `regions` arrays with a `cause` dim, the
`status` dim of `budget`, and the `failures` `transition` dim by two entries. That
is 8 bytes more per row of such an array, and the estimate, the summary and
`kelp info` count it from the item shapes. The same holds when a run's modules
declare `surfaced`, `settled` or `retired`: `budget` (`status`), `failures`
(`transition`) and `snapshots` (`end_state` for declared module statuses not in
the item's `status` set) grow by the new label counts, and the memory estimate,
the run summary and `kelp info` count them from the item shapes. The
per-particle state does not grow in either case:
the end record (38 or 37 B per particle), the positions table (25 or 17 B per
particle and age) and the restart keep their size, and the
restart carries only the resolved step count for `time.max_age_days`.

The additions to `field_events` and `field_excursions` ([§6.5](field_events.md), [§6.20](field_excursions.md)) count in the
estimate as follows: the interval state of `log_instants` or `change_sums`,
`(48 + 8 n)·E·K` bytes per particle with `n` properties, and `home`, `E·K·H`
bytes per particle with `H` home holds, are particle state (counted twice, with
the checkpoint copy), as is the `field_excursions` state `2E + 18EK` (`+ 4EK`
with labels); the `change_*`, `returned*` and `intervals*` arrays are dense
arrays; the decision buffers of the interval state add `(72 + 16 n)` bytes per record of
the pending capacity and a `field_excursions` item its own field values and end buffers to the
scratch; a `delta_<name>` quantity of `sums` takes 24 bytes per particle of
scratch instead of 8. A derived scalar counts its two inputs as sampled names in
the sampler scratch. For a configuration with 17 entries, one level and two
properties the interval state is 1088 bytes per particle, about 3.9 GB for 3.57
million particles, twice in the estimate, and about as much again in each restart
file.

**Headroom.** Every count and fixed-point sum is an int64. At start, and in every
merge, the statistics check per axis that the run fits its scope
(`statistics.headroom: {particles, steps}`; by default the expected full particle
range — the whole release for a shard with `shards_meta.npz` beside its seed file
— times the planned steps) and that no accumulator can reach 2⁶³ over that scope.
A run that will be merged into a larger store declares the merged scope in every
run. Each accumulator bounds the number of step ends that can land in one bin
(`step_bound`): arrays carrying a `window` dim use the definition's calendar
upper limit (31 days for `1M`, 1 day for `1D`, `N` days for `every_days: N`,
never the dates of a single leg); arrays carrying `age` use the widest age bin;
`every_steps: N` bounds by `ceil(scope_steps / N) + 1`; `age_moments` uses
`step_bound = 1` because each particle contributes at most once per listed age;
arrays without those dims (such as `outside`, `invalid` totals or unwindowed
maps) keep `scope_steps`. For `sums` and `age_moments`, products use
`max_term = I_max,a × I_max,b` (multiplied by `max(1, max|q_p|)` for `wsum_*`),
and a refusal names a coarser quantum or axis that passes. For `field_events`,
one step can add at most twice per direction and `(hold, field, level)` (the
`returned` arrays of a home hold as `count`; the `change_*` arrays over
`change_sums.by` with the `i_max` of each change as their term, [§6.5](field_events.md)), so the
multiplicity of `count`, `failed`, `unresolved` and `from_start` is the product
of the sizes of `hold`, `field` and `level` not in `by`, times 2 when
`direction` is not in `by`; the outside arrays carry multiplicity `2 × holds ×
entries × levels` over `scope_steps`. For `regions`, `first_entries` uses
`step_bound = 1`, while `entries`, `exits` and `stays` use the window or age
step bound (and `scope_steps` without either). For `face_transports`, `east`,
`north` and `down` have multiplicity 1 (one particle crosses a face at most once
per step) with the window step bound when `window` is in `by` and `scope_steps`
otherwise; `outside` has the multiplicity of the item's number of grid lines over
`scope_steps` ([§6.15](transports.md)). `first_hit` adds at most once per particle. A weight twin multiplies its
term by `max(1, max|q_p|)`; when it fails, a coarser quantum makes the integers
smaller. `kelp info` makes the same check with the same message (exit status 1)
when it knows the scope: `statistics.headroom`, or the seed file's particles times
`time.n_pulses` (the expected full range of a shard as above) and the planned
steps, resolved as the run resolves them (with `time.start_date`,
`duration_days` over the step length before `time.n_steps`; else `time.n_steps`
or `end_time_idx − start_time_idx`; the step length is `numerics.dt`, else the
run's own detection from the time axis). It takes the
weight term from the seed file's fifth column (1 without the file) and the step
bounds of windows and age bins on whole-second window edges, the smallest bound a
run can have, so what it refuses every run refuses; without a known scope or step
length the run checks it at its start.

**Cost.** Measured on one 128-core node with 1.55 M particles
(`benchmarks/single_node/statistics_cost.md`): in the geographic frame the
statistics phase costs per particle-step about 3–6 ns for `failures`, 6 ns for
`horizon_crossings`, 11–24 ns for a section line of 4,000 pieces, 28–32 ns for a
`counts` map and 40–41 ns for a `snapshots` item at eight ages; five such items
together cost 64–77 ns, added 8 % to the step at 16 threads and took 21 % of it
at 128 threads. In a rotated frame (`mesh.rotation`) every statistics step first
converts the positions to geographic coordinates, which adds about 5 ns per
particle-step at 128 threads and 12 ns at 16 threads; there the five items
together cost 78–99 ns per particle-step, added 11 % to the step at 16 threads
and took 15 % of it at 128 threads. A `snapshots` item costs 59–82 ns per
particle-step at a step where every particle reaches an age and 8–29 ns at the
other steps, and weights on all five items add 11–24 % to their statistics
phase. For the other items: `sums` evaluates one endpoint sample per listed
quantity and ALIVE particle on each sampled step (so `every_steps` is the main
cost lever); `field_events` evaluates one bilinear lookup per entry and eligible
particle-step (a second only when the band changes) plus the pending-buffer
scan; `regions` performs one pre-step cell-and-label lookup per particle-step
(sharing the post-hook lookup with the other items) plus state and table updates
for particles with events; `age_moments` runs the age check on ordinary steps
(plus the lightweight longitude-turn check when `displacement: true`), samples
step-start velocities on release steps (`velocity: true`), and evaluates field
or velocity samples only on the particles matching a listed age; `by: group`
adds one index term to the binning; and `log_properties` samples only the
particles that emit a row in that step. A `budget` item makes one pass over all
particles at each sampled step end; an `along_path` item makes one compiled pass
over the particles per step, plus one endpoint sample per sampled extremum and
mixed-layer depth; a `snapshots` item with `per_particle: true` copies the
positions of the particles that reach an age in that step; the end record compares
the two status arrays and writes only the rows of the particles whose status
changed; `by: class` adds one index term to the binning, as `by: group` does.
**[The measured cost of `along_path`, the end record, positions at ages, an item
split by hash classes and `budget` (runs (p), (q), (r) and (v) of
`benchmarks/single_node/statistics_cost.py`) is not yet in this document; it will be
added from the cost benchmark.]** **[The measured cost of a `face_transports` item and
of `first_of_set` is not yet in this document; it will be added from the cost
benchmark.]** The rows above were measured with the binning and
the accumulation on one thread; the HEALPix pixel lookup, the crossing search, the
bilinear field lookup and the conversion of rotated-frame positions were parallel
loops, so the share of the statistics in the step grew with the thread count. In
this version the integer accumulation of the dense arrays (`sums`, `field_events`,
`regions`, `age_moments` and the shared scatter of the counts) and the scalar
endpoint sampling also run as parallel loops, with unchanged stored bytes; the rows
have not been measured again since. The verbose step line gains a ` stat=…ms` field with the time of
the statistics in that step, and the mean-phases summary at the end of the run a
`stat=` entry.

**`kelp info`.** With a `statistics:` section `kelp info config.yaml` prints the
items with their number of bins and bytes, per-input shapes and bytes from
metadata (including `fields` and `references` without reading their data arrays),
and the `variables:` list (`resident snapshots: known at run start`; on HEALPix
separate stores, `describe_stores` also prints which store supplies each
variable). For `sums` it prints the bin count from `n`, the number of arrays,
their bytes and the resolved quanta; for `field_events` it prints field entries ×
levels, holds, distinct level-set values, bins and bytes, per-particle state
bytes ("needs the particle count"), row bytes and `pending_capacity`; for
`regions` it prints regions × sources (when known without reading label files),
bins and bytes (or "known at run start" when either `labels` or `source_labels`
is file-backed), per-particle state bytes (`16 B per particle and layer` plus
visited-bit and per-particle table terms, "needs the particle count") and row
bytes (`63 B + 8 per property` when `log: true`); for `age_moments` it prints
the age count, enabled blocks, bins, array count, bytes, per-particle state
bytes (`2 B`, `8 B` or `10 B per particle`) and resolved quanta; for
`horizon_crossings` with `log: true` and any item with `log_properties` it
prints the row-byte breakdown; and with `statistics.groups` it prints a
`groups:` line with the file path and the number of groups from the
`group_values` attribute (or "groups known at run start" without it). With the
features of [§6.9](per_particle.md)–[§6.13](groups_and_classes.md) it prints the line `classes: K (seed s)`, the bins of an
item with `class` in `by` `K` times larger, `end record: 38 B per particle`,
`seed lattice: R x C per pulse` (checked against the seed file, or at run start
without it), the positions table of a `snapshots` item (`positions table 25 B per
particle and age`, 17 B in 2-D) and a table-only `along_path` item as `table, n B
per particle (needs the particle count)` (with labels from a file, the exposure as
`+ 8 B per region and decay (needs the label values)`). It reads
no label, field, reference or group-row data arrays, and imports neither
`kelp.tracking` nor `kelp.statistics.sampler`, so sizes that depend on label
values, cohorts, group rows or particle counts are given as known at run start,
others as upper bounds ("at most"); the peak memory is printed by the run.
An error in the section, and what the config and the dataset's time axis already
decide (a 2-D key of [configuration/statistics_checks.md §7.5](../configuration.md), `w` on a sigma mesh or where NEMO layers move with the sea surface, a
HEALPix field given to `field_events` or `age_moments`, a `label_per_entry` or
`along`/`across` entry-count mismatch, a `regions` `source_labels.layer` out of
range, an `age_moments` velocity `I_max >= 2³¹ − 1`, a periodic window with
`crossings`, `horizon_crossings`, `field_events`, `regions`, `age_moments` or
`along_path`, an `along_path` refusal of [§6.10](per_particle.md), a `seed_grid` that does not fit the
seed file, a calendar window without calendar epoch, the integer headroom check
above when the scope is known), is printed as `error: statistics: …`
with exit status 1. The byte counts of a weighted item include its twins. The
ages of `snapshots` and `age_moments` items (including `age_bins` upper edges on
`age_moments`) are checked only against a `numerics.dt` set in the
configuration, and a configured `dt` that is not a finite number > 0 is refused;
with a `dt` detected from the time axis the item line ends with "ages:
whole-step check known at run start", and the run checks them. With static `statistics.weights`, `kelp info` reads the seed file's fifth column as
the run does (tiled by `time.n_pulses`), refuses what the run would refuse, and
prints the run's `weights:` line ([§6.2](weights.md)); without a seed file it prints the quantum
and the units and says that the weight column is known at run start. With dynamic
`statistics.weights` (`property` and `max`), `kelp info` validates the property
against the run's modules, checks the headroom using
`max(1, rint(max / quantum))` without requiring a fifth seed column, checks the
start values (the optional fifth seed column when the property declares
`initial_from="seed_weight"`, else the property's `initial`) against `max`, and
prints the dynamic `weights:` and `start values:` lines ([§6.2](weights.md)). With
`statistics.pairs` it reads the sixth column of the seed file in the same way,
makes the cluster refusals and the shard rule of [§6.14](pairs.md), and prints `pairs: N pairs
in C clusters (max_cluster m)`; without a seed file it prints `max_cluster` and says
that the cluster column is known at run start. A `pair_separation` item line names
its ages and separation bins, `moments`, its scales and exit-time bins, the bins and
bytes, the state of 28 B per pair (with the total once the pair count is known), the
rows of 39 B with `log: true` and the quantum of `separation`; its ages are checked
against a configured `numerics.dt` as those of `snapshots`.

A `face_transports` item line names the grid with its shape and whether it spans a
full turn, the vertical axis and where its bin is taken, the listed faces, the
bins (the elements of the listed face arrays, per family) and the bytes of every
array, for example

    item flux (face_transports, by []): grid g1 180 x 360 (full turn), vertical 4 depth bins (walk), faces east north down, 843840 bins (east 259200, north 260640, down 324000), 6.4 MiB (6750744 B)

The vertical axis reads `N depth bins (walk)` with `down`, `N depth bins (at the
crossing)` with `vertical: {depth_bins}` without `down`, `<variable> N bins (at
the crossing)` for a scalar axis and `no vertical axis` without the key; whether
the grid spans a full turn is decided by building the grid as the run does. A
`crossings` item with `first_of_set: true` ends its line with `; first line
reached: 21 B per particle`, and the run summary does the same. `kelp info` refuses
`down` or `vertical.depth_bins` of a `face_transports` item in a 2-D run and the
item next to a periodic window, as the run does.

With the additions of [§6.4](quantities_and_sums.md), [§6.5](field_events.md) and [§6.20](field_excursions.md) the `field_events` line counts the
interval state and `home` in its `state`, gives the row bytes with the instant
columns (`rows 147 B + 24 per property` with `log_instants`; a home hold adds the
1-byte `home_change` whenever the `holds` stream exists: `rows 76 B + 8 per
property`, `rows 148 B + 24 per property`; the `row properties` part counts 24 B
per property with `log_instants`; an item with one of these keys that writes no
row stream, no logged hold and no `stream`, makes no row claim), and ends with the
interval state and the change sums, sized by the keys of `change_sums.by` (known
also when the item's own bins wait for the run, e.g. `label` in `by` but not in
`change_sums.by`), for example

    item fronts (field_events, by [hold, level, direction]): 1 field x 2 levels, 2 holds, 6 distinct values, 8 bins (1.0 KiB), state 212 B per particle (needs the particle count), rows 148 B + 24 per property, pending_capacity 1; row properties thetao, sigma2 (+48 B per row); interval state 128 B per particle (log_instants, change_sums); change sums of thetao, sigma2, z by [hold, level, direction], 8 bins (584 B), quanta thetao 0.01, sigma2 1e-05, z 2

(`interval state` names whichever of `log_instants` and `change_sums` the item
sets); a `sums` item of `delta_<name>` quantities lists their quanta
(`; quanta delta_sigma2 1e-05`); a `field_excursions` item prints

    item exc (field_excursions, by [level, side]): 1 field x 2 levels, 2 offsets (3 offset bins), 3 duration bins, 4 end causes, 288 bins (2.3 KiB), state 38 B per particle (needs the particle count)

with `bins: known at run start (the label values are not read by kelp info)` in
place of the bins when `label` is in `by`, and refuses a label set of several
layers without `label_per_entry: true` as the run does; and each derived scalar
gets one line after the `variables:` line (and in the run's `Statistics:` summary),

    derived: sigma2 = TEOS-10 sigma2 (75-term polynomial, 2000 dbar, Reference Salinity) of thetao [K] and so, kg m-3; inputs: potential temperature and practical salinity (data.ts_convention: eos80)

or, with `data.ts_convention: teos10`,

    derived: sigma2 = TEOS-10 sigma2 (75-term polynomial, 2000 dbar) of thetao [K] and so, kg m-3; inputs: Conservative Temperature and Absolute Salinity (data.ts_convention: teos10)

where the units of theta (`[K]`) appear only when `kelp info` has the dataset,
which it then also checks against the accepted spellings ([§6.3](quantities_and_sums.md)); without
`statistics.derived` neither `kelp info` nor the run summary prints a derived or
convention line.
