# Sea ice: what is checked in the ice files

> **Covers:** units of the concentration, vector frame and file layouts of FESOM2, wet mask and open water on HEALPix, the speed warning, and the rules for the ice stream of `two_state`.
> **Index of the guide:** [sea_ice.md](../sea_ice.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/engine/primary_ice.py:units_scan`, `src/kelp/engine/primary_ice.py:units_recheck`, `src/kelp/engine/primary_ice.py:conc_segments`, `src/kelp/engine/primary_ice.py:decide_units`, `src/kelp/engine/primary_ice.py:stream_units`, `src/kelp/engine/primary_ice.py:ice_stream_records`, `src/kelp/engine/primary_ice.py:stream_ice_inputs`, `src/kelp/engine/primary_ice.py:speed_warning`, `src/kelp/readers/__init__.py:check_fesom_frame`, `src/kelp/readers/healpix.py:IceReadArgs`, `src/kelp/numerics/ice_drift.py:IceStreamRecords`.

## 7. Data checks at preflight

Before any output is opened (and during `kelp info`), `preflight_ice` runs
for **every realization's own forcing window** (`time.num_runs > 1` with
`time.run_interval`):

### Concentration units (decided from values, never from the `units` attribute)

Model archives sometimes mislabel concentration units (for instance, `units =
"%"` on data stored as 0–1 fractions). Preflight scans each source file of
`conc_var` the run reads, in travel order along `time_dir`, from the first
record the run reads in that file to the **end of that source file** (even
past the run's last record), stopping at the first deciding record:

- Records whose finite maximum `M` over the run's nodes is `<= 0` or all-NaN
  hold no ice and are skipped.
- First record with ice: `M <= 1.01` → **fraction** (`scale = 1.0`);
  `15 < M <= 101` → **percent** (`scale = 0.01`); `M > 101` → **refused**.
- Values in `(1.01, 15]` open an **ambiguous band**: the scan continues to the
  end of the file, and the first later maximum `> 15` decides (`<= 101` →
  percent, `> 101` → refused); if none appears, the segment is `"ambiguous"`.
- **No ice at all:** a warm year, a summer start or a small region may leave no
  ice from the first record the run reads to the end of the file. A field that is
  zero everywhere decides no units, so the run is refused and names the setting
  that solves it: `conc_units: "1"` (fraction) or `"%"` in `modules.sea_ice` for
  pure ice, `conc: {name: a_ice, units: "1"}` or `"%"` in the `variables` of the
  ice stream. With it the run is accepted (one file without ice in a series of
  start dates needs no other set-up), and the files that do hold ice must agree
  with it.
- **Across files (multi-year FESOM2):** the first file must decide fraction or
  percent. If it holds no ice (`"none"`), the declared units are taken; if it is `"ambiguous"`, only
  declared `"%"` is taken; otherwise the run is refused. Every later file the
  run reaches is checked too: it passes when it decides the same units, when
  it holds no ice (`"none"`, valid in both fraction and percent runs — e.g. an
  ice-free year in a regional crop), or when it is `"ambiguous"` in a percent
  run (a file with only low concentrations); a change of units, an ambiguous
  later file in a fraction run, or `M > 101` is refused, naming the file,
  record, time, and `M`.
- If the variable's `units` attribute, or the declared units, disagree with the
  value-based decision,
  KELP emits a `UserWarning` (printed as `warning: ...` on stderr by
  `kelp info`) and proceeds with the value-based decision.

### FESOM2 vector frame and file layouts

Every FESOM2 velocity file (`u` and `v`, in every reader branch) and every
HEALPix `u`/`v` store carrying `FESOM_*` global attributes is checked by
`kelp.readers.check_fesom_frame` before bare variables are extracted:
`FESOM_autorotate_back_to_geo = 0` with `FESOM_force_rotation != 0` (comparing
with `!= 0` so both `-1` and `1` count as true) is **refused** because the
vectors are in the model's rotated frame and the Euler angles are not in the
output ([io_and_time/finding_files.md](../io_and_time/finding_files.md) §2).

For pure ice on FESOM2:

- Velocity layout must be **node** (`probe_uv_layout == "node"`); element
  `u`/`v` are refused.
- A directory input must use the exact yearly layout
  `<var>.fesom.<YYYY>.nc` (or `.zarr`) with consecutive four-digit years for
  `var_u`, `var_v`, and `conc_var` (year gaps and non-yearly directories are
  refused before the broad `u*`/`v*` glob).
- A single file or store holding the variables also accepts a separate
  `data.ncinput_v` file, from which `mode.var_v` is attached under its own
  name (refused if absent).

### Missing values in FESOM2 ice files

Versions of FESOM2 from June 2026 on write a fill value in place of every number below 1e-30, so
there an exact zero of the ice arrives as a missing value; older output holds the zeros, and the
newest versions write them again. On the
native mesh (`mesh.type: fesom2`), for pure ice and for an ice stream (`two_state`, `iceberg`,
`oil`), a missing value is read as follows:

| Field | Missing value |
|---|---|
| concentration, ice volume per area (`a_ice`, `m_ice`; `conc_var`, `volume_var`, roles `conc`, `volume`) | 0 at every node: no ice in the averaging window |
| ice speed (`uice`, `vice`) at a node of the coast (an edge of the mesh) or of an element under an ice shelf, those of its front included | 0: the model holds the ice at rest there |
| ice speed where the concentration of the same record is below 1 % | 0: the model sets it so, whatever `conc_floor` is |
| one component of the ice speed beside a value of the other | 0: the node has a speed, and this part of it is zero |
| both components at any other node | stay missing; the masked interpolation leaves the node out |
| ice thickness (`thickness_var`, role `thickness`) | stays missing: without ice there is no thickness |

So the concentration falls to 0 across the elements of the ice edge, and the ice slows down
towards the coast, as with the zeros. A record without any ice is missing everywhere
and is an ordinary record. A pure-ice run refuses, with its time, a record that holds ice
(at least `conc_floor` and 1 %) but no speed at any of its nodes away from the coast and the ice
shelves. An ice stream goes on: a particle there has no usable ice, and an iceberg
counts the step in `berg_n_no_ice`.

The mesh file tells the ice shelves by `ulevels` or `ulevels_nod2D`. Remapped output (HEALPix)
and other models keep their own rules: there a missing value means that there is no value.

### HEALPix wet mask, non-finite guard, and open-water reads

On HEALPix ([healpix.md](../healpix.md) §2):

- **`mesh.wet_mask_vars`** (required for pure ice): `mesh.meshpath` points at
  an ocean-velocity store (e.g., `wet_mask_vars: [uo, vo]`) so the wet mask
  covers the whole ocean rather than only the first record's ice cover.
  `HealpixReader.prepare` checks that `data.ncinput` matches the wet-mask
  store's `nside`, ordering, and cell count.
- **Ice-only 5 % non-finite guard:** `read_velocities` reads `conc_var` first
  and counts non-finite `u`/`v` only over wet nodes with finite
  `A · scale >= conc_floor` (0 when no node has ice), so `NaN` velocities over
  open water do not trigger the 5 % refusal.
- **No zeroing:** non-finite `u` and `v` are left `NaN` so `masked_uv` drops
  them rather than treating them as stationary ice.
- **Open-water joined records:** an all-NaN record in a joined `v` or
  `conc_var` store is treated as open water rather than raising the empty
  joined-store refusal (emitting one warning per process and store for
  `conc_var`), including in the startup probes for `mode.sample_vars` and
  `statistics.variables` and in the units scan. The ice-only non-finite guard
  above still applies at each read: an all-NaN `v` record under ice (finite
  `A · scale >= conc_floor`) is refused at the read of that record, which for
  a record inside the run's window happens after the output has been opened.

**More ice reaches the edge of the mesh than on the native mesh.** In FESOM2 output the
ice at a coast node is at rest, so a particle does not cross the coast. In a HEALPix
remap the outermost wet pixels mix this node with moving ones: on the 51 km remap of
the CORE2 output 87 % of them move. Particles then drift over the edge and end as
`outside`, or as `beached` with `beaching.criteria: [on_failure]` (two-state mode). In
a pair of runs over the Arctic in 2005 (3000 particles, the same settings) the open ice
agreed within 3 km after 150 days, while 10 % of the particles were stranded on the
remap and 1 % on the native mesh. Count the particles lost at coasts on a finer remap
or on the native output.

### Step-length speed warning

On node meshes (FESOM2, FESOM 1.4, FVCOM, HEALPix), on the start record of each realization,
preflight computes `q = |u_ice| · |dt| / h_node` over all nodes with finite
`A · scale >= conc_floor` and finite `u`, `v`, where `h_node` is the node's
shortest incident element edge (great-circle length on `mesh.r_earth`). If the
99th percentile of `q` exceeds `0.5`, KELP warns to consider a smaller
`numerics.dt`. This warning is not computed on C-grid meshes ([§14](cgrid.md)).

### 10.5 Ice stream data rules (units, cadence, and HEALPix open water)

The ice auxiliary stream obeys the general `data.aux_streams` rules
([aux_streams.md](../aux_streams.md)) plus three ice-specific checks. They run before any output is
opened, except the HEALPix 5 % guard, which runs when each record is read:

- **Units from values:** concentration units (fraction vs percent) are decided
  from the concentration values by the same scan as pure mode (§7), per source
  file in travel order across the union of all realizations' read records.
  **If the first file of the ice stream holds no ice, declare the units** in the
  `variables` of the stream (`conc: {name: a_ice, units: "1"}` or `"%"`);
  without them the run is refused, because a field of zeros decides no units.
  A first file that stays in the ambiguous band `(1.01, 15]` is accepted only
  with declared `"%"`. The decision is stamped in the core global
  attribute `ice_conc_units_decision` (naming the deciding file by its base
  name) and, when the variable carries a `units` attribute,
  `ice_conc_units_attribute`.
- **Record interval and coverage:** ice records more than one day (+60 s) apart
  on the source stamps give a warning, and the run goes on; the drift of
  longer means is too slow ([pure.md](pure.md), "Cadence on the source
  stamps"). The stream plans every step end `t_end` in addition
  to the RK stage times, so coverage, caching, and read-ahead include the
  end-of-step post evaluation (even for Euler or RK2 where no stage hits
  `t_end`).
- **HEALPix open water, FESOM2 frame, and C-grid closed sides:** on HEALPix ice
  streams, `u`, `v`, `conc`, and any thickness/volume role are read with
  open-water support (an all-NaN ice-free record is accepted with one warning per
  stream and role, and non-finite values are never zeroed), and the 5 %
  non-finite guard runs on `(u, v, conc)` over wet pixels with
  `A * scale >= conc_floor` at each record read. A record that fails it stops
  the run at that read, so `kelp info` does not see it and the output written
  so far stays on disk. On FESOM2 ice streams, `check_fesom_frame` checks the
  `u`/`v` files as for primary velocities, and missing values are read as in
  "Missing values in FESOM2 ice files" (§7). On C-grid ice streams with speeds on the sides (`nemo`,
  `mitgcm`, `roms`, and `mom6` with `UI`, `VI`), closed sides are checked for non-zero speeds at open (first record
  with any non-zero speed) and on every record read, while missing speeds on
  open sides stay `NaN` ([§14](cgrid.md)).
