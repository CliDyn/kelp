# Icebergs: output and statistics

> **Covers:** the output variables, what `kelp info` and the end of a job print, and in-run
> statistics of the ice mass and the meltwater.
> The sections keep their numbers over all pages of this guide; the index is in [iceberg.md](../iceberg.md).
>
> **Code:** `src/kelp/modules/iceberg.py:Iceberg`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

---

## 8. Output, `kelp info`, and the line at the end of a job

| Variable | Written | Unit | Meaning |
|---|---|---|---|
| `berg_length`, `berg_width`, `berg_thickness` | every record | m | Present size; the length is the longer side. |
| `berg_draft` | every record | m | Present draft. |
| `berg_water_depth` | every record | m | Depth of the water at the iceberg, as the grounding test uses it: the bed of the nearest node, on C-grids with levels the floor of the containing cell, plus the elevation (0 m on C-grids unless the layers move with the surface); with `bed_map` the map depth under the iceberg (`footprint` minimum or `centre` bilinear value, at least 1 m) plus the elevation, falling back to the mesh bed where the map has no value. 0 where the mesh has no bed depth or a value is missing. |
| `berg_mass` | every record | kg | Present mass of all icebergs of the particle. |
| `berg_melt_basal`, `berg_melt_side`, `berg_melt_erosion` | every record | quanta (`units` is e.g. `1000 kg`) | Mass lost since the release at the base, at the sides and by wave erosion. |
| `berg_calved` | every record (with breakup only) | quanta (`units` is e.g. `1000 kg`) | Mass broken off as fragments since the release. Present only when `breakup` is `england2020` or `huth2022`. |
| `berg_dmelt` | every record | kg | Mass melted in the one step that ends at the record (does not include calved mass). |
| `berg_scale` | once | 1 | Icebergs per particle. |
| `berg_q0` | once | quanta | Released mass. |
| `berg_n_grounded`, `berg_n_refloated`, `berg_n_capsized` | once | 1 | How often the iceberg ran aground, floated again, capsized. |
| `berg_n_held` | once | 1 | Steps held at a coast, an ice shelf, or (with `boundaries_as_coast: true`) an open edge of a regional FESOM2, FESOM 1.4, HEALPix, FVCOM or FESOM-C mesh. On C-grids, icebergs that leave through an open edge are counted in neither `berg_n_held` nor `berg_n_slid`. |
| `berg_n_slid` | once | 1 | Steps in which the iceberg slid along one of them. |
| `berg_n_locked` | once | 1 | Steps in the grip of the sea ice: the ice at the end of the step gives at least half of the velocity (`alpha` of [§2.3](physics.md) is 0.5 or more). Never for an iceberg that was longer than `lock_max_length_m` at the start of the step. |
| `berg_n_no_wind`, `berg_n_no_water`, `berg_n_no_ice`, `berg_n_no_bed` | once | 1 | Steps with a missing value ([§4](inputs.md)). |
| `berg_n_no_map` | once (with `bed_map` only) | 1 | Steps in which the map of `bed_map` had no value under the iceberg and the mesh bed was used instead ([§15](bed_map.md)). |

The three melt variables become kilograms with the quantum, which is a global attribute:

```python
import xarray as xr

ds = xr.open_dataset("tracks_bergs.zarr", engine="zarr", consolidated=False)
quantum = ds.attrs["iceberg_mass_quantum_kg"]
melt_kg = (ds.berg_melt_basal + ds.berg_melt_side + ds.berg_melt_erosion) * quantum
```

`vel_u` and `vel_v` are the velocity of the drifting iceberg at the start of the step. They
are missing while it is aground. In a step along a coast they are the velocity of the slide,
the distance over the length of the step, and 0 for an iceberg that is held.

The state of an iceberg takes 144 bytes per particle without breakup (`breakup: none`),
152 bytes with `breakup: england2020` (adding `berg_calved`), and 176 bytes with
`breakup: huth2022` (adding `berg_calved` and the three restart-only foot properties
`berg_foot`, `berg_foot_erosion`, and `berg_foot_side`); `bed_map` adds 4 bytes for
`berg_n_no_map` (148, 156, or 180 bytes). All of it is stored in the
restart file. With `numerics.output_float32: true` the variables in metres and kilograms
that are written at every record are stored in single precision. The melt and calved
masses in quanta stay exact `int64` integers.

Every setting is a global attribute `iceberg_<key>`, together with the fixed numbers of the
equations. `iceberg_basal_law`, `iceberg_slip_background`, the three `iceberg_*_factor`,
and `iceberg_breakup` tell how the iceberg melted and whether it broke up. A key that
belongs to another law of the base or another breakup scheme is left out: for example,
`iceberg_basal_gate` is absent with `three_equation`, and `iceberg_breakup_yield_stress`
is present only with `huth2022`. When `bed_map` is set, the output carries
`iceberg_bed = "map"` (replacing `"stepped"` on a stepped-bed store) and
`iceberg_bed_map = "<file>, <variable>, <under>"` (using the file basename without its
folder, e.g. `"etopo2022.nc, z, footprint"`, so shards in different folders compare equal).
The random seed of `breakup: england2020` is stored in
the core attribute `modules_seeds` rather than in an `iceberg_seed` attribute, so merging
shards that used different seeds is refused automatically.

`kelp info` prints the ranges of size and draft, the chosen processes with their numbers,
the active breakup scheme (or, with `breakup: none`, a note whenever released icebergs
are longer than three fragment lengths and would lose fragments), the `Maps (data.maps):`
block and bed-map note when `bed_map` is set ([configuration/data.md](../configuration/data.md) §5.3),
and the notes on missing sea ice, beaching, a stepped bed, and (on C-grids) the bed source, sea surface (at 0 m, or at its
elevation where the layers move), closed sides, and open edges. At the end of a job the log
has a line such as:

```text
iceberg: 812 drifting, 41 aground, 147 melted; went aground 230 times, refloated 189, capsized 96, held at a coast in 1204 steps, slid along one in 5310, in the grip of the ice in 8450 steps, 281457911000 kg calved; the map of the bed had no value in 42 steps
```

The trailing `, <n> kg calved` is printed only when a breakup scheme is switched on, and
`; the map of the bed had no value in <n> steps` only when `bed_map` is set. The
three numbers of steps are sums over all icebergs since their release. The numbers of
icebergs are numbers of particles: one with `scale` 100 counts once. If almost no step
is in the grip of the ice although the region is covered, the ice is thinner than [§2.3](physics.md)
needs.

A warning follows when wind, water or bed values (`berg_n_no_wind`, `berg_n_no_water`,
`berg_n_no_bed`) were missing in more than 1 % of the steps of the icebergs in this job.

---

## 9. In-run statistics

[statistics.md](../statistics.md) explains the `statistics:` section. Two uses are made for icebergs. Both
need `quantum` equal to `mass_quantum_kg` and `units: kg`.

### 9.1 How much ice is left (`berg_mass`)

```yaml
statistics:
  output_path: berg_budget_stats.zarr
  weights:
    property: berg_mass
    quantum: 1000.0                 # as mass_quantum_kg
    max: 1.0e+12                    # kg, at least the largest released mass of a particle
    units: kg
  windows:
    month: {every: 1M}
  items:
    - name: mass_by_status
      type: budget
      by: [window]
      window: month
      weighted: true
```

`weight` divided by `steps_in_window` is the mean mass in each month, separately for drifting
(`surfaced`), grounded (`settled`), exited (`outside`, e.g. through open edges of a regional
C-grid mesh) and other icebergs. The released mass minus the sum over
all statuses is the mass that has melted plus, when breakup is switched on, the mass broken
off as fragments (`berg_calved * mass_quantum_kg`).

### 9.2 Where the meltwater goes (`berg_dmelt`)

```yaml
statistics:
  output_path: berg_melt_stats.zarr
  weights:
    property: berg_dmelt
    quantum: 1000.0                 # as mass_quantum_kg
    max: 1.0e+11                    # kg, more than one particle can lose in one step
    units: kg
  grids:
    so: {lonlat: {lon: [-180, 180, 1.0], lat: [-80, -40, 1.0]}}
  windows:
    month: {every: 1M}
  items:
    - name: melt_map
      type: counts
      grid: so
      by: [cell, window]
      window: month
      status: [surfaced, settled, retired]   # the default is [alive], which no iceberg is
      every_steps: 1
      weighted: true
```

`weight` is the mass of meltwater in each cell and month, in kilograms. `retired` must be in
the list, because the last melt of an iceberg falls in the step in which it ends. Mass
broken off as fragments (`berg_calved`) is not in `berg_dmelt`. A value above
`max` stops the run, so give a generous one.

- The map must count every step. `every_steps` above 1 is refused with this weight.
- A weighted `snapshots` item adds up only the melt of the single steps that end at its ages.
- A run has one weight. The budget and the map need two runs. The map can also be made after
  the run, from the differences of the three melt variables between two records.

**Other items.** `failures` counts the changes between drifting, aground, melted and expired.
`counts` and `snapshots` count icebergs when `status` names `surfaced` or `settled`, and
`crossings` counts drifting icebergs. `sums` counts only `alive` particles and stays empty. `regions`, `age_moments`, `field_events`, `field_excursions`,
`along_path` and `pair_separation`, and statistics of the horizontal velocity, are refused in a
run with icebergs.
