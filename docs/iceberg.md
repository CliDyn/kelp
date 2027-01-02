# Icebergs (`modules.iceberg`): start here

> **Covers:** what an iceberg is in KELP, every configuration key, the choice of the melt law,
> the refusals and what to do about them, limits, and the index of the other pages.
> **Does not cover:** forcing streams in general (`aux_streams.md`), in-run statistics in
> general (`statistics.md`), HEALPix stores (`healpix.md`), internals (`dev/engine.md`).
>
> **Code:** `src/kelp/modules/iceberg.py:Iceberg`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

With `modules.iceberg` every particle of a run is an iceberg, from a small berg of
some tens of metres to a giant one. It drifts with the current, the wind and the
sea ice. It melts, may capsize, may run aground and float again, and may break up
into fragments. The module needs the ocean output of the run (currents, temperature,
salinity), the 10-m wind, and the sea ice. One particle can also stand for several
equal icebergs that are released together.

**To set up a run:** copy `examples/config_iceberg.yaml`, set the paths, give the sizes in
the seed file ([§5](iceberg/inputs.md)), and read what `kelp info` prints.

| Question | Page |
|---|---|
| Which keys are there, which melt law, why is my run refused? | this page: §3, §12, §13 |
| Which fields and units, the seed file, 2-D output, regional meshes and ice shelves | [iceberg/inputs.md](iceberg/inputs.md): §4 to §7 |
| Grounding on a user-supplied sea-bed map (`data.maps` + `bed_map`), `footprint` vs `centre` | [iceberg/bed_map.md](iceberg/bed_map.md): §15 |
| What is in the output, how much ice is left, where the meltwater enters | [iceberg/output.md](iceberg/output.md): §8, §9 |
| How drift, melt, capsize, grounding and breakup are computed, sources | [iceberg/physics.md](iceberg/physics.md): §2, §10, §14 |
| Follow the fragments and the meltwater in further runs | [iceberg/meltwater.md](iceberg/meltwater.md): §11, `examples/config_iceberg_meltwater.yaml` |

The sections keep their numbers over all pages.

---

## 1. What an iceberg is and what its statuses mean

An iceberg is a block of ice with the horizontal length `L`, the width `W` and the
thickness `H`, in metres. The length is always the longer side. The thickness is
that of the whole berg. The draft `D`, the part below the water line, follows from
the densities of the berg and of the water:

    D = (rho_berg / rho_water) * H

The mass `berg_mass` is that of all bergs of the particle (`berg_scale` bergs).

The variables `status` and `failure_reason` tell what the iceberg is doing at each
record. A reason does not have to be a failure here.

| Status (code) | Reason (code) | Meaning |
|---|---|---|
| `NOT_RELEASED` (`4`) | `NONE` (`0`) | Not released yet. |
| `SURFACED` (`6`) | `ICEBERG` (`12`) | Drifting. The iceberg also melts, and may capsize or run aground at the end of a step. |
| `SETTLED` (`7`) | `GROUNDED` (`10`) | Aground. The iceberg rests, goes on melting, and drifts again as soon as it floats. |
| `RETIRED` (`8`) | `MELTED` (`6`) | Melted. Mass and sizes are 0, and the position stays where the iceberg ended. |
| `OUTSIDE` (`3`) | `INTERPOLATION_FAILED` (`1`) or `OUT_OF_BOUNDS` (`2`) | Released on land, outside the mesh or under an ice shelf (never moves or melts), or left through an open edge of a regional C-grid mesh ([§7](iceberg/inputs.md)). |
| `EXPIRED` (`5`) | `NONE` (`0`) | Reached `time.max_age_days`, drifting or aground. |

An iceberg is never `BEACHED`. At a coast it slides along or stays, and it may drift away later ([§7](iceberg/inputs.md)).

The depth of an iceberg is always 0, also when it is aground, because `z` is the
depth of its water line. All seeds must therefore start at depth 0.

---

## 3. Configuration keys (`modules.iceberg`)

An unknown key, a value of the wrong kind and a value out of range are refused, with
the valid values. A key set to `null` counts as not given.

| Key | Unit | Default | Meaning and valid values |
|---|---|---|---|
| `length_m`, `width_m` | m | required | The horizontal sides, in either order; 1 to 500000. One number for all icebergs, or `{source: seed_column, column: k}` with `k` at least 7. |
| `thickness_m` | m | required | The whole thickness, not the draft; 1 to 1000. A number or a seed column. |
| `scale` | 1 | `1.0` | Equal icebergs per particle; above 0. A number or a seed column. |
| `temp_var` | — | required with `decay` | The temperature variable of the run's own output. Its `units` must be kelvin or degrees Celsius. |
| `salt_var` | — | required with `decay` and `basal_gate: freezing`, `basal_law: three_equation` or `side_melt: rackow2017` | The salinity variable of the run's own output. Salinity in `kg/kg` is refused. |
| `atmos_stream` | — | required | The entry of `data.aux_streams` with the 10-m wind, roles `u10` and `v10` in m s-1. |
| `ice_stream` | — | required with `lock` | The entry of `data.aux_streams` with the sea ice, roles `conc`, `u`, `v`, and `volume` or `thickness` (the reader of the run's mesh; `oceananigans` and `fesomc` read no sea ice; [§7](iceberg/inputs.md)). |
| `current` | — | `draft_mean` | `draft_mean` (3-D runs) or `surface`. |
| `lock` | — | `true` | The iceberg moves with dense sea ice. |
| `lock_strength` | — | `true` | The strength of the ice counts too; `false`: the concentration alone. |
| `lock_max_length_m` | m | none | Icebergs longer than this are not carried by the ice ([§2.3](iceberg/physics.md)); above 0. Refused with `lock: false`. |
| `thickness_source` | — | `volume` | The role read for the strength: `volume` (per area) or `thickness` (of the floes). |
| `decay` | — | `true` | `false`: no melt and no erosion. Capsize and grounding still work. |
| `coeffs` | — | `martin_adcroft2010` | `martin_adcroft2010` or `england2020`: the coefficients of the melt at the base and the sides. |
| `basal_law` | — | `weeks_campbell1973` | `weeks_campbell1973` or `three_equation`: the law of the melt at the base ([§2.4](iceberg/physics.md)). |
| `basal_level` | — | `keel` | `keel` (3-D runs) or `surface`: the temperature for the base, and for the three equations also the salinity. |
| `slip_ref` | — | `keel` | The water whose speed past the iceberg melts the base: `keel` (3-D runs with `current: draft_mean`), the layer that holds the keel; or `current`, the current that moves the iceberg. |
| `slip_background` | m s-1 | `0.0` | The speed at the base that the ocean output does not have, such as tides; 0 to 0.3. Only for the melt at the base. With [`modules.tides`](tides.md) leave the tides out of it. |
| `basal_gate` | — | `freezing` | `freezing` or `none`. Only with `basal_law: weeks_campbell1973`; refused with `three_equation`. |
| `heat_transfer`, `salt_transfer` | 1 | `1.1e-3`, `3.1e-5` | The transfer of heat and of salt per speed; above 0, at most 0.1. Only with `basal_law: three_equation`; refused with `weeks_campbell1973`. |
| `ice_temperature` | °C | `-15.0` | The temperature inside the iceberg; -60 to 0. Only with `basal_law: three_equation`; refused with `weeks_campbell1973`. |
| `side_melt` | — | `merino2016` | `merino2016`, `rackow2017` (both 3-D runs) or `neshyba_josberger1980`. |
| `erosion` | — | `martin_adcroft2010` | `martin_adcroft2010` or `england2020`. |
| `slip_floor` | m s-1 | `0.01` | The least speed of the water past the iceberg; 0 to 0.1. |
| `basal_factor`, `side_factor`, `erosion_factor` | 1 | `1.0` | Multiply the melt at the base, the melt at the sides and the erosion by waves; 0 to 100. 0 switches the process off. |
| `capsize` | — | `true` | Icebergs may roll over. |
| `breakup` | — | `none` | `none`, `england2020`, or `huth2022` ([§10](iceberg/physics.md)). `huth2022` needs `decay: true`. |
| `breakup_rate_per_day` | day^-1 | `4.0` | Mean number of fragments broken off per day; in `(0, 100]`, and `breakup_rate_per_day * dt / 86400` at most `8`. Only with `breakup: england2020`; refused otherwise. |
| `breakup_youngs_modulus` | Pa | `1.0e+8` (`england2020`), `1.0e+7` (`huth2022`) | Effective Young's modulus of ice; in `[1.0e+6, 1.0e+10]`. Sets the fragment length `l`. Only with `breakup: england2020` or `huth2022`; refused with `none`. |
| `breakup_yield_stress` | Pa | `2.5e+5` | Yield stress of ice; in `[1.0e+3, 1.0e+7]`. Sets the critical underwater foot length `l_f`. Only with `breakup: huth2022`; refused otherwise. |
| `seed` | — | `numerics.diffusion.seed` (default `0`) | Random seed for the Poisson breakup draw; integer in `[0, 2^64)`. Only with `breakup: england2020`; refused otherwise. |
| `grounding` | — | `true` | Icebergs may run aground. |
| `bed_map` | — | none | `{map: <name>, under: footprint \| centre}` (`under` defaults to `footprint`). Takes the sea bed for grounding from `data.maps.<name>` ([configuration/data.md](configuration/data.md) §5.3), falling back to the mesh bed where the map has no value ([iceberg/bed_map.md](iceberg/bed_map.md) §15). Refused with `grounding: false`. |
| `boundaries_as_coast` | — | `false` | Must be `true` on a regional FESOM2, FESOM 1.4, HEALPix, FVCOM or FESOM-C mesh, where every edge then acts as a coast, also the open ones. Refused on C-grid meshes ([§13](#13-scope-and-limits)), which distinguish coasts from open edges ([§7](iceberg/inputs.md)). |
| `rho_berg` | kg m-3 | `850.0` | Density of the iceberg; between 800 and 920. |
| `rho_water` | kg m-3 | `1025.0` | Density of the water; from 990 to below 1040. In a lake give that of fresh water, about 1000. |
| `c_air`, `c_water` | 1 | `1.3`, `0.9` | Drag coefficients of the wind drift; above 0. |
| `gamma` | 1 | from the densities and drag coefficients: `0.018659` | The wind drift of a small berg per wind speed; 0 to 0.1. A given value replaces the computed one, also in `Lambda`. |
| `mass_quantum_kg` | kg | `1000.0` | The smallest amount of mass; above 0. Every particle must have at least one quantum and fewer than 2^53. |
| `max_forcing_interval_h` | h | `6.0` | The run warns where two wind records are further apart than this; above 0. A higher value silences the warning. What longer means lose: [§4](iceberg/inputs.md). |
| `ocean_max_interval_d` | days | `1.0` | The same for the run's own ocean output, measured on the files of the run's velocity and any ocean scalars the module reads. |
| `ice_max_interval_d` | days | `1.0` | The same for the sea ice. |

### 3.1 Choosing the melt

The configuration sets the laws of the melt and their strength. Nothing in the code has to be
changed. With `decay: false` there is no melt at all, and these keys have no effect.

| To choose | Set | What it does |
|---|---|---|
| The law at the base | `basal_law` | `weeks_campbell1973`: grows with `slip^0.8` and the temperature, and is smaller for a longer iceberg. `three_equation`: from the balances of heat and salt; proportional to the slip and, nearly, to the temperature above the freezing point. |
| The water at the base | `basal_level`, `slip_ref` | The temperature and salinity, and the current, at the keel or nearer to the surface. |
| Tides and eddies at the base | `slip_background` | A speed that the ocean output does not have; more melt at the base in both laws. |
| The numbers of the three equations | `heat_transfer`, `salt_transfer`, `ice_temperature` | More transfer gives more melt; colder ice gives a little less. |
| The melt in cold water with `weeks_campbell1973` | `basal_gate` | `freezing`: none where the top layer is at its freezing point. |
| The law at the sides | `side_melt` | From the temperature over the draft, at the surface, or above the freezing point. |
| The erosion by waves | `erosion` | From the wind and the temperature (`martin_adcroft2010`), or from the wind alone (`england2020`). |
| The coefficients of the older laws | `coeffs` | `martin_adcroft2010` or `england2020`, for the sides and for the base with `basal_law: weeks_campbell1973`. |
| The strength of one process | `basal_factor`, `side_factor`, `erosion_factor` | Multiplies the rate. 0 switches this process off, 2 doubles it. |

A factor acts on the rate of melt in metres per day, not on the mass. The processes influence each
other: an iceberg that gets smaller by erosion also loses less at its base. The module reads the
fields of a process also when its factor is 0.

**As in the NEMO iceberg code.** These are the defaults, written out:

```yaml
modules:
  iceberg:
    length_m:    {source: seed_column, column: 7}
    width_m:     {source: seed_column, column: 8}
    thickness_m: {source: seed_column, column: 9}
    temp_var: temp
    salt_var: salt
    atmos_stream: atmos
    ice_stream: ice
    basal_law: weeks_campbell1973
    basal_level: keel
    slip_ref: keel
    slip_background: 0.0
    basal_gate: freezing
    side_melt: merino2016
    erosion: martin_adcroft2010
    coeffs: martin_adcroft2010
    basal_factor: 1.0
    side_factor: 1.0
    erosion_factor: 1.0
```

**The three equations with a background speed**, by default for giant icebergs (tens of
kilometres). A giant iceberg moves almost with the water, and daily means hold no tides, so the
slip alone gives far too little melt. The table compares the laws, with the daily output of one
ocean hindcast and hourly winds along the observed tracks of two icebergs, with the thinning
seen by satellites (Braakmann-Folgmann et al. 2021, 2022), in metres per year:

| | B30, Pacific sector, 2012–2018 | A68A, Weddell Sea | A68A, Scotia Sea |
|---|---|---|---|
| observed | 17.3 ± 1.8 | 7.8 ± 2.1 | 49.5 ± 6.5 |
| `weeks_campbell1973` | 3 | 2 | 4 |
| `weeks_campbell1973`, 0.03 m s-1 | 6 | 4 | 7 |
| `three_equation` | 9 | 4 | 18 |
| `three_equation`, 0.02 m s-1 | 14 | 7 | 26 |
| `three_equation`, 0.03 m s-1 | 20 | 10 | 34 |
| `three_equation`, 0.05 m s-1 | 30 | 16 | 52 |

This is a calculation along the tracks with a constant draft and without sea ice, not a run.
0.02–0.03 m s-1 fits two of the three; the Scotia Sea needs more. Runs of 90 days from observed
positions, with `three_equation` and 0.03 m s-1, gave 11 m a year for A68A in the Weddell Sea and
36 near and in the Scotia Sea, and 27 for B30 while it was free of the ice. **In dense sea ice the
melt came out much too large**: 62 m a year for B30 when the ice held it for more than half of the
time, because `lock` then moves the iceberg through the water as fast as the ice. In those runs
icebergs longer than 80 km moved nearly twice as far with the ice as observed; shorter ones moved
about as far as observed. For giant icebergs in the pack set `lock_max_length_m`, for example
`lock_max_length_m: 80000` (metres): longer icebergs then drift as with `lock: false`, and shorter
ones still move with the ice ([§2.3](iceberg/physics.md)). The value of 80 km rests on only 12 observed icebergs longer
than that, so compare a run without the limit.

Choose another speed when you know the tides of your region, or when your ocean output holds them or `modules.tides` adds them:

```yaml
modules:
  iceberg:
    length_m:    {source: seed_column, column: 7}
    width_m:     {source: seed_column, column: 8}
    thickness_m: {source: seed_column, column: 9}
    temp_var: temp
    salt_var: salt
    atmos_stream: atmos
    ice_stream: ice
    basal_law: three_equation
    slip_background: 0.03          # m s-1
    heat_transfer: 1.1e-3          # Jenkins et al. (2010), the default
    salt_transfer: 3.1e-5          # Jenkins et al. (2010), the default
    ice_temperature: -15.0         # °C, the default
```

**One process switched off**, to see what it contributes. Here the waves do not erode; the base
and the sides melt as usual:

```yaml
modules:
  iceberg:
    length_m:    {source: seed_column, column: 7}
    width_m:     {source: seed_column, column: 8}
    thickness_m: {source: seed_column, column: 9}
    temp_var: temp
    salt_var: salt
    atmos_stream: atmos
    ice_stream: ice
    erosion_factor: 0.0
```

`kelp info`, the log of the run and the global attributes of the output name the laws and all
these numbers. A run that is resumed with another value is refused.

---

## 12. Common mistakes and what the refusal says

`kelp info` and `kelp run` refuse these before any output is written.

| Mistake | The refusal |
|---|---|
| `numerics.sample_interp` left at its default `leastsq` (FESOM2, FESOM 1.4, HEALPix, FESOM-C, FVCOM; on C-grids it needs no setting) | `the mean of 'temp' over a depth is taken with numerics.sample_interp barycentric or nearest (got leastsq)` |
| No wind stream | `the configuration has no data.aux_streams.atmos, from which the module reads the roles 'u10', 'v10'; ...` |
| `lock: true` without `ice_stream` | `lock: true needs ice_stream, the stream of the sea ice (conc, u, v) in data.aux_streams; ...` |
| A limit of the length for a lock that is off | `lock_max_length_m: 80000.0 belongs to lock: true, and this run has lock: false; valid: no lock_max_length_m, or lock: true` |
| No ice volume in the stream | `data.aux_streams.ice has no variable for the role 'volume', which the module reads; ...` Add it, or set `lock_strength: false`. |
| 2-D run with the default settings | `current: draft_mean averages the current over the draft and needs all layers; ...` |
| Seed file without the size columns | `seed file 'bergs.dat': line 1 has 3 columns, no column 7; valid: at least 7 columns on every row` |
| A wrong name for the temperature or the salinity | `temp_var: the variable 'temp' is not in the run's dataset (...); valid: a variable of data.ncinput or data.ncinput_scalars (there: so, thetao, uo, vo, wo, zos)` |
| `current: surface` with the default `slip_ref` | `slip_ref: keel takes the speed of the water past the base from the current at the keel, and current: surface leaves the run with that of the top layer; valid: slip_ref: current, or current: draft_mean (3-D runs)` |
| A key of the other law of the base | `basal_gate: freezing belongs to basal_law: weeks_campbell1973, and this run has basal_law: three_equation; valid: no basal_gate, or basal_law: weeks_campbell1973` |
| A key of another breakup scheme | `breakup_rate_per_day: 4.0 belongs to breakup: england2020, and this run has breakup: none; valid: no breakup_rate_per_day, or breakup: england2020` (and similarly for `breakup_youngs_modulus`, `breakup_yield_stress`, and `seed`) |
| `breakup: huth2022` with `decay: false` | `breakup: huth2022 needs decay: true (the foot under the waterline grows by the erosion); valid: decay: true, or breakup: england2020` |
| Too many breakups per step in `england2020` | `breakup_rate_per_day: 40 makes 10 breakups per step of 21600 s; valid: at most 8 per step (a shorter numerics.dt or a smaller rate)` |
| Sizes in kilometres | `width_m of 1 of 1 bergs is outside [1, 500000] m, the first in seed row 1 (0.8); sizes are in metres; ...` |
| A seed below the surface | `release depth 5 m in seed row 1; valid: 0 (an iceberg floats at the sea surface)` |
| Regional FESOM2, FESOM 1.4, HEALPix, FVCOM or FESOM-C mesh | `the mesh covers 4.1 % of the globe, so some of its edges are open water and not coast, and the mesh does not say which; valid: a global mesh, or boundaries_as_coast: true to hold bergs at every edge` |
| `boundaries_as_coast: true` on a C-grid mesh | `boundaries_as_coast: true, and this mesh knows its open edges: bergs leave there and slide along the coast; valid: no boundaries_as_coast` |
| Unsupported mesh (NEMO `tpoint`) | `icebergs do not run on this mesh in this version` |
| Mesh without a bed depth | `grounding needs the bed depth and the mesh has none (zbar_n_bottom of the FESOM2 mesh file; a depth variable or 3-D output on HEALPix; a bathymetry or a mesh file with levels on a C-grid); valid: a mesh with depths, or grounding: false` |
| NEMO `zps` mesh file without `e3t_0`, `e3u_0`, `e3v_0` in 3-D | `mesh file '<path>': the vertical grid has partial steps (zps) but the file lacks e3t_0 / e3u_0 / e3v_0; full reference cells would misplace the floor and the fluxes (use a mesh_mask / domain_cfg that carries them)` |
| NEMO, MITgcm or ROMS sea-ice speeds not on U and V points | `data.aux_streams.ice: sea ice: <n> closed cell sides have a speed: these are not the normal speeds at the U and V points of the grid (<u_var>, <v_var>)` ([sea_ice/cgrid.md](sea_ice/cgrid.md) §14.1) |
| `bed_map` with `grounding: false` | `bed_map: the map <name> is read by the test of the grounding, and this run has grounding: false; valid: no bed_map, or grounding: true` |
| `bed_map` naming a map not in `data.maps` | `modules.iceberg: bed_map: data.maps has no map '<name>'; valid: ...` |
| A map in `data.maps` no module reads | `data.maps.<name> is read by no module; remove it` |
| A map with no cell over the mesh, or missing `positive` / metres `units` | `data.maps.<name>: ...` (all refusals listed in [configuration/data.md](configuration/data.md) §5.3) |
| `mode.max_levels` too small | `mode.max_levels 12 ends at 100 m and the deepest keel is at 207.3 m; valid: max_levels of at least 17, or no max_levels` |
| Diffusion switched on | `numerics.diffusion.enabled: true; a random walk stands for unresolved eddies acting on water parcels, not on a berg of hundreds of metres; ...` |
| Backward run | `a berg cannot be un-melted or un-grounded: backward runs are refused; ...` |
| Weight `max` below the largest iceberg | `statistics.weights.max 100000000000.0 is below the mass of the largest berg, 740013474000.0 kg; ...` |

`utils/iceberg_seeds.py` also refuses inconsistent inputs before writing a seed file:
stores without `iceberg_mass_quantum_kg`, `fragments` on a store without `berg_calved`,
`meltwater` on a store with `decay: false`, a later segment of a chained run given alone,
mixed calendars (or mixed densities/quanta for `fragments`), `--mass` not a whole
multiple of a store's quantum, `--start` after a record with losses, `--dt` not dividing
the release offsets evenly, and counts above `--max-particles`.

**Warnings, not refusals.** Records further apart than the three intervals of §3
([§4](iceberg/inputs.md)) and a `numerics.dt` above one day (§13) give a warning, and the run
goes on. When icebergs are narrower than a tenth of their thickness, the run says how many,
and gives the three sizes of the first one with its row in the seed file.
Such an iceberg rolls over again and again and melts within days. The usual cause is a length
and a width in kilometres beside a thickness in metres: 2.3 and 1.5 km pass as 2.3 and 1.5 m.
All three sizes are in metres.

In YAML write a large number as `1.0e+12`. Without the plus sign it is read as a text and
refused.

---

## 13. Scope and limits

**Where it runs.** FESOM2 meshes with node or element velocities, FESOM 1.4 meshes, HEALPix meshes with
`mesh.healpix_geometry: dual`, FVCOM and FESOM-C meshes, and C-grid meshes with velocities on the cell sides
(`mesh.nemo_grid: cgrid`, `mesh.type: mitgcm`, `oceananigans`, `mom6`, `icon`, `lonlat_centre`, `roms`),
in 2-D or 3-D, forward in time. FESOM-C and Oceananigans have no sea ice, so
such a run needs `lock: false` and has the erosion of open water. `numerics.integrator` is `euler`, `rk2`
or `rk4`, `numerics.temporal_reconstruction` `linear`, `mode.uv_vertical` `layer` or `linear` (on `fesom14` the velocities sit on the levels, so `uv_vertical` stays unset),
`numerics.elem_search` `local` or `walk` ([localization.md](localization.md) section 7), and `time.on_exhausted` `stop` or `cycle` (wind and ice repeat with the ocean, for runs
over many years: [aux_streams/repeating.md](aux_streams/repeating.md)). On FESOM2, FESOM 1.4, HEALPix, FVCOM and FESOM-C,
`numerics.uv_interp` is `barycentric` or `leastsq` (`barycentric` on `fesom14`) and `numerics.sample_interp` must be
`barycentric` or `nearest` when temperature or salinity is averaged over the draft. On
C-grid meshes, `numerics.uv_interp` is set to `side` automatically and
`numerics.sample_interp` is not needed for averages over the draft; it only chooses how the
temperature at the keel is read: linear in depth, or `nearest` = the value of the layer
([§7](iceberg/inputs.md)). A `numerics.dt` above one day gives a warning:
a step reads the wind at one or a few instants, so where the wind changes within the step
the icebergs drift too far ([§4](iceberg/inputs.md)), and melt and grounding are worked out
once per step. A shorter step is more accurate. With
`breakup: england2020` the limit of 8 breakups per step (§3) ends at 2 days for the default
rate. `mesh.rotation`, resumed jobs, restarts, shards and any number of threads work as in
every run.

**Refused:** diffusion of the run, backward runs,
`numerics.integrator: rk45`, `numerics.temporal_reconstruction: pchip`, every other
physics module beside `iceberg`, NEMO `tpoint`, the
eddy-induced velocity ([eddy_velocity.md](eddy_velocity.md)), sea ice from
`cf_latlon`, NEMO, MITgcm and ROMS sea-ice speeds that are not on U and V points,
`boundaries_as_coast: true` on C-grid meshes, and in 3-D on C-grid meshes and on sigma layers cutting
`mode.max_levels`.

**Limits of this version:**

1. **Breakup is off by default and not yet compared with observations.** Large icebergs
   break apart (England et al., 2020; Huth et al., 2022); with the default `breakup: none`
   they live too long, and `kelp info` warns when released icebergs exceed three fragment
   lengths. When `england2020` or `huth2022` is enabled, the parameters (`r`, `E`,
   `sigma_y`) are tuned numbers, and breakup in KELP runs on real ocean forcing has not
   been compared with observed icebergs yet.
2. **Icebergs that stand still in reality often drift away in the model.** Observed Antarctic icebergs
   (tracking database of Budge and Long, 2018) were compared with 90-day runs on a global ocean
   hindcast, 2000–2020, with an assumed thickness of 250 m and without breakup. Icebergs that really moved more than 90 km went
   about as far as observed (medians 343 km observed, 305 km in the model), with a median position error
   of 200 km. Of 1,569 starts at which the real iceberg moved less than 5 km, only 15 % stayed within
   10 km in the model; the median way was 213 km. Three causes are likely, and they add up:
   - *The bed.* A coarse mesh smooths the banks on which icebergs rest. At the 98 icebergs that stood
     still, the shallowest ground under the iceberg was 336 m deep in the ETOPO 2022 relief and the bed of
     the mesh 557 m (medians). The reverse also happens: at 8 of them the mesh had its minimum depth of
     30 m where the relief has 420 m or more, so the model held them for the wrong reason.
   - *The thickness.* It is seldom known. A thickness of 250 m reaches the shallowest real ground at
     13 % of these icebergs, 350 m at 40 %.
   - *Fast ice.* Ice that is fixed to the coast holds icebergs. The module knows no fast ice: it holds an
     iceberg only as far as the sea ice of the forcing itself stands still.

   Do not read grounding places, residence times on the shelf, or the melt there from such a run without
   a check of the bed. Compare `berg_water_depth` with a real relief first, or supply a finer
   sea-bed relief through `data.maps` and `bed_map` ([iceberg/bed_map.md](iceberg/bed_map.md) §15).
3. **Only icebergs in a run.** Diffusion and all other physics modules but [`tides`](tides.md) are refused. To
   track fragments and meltwater with passive 3-D advection and vertical mixing, use
   `utils/iceberg_seeds.py` to chain the parent run, the fragment run, and the meltwater
   run ([§11](iceberg/meltwater.md)).
4. **Forward runs only**, because melt and grounding cannot be undone.
5. **A 3-D run looks for the vertical velocity `w` on FESOM2, FESOM 1.4, HEALPix, FVCOM and FESOM-C**, although icebergs do not use it. For
   output without `w` set `mode.w_source: zero`. On C-grid meshes, the reader computes `w` from side fluxes, so no W file is needed.
6. **`numerics.sample_interp` must be `barycentric` or `nearest` on FESOM2, FESOM 1.4, HEALPix, FVCOM and FESOM-C** when temperature or salinity is
   averaged over the draft (`side_melt: merino2016` or `rackow2017`). On C-grid meshes, the averages need no setting; `sample_interp` only chooses how the temperature at the keel is read (linear in depth, or `nearest` = the value of the layer).
7. **`berg_dmelt` in the trajectories is the melt of one step.** With `numerics.output_freq` above
   1 the steps between the records are not in it. Use the three cumulative melt variables.
8. **The melt at the base of a giant iceberg depends on `basal_law` and `slip_background`.** The
   law of Weeks and Campbell gives little melt when the iceberg moves with the water. Compare both laws, and
   say which one and which background speed a result has.
9. **The freezing point uses practical salinity.** With the Absolute Salinity of TEOS-10 output it
   is about 0.01 °C off.
10. **Thin sea ice does not hold icebergs** ([§2.3](iceberg/physics.md)). Set `lock_strength: false` if the
   concentration alone should decide.
11. **The interval of the ocean records is looked at only when the module reads the ocean itself.** With `current: surface` and `decay: false` there is no warning about ocean records that are far apart, although the drift lacks the same motions ([§4](iceberg/inputs.md)).
12. **One bed depth per iceberg, however long it is.** Without `bed_map` it is that of the nearest node on FESOM2, FESOM 1.4, HEALPix, FVCOM, FESOM-C, and surface-only C-grid mesh files, or the floor of the containing cell on C-grids with levels (including 2-D runs on a 3-D mesh file), with sea-surface elevation 0 m on C-grids unless the layers move with the surface. On a coarse mesh, icebergs ground at the sides of shallow cells, and where an iceberg runs aground and how long it rests depend on the resolution of the mesh ([§2.7](iceberg/physics.md) and point 2). Supply a finer sea-bed relief with `bed_map` when grounding on banks matters ([iceberg/bed_map.md](iceberg/bed_map.md) §15).
13. **The coast is that of the mesh.** Icebergs slide along its edges (on C-grids, along closed cell sides) without friction, and on C-grids leave through open edges as `OUTSIDE` ([§7](iceberg/inputs.md)).
14. **An iceberg is a rectangle.** Its mass is length × width × thickness × density. Real giant icebergs
    fill less than the rectangle around them: for A68A it gives 7,030 km² instead of the observed 5,719 km².
    Where the area is known, give the length and `width_m` = area / length; the mass and the meltwater are
    then right.
