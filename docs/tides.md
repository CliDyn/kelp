# Tidal currents from an atlas (`modules.tides`)

> **Covers:** adding the tidal current of an atlas to the current of a model run that has no tides: when to use it, how
> to get an atlas, a complete configuration, how to check it, what it leaves out, what does not run with it, how it is
> computed.
> **Does not cover:** the keys one by one ([configuration/module_tides.md](configuration/module_tides.md)), models that have
> tides of their own (nothing is needed: their output holds them).
> **Code:** `src/kelp/modules/tides.py:Tides`, `src/kelp/engine/harmonics.py:HarmonicSource`,
> `src/kelp/numerics/tides.py`, `src/kelp/readers/tides/`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Many ocean models run without tides, or their output is stored as daily means in which the tide is averaged away. A
tidal atlas holds, for every place, how strong and at what phase each part of the tide is. From these numbers the tidal
current can be computed for any instant. The module does this at the place and the time of every particle and adds it to
the current of the model.

**To set up a run:**

1. Make sure that the model had no tides (§1). With them the tide would count twice, and KELP does not find out by itself.
2. Get an atlas (§2). KELP does not bring one: every atlas has its own terms, and the permission is yours to get.
3. Write the section (§3) and run `kelp info config.yaml` (§4).
4. Run the experiment with and without the section. The difference tells how much the tide matters.

| Question | Where |
|---|---|
| Does it make sense for my run? | §1 |
| Which atlas, which files, which terms? | §2 |
| What does the configuration look like? | §3, all keys in [configuration/module_tides.md](configuration/module_tides.md) |
| Did it work? | §4 |
| What happens with the depth of a particle? | §5 |
| What is not in it? | §6 |
| What does not run together with it? | §7 |
| How is it computed, what was compared? | §8 |

## 1. When to use it

- **The model has no tides.** Most global runs have none, most regional ones do. Two looks tell it:
  - **The output**, when it has a record every few hours. Draw the sea level, or the current, at one place on the shelf
    over two days. Two highs a day, or one, are the tide, whatever the settings or the header of the file say. Daily means
    hold next to nothing of it, so they prove nothing.
  - **The settings of the model run.** The tide can also come in with hourly data at the boundary, from a larger model that
    has it; then none of the switches below is on.

| Model | Tides are on when |
|---|---|
| FESOM2, FESOM 1.4 | `use_global_tides = .true.` (tidal potential); in a regional FESOM 1.4 set-up also the compiler key `use_opbnd_tide` |
| NEMO | `ln_tide = .true.` in `&nam_tide`, with `ln_tide_pot` (potential) or `&nambdy_tide` (open boundaries); newer versions: `ln_tsltde_pot` in `&namtsl_tde` |
| MITgcm | `useOBCStides = .TRUE.` in `data.obcs` (open boundaries), or a `tidePotFile` in `data.exf` (potential) |
| MOM6 | `TIDES = True`, or `OBC_TIDE_N_CONSTITUENTS` above 0 (open boundaries), in `MOM_parameter_doc` |
| ICON-O | `use_tides = .TRUE.` in `&ocean_forcing_nml` |
| FESOM-C | `key_obc = T` in `fv_run.dat` with the constituents in `Harmonics_tf` (open boundaries), or `T_potential = T` |
| FVCOM | `OBC_ON = T` with `OBC_ELEVATION_FORCING_ON = T` in the namelist of the run (the sea level at the open boundary), or the compiler key `-DEQUI_TIDE` in `make.inc` (potential), or `NESTING_ON = T` with a larger model that has the tide. The attribute `Tidal_Forcing` of the output names the first switch alone: `TIDAL ELEVATION FORCING IS OFF!` also stands in files of a nested run that are full of tides |
| ROMS, CROCO | the compiler keys `SSH_TIDES`, `UV_TIDES` (open boundaries) or `POT_TIDES` (potential). The output names them in its attribute `CPP_options` or `CPP-options`. |
| Oceananigans | the script of the run: a tidal forcing or a tidal speed at its open boundaries |
| Copernicus Marine | the manual of the product. In the merged surface currents (SMOC) `uo` and `vo` are without tides, `utotal` and `vtotal` hold them. Products for one shelf sea often hold the tide |
| HEALPix stores | the settings of the model the store was made from |

- **The model has tides, but its output holds daily means.** Such means hold 4 % of M2 and 8 % of O1, so the daily and
  shorter tides can be added as an approximation. Then write the list of constituents out, without `mf`, `mm`, `msf`,
  `mtm`, `msqm`, `ssa` and `sa`: a daily mean keeps tides of a week and longer almost whole, and they would count twice.
  What the tide leaves behind after averaging (a mean current over banks, stronger mixing) is in such output already.
  Means over a few hours or snapshots of a model with tides still hold the tide: do not use the section with them.
- **The question is about shelf seas, straits, coasts or days.** In the open ocean the tidal current is some centimetres
  per second and a particle goes round an ellipse of a few hundred metres. In the North Sea it is up to 1 m/s and the
  ellipse is 10 km long.

After 24.84 h (two tides of the moon) a particle in an even tidal current is nearly back where it was; after 12.42 h the
daily tide still holds it away. What stays is what the ellipse makes of the differences on its way: other currents, a
coast, a slope. Spreading by this is real, but only as good as the atlas and the mesh near the coast.

## 2. The atlas

| `atlas` | Files in `path` | Grid | Constituents | Terms |
|---|---|---|---|---|
| `fes2014` | `eastward_velocity/<name>.nc`, `northward_velocity/<name>.nc` | 1/16° | 34 | registration with AVISO+; read the licence there |
| `tpxo9_atlas` | `u_<name>_tpxo9_atlas_30_v<n>.nc` and `grid_tpxo9_atlas_30_v<n>.nc` | 1/30° | as in your folder; often without `k2`, `p1`, `q1` | registration with the authors; free for academic use only |
| `tpxo10` | `u_tpxo10*.nc` and `grid_tpxo10*.nc`, all constituents in one file | 1/6° | 25, of which KELP uses 24 (not `m1`) | as `tpxo9_atlas` |

- **The permission is your own matter.** KELP reads the files where they are and copies nothing. Do not pass the files
  on, and cite the source in your work: `kelp info` prints it, and the output holds it in `tides_reference`.
- **The currents are needed, not only the heights.** Files with elevations (`ocean_tide`, `h_*`) cannot be used.
- **Which one?** `fes2014` has the most constituents. The current of a second atlas shows how sure the tide is: `tpxo10`
  against `fes2014` gave a correlation of 0.997 in the open Atlantic, 0.95 in the North Sea and on the Patagonian shelf,
  and 0.74 in the Weddell Sea with its ice shelves.
- Data of FES2014: "FES2014 was produced by Noveltis, Legos and CLS and distributed by Aviso+, with support from Cnes".

| Name in `constituents` | Kind |
|---|---|
| `m2` `s2` `n2` `k2` | half-daily, the largest |
| `k1` `o1` `p1` `q1` | daily |
| `2n2` `mu2` `nu2` `l2` `t2` `r2` `la2` `eps2` `mks2` | half-daily, small |
| `2q1` `j1` `oo1` `s1` | daily, small |
| `m4` `mn4` `ms4` `n4` `s4` `m6` `m8` `m3` | six, four, three and eight hours, in shallow water |
| `msqm` `mtm` `mf` `msf` `mm` `ssa` `sa` | a week to a year |

**Without `constituents` the run takes every constituent of the folder.** With a list it takes these alone, so you can
see what one of them does: run with `[m2]`, then with `[m2, s2]`. A name on the list that the folder does not hold stops
the run, with the names of those it holds. Constituents that KELP does not know are left out, and `kelp info` names
them.

## 3. The configuration

A surface run over 30 days, daily currents without tides on the nodes (with comments:
[examples/config_tides.yaml](../examples/config_tides.yaml)):

```yaml
mode:
  Fdrift2D: true
  var_u: unod
  var_v: vnod
numerics:
  dt: 1200.0                      # 1/12 of the shortest period or less: see section 4
  integrator: rk4
  temporal_interp: true
  uv_interp: barycentric
mesh:
  type: fesom2
  meshpath: mesh/fesom.mesh.diag.nc
data:
  ncinput: output
  time_averaging: mean
  inicloud: seeds.txt
  output_path: with_tides.nc
modules:
  tides:
    atlas: fes2014
    path: atlases/fes2014         # your folder
    # constituents: [m2, s2, k1, o1]   # without it all of the folder
    # on_missing: nearest              # without it no tide where the atlas has land
time:
  start_time_idx: 0
  n_steps: 2160
```

- **The time of the data must be real dates in UTC.** The phase of the tide hangs on them. A calendar of 360 days is
  refused. One without leap years runs, and each date is taken as the same date of the real calendar. In a run of a
  climate model whose years are only numbers the tide is right in size and rhythm, but belongs to no real day.
  Oceananigans files that count seconds need `mesh.time_origin` ([oceananigans.md](oceananigans.md) §5).
- **`temporal_interp: true`** with a step well below one hour is the normal case. The tide itself is computed at the
  exact time of every stage of the integrator and is not interpolated between records.
- **`time.on_exhausted: cycle`**: when the data are repeated the tide goes on with the clock of the run and does not
  repeat.
- **`numerics.output_freq`**: with one record a day the path looks jagged, as each record hits another phase of the
  tide. Take a record every hour or two when the ellipse matters.
- **The step must hit the records** of the data, as in every run ([running.md](running.md)). A step of 1200 s fits
  FESOM2 files with stamps at 23:40; 3600 s does not. The refusal names the steps that fit.
- **In 3-D** nothing changes in the section (§5). A mesh with ice shelves needs `numerics.w_interp: barycentric`, as
  without tides.
- **Another model** changes `mesh`, `data` and the interpolation, as its own guide says, and nothing in this section.

## 4. Checks

`kelp info config.yaml` prints a block like this:

```text
Tides (modules.tides):
  atlas:         FES2014, folder fes2014, 9026.0 MB over the mesh
  constituents:  m2 s2 n2 k2 k1 o1 p1 q1 m4 ... (all of the folder)
  note:          the model must not contain tides of its own; the permission to use the atlas and its terms are the user's matter
  cite:          Lyard et al. (2021), ...
  release:       12 of 2000 points without a value (no tide there)
```

- **MB over the mesh**: only the part of the atlas over the mesh is read, and it is held once. On a global mesh
  `fes2014` takes 9 GB and two minutes to read with all 34 constituents, 2 GB with the largest eight; `tpxo10` takes 1
  GB. The sum over 34 constituents costs about twice the time of that over eight. For a region cut the mesh and the
  output first (`utils/extract_fesom_region.py`).
- **release**: near the coast the atlas can have land where the mesh has water. There the tide is 0, and the run goes
  on. A particle that the tide carries to such a place can stay there, since no tide brings it back. With `on_missing:
  nearest` it gets the tide of the nearest point of the atlas with a value. That keeps it moving, but in a narrow fjord
  the true tide can be quite different, and in a lake or an inland sea that the atlas leaves out there is no such tide:
  `kelp info` prints how far away the values come from. Both ways count such steps per particle in
  `tides_missing_steps`. Many steps there mean that the atlas does not know the region. In 3-D the line also counts the
  points below an ice shelf. Atlases are least sure there, and at the edge of the water below the ice the tide can
  change within a few cells, so a tide taken from the nearest point gives its order of size there and not more.
- **At the coast.** The current of a C-grid model never crosses a closed side of a cell, and the tide of the atlas knows
  nothing of these sides. It can push a particle onto land, as wind does, and the particle ends there as `outside`. Of
  the particles released within 25 km of land 22 to 33 % were lost in 28 days on real grids of NEMO, MITgcm, MOM6 and
  ICON-O, and none without the tide. Released anywhere on the same shelves it was 0 to 2 % in 10 days. To keep them in
  the water, close the coast: such a step is then taken back and the particle goes on from where it began. In the same
  runs on grids of MITgcm, FESOM2, FESOM 1.4 and HEALPix no particle was lost then, and the paths of the others did not
  change. KELP does not close the coast by itself. With `resuspension: never` the particle stays where it met the land, as
  `beached`; that is an upper limit and no forecast of strandings. On regional meshes of triangles or pixels (FESOM2, FESOM 1.4,
  FESOM-C, HEALPix) both hold particles at the open edge of the mesh too, which KELP cannot tell from a coast there. Give
  a run without tides that you compare with the same setting. On FESOM2 and HEALPix the setting also stops the losses that the current alone has near the coast
  ([beaching.md](beaching.md) §3, §6):

```yaml
numerics:
  beaching:
    enabled: true
    criteria: [on_failure]
    resuspension: auto
    min_wet_steps: 1
```

- **warning**: with more than one record a day a tide of the model itself would be in the files, and KELP says so; do the
  look of §1. This line comes for every such file, also when the model has no tides.
- **warning**: a step longer than 1/12 of the shortest period follows the tide badly (about 3600 s for the half-daily
  tides, 1800 s for `m4`). A constituent counts here when its current in the part of the atlas around the mesh is at least a
  tenth of that of the strongest. The run goes on.

In the output `vel_u` and `vel_v` hold the current plus the tide. In 3-D `vel_w` stays the vertical velocity of the
model; the up and down of §5 shows in `z` alone. The tide by itself is not written. The attributes `tides_atlas`,
`tides_constituents` and `tides_reference` name the source, `tides_on_missing` the choice for places without a value. A
run can be stopped and resumed ([running.md](running.md)). It goes on only with the same files of the atlas, which may
lie in another folder by then.

## 5. In 3-D

The atlas gives one current for the whole depth. Every particle gets it, whatever its depth.

The water that moves up a slope with the tide is squeezed, and it moves down again when the tide turns. A particle that
only went sideways would run into the slope. The module therefore keeps the share of the depth: a particle half-way
between surface and bed stays half-way while the tide carries it. The depth comes from the nodes of the mesh, linear in
the element. On a C-grid the depth at the corner of a cell is the mean of the floors of the wet cells around it.
Where the layers follow the bottom (FESOM-C, FVCOM, ROMS, CROCO) the step itself keeps a particle in its layer and at its
place in it, for the way of the model's current and the tide together and with the sea level of the model. There the
module adds the sideways current alone, and the points below do not apply. On z-levels:

- Only the way of the tide counts. The current of the model has its own vertical velocity.
- The depth used here is smooth, the bed of a run is a staircase: every cell has its own flat bed. On a coarse mesh the
  smooth depth beside a steep slope can be twice the bed of the cell, and the share that is kept is that of the smooth one.
  A step of the bed is a wall ([vertical/bounds.md](vertical/bounds.md) §4). A particle just above the bed is stopped where the tide presses it
  onto the bed of its cell or against a step. When the tide turns it leaves from there, so it can rise a little with
  time. In a test with M2 alone in still water, on steep triangles of a real mesh, 13 of 1000 particles rose by more than
  2 % of the depth in 14 days when they were released at nine tenths of the depth of the bed of their cell. None of the
  2000 released at half and at a tenth of it did.
- **On C-grids** a particle that passes into the next cell keeps its place within the layer, also without tides
  ([cgrid_modules.md](cgrid_modules.md) §2). Where the lowest layers of the two cells differ in thickness its depth
  jumps there. The jump is taken back when the tide brings the particle back. On HEALPix the flat bed of each pixel
  stops the lowest particles, and what is lifted there stays higher.
- **Below an ice shelf** the tide moves the particles too, while wind and waves do not. There a particle keeps its share
  of the water between the base of the ice and the bed. Both are linear in the triangle between the nodes; the base at a
  node is that of the shallowest triangle around it. The front of the ice and its steps stay walls, as without tides
  ([vertical/ice_shelves.md](vertical/ice_shelves.md)).

## 6. What is not in it

- **No change of the sea level**, and no drying of flats.
- **No friction at the bed.** The real tidal current gets weaker and turns in the last metres to tens of metres above
  the bed.
- **No internal tides**, which move water at depth in the opposite direction to the water above.
- **What the tide does to the slow current of the model.** A model run with tides also has another current between the
  tides, in shallow water above all. In the test of §8 it was weaker than without tides, with a steady part of about
  1 cm/s that the tide leaves behind. The sum cannot give this. Use the section for the speed of the water, the length of the way and the place within the first
  hours. For the place after days in a shallow sea with strong tides, take a model run with tides (numbers in §8).
- **No tidal mixing.** Add it with [diffusion.md](diffusion.md) when it matters.
- **Warning: the current of the atlas is not adapted to the depth of the mesh.** The same tide moves the same water, so
  its current is faster where the water is shallower: where the mesh has 50 m and the atlas 100 m, the current should be
  twice that of the atlas, and KELP takes that of the atlas. Such places are narrow straits, banks, the shelf edge, a
  smoothed or coarse mesh, and the water below ice shelves. Compare the depths there before you trust the speed.
  This holds where the mesh is right. Where a coarse mesh is wrong, the atlas is nearer to the sea: a global mesh can have
  1000 m on a bank that lies at 40 m, and a tide scaled to 1000 m would be far too weak there. The folder of TPXO holds the
  depth of the atlas (`hz` in its grid file), the currents of FES2014 come without one: take a chart or a global
  bathymetry. Near
  coasts the flow across the mesh is then not closed: particles can come closer to the coast than water would, and the
  coast rule of the run decides ([beaching.md](beaching.md)).

## 7. With other parts of KELP

The module runs forward and backward, with `euler`, `rk2` and `rk4`:

| Mesh | 2-D | 3-D |
|---|---|---|
| FESOM2, FESOM 1.4, HEALPix (`mesh.healpix_geometry: dual`) | yes | yes |
| C-grids on z-levels: NEMO (`cgrid`), MITgcm, MOM6, ICON-O, Oceananigans, and `lonlat_centre` | yes | yes |
| FESOM-C, FVCOM, ROMS, CROCO | yes, for a run without tides of its own | yes, for a run without tides of its own |
| NEMO at the T-points | refused, take `mesh.nemo_grid: cgrid` | |

These four models are used for coasts, where the model has the tide itself as a rule. The sum does not make
tidal flats fall dry and flood again, and the atlas knows no flats: do not use it there.

| Together with | |
|---|---|
| `windage`, `stokes`, `oil`, `dvm`, `buoyancy`, `bgc_traits`, random walk, `data.eddy_velocity` | runs, the velocities add up |
| `sea_ice` in two states | runs; a particle that is frozen in moves with the ice and gets no tide |
| `sea_ice` with pure ice | refused: the particles follow the ice, not the water |
| `buoyancy` with `resuspend` | runs; the stress on the bed is that of the model current and the tide together. Near the bed the tide is weaker than its mean over the depth, by the power law of Soulsby (1997) at the middle of the lowest wet layer (§8) |
| `iceberg` | runs; the berg drifts with the tide, and the tide flows past one that is aground and melts it. Give `slip_background` for eddies alone then, not for tides. The tide moves no sea ice: a berg held by it follows the ice of the model |
| `biofouling`, `regulated_sinking` | runs; the particle sinks or rises through the water, and the tide carries the water with it |
| in-run statistics of `u`, `v` | refused, as with every added velocity: they would show the current without the tide |
| `rk45` | refused in this version |

## 8. How it is computed

For the constituents `k` the current at the place `x` and the time `t` is

$$u(x,t)=\sum_k f_k(t)\,A_k(x)\,\cos\bigl(V_k(t)+u_k(t)-G_k(x)\bigr)$$

with the amplitude `A` and the phase lag `G` (Greenwich) of the atlas, the astronomical argument `V`, and the slow
corrections `f` and `u` for the 18.6-year cycle of the moon after Schureman (1958), as the makers of FES do. The
longitudes of sun and moon are those of Meeus (1998). The programs of the TPXO authors use shorter formulas for `f` and
`u`. Over the 18.6 years the two differ by up to 0.7 % for Q1, 0.2 % for O1 and less than 0.15 % for the other six of
the largest eight.

- **In space**: linear between the four nodes of the atlas, on the real and the imaginary part and not on amplitude and
  phase, which jump. Near land the nodes with water share the weight. Where none of the four has water, `on_missing`
  decides. With `nearest` each of the four takes the value of the node with water nearest to it, and these are weighted
  as before, so the current does not jump between them. The distance is that on the sphere, for east and north each on
  their own nodes, also beyond the mesh. The files of `tpxo9_atlas` hold transports; they are divided by the depth of the same node, east and
  north each on their own nodes.
- **In time**: at the instant of every stage, without interpolation in time. So the tide has no hole where a record of the
  model is missing and `data.fill_gaps: true` lets the run go on: only the current of the model is a straight line there.
- **The slope** (§5): the rate is `ln(H(x + d) / H(x)) / dt`, with `H` the water from the surface or the ice to the bed
  and `d` the way of the tide alone during the step, computed with the integrator of the run. Below the ice the change
  of its base is added.
- **At the bed**, for `resuspend`: the tide times `(z / (0.32 H))^(1/7)` for `z < H/2`, else times 1.07 (Soulsby 1997),
  with `z` the height of the middle of the lowest wet layer at the nearest node (C-grid: of the cell). With a layer of
  5 m in 40 m of water this is 0.79. In the deep sea a layer is thicker than the part where friction slows the tide, and
  the law makes the current there somewhat too weak.
- **On a mesh with `mesh.rotation`** the vector is turned into the frame of the mesh.

Compared:

- the tide of the first step with a sum computed apart from KELP, on real output of FESOM2, FESOM 1.4, HEALPix, NEMO,
  MITgcm, MOM6, ICON-O, Oceananigans, FVCOM, ROMS, CROCO and a global Copernicus Marine product, in 2-D and 3-D: equal to 0.1 mm/s (MOM6,
  with dates of the year 151: 1 mm/s);

- the arguments and corrections with two other programs, UTide 0.4 and pyTMD 3.1, at four dates: with the latter to
  0.03° and 0.0002 for all 36 constituents, but for `m3`: pyTMD has it half a turn away from Schureman (1958) and from
  the files of the atlases, and KELP follows these;
- the current from FES2014 with the hourly tidal current that the Copernicus Marine Service computes from the same atlas
  (product GLOBAL_ANALYSISFORECAST_PHY_001_024), over 15 days in January 2026. With all 34 constituents the rms
  difference is 0.2 cm/s (Bay of Biscay) to 0.6 cm/s (Yellow Sea, at 31 cm/s), with 18 of them 0.6 to 1.6 cm/s. With the
  largest eight the correlation is 0.988 to 0.998;
- two runs of FESOM-C for the southern North Sea over 15 days in February, one with the tide at its open boundary and one
  without, where the water is deeper than 10 m. The tide of the model is 32 cm/s (rms), and 11 cm/s of it are left when
  that of FES2014 is taken off. 3000 particles over 12 days, the median distance to those in the run with tides:

| Current | 6 hours | 1 day | 6 days | 12 days | Way in 12 days |
|---|---|---|---|---|---|
| run with tides | | | | | 301 km |
| run without tides | 2.7 km | 2.3 km | 10.9 km | 7.1 km | 65 km |
| run without tides + FES2014 | 1.5 km | 2.1 km | 11.6 km | 7.9 km | 291 km |
| slow current of the run with tides | 2.5 km | 1.1 km | 2.6 km | 4.8 km | 40 km |
| the same + FES2014 | 1.1 km | 0.4 km | 1.9 km | 2.7 km | 283 km |
| the same + the tide of the model itself | 0.0 km | 0.0 km | 0.1 km | 0.2 km | 308 km |

  The last row is the error of the sum itself. The table is for depth-mean currents in 2-D; in 3-D all distances are the
  same to 0.1 km. The slow current of the two model runs differs, and no tide that is added can change that.

## 9. References

- Egbert, G. D., & Erofeeva, S. Y. (2002). Efficient inverse modeling of barotropic ocean tides. *Journal of Atmospheric
  and Oceanic Technology*, 19(2), 183-204. https://doi.org/10.1175/1520-0426(2002)019<0183:EIMOBO>2.0.CO;2
- Lyard, F. H., Allain, D. J., Cancet, M., Carrère, L., & Picot, N. (2021). FES2014 global ocean tide atlas: design and
  performance. *Ocean Science*, 17(3), 615-649. https://doi.org/10.5194/os-17-615-2021
- Meeus, J. (1998). *Astronomical Algorithms* (2nd ed.). Willmann-Bell.
- Schureman, P. (1958). *Manual of Harmonic Analysis and Prediction of Tides*. U.S. Coast and Geodetic Survey, Special
  Publication 98.
- Soulsby, R. (1997). *Dynamics of Marine Sands*. Thomas Telford.
