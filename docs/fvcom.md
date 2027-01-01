# FVCOM: tracks on the triangles of a coastal model

> **Covers:** `mesh.type: fvcom`: which files and variables, the shortest way to a run, layers and vertical velocity, times, tidal flats, modules, wind and ice of the files, mixing, messages, what was tested, a check of new files.
> **Does not cover:** every key of the configuration ([configuration.md](configuration.md)), the arithmetic of sigma layers ([vertical/layers.md](vertical/layers.md)), settling and lift-off ([buoyancy.md](buoyancy.md), [sediment.md](sediment.md)).
> **Code:** `src/kelp/readers/fvcom/reader.py:FvcomReader`, `src/kelp/readers/fvcom/_mesh.py:load`, `src/kelp/readers/fvcom/_continuity.py:w_from_continuity`, `src/kelp/readers/fvcom/_ice.py`, `src/kelp/readers/fvcom/_declare.py`, `src/kelp/readers/_sigma.py:layer_mean`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

**To set up a run:** copy `examples/config_fvcom.yaml`. Set `mesh.meshpath` to one output file and `data.ncinput` to all of them. Then read the lines
`Velocity:`, `Time range:` and `Seeds:` of `kelp info config.yaml`.

| Question | Section |
|---|---|
| Which files and variables? | §1 |
| Which velocity does a 2-D run take? | §2 |
| What do depth and vertical velocity mean? Can my run be 3-D? | §3 |
| Snapshots, means, several files | §4 |
| Tidal flats, shallow water | §5 |
| Physics modules, wind and ice of the files, mixing, sampled fields | §6 |
| A run is refused or warns | §7 |
| What was tested, what is not there | §8 |
| New files: can I trust the particles at the shore? | §9 |

The layers are sigma layers: shares of the water column that stay fixed in time. They may differ from node to node. KELP treats them as those of FESOM-C, so what the other guides say about
sigma layers holds here too.

## 1. Files

NetCDF files as the model writes them. One file holds everything, the mesh as well:

| Variable | Place | Needed |
|---|---|---|
| `lon`, `lat`, `h`, `nv` (or `grid1`) | nodes, triangles | always, in `mesh.meshpath` |
| `siglev` | levels, nodes | 3-D, `mode.sigma_mean` |
| `u`, `v` | centres of the triangles, layers | always; for 2-D see §2 |
| `omega` | nodes, levels | 3-D; without it `mode.w_source`, §3 |
| `zeta` | nodes | 3-D |
| `wet_nodes` | nodes | tidal flats, §5 |
| `temp`, `salinity`, `kh`, `viscofh`, any other variable at the nodes | nodes | when a run asks for it |
| `uwind_speed`, `vwind_speed` | centres of the triangles | wind for a module, §6 |
| `uuice`, `vvice`; `aice`, `vice` | centres of the triangles; nodes | sea ice, §6 |

- The files must hold longitude and latitude. A run on a plane without a place on the earth is refused.
- Longitudes from 0 to 360 are fine.
- **Runs in a projection.** With `CoordinateSystem: Cartesian` in the files, `u` and `v` lie along the axes of the projection, although their names say
  eastward and northward. KELP then takes `u_EAST` and `v_NORTH` where the files hold them. Else it turns `u` and `v` itself, with the formula of the model, from
  `x`, `y`, `lon` and `lat` of the nodes. With `GeoReferenced` nothing has to be turned.
- Variables at the centres of the triangles cannot be sampled along the tracks. Wind and ice reach the modules as streams, §6.

## 2. 2-D runs

| Setting | Velocity |
|---|---|
| nothing | the top layer of `u`, `v`; in files of the surface alone `u_surface`, `v_surface` |
| `mode.sigma_layer: k` | layer `k`, from 0 at the surface |
| `mode.sigma_mean: true` | the mean of the layers, weighted by their thickness |
| `mode.var_u: ua`, `mode.var_v: va` | the mean over the depth that the model writes. It comes from the external mode and differs a little from the mean of the layers |

`mode.var_u` and `mode.var_v` are set together, or neither. A layer below the surface, or the mean of the layers, needs files with `u` and `v` on the layers: with files of the surface
alone it is refused.

## 3. Depth and vertical velocity

- **Depth** `z` of a particle is in metres below the moving surface. A particle that only drifts keeps its place among the levels, so its `z` changes with the tide and over a slope. With one table for all nodes that is its share of the water column. With levels that differ from node to node it follows those levels: near the surface, where the layers are about equally thick everywhere, it nearly keeps its depth while the bed falls.
- **Vertical velocity** is `omega`, the flow through the sigma levels. It is positive up and in m/s; the unit `s-1` in the files is wrong (the model's own tracker
  divides it by the depth). KELP does the same. How it is integrated: [vertical/w.md](vertical/w.md).
- **`ww` is refused.** It is the vertical velocity in space and holds the motion along the sloping layers, which the step already makes.
- **Files without `omega`**: `mode.w_source: continuity` computes it from `u` and `v`. Around each node lies a box bounded by lines from the middles of the edges to the centres of the triangles, as in the model (Chen
  et al. 2003). What flows into the box in a layer and does not lift the surface passes through the levels. The surface may rise and fall: every layer takes its share of it. Two things are not in the result:
  - *Rain, evaporation, rivers and ground water*, since the files do not hold their volume in a common form.
  - *The open boundary.* The files do not tell it from the coast. At the nodes on it w is too large, several times the real one; one row of triangles further in it is good. At the mouth of a river, where water comes in through the edge of the mesh, it is wrong at the nodes of the mouth. How near it comes to `omega`: §8.

  From files of means the result lacks what `u`, `v` and the tide do together within a window: take snapshots, or means over a small part of the tide.

  `mode.w_source: zero` lets particles keep their layer; it fits particles that sink, rise or swim much faster than the water ([vertical/w.md](vertical/w.md) §3.1).
- **Levels that depend on the depth** (`GENERALIZED`) are read at every node in 3-D; between the nodes they are blended inside the containing triangle. Set `numerics.w_interp: barycentric`: the depth of the water then comes from the same triangle, while `nearest` and `idw` let a level jump between two nodes. Cutting the column with `mode.max_levels` and taking the mean with `mode.sigma_mean` do not work on such files. Vertical mixing (`var_az: kh`) reads the profile and the levels of the nearest node at the particle's share of the water: over a steep slope the mixed layer can sit too deep or too shallow, while evenly filled water stays even.
- **A bed that moves** (`h_morpho` in the files) is refused in 3-D.

## 4. Times

- The model writes snapshots, each with its own time: set `data.time_averaging: instant`.
- **Files of means** (`Average output file!` in the title) are stamped at the END of their window: set `data.time_averaging: mean`. Without it the run warns. `data.time_stamp: end` with `data.time_window`
  in its place checks that the windows follow each other without a gap ([io_and_time/time_axis.md](io_and_time/time_axis.md)). Where a record is
  missing, add its file, run the records before and after the gap apart, or set `data.fill_gaps: true`.
- Several files: a list or a pattern in `data.ncinput`, in any order. When a file begins with the last record of the one before, this record is taken once.
- KELP reads `Itime` and `Itime2` where the files hold them. `time` in days in single precision is wrong by minutes.
- A model clock without a date gives a run without dates; start it with `time.start_time_idx`.
- With a tide take hourly records or shorter ones.

## 5. Tidal flats and shallow water

- **Dry cells.** The model sets the velocity of a dry triangle to zero, but KELP forms the velocity of a particle from several triangles around it. A particle on a dry
  flat can therefore creep. To hold it there, use the mask of the model:

```yaml
numerics:
  beaching:
    enabled: true
    criteria: [depth]
    use_eta: true                 # the depth with the tide, not the one below the zero level
    depth_min: 0.05               # MIN_DEPTH of the model
    rewet_hysteresis: 0.02
    dry_mask_var: dry_nodes       # made by the reader: 1 where wet_nodes is 0
    resuspension: auto            # the particle goes on when the water is back
```

  `modules.oil` refuses `resuspension: auto`: oil that has stranded on a flat stays there in KELP and evaporates no more. In a bay with tides the stranded mass is therefore an upper limit.

  Without `use_eta` a flat above the zero level of the model counts as dry at high water too ([beaching.md](beaching.md)).

- **Thin water.** The model lets water of a few centimetres flow (`MIN_DEPTH`). KELP takes each column as at least `numerics.Dmin` = 0.5 m deep, and keeps particles
  `numerics.z0b_min` = 0.1 m above the bed. The run warns when wet nodes have less than `Dmin`. Then set `Dmin` to `MIN_DEPTH` of the model and `z0b_min` below it.

## 6. Modules, mixing, sampled fields

- **3-D:** all modules run: `buoyancy` (a given speed or a settling law, lift-off from the bed), `dvm`, `biofouling`, `regulated_sinking`, `bgc_traits`, `windage`, `stokes`, `oil`, `iceberg` and `sea_ice` with
  `mode: two_state`. **2-D:** `bgc_traits`, `windage`, `stokes`, `oil`, `iceberg` and `sea_ice` in both modes; the others move particles in the vertical ([capabilities.md](capabilities.md)).
- **`tides`** (the tidal current of an atlas) runs in 2-D and 3-D, but most runs of FVCOM have the tide, at their open boundary or from the larger model they are nested in: then leave it out. `Tidal_Forcing: ... OFF` in the file does not prove a run without tides: look at `zeta` over two days ([tides.md](tides.md) §1).
- **Wind of the files** (`uwind_speed`, `vwind_speed`, 10 m above the water) and **ice of the files** come in as streams of `data.aux_streams` with `reader: fvcom`. Wind and waves of other files work as on every mesh ([aux_streams.md](aux_streams.md)).

```yaml
data:
  aux_streams:
    wind:
      reader: fvcom
      path: fvcom_*.nc            # the files of the run
      time_averaging: instant
      variables: {u10: uwind_speed, v10: vwind_speed}
    ice:
      reader: fvcom
      path: fvcom_*.nc
      time_averaging: instant
      variables: {u: uuice, v: vvice, conc: aice, volume: vice}
modules:
  windage: {stream: wind, wind_factor: 0.03}
```

  Files with wind stress alone (`uwind_stress`) do not give a wind. The ice speed at a node is the mean over the triangles that hold ice, by the rule of the model. In files of means a triangle that held ice only in a part of the window has a speed that is too small, since the model counts 0 for the rest.
- **Wind and waves push along the layers**, like the current: over a bed that falls, a particle pushed by them keeps its share of the water column.
- **Drift with the ice alone** (`sea_ice` with `mode: pure`, 2-D): `mode.var_u: uuice`, `mode.var_v: vvice`, `conc_var: aice`, `volume_var: vice`, `numerics.uv_interp: barycentric`.
- **Two-state ice in 3-D** needs `z_entrain` in metres.
- **Icebergs:** set `numerics.sample_interp: barycentric` and `boundaries_as_coast: true`, no `mode.max_levels`. The current is the mean over the draft at the place of the iceberg, from the least-squares plane through the triangles around the nearest node, also with `uv_interp: barycentric`.
- **Biofouling and regulated sinking** need algae or nitrate at the nodes and layers of the mesh, in the files of the run or in a stream.
- **Lift-off of sediment: compare the stress with the model's own.** Many files hold it as `tauc`, in m²/s²; times the density of the water it is in N/m². It contains the resistance of ripples and larger forms, KELP's stress from
  `roughness` that of the grains alone. On the flats of San Francisco Bay the median of the model is 0.12 N/m², that of KELP 0.007 N/m² with the roughness of flat mud (2e-4 m), and with 1e-2 m in its place grains are lifted 150 times more often.
  So show the result for a range of the roughness ([sediment.md](sediment.md) §3).
- **Water for settling laws:** `temp_var: temp`, `salt_var: salinity`; keep `data.ts_convention: eos80`.
- **Vertical mixing of the model:** `numerics.diffusion` with `az_enabled: true` and `var_az: kh`. The model adds a constant background to `kh` when it mixes heat
  and salt (`UMOL`, 1e-5 m²/s unless its namelist says otherwise); the files do not hold it. Not `km`: it mixes momentum.
- **Horizontal mixing of the model** (`viscofh`): the file does not hold a diffusivity. The model multiplies `viscofh` by `HORIZONTAL_MIXING_COEFFICIENT` of its namelist, and with `HORIZONTAL_MIXING_TYPE = 'closure'` the product is what
  mixes heat and salt. So `viscofh` needs that number in `numerics.diffusion.var_kh_factor`; without it the run is refused. Files of a forecast do not name it: look in the report on the forecast system or ask its operator. Where it stays unknown, show the result
  for two values far apart; the width of a cloud grows with the square root of the factor. With `'constant'` the field plays no part: use the coefficient itself as `kh_zonal` and `kh_meridional`.
  - 3-D: `scheme: hastings1970`, `var_kh: viscofh` ([diffusion/varying_in_3d.md](diffusion/varying_in_3d.md)), together with the vertical mixing above. Without it every particle stays in its layer and the shear pulls a cloud apart: in Lake Erie to 3.9 km
    in two days, in place of 0.9 km.
  - 2-D: `scheme: em`, `var_kh_zonal: viscofh`, `var_kh_meridional: viscofh`; with RK2 or RK4 also `composition: split_rk`. The warning about the reference scheme that follows is expected: this split is good to the order of the step. The run uses the field of the tracked layer (top layer by default, or the layer mean with `mode.sigma_mean: true`).
- **Sampled fields:** any variable at the nodes in `mode.sample_vars`, for example `temp`.

## 7. Messages

| Message | What to do |
|---|---|
| `the sigma levels of this run of the model differ from node to node, and there mode.max_levels: ...` | remove `mode.max_levels`, §3 |
| `mode.sigma_mean needs the same sigma levels at all nodes` | `mode.var_u: ua`, `mode.var_v: va`, §2 |
| `siglev of ... does not go from 0 at the surface down to -1 at the bed at node ...` | the mesh file is damaged or of another kind |
| `omega is not in the files` | `mode.w_source: continuity` computes it, `zero` goes without, §3 |
| `viscofh ... var_kh_factor` | the coefficient of the model's namelist, §6 |
| `km is a viscosity, the mixing of momentum` (warning) | `var_az: kh`, §6 |
| `a record is missing: ... lie between the stamps ...` | a file of the period is missing: add it, §4 |
| `ww is the vertical velocity in space` | remove `mode.var_w` |
| `set mode.var_u and mode.var_v together`, `... lie along other axes` | a whole pair: `u`, `v`, or `u_EAST`, `v_NORTH`, or `ua`, `va` |
| `... asks for a layer below the surface, and ... has no layers`, `... the mean over the layers, and ...` | files with `u`, `v` on the layers, or remove the key, §2 |
| `must hold x and y` | the run was made in a projection: give a mesh file with `x` and `y` of the nodes, §1 |
| `the files do not say in which coordinates the model ran` (warning) | ask the owner of the run; if it was a projection, the tracks are turned by its angle |
| `wet_nodes is 1 where it is wet` | `beaching.dry_mask_var: dry_nodes` |
| `the first record of mesh.meshpath has wet nodes with … m of water` (warning) | `numerics.Dmin`, §5 |
| `files of another mesh` | `mesh.meshpath` and `data.ncinput` are of two runs |

`mesh.rotation`, `mesh.crop_bbox`, `mode.Vpuls`, `data.ncinput_v` and `data.ncinput_w` are refused.

## 8. What was tested

- **Against FESOM-C.** One flow, with a sloping bed, a rising and tilted surface, shear and a flow through the levels, was written in the layouts of both models. The tracks are the same
  within 0.1 mm, forward and backward.
- **By hand.** In a column that deepens from 10 to 12 m along the way a particle ends at the depth the equations give.
- **On output of the model:** the NOAA forecast for Lake Erie (LEOFS), 48 hourly files of 19 to 21 December 2026, 11,509 triangles of about 400 m and more, 20 layers. 3000
  particles were spread evenly over the volume of the lake and followed for 47 hours; half of them ended more than 6.6 km from their start.
  - *Even mixture:* after 47 hours each fifth of the water column still holds 583 to 614 of 2988 particles, with the mixing of the model (`kh`) 581 to 617.
  - *There and back:* a run backward from the end points returns to the start within 0.5 mm (median) and 2.3 cm (90 %). The worst particle missed it by 1.1 km.
  - *Time step:* 300 s with RK2 against 60 s with RK4 differs after 47 hours by 0.2 m (median) and 1.6 m (90 %), at most 75 m.
  - *Temperature:* the lake lost 0.36 K, the water along the tracks 0.35 K.
  - *Coast:* 12 of 3000 particles left the mesh at the shore of this closed lake. See [beaching.md](beaching.md) for the ways to hold them.
  - *Strandings are not a result.* 4000 particles were released in the triangles at the shore, at the surface, without a random walk: 1169 of 3997 stranded within 42 hours
    (`criteria: [on_failure]`), with a step of 60 s 1186, with `uv_interp: edge_leastsq` 1042. When every particle simply moves with the speed the model gives for its triangle, 394 do. The model lets no
    water through the shore, but a speed interpolated between triangles is not parallel to the shore in the last half cell
    ([velocity_interpolation.md](velocity_interpolation.md)). So do not read a number of strandings as transport to the coast; compare runs with the same setting, or count the
    particles that come within a distance of the shore that is larger than a cell.
  - *Directions:* `u` and `v` of these files point to the east and to the north: the coefficients of the model's own gradients in the file show it.
- **On the hindcast of the Gulf of Maine** (GOM3, [open data](https://registry.opendata.aws/fvcom_gom3/), CC0): 49 hourly records of 11 to 13 June 1992, 48,451 nodes, 90,415 triangles, 45 layers.
  The run is in a projection, and its levels differ from node to node: down to 225 m all layers of a node have the same thickness, below that they do not. Between two
  neighbouring nodes a level moves by one layer or less for nine edges in ten, and by up to 7.6 layers at the edge of the shelf.
  - *Speeds and levels:* `omega` computed from `u`, `v` along the axes of the projection and the levels of the nodes has a correlation of 0.997 with `omega` of the file. With
    `u`, `v` taken as east and north it is 0.989, with one table of levels for all nodes 0.69.
  - *Even mixture:* 200,000 particles spread evenly over the volume, 48 hours, half of them moved more than 16 km. Off the coast, in water shallower than 200 m, each fifth of the column
    keeps its share within 3 %, with the mixing of the model (`kh`) as well.
  - *The coast gathers particles.* In the triangles at the shore, where the water is less than 20 m deep, there are 1.5 times as many after 48 hours as in an even mixture, and still more later. The speeds in these
    files do not balance the water at the nodes: what flows to a node differs from the rise of its surface, and particles gather where more water comes than the surface rises. A shorter time step does
    not help. In the Lake Erie files the balance is much better and nothing gathers. §9 checks other files. With `uv_interp: edge_leastsq` nothing gathers here either (0.96 in all triangles that touch the shore, 0.75 in those with an edge on it), but 1.4 % of the particles leave the mesh at the shore in place of 0.3 %. So do not read a
    concentration in the last triangle.
  - *Levels without flow through them* (`mode.w_source: zero`): the particles keep their layer to 1e-11 layers (99 %) while their depth changes by 10 m (median).
  - *There and back:* 0.3 mm (median), 3 m (90 %), 1 km (99 %) from the start after 48 hours each way.
  - *Time step:* 300 s with RK2 against 60 s with RK4: 2 m (median), 14 m (90 %), 130 m (99 %).
  - *`w_interp`:* `leastsq` in place of `barycentric` moves the end points by 290 m and 6 m in depth (median), and the lowest fifth of the column loses 5 %. Keep `barycentric`.
  - *Temperature:* from hour 12 to hour 48 the water of the shelf warmed by 0.15 K in the files and by 0.11 K along the tracks.
  - *Lift off the bed:* 1500 grains (15 mm/s, critical stress 0.18 N/m², `roughness: 4e-4`) in water shallower than 60 m were lifted 8393 times in 8 hours; the formula with the speeds and levels
    of the files gives 8449 ± 92.
- **w from `u` and `v`** (`mode.w_source: continuity`) against `omega` of the files, away from the edge of the mesh:

  | | Correlation | Difference (rms, share of `omega`) |
  |---|---|---|
  | Lake Erie | 0.99999 | 0.5 % |
  | Gulf of Maine, June and December 1992 | 0.998, 0.997 | 6 %, 8 % |

  On the coast in shallow water the correlation is 0.99. The rule that tells the open boundary from the coast was chosen on these files. On the open boundary of the Gulf of Maine, deeper than 60 m, the difference is three to five times `omega`; one row of triangles further in it is below 1 %. In Lake Erie
  it is large at ten nodes only, at the mouths of the Detroit and Niagara rivers.

  20,000 particles followed for 24 hours, the depth and the place at the end against the run with `omega`:

  | | Depth: median, 90 %, 99 % | Place: median, 90 %, 99 % | With `mode.w_source: zero`, depth |
  |---|---|---|---|
  | Lake Erie | 0, 3 mm, 11 mm | 99 %: 12 m | 0.18, 1.2, 5.8 m |
  | Gulf of Maine | 0.02, 0.5, 12 m | 1, 52, 472 m | 4.2, 121, 387 m |

- **Physics modules on sigma layers**, with the fields of the files; SFBOFS is the NOAA forecast for San Francisco Bay, 49 hourly files of 27 to 29 December 2026, 54,120 nodes, 20 layers, without `omega`:

  | Module | Run | Result |
  |---|---|---|
  | `windage` | SFBOFS, 2-D, 4000 particles, 3 % of the wind | over one minute the added way is 0.996 and 0.999 times the one by hand (eastward, northward), correlation 0.99 and 0.97 |
  | `buoyancy` with `resuspend` | SFBOFS, 3-D, `w` from continuity, 4000 grains of 2 mm/s | 30,529 lifts in two days, half of the grains never lifted; the lift itself is checked above on the Gulf of Maine |
  | `dvm` | SFBOFS, 3-D | swimmers at 2 m in the night and 15 m in the day |
  | `oil` | SFBOFS, 3-D, waves from the wind | all four samples valid in every step, 18 % evaporated in two days, 45,972 entrained and 45,862 surfaced again |
  | `bgc_traits` | SFBOFS, 3-D, mortality with `q10` | the numbers left agree within 0.1 % with an integration by hand over the temperature of the records |
  | `sea_ice` | LEOFS, 24 hours, both modes | pure mode equals an integration by hand; two-state mode 179 entries, 124 releases |
  | `iceberg` | LEOFS, 2 days, 500 blocks of 60 m with a draft of 3 to 11 m, wind and ice of the files | 101 aground at the end, 2 melted; waves took 18 m of the length |
  | `biofouling`, `regulated_sinking` | GOM3, 3000 particles, temperature and salinity of the files, *made-up* algae, primary production and nitrate | spheres of 0.1 mm and 920 kg m⁻³ rise to the surface within hours and grow a film; cells sink or rise with the nitrate at their depth and move away from the passive ones |
  | `scheme: hastings1970` | LEOFS, `viscofh` with a factor, still water, 150,000 particles | an even mixture stays even (chi-square per degree of freedom 1.02 at the end); all particles still there |

  These files hold no algae and no nutrients, so the last two sinking modules are checked for reading and for the vertical step, not for a result.
- **Tidal flats:** SFBOFS, 2-D, 2000 particles on the flats with `beaching` on `dry_nodes`, two days. At the lowest water of each day up to 1947 and 845 nodes fall dry. Up to 243 particles lay on dry ground at a time and
  floated again with the water; at the times of the records one floating particle was at a dry node and 24 of 810 stranded ones at a node that had just become wet.
  In 3-D, with `w` from `u` and `v`, 4000 particles, half of them where the water is less than 2 m deep, 47 hours: up to 231 lay on dry ground at a time, and particles came afloat again 382 times. In 188,000 particle
  records 5 were afloat at a dry node and 13 at rest at a wet one. Every particle has a depth, none is above the surface.
- **Not yet on real files:** files of means.

Tests: `tests/test_fvcom_reader.py`, `tests/test_fvcom_node_levels.py`, `tests/test_sigma_nodes.py`, `tests/test_fvcom_continuity.py`, `tests/test_sigma_modules.py`, `tests/test_sigma_sea_ice.py`, `tests/test_sigma_icebergs.py`.

## 9. New files: does the water balance?

A recommendation for files you have not used before, once per data set. In the model the water that flows to a node lifts its surface. In some files the speeds do not do that. Particles then gather
where more water comes than the surface rises, most of all in shallow water at the shore, and a shorter time step does not help. Eight records spread over the period are enough, so a long run of the model costs no more than a short one:

```python
import sys, numpy as np, netCDF4
times = lambda v: netCDF4.num2date(v[:], v.units, only_use_cftime_datetimes=False)
records = sorted((t, f, i) for f in sys.argv[1:] for i, t in enumerate(times(netCDF4.Dataset(f)["time"])))
get = lambda name, r: np.asarray(netCDF4.Dataset(r[1])[name][r[2]], "f8")
d = netCDF4.Dataset(records[0][1]); x, y, h = (np.asarray(d[n][:], "f8") for n in ("x", "y", "h")); nv = np.asarray(d["nv"][:], int).T - 1
X, Y = x[nv], y[nv]; turn = (X[:, 1]-X[:, 0])*(Y[:, 2]-Y[:, 0]) - (X[:, 2]-X[:, 0])*(Y[:, 1]-Y[:, 0])
nx, ny = np.sign(turn)[:, None]*(Y[:, [1, 2, 0]]-Y[:, [2, 0, 1]])/2, np.sign(turn)[:, None]*(X[:, [2, 0, 1]]-X[:, [1, 2, 0]])/2
to_nodes = lambda q: np.bincount(nv.ravel(), q.ravel(), h.size)
area = to_nodes(np.repeat(abs(turn)/6, 3)); left = []
for k in np.linspace(1, len(records)-2, 8).astype(int):      # 8 records over the whole period
    before, now, after = records[k-1:k+2]; seconds = (after[0]-before[0]).total_seconds()
    if "ua" in d.variables: u, v = get("ua", now), get("va", now)
    else:
        share = -np.diff(np.asarray(d["siglev"][:], "f8"), axis=0)[:, nv].mean(2); u, v = ((get(n, now)*share).sum(0) for n in "uv")
    water = (h + get("zeta", now))[nv].mean(1)
    inflow = to_nodes((u*water)[:, None]*nx + (v*water)[:, None]*ny)/area
    left.append(inflow - (get("zeta", after)-get("zeta", before))/seconds)
wrong = abs(np.mean(left, 0))/h*86400; s = h < 20
print("h < 20 m, share of the water per day: median %.2f, 90 %% %.2f" % tuple(np.quantile(wrong[s], [.5, .9])))
```

Run it with files that follow each other in time: `python balance.py fvcom_*.nc`. It needs snapshots an hour or so apart, and `x`, `y` in metres; with daily records or files of means it says nothing. A river counts as a fault at its nodes.

| Files | Median | 90 % |
|---|---|---|
| Lake Erie forecast, nothing gathers | 0.01 | 0.24 |
| San Francisco Bay forecast | 0.06 | 0.37 |
| Gulf of Maine hindcast, June 1992, 1.5 times an even mixture at the shore after two days | 0.63 | 3.98 |
| the same, December 1992, 1.4 times | 0.43 | 3.23 |

With values like those of the Gulf of Maine do not read concentrations, strandings or residence times in the triangles at the shore as a result, and say so beside the figure. Larger areas suffer less but are not free of it: squares of 11 km in water shallower than 200 m
differed from an even mixture by 0.2 to 0.3 (standard deviation) after two days.

## References

- Chen, C., Liu, H., and Beardsley, R. C. (2003): An unstructured grid, finite-volume, three-dimensional, primitive equations ocean model: application to coastal ocean and
  estuaries. *Journal of Atmospheric and Oceanic Technology*, 20, 159–186.
