# Sediment: sand, silt and mud (`modules.buoyancy` with `resuspend`)

> **Covers:** grains that settle, rest on the bed and are lifted off it again by the current and the waves: what such a run answers, how to choose the settling speed, the critical stress, the drag or the roughness of the bed, `rate` and `height`, waves, the records and the time step, how to read the result, limits, references.
> **Does not cover:** every key with its refusals and the formulas (see `configuration/module_buoyancy.md` §8.1), the settling laws (see `buoyancy.md`), plastic on which algae grow (see `biofouling.md`).
> **Code:** `src/kelp/modules/buoyancy.py:resuspend`, `src/kelp/modules/buoyancy.py:resuspend_waves`, `src/kelp/modules/buoyancy.py:resuspend_sigma`, `src/kelp/modules/buoyancy.py:resuspend_terrain`, `src/kelp/modules/buoyancy.py:resuspend_waves_terrain`, `src/kelp/modules/buoyancy.py:Resuspension`, `src/kelp/modules/buoyancy.py:BedWaves`, `src/kelp/modules/buoyancy.py:critical_stress_soulsby_whitehouse1997` (authoritative implementation).
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

A grain sinks with its own speed, comes to rest on the bed, and returns to the water when the water pulls hard enough on the bed. This pull is the **bed stress**, in N m⁻². The stress at which grains begin to leave is the **critical stress**. A complete configuration to copy is `examples/config_sediment.yaml`.

## 1. What a run answers

It answers questions about the paths of grains: where the sand, silt or mud of a river, a dredging site or a slide goes, how far each class of grains gets, where it comes to rest, how often it is lifted again, and which share is still in the water after a month.

It does not answer how much the sea bed grows or is worn away. A particle stands for a grain, not for a layer of the bed, and the bed itself never changes (§8).

The run must be 3-D and forward, with `bed_outcome: to_settled`. It needs the ocean velocity down to the bed and, in nearly every case, vertical mixing (`numerics.diffusion.az_enabled: true`). Without mixing a lifted grain sinks straight back, and KELP warns. The mixing coefficient of the ocean model (`var_az`) can be read on every 3-D reader ([diffusion.md](diffusion.md) §7).

## 2. Settling speed

Give the speed with `w_sink` (m/s, positive down), or let KELP compute it from the size and the density of the grain (`law`, [buoyancy.md](buoyancy.md) §3). For grains of different classes in one run write the speed of each grain into column 7 of the seed file.

**Sand and silt** fall as single grains. Use `law: cheng1997` or `zhiyao2008`, which were made for natural grains, or take the number from this table. It holds for quartz (2650 kg m⁻³) in sea water of 10 °C and salinity 35. The threshold is explained in §3.

| Grain | Diameter | Speed, Cheng (1997) | Critical stress, Soulsby and Whitehouse (1997) | The same as a current (`drag_coefficient` 0.0025) |
|---|---|---|---|---|
| fine silt | 16 µm | 0.12 mm/s | 0.055 N m⁻² | 15 cm/s |
| coarse silt | 63 µm | 1.8 mm/s | 0.12 N m⁻² | 22 cm/s |
| fine sand | 125 µm | 6.7 mm/s | 0.15 N m⁻² | 24 cm/s |
| fine sand | 200 µm | 15 mm/s | 0.18 N m⁻² | 26 cm/s |
| medium sand | 500 µm | 53 mm/s | 0.26 N m⁻² | 32 cm/s |

**Mud** is clay and fine silt that sticks together in **flocs**, loose lumps with much water inside. A floc sinks much faster than its single grains, so do not use the size of a clay grain in a law. Give a measured speed as `w_sink`:

- Models of estuaries usually take a fixed speed of 0.5 to 5 mm/s (Soulsby et al. 2013).
- Flocs in glacial meltwater can be far slower: below 0.012 mm/s in six of seven samples of Markussen et al. (2016). That is the speed of one quartz grain of about 5 µm.
- `law: maggi2013` computes the speed of a floc, but it needs the size and the inner structure of the floc.

## 3. Critical stress

**Clean sand and silt.** KELP has the curve of Soulsby and Whitehouse (1997):

```python
from kelp.modules.buoyancy import critical_stress_soulsby_whitehouse1997
critical_stress_soulsby_whitehouse1997(2.0e-4, 2650.0)     # diameter m, density kg m-3 -> 0.176 N m-2
```

**Mud.** There is no formula for it in KELP. Mud that sticks together holds longer than the curve says, and how much longer depends on its water content, its age and the life in it. Published values usually lie between 0.1 and 5 N m⁻² and can lie outside (Winterwerp et al. 2012). On beds of the Finnish Archipelago the means were 0.49 N m⁻² for mud, 1.02 for mixed beds and 1.56 for sand (Björkqvist et al. 2026): real sand, too, can hold far better than clean sand. The owner of the experiment decides on the value, best from a measurement at the place. Without one, run a low and a high value that lie a factor of ten apart, and report both.

One number holds for all grains. For one value per grain write `critical_stress: {source: seed_column, column: 8}`.

**Drag coefficient.** The stress of the current is `1025 · drag_coefficient · speed²`, with the speed in the lowest wet layer of the ocean model (also with `mode.uv_vertical: linear`; on FESOM 1.4, where currents sit on the levels, the speed of the last wet level of each column). Take the coefficient of the ocean model when it is known; 0.0025 is a common value and the default. `kelp info` prints the threshold as a current. Compare this number with the currents near the bed in your data before you start a long run: when they never reach it, no grain is ever lifted by the current alone. Waves (§5) lift grains in slower water too, also in still water.

**Roughness, on layers that follow the bottom (FESOM-C, FVCOM, ROMS, CROCO).** There the lowest layer is thin in shallow water and thick in deep water: its middle lies 5 cm above the bed in one place and metres above it in another. The same current means a much larger stress close to the bed than high above it, so one drag coefficient cannot fit the whole mesh. Give the roughness length of the bed instead (`resuspend.roughness`, m). KELP then assumes the logarithmic profile of the current above the bed (Soulsby 1997), `stress = 1025 · (0.4 · speed / ln(1 + z_b / roughness))²`, where `z_b` is half the thickness of the lowest layer at the grain, with the water level of the moment. On these layers one of the two keys must be given; there is no default. On sigma layers with one level table (FESOM-C, uniform FVCOM) the lowest layer is one share of the depth for the whole mesh; on FVCOM with levels that differ from node to node it varies from node to node (blended in the triangle at the grain), and on ROMS and CROCO every cell has its own. On all other meshes only `drag_coefficient` runs in this version.

| Bed (Whitehouse and Chesher 1994, table 1, after Soulsby 1990) | `roughness` | The drag coefficient at `z_b` = 5 cm | at 50 cm | at 2 m |
|---|---|---|---|---|
| mud | 2.0e-4 m | 0.0052 | 0.0026 | 0.0019 |
| flat sand | 4.0e-4 m | 0.0068 | 0.0031 | 0.0022 |
| rippled sand | 6.0e-3 m | 0.032 | 0.0081 | 0.0047 |

- A grain feels only the friction on the grains of the bed, the skin friction, and the curve of the critical stress above holds for this part (Soulsby 1997). The value of a rippled bed contains the resistance of the ripples as a whole, which lifts no grain. So take the value of a flat bed also where there are ripples, unless you have a reason not to.
- The profile holds for a few metres above the bed (Dalyander et al. 2012). KELP warns when `z_b` is above 5 m at the median depth of the mesh (on ROMS: in the median cell; on FVCOM with levels that differ from node to node: in the median node): the stress is then uncertain, too large or too small.
- The result hangs on this number as much as on `rate` and `height` (§4). On tidal flats a roughness of 1e-2 m in place of 2e-4 m lifted grains 150 times more often. Compare the stress with that of the ocean model where its files hold one (FVCOM: `tauc`, [fvcom.md](fvcom.md) §6), and show the result for a range of the roughness.
- `kelp info` prints the threshold as a current, the drag coefficient and `z_b` at the median depth. On ROMS it prints them for the median cell, with the range over the cells of the mesh (where the thickness varies across cells); on FVCOM with levels that differ from node to node it prints them for the median node, with the range over the wet nodes. It warns when `roughness` is above 0.03 m: the value is then most likely in millimetres.
- FESOM-C takes its own lowest layer to be at least its smallest water depth thick when it computes the friction at the bed. In very shallow water its stress is therefore smaller than the one here. To follow the ocean model with one number, give `drag_coefficient`.
- On sigma layers (FESOM-C, FVCOM), where the water is no deeper than `numerics.Dmin`, the bed counts as dry and no grain is lifted, with either key. Set `numerics.Dmin` and `numerics.z0b_min` to the values of the ocean model's own namelist (`Dmin`, `z0b_min`). KELP's defaults are 0.5 m and 0.1 m: in 0.4 m of water with a strong current nothing is lifted with them. `kelp info` names the depth; the log does not say during the run that the bed fell dry. A grain on a dry bed is written at `z = Dmin - z0b_min`, also where the file has less water than that.
- On sigma layers (FESOM-C, FVCOM), set `numerics.w_interp: barycentric`. It gives the depth of the water at the grain exactly as the mesh has it. The default `leastsq` lays a plane through the nodes around the grain: grains then rest up to half a metre above or below the bed of the mesh where it is 6 m deep, and about a metre on a tidal flat. `nearest` and `idw` miss the bed by similar amounts. KELP warns with all three.
- On sigma layers (FESOM-C, FVCOM), the stress on a tidal flat comes out too small. The speed near the bed is an average over the cells around the grain (always the least-squares plane, also with `uv_interp: barycentric`), and dry cells enter it with the speed zero that the ocean model writes there. In a run over one day on a flat with narrow channels silt was lifted 0.1 times per grain; with the speed of the cell itself it would have been 6 times. Away from dry cells the number of lifts agreed with the formula within 4 %. So do not draw conclusions on flats that fall dry.

## 4. `rate` and `height`

Both must be given, and neither can be taken from a table. They are free parameters.

- `rate` (s⁻¹) is the rate at which grains leave the bed at twice the critical stress: a grain at rest leaves within the time `t` with the chance `1 - exp(-rate · t)`. The rate grows with the excess stress (Partheniades 1965), and below the critical stress it is zero. With `1.0e-3` and twice the critical stress, 6 % of the resting grains leave in one minute and 97 % in one hour.
- `height` (m) is how far up a lifted grain can start. The height is drawn evenly between the bed and this value. It stands for the bursts near the bed that the ocean model does not show. Keep it well below the depth of the water: a grain that would start above the surface starts at the surface. With 1 m in 0.8 m of water a fifth of the lifted grains starts at the surface itself; with 0.25 m none starts higher than 0.25 m above the bed.

Start with `rate: 1.0e-3` and `height: 1.0`. Then repeat the run with a `rate` ten times smaller and ten times larger, and with a `height` three times smaller and three times larger. Report the spread of the result, and draw only conclusions that hold for all of these runs.

## 5. Waves

In shallow water waves often lift more than the current. The block `resuspend.waves` takes them from an entry of `data.aux_streams` ([aux_streams.md](aux_streams.md)):

- `hs`, the significant wave height in m, and the period in s are read. `period_kind` names the period: `tm02` (zero-crossing period, the default) or `tp` (peak period, which is divided by 1.28).
- `grain_diameter` (m) is the size of the grains that make the bed rough. It is needed, and it can be a seed column. On a bed of mud any value up to 63 µm gives the same stress, because such a bed is smooth to the waves; coarser grains make it larger.
- Look at the name of the period in the file (`ncdump -h`). `sea_surface_wave_period_at_variance_spectral_density_maximum` (often `VTPK`, `pp1d`) is the peak period: `tp`. Read as `tm02` it makes the stress too large, for waves of 1.5 m and 6 s by 5 to 15 % at 5 m (more over mud than over sand) and nearly twice at 30 m. KELP does not compare the name with `period_kind`.
- The file must cover the whole run. For a long run on a short record set `time.on_exhausted: cycle`: the waves then repeat together with the currents ([aux_streams/repeating.md](aux_streams/repeating.md)). Take whole tidal periods, two weeks for example, so that the tide goes on smoothly.

Where the height or the period is missing, or the period is 0, the current acts alone. `buoyancy_n_no_waves` counts these steps for each particle, and the log gives the sum. A wave height of 0 with a valid period is a calm sea and is not counted. When many steps are counted, the wave file does not cover the coast: say so in the result. Steps under an ice shelf are counted too: there are no waves there, the current alone lifts ([vertical/ice_shelves.md](vertical/ice_shelves.md) §6.5).

The effect falls fast with depth. Over sand of 0.2 mm (critical stress 0.18 N m⁻²) waves of 1 m and 4 s give 0.50, 0.20 and 0.06 N m⁻² at 5, 10 and 20 m. `kelp info` prints the depth below which a wave of 1 m and 5 s alone lifts nothing.

## 6. Records and time step

- **Currents:** use hourly records in tidal seas. The stress grows with the square of the speed, and a daily mean loses the peaks of the tide, so that far too few grains are lifted. KELP warns when the records of the current or the waves are more than 3 h apart, and the run goes on. For a FESOM2 run without tides, or with daily means, [`modules.tides`](tides.md) adds the tide of an atlas to the stress at every step; the warning comes all the same, for the rest of the current.
- **Time step against `height`:** choose `dt` so that a grain falls at most a third of `height` in one step (`w_sink · dt ≤ height / 3`). For a `height` of 1 m this is 20 s for sand of 0.2 mm (15 mm/s) and 180 s for silt of 63 µm (1.8 mm/s). With longer steps the time in the water comes out too short. KELP warns from half of `height` on and names a step that is short enough (not with `law`). The numbers for sand of 0.2 mm, a current of 0.6 m/s and a `height` of 1 m, as the mean speed at which all grains move, with the hand calculation in the last row:

  | `dt` | fall in a step | `az_const` 0.01 m²/s | without mixing |
  |---|---|---|---|
  | 60 s | 0.9 m | 0.121 m/s | 0.068 m/s |
  | 20 s | 0.3 m | 0.141 m/s | 0.073 m/s |
  | 5 s | 0.075 m | 0.147 m/s | 0.074 m/s |
  | by hand | | 0.149 m/s | 0.074 m/s |

- **Time step against the rest on the bed:** a grain is never lifted in the step in which it settles. Where the stress is several times the critical stress, a grain rests for only a few steps, and its time in the water comes out too short, also with the step chosen above: by about a tenth when a grain has a chance of 0.2 to be lifted in a step at rest, by up to a half when it is lifted almost at once. The end of the run counts the lifts that came in the first step at rest and warns above 30 %, with the largest error this can make. Then take a smaller `dt` and compare with half the step.
- **Profiles near the bed:** with the step chosen above too many grains are close to the bed. In 10 m of water with grains of 2 mm/s, a `height` of 1 m and `dt` a third of `height`, the lowest metre held 14 to 18 % too many, and a shorter `az_dt_sub_max` did not cure it. With a `dt` in which a grain falls a twentieth of `height` the error was 1 %. Use such a `dt` where the grains near the bed are the result.
- **Sub-steps of the mixing:** sinking and mixing follow each other in every sub-step of the kick (`numerics.diffusion.az_dt_sub_max`; unset, a sub-step is at most 300 s long with a field `var_az`, and with a constant `az_const` there is one per step). Where a grain falls through a good part of a layer in one sub-step, the thin layers come out wrong. On layers that follow the bottom (FESOM-C, FVCOM, ROMS) they get as thin as the water.
  - At the bed they hold too many grains. With 2 mm/s in 2 m of water and ten even layers of 0.2 m, the lowest tenth held 1.9 times the right number with 60 s (0.6 of a layer), 1.3 times with 20 s (a fifth) and the right number with 5 s (a twentieth). In 20 m of water 60 s gave 1.1 times.
  - At the surface they hold too few, in deeper water too. In 10 m with the default sub-step a top layer of 1 m held 0.76 and one of 0.5 m held 0.47 of the right number, and 0.82 with a fifth of a layer per sub-step. Mind this when you compare with the turbidity a satellite sees.
  - Choose `az_dt_sub_max` so that a grain falls no more than a fifth of the thinnest layer in one sub-step, and a twentieth where the grains near the bed or the surface are the result.
- **Layers:** a second warning says that a grain crosses a large part of a layer in one step. It is often stricter than needed. Test with half the step ([running.md](running.md), "Time step").

## 7. Reading the result

- `z` is the depth below the surface of the water. On sigma layers (FESOM-C, FVCOM) and on output with moving layers (NEMO, MITgcm, Oceananigans, MOM6, ROMS) this is the surface of the moment, so the `z` of a grain at rest goes up and down with the tide although the grain does not move. Sampled variables (`mode.sample_vars`) have no value while a grain rests, the water level included: for a fixed height take the water level from the output of the ocean model at the place of the grain and subtract it from `z`.
- With `var_az`, `kelp info` prints the median and the largest value of the field in the first record, and warns when it is too small to hold a grain in the water (the warning not with `law`, whose speed is not known before the run: compare the printed value with the speed yourself).
- `status` is 7 (`SETTLED`) for a grain at rest and 1 (`ALIVE`) for one in the water. A lifted grain has status 1 again.
- `buoyancy_n_lifts` holds how often each grain was lifted. The log gives the sum and the number of grains that were never lifted. When nothing was lifted, compare the printed threshold with the currents, and check the unit of the critical stress (N m⁻²).
- A grain that falls back within the step in which it left the bed stays at rest and is not counted, so the number of lifts grows when `dt` gets shorter. Compare it only between runs with the same `dt`.
- In the record of a lift `vel_u`, `vel_v` and `vel_w` are missing values. The grain moves from the next step on.
- With `time.max_age_days` a grain at rest expires at its age, as one in the water does.

In the statistics of a run (`statistics:`, [statistics.md](statistics.md)):

| Question | Item |
|---|---|
| How many are in the water and at rest, over days or months | `budget` by window; for the changes within a tide use the trajectories |
| Where grains came to rest and where they were lifted | `failures` by cell: the transitions `alive_to_settled` and `settled_to_alive` |
| How many grains pass a depth, up and down | `face_transports` with `faces: [down]` (net), `horizon_crossings` by `direction`: a lift counts as a way up |
| Where grains lie at the end | `end_record: true`: `end_status` `settled` with `end_lon`, `end_lat`; `resuspensions` counts the lifts |

A grain can settle many times, so `alive_to_settled` counts arrivals, not grains. For the final deposit use `end_record`. The items `regions`, `age_moments`, `along_path`, `pair_separation`, `field_events` and `field_excursions` are refused in a run with settling grains.

## 8. Limits

- Waves change only the stress on the bed. The water is not mixed more by them. Their drift is the module `stokes`.
- The direction of the waves is not read. For waves across the current the stress is too large, by a factor of at most 1.41.
- Grains do not clump or break up: with `w_sink` the speed stays the same for the whole run.
- Sand that rolls or hops along the bed is not described. A resting grain does not move. On z-level meshes settling and lift-off use the bed of the grain's cell, and a step of the bed is a wall along which a moving grain goes or waits ([vertical/bounds.md](vertical/bounds.md) §4).
- The stock of the bed has no limit, and grains neither bury each other nor protect each other.
- The sea bed does not change, neither its height nor its roughness. The depth of the water above it changes with the tide only on output with moving layers (NEMO, [nemo/moving_layers.md](nemo/moving_layers.md), MITgcm, [mitgcm/moving_layers.md](mitgcm/moving_layers.md), Oceananigans, [oceananigans.md](oceananigans.md), MOM6, [mom6.md](mom6.md), and ROMS, [roms.md](roms.md)) and on sigma layers (FESOM-C, FVCOM); elsewhere the waves act on the depth at rest, which matters where the tide is a large part of the depth.
- Next to cells that fall dry the stress is too small, because their zero speed enters the average (§3).
- Meshes with z-levels (FESOM2, FESOM 1.4, HEALPix with `healpix_geometry: dual`), meshes with the velocity on the cell sides (NEMO with `nemo_grid: cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS, `lonlat_centre`) and sigma layers (FESOM-C, FVCOM) only. 2-D and backward runs are refused, and so are `data.eddy_velocity`, `integrator: rk45`, `temporal_reconstruction: pchip` and a `mode.max_levels` that leaves out the lowest layer of a wet column. Waves are refused with `mesh.nemo_partial_cells: porous`: the depth in a partial cell is then counted on the whole layer and is not the depth of the water.

## 9. References

- Björkqvist, J.-V., Savela, M., Pettersson, H., Alari, V., & Norkko, A. (2026). Wave-induced sediment resuspension potential in the Finnish Archipelago, Baltic Sea: integrating field measurements with large-scale numerical model simulations. *Ocean Science*, 22, 2123-2141. https://doi.org/10.5194/os-22-2123-2026
- Cheng (1997), Zhiyao et al. (2008), Maggi (2013): [buoyancy.md](buoyancy.md) §9.
- Dalyander, P. S., Butman, B., Sherwood, C. R., & Signell, R. P. (2012). *Documentation of the U.S. Geological Survey sea floor stress and sediment mobility database*. U.S. Geological Survey Open-File Report 2012-1137. https://doi.org/10.3133/ofr20121137
- Markussen, T. N., Elberling, B., Winter, C., & Andersen, T. J. (2016). Flocculated meltwater particles control Arctic land-sea fluxes of labile iron. *Scientific Reports*, 6, 24033. https://doi.org/10.1038/srep24033
- Partheniades, E. (1965). Erosion and deposition of cohesive soils. *Journal of the Hydraulics Division, ASCE*, 91(1), 105-139.
- Soulsby, R. L. (1997). *Dynamics of Marine Sands*. Thomas Telford, London.
- Soulsby (1995, 1997, 2006) for the stress of waves: [configuration/module_buoyancy.md](configuration/module_buoyancy.md) §8.1.
- Soulsby, R. L., & Whitehouse, R. J. S. (1997). Threshold of sediment motion in coastal environments. *Proceedings of Pacific Coasts and Ports '97*, Christchurch, 149-154.
- Soulsby, R. L., Manning, A. J., Spearman, J., & Whitehouse, R. J. S. (2013). Settling velocity and mass settling flux of flocculated estuarine sediments. *Marine Geology*, 339, 1-12. https://doi.org/10.1016/j.margeo.2013.04.006
- Whitehouse, R. J. S., & Chesher, T. J. (1994). *Seabed roughness in tidal flows. A review of existing measurements*. Report SR 360, HR Wallingford.
- Winterwerp, J. C., van Kesteren, W. G. M., van Prooijen, B., & Jacobs, W. (2012). A conceptual framework for shear flow-induced erosion of soft cohesive sediment beds. *Journal of Geophysical Research: Oceans*, 117, C10020. https://doi.org/10.1029/2012JC008072
