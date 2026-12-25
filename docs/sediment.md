# Sediment: sand, silt and mud (`modules.buoyancy` with `resuspend`)

> **Covers:** grains that settle, rest on the bed and are lifted off it again by the current and the waves: what such a run answers, how to choose the settling speed, the critical stress, `rate` and `height`, waves, the records and the time step, how to read the result, limits, references.
> **Does not cover:** every key with its refusals and the formulas (see `configuration/module_buoyancy.md` §8.1), the settling laws (see `buoyancy.md`), plastic on which algae grow (see `biofouling.md`).
> **Code:** `src/kelp/modules/buoyancy.py:resuspend`, `src/kelp/modules/buoyancy.py:resuspend_waves`, `src/kelp/modules/buoyancy.py:Resuspension`, `src/kelp/modules/buoyancy.py:BedWaves`, `src/kelp/modules/buoyancy.py:critical_stress_soulsby_whitehouse1997` (authoritative implementation).
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

A grain sinks with its own speed, comes to rest on the bed, and returns to the water when the water pulls hard enough on the bed. This pull is the **bed stress**, in N m⁻². The stress at which grains begin to leave is the **critical stress**. A complete configuration to copy is `examples/config_sediment.yaml`.

## 1. What a run answers

It answers questions about the paths of grains: where the sand, silt or mud of a river, a dredging site or a slide goes, how far each class of grains gets, where it comes to rest, how often it is lifted again, and which share is still in the water after a month.

It does not answer how much the sea bed grows or is worn away. A particle stands for a grain, not for a layer of the bed, and the bed itself never changes (§8).

The run must be 3-D and forward, with `bed_outcome: to_settled`. It needs the ocean velocity down to the bed and, in nearly every case, vertical mixing (`numerics.diffusion.az_enabled: true`). Without mixing a lifted grain sinks straight back, and KELP warns. The mixing coefficient of the ocean model (`var_az`) can be read on FESOM2 and NEMO; on HEALPix and MITgcm set a constant (`az_const`).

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

**Drag coefficient.** The stress of the current is `1025 · drag_coefficient · speed²`, with the speed in the lowest wet layer of the ocean model. Take the coefficient of the ocean model when it is known; 0.0025 is a common value and the default. `kelp info` prints the threshold as a current. Compare this number with the currents near the bed in your data before you start a long run: when they never reach it, no grain is ever lifted.

## 4. `rate` and `height`

Both must be given, and neither can be taken from a table. They are free parameters.

- `rate` (s⁻¹) is the chance per second that a grain leaves the bed at twice the critical stress. The chance grows with the excess stress (Partheniades 1965), and below the critical stress it is zero. With `1.0e-3` and twice the critical stress, 6 % of the resting grains leave in one minute and 97 % in one hour.
- `height` (m) is how far up a lifted grain can start. The height is drawn evenly between the bed and this value. It stands for the bursts near the bed that the ocean model does not show.

Start with `rate: 1.0e-3` and `height: 1.0`. Then repeat the run with a `rate` ten times smaller and ten times larger, and with a `height` three times smaller and three times larger. Report the spread of the result, and draw only conclusions that hold for all of these runs.

## 5. Waves

In shallow water waves often lift more than the current. The block `resuspend.waves` takes them from an entry of `data.aux_streams` ([aux_streams.md](aux_streams.md)):

- `hs`, the significant wave height in m, and the period in s are read. `period_kind` names the period: `tm02` (zero-crossing period, the default) or `tp` (peak period, which is divided by 1.28).
- `grain_diameter` (m) is the size of the grains that make the bed rough. It is needed, and it can be a seed column. On a bed of mud any value up to 63 µm gives the same stress, because such a bed is smooth to the waves; coarser grains make it larger.
- Look at the name of the period in the file (`ncdump -h`). `sea_surface_wave_period_at_variance_spectral_density_maximum` (often `VTPK`, `pp1d`) is the peak period: `tp`. Read as `tm02` it makes the stress too large, for waves of 1.5 m and 6 s by 5 to 15 % at 5 m (more over mud than over sand) and nearly twice at 30 m. KELP cannot see this mistake.
- The file must cover the whole run. For a long run on a short record set `time.on_exhausted: cycle`: the waves then repeat together with the currents ([aux_streams/repeating.md](aux_streams/repeating.md)). Take whole tidal periods, two weeks for example, so that the tide goes on smoothly.

Where the height or the period is missing, or the period is 0, the current acts alone. `buoyancy_n_no_waves` counts these steps for each particle, and the log gives the sum. A wave height of 0 with a valid period is a calm sea and is not counted. When many steps are counted, the wave file does not cover the coast: say so in the result.

The effect falls fast with depth. Over sand of 0.2 mm (critical stress 0.18 N m⁻²) waves of 1 m and 4 s give 0.50, 0.20 and 0.06 N m⁻² at 5, 10 and 20 m. `kelp info` prints the depth below which a wave of 1 m and 5 s alone lifts nothing.

## 6. Records and time step

- **Currents:** use hourly records in tidal seas. The stress grows with the square of the speed, and a daily mean loses the peaks of the tide, so that far too few grains are lifted. KELP warns when the records of the current or the waves are more than 3 h apart, and the run goes on.
- **Time step against `height`:** choose `dt` so that a grain falls at most a third of `height` in one step (`w_sink · dt ≤ height / 3`). For a `height` of 1 m this is 20 s for sand of 0.2 mm (15 mm/s) and 180 s for silt of 63 µm (1.8 mm/s). With longer steps the time in the water comes out too short. KELP warns from half of `height` on and names a step that is short enough (not with `law`). The numbers for sand of 0.2 mm, a current of 0.6 m/s and a `height` of 1 m, as the mean speed at which all grains move, with the hand calculation in the last row:

  | `dt` | fall in a step | `az_const` 0.01 m²/s | without mixing |
  |---|---|---|---|
  | 60 s | 0.9 m | 0.121 m/s | 0.068 m/s |
  | 20 s | 0.3 m | 0.141 m/s | 0.073 m/s |
  | 5 s | 0.075 m | 0.147 m/s | 0.074 m/s |
  | by hand | | 0.149 m/s | 0.074 m/s |

- **Time step against the rest on the bed:** a grain is never lifted in the step in which it settles. Where the stress is several times the critical stress, a grain rests for only a few steps, and its time in the water comes out too short, also with the step chosen above: by about a tenth when a grain has a chance of 0.2 to be lifted in a step at rest, by up to a half when it is lifted almost at once. The end of the run counts the lifts that came in the first step at rest and warns above 30 %, with the largest error this can make. Then take a smaller `dt` and compare with half the step.
- **Layers:** a second warning says that a grain crosses a large part of a layer in one step. It is often stricter than needed. Test with half the step ([running.md](running.md), "Time step").

## 7. Reading the result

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
- Sand that rolls or hops along the bed is not described. A resting grain does not move.
- The stock of the bed has no limit, and grains neither bury each other nor protect each other.
- The sea bed does not change, neither its height nor its roughness. The depth of the water above it changes with the tide only on NEMO output with moving layers ([nemo/moving_layers.md](nemo/moving_layers.md)); elsewhere the waves act on the depth at rest, which matters where the tide is a large part of the depth.
- Meshes with z-levels (FESOM2, HEALPix with `healpix_geometry: dual`) and C-grids (NEMO with `nemo_grid: cgrid`, MITgcm) only. FESOM-C (sigma layers), FESOM 1.4, 2-D and backward runs are refused, and so are `integrator: rk45` and `temporal_reconstruction: pchip`.

## 9. References

- Björkqvist, J.-V., Savela, M., Pettersson, H., Alari, V., & Norkko, A. (2026). Wave-induced sediment resuspension potential in the Finnish Archipelago, Baltic Sea: integrating field measurements with large-scale numerical model simulations. *Ocean Science*, 22, 2123-2141. https://doi.org/10.5194/os-22-2123-2026
- Cheng (1997), Zhiyao et al. (2008), Maggi (2013): [buoyancy.md](buoyancy.md) §9.
- Markussen, T. N., Elberling, B., Winter, C., & Andersen, T. J. (2016). Flocculated meltwater particles control Arctic land-sea fluxes of labile iron. *Scientific Reports*, 6, 24033. https://doi.org/10.1038/srep24033
- Partheniades, E. (1965). Erosion and deposition of cohesive soils. *Journal of the Hydraulics Division, ASCE*, 91(1), 105-139.
- Soulsby (1995, 1997, 2006) for the stress of waves: [configuration/module_buoyancy.md](configuration/module_buoyancy.md) §8.1.
- Soulsby, R. L., & Whitehouse, R. J. S. (1997). Threshold of sediment motion in coastal environments. *Proceedings of Pacific Coasts and Ports '97*, Christchurch, 149-154.
- Soulsby, R. L., Manning, A. J., Spearman, J., & Whitehouse, R. J. S. (2013). Settling velocity and mass settling flux of flocculated estuarine sediments. *Marine Geology*, 339, 1-12. https://doi.org/10.1016/j.margeo.2013.04.006
- Winterwerp, J. C., van Kesteren, W. G. M., van Prooijen, B., & Jacobs, W. (2012). A conceptual framework for shear flow-induced erosion of soft cohesive sediment beds. *Journal of Geophysical Research: Oceans*, 117, C10020. https://doi.org/10.1029/2012JC008072
