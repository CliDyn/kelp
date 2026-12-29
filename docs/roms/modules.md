# ROMS and CROCO: physics modules

> **Covers:** which physics modules run on ROMS output in 2-D and 3-D, what they take as bed and layer, a sinking grain as an example.
> **Does not cover:** the modules themselves ([cgrid_modules.md](../cgrid_modules.md) and the guide of each module).
> **Index of the guide:** [roms.md](../roms.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/engine/capabilities.py`, `src/kelp/core/side_grid.py:TerrainSides`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 7. Physics modules

### Which run

| Module | 3-D | Note |
|---|---|---|
| `buoyancy` (a given speed or a settling law) | yes | run on real files, see below; with `resuspend` (lift off the bed) also run on real files, without waves |
| `dvm`, `bgc_traits` | yes | run on real files, see [validation.md](validation.md) §10 |
| `biofouling`, `regulated_sinking` | yes | tested on synthetic files |
| `windage`, `oil`, `stokes` | yes | `windage` and `oil` run on real files, `stokes` tested on synthetic files; wind and waves come from files on a regular longitude-latitude grid (`reader: cf_latlon`) or on HEALPix (`reader: healpix`, [aux_streams.md](../aux_streams.md)) |
| beaching (`numerics.beaching`, `criteria: [on_failure]`) | yes | with `depth` and `dry_mask_var: dry_rho` also in cells that fall dry ([layers.md](layers.md) §4); `use_eta` and `zone_depth` are refused |
| `iceberg` | yes | means over the draft from the layers of the cell; without the sea ice of the model (`lock: false`, no `ice_stream`) |
| `sea_ice` | **no** | the reader gives no stream of the sea ice of the model |

In 2-D the modules follow the general table for C-grids ([cgrid_modules.md](../cgrid_modules.md) §1), without `sea_ice`. An iceberg with the settings for surface output is accepted
there. It takes the depth at rest for the bed, without `zeta`; for bergs that may run aground take a 3-D run.

**`z_entrain` must be given.** This concerns `sea_ice` with `mode: two_state` on layers that follow the bottom, for a reader that has a stream of the ice. The default is the thickness of
the top layer, and this differs from cell to cell here. The run is refused without the key. With `mesh.type: roms` you do not get that far, because the ice is not read.

### What a module sees

- **Bed**: the bed of the moment, `h + zeta` of the cell, less 1 mm. A settled grain stays on it, so its `z` rises and falls with the tide while `lon` and `lat` stand still.
- **Layer**: the layer the particle is in, with its thickness of the moment. The lowest layer covers the whole bed. There is no wall below the floor of the next cell. The lift off the bed takes the current of the lowest layer and half its thickness at the end of the step.
- **Draft of an iceberg**: current, temperature and salinity are averaged over the layers of the cell down to the draft, with their thickness of the moment. The berg is aground while its draft is larger than `h + zeta` of the cell, and floats again with
  the tide.
- **`temp`, `salt` and others**: from the cell of the particle, linear in depth. `salt` of ROMS is practical salinity and `temp` potential temperature, so
  `data.ts_convention` keeps its default `eos80`.
- The line `modules.buoyancy: ... particle-steps with |w_sink|*dt above 0.5 of the layer` counts steps in very thin layers. They are thin in shallow water (5 cm in Hood Canal at low water).
  In the example below these were 147 of 2.8 million steps, which is no reason to change the time step.

### Wind and light from the files of the model

ROMS can write its wind (`Uwind`, `Vwind`) and short-wave radiation (`swrad`) into the history file. `reader: cf_latlon` takes them where the grid runs along longitudes and
latitudes; write them to a file of their own with the axes `time`, `lat`, `lon`. On a turned or curved grid put them on a regular grid first, and turn the wind to east and north.
The model may leave these fields empty on land. A particle beside the coast then has no wind and is stopped (`outside`; the run prints `particles were stopped at a place where the
stream has no value`). Fill the land with the nearest value over water before the run.

### Example: silt that settles

Grains of quartz with a diameter of 0.06 mm sink by the law of Dietrich (1982) with temperature and salinity of the water around them, and they are mixed by `AKs`. Add this to `examples/config_roms.yaml`:

```yaml
modules:
  buoyancy:
    law: dietrich1982
    temp_var: temp
    salt_var: salt
    particle:
      a: {source: constant, value: 6.0e-5}        # the three axes, m; a sphere has equal ones
      b: {source: constant, value: 6.0e-5}
      c: {source: constant, value: 6.0e-5}
      rho_p: {source: constant, value: 2650.0}    # kg/m3
      powers: {source: constant, value: 3.5}      # roundness of natural grains; 6 = a smooth sphere
    surface_outcome: clamp_alive
    bed_outcome: to_settled                       # stays where it lands
```

With 2000 grains released 1 m below the surface at the places of [hood_canal.md](hood_canal.md) §3 the run gave a sinking speed of 2.2 mm/s and this end:

| Water at the release | Grains | Settled after 23 h | Median time to the bed |
|---|---|---|---|
| 20 to 50 m | 615 | 99.7 % | 5 h |
| 50 to 100 m | 680 | 99.6 % | 9 h |
| 100 to 190 m | 705 | 94 % | 16 h |

`Particles at end` was `alive 46, outside (beyond the grid or no data there) 2, settled 1952`. For particles with one known speed use `w_sink: {source: constant, value: 0.001}` (m/s, positive down) in place of `law`
and its keys ([buoyancy.md](../buoyancy.md)).

Without `resuspend` a settled grain does not lift off again. With it the current and the waves lift it ([sediment.md](../sediment.md)); give `resuspend.roughness` (m), because the lowest layer has another thickness in every cell.
