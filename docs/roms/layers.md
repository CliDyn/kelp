# ROMS and CROCO: layers that follow the bottom and the tide

> **Covers:** how the layers move, what a depth in metres means, seeds in shallow water, cells that fall dry, how the vertical velocity is made and why `w` of the files is not used, 2-D runs.
> **Does not cover:** what changes in the statistics and the output with moving layers ([nemo/moving_layers.md](../nemo/moving_layers.md) §4a).
> **Index of the guide:** [roms.md](../roms.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/roms/_grid.py:Layers`, `src/kelp/readers/roms/reader.py:RomsReader`, `src/kelp/core/side_grid.py:TerrainSides`, `src/kelp/readers/_sides.py:vertical_velocity`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 4. Layers, depth and vertical velocity

### The layers move, always

In a 3-D run all layers of a column are stretched by one factor when the sea surface moves:

`J = 1 + zeta / h`

`h` is the depth at rest. This is what the model does itself, with both values of `Vtransform` (Shchepetkin and McWilliams, 2005). There is no key for it and it cannot be switched
off, so `zeta` must be in the files. `kelp info` prints the smallest and largest `J` in up to six records:

```
moving layers: J from 0.50905 to 1.36389 (6 of 24 records), ...
```

A value far below 1 belongs to shallow water at low tide. Here it is a cell of 4 m.

### What depth means

**Every depth in metres counts from the sea surface of that moment, positive down**: in the seeds, in the output variable `z`, in the statistics and in the physics modules.
The bed lies at `h + zeta`, not at `h`.

- A particle that only drifts keeps its place among the layers. Its `z` rises and falls with the tide.
- **A seed at depth 0 stays at depth 0** without mixing or a physics module, because nothing flows through the surface. In Hood Canal such a 3-D run lay 24 m (median) from the 2-D run after 12 hours.
- When it drifts over a slope, its `z` changes too, because the layers follow the bottom. The change comes in small steps from cell to cell.
- To get the height above the zero of the model, take `zeta - z` with `zeta` of the cell at that time. `zeta` can be sampled along the track (`mode.sample_vars`).
- To know the layer of a particle, divide `z` by `J` and compare with the depths at rest.

### Seeds

- **A seed at a depth between `h + zeta` and `h` lies below the bed at low water.** It does not move, and it does not come back into the water by itself when the tide rises. Take
  `h + zeta` of the record at the release as the largest depth, as the script in [hood_canal.md](hood_canal.md) §3 does.
- **A release at a given depth, or 1 m above the bed**: ask KELP for the bed of the cell at the time of the release. `mesh.depth` is not the way: it belongs to the corners of the cells and is the deepest
  of the cells around, at rest.

  ```python
  from kelp.statistics import FlowSampler

  with FlowSampler("config.yaml") as flow:      # needs numerics.dt and time.start_date
      bed = flow.bed_depth(lon, lat)            # m below the moving surface at the start; 0 on land, NaN outside
  keep, depth = bed > 100.0, 0 * bed + 100.0    # all at 100 m, where the water is deep enough
  keep, depth = bed > 1.0, bed - 1.0            # or: all 1 m above the bed
  np.savetxt("seeds.dat", np.c_[lon, lat, depth][keep], fmt="%.8f %.8f %.3f")
  ```

  For a later pulse give `release_sec`, the seconds after the start, to `bed_depth`. In Hood Canal, in circles of 1 km around three places, no seed of these two kinds lay below the floor.
- `kelp info` and `kelp run` count the seeds below the bed with the sea surface of the first record of the run. The warning says how many of them would be in the water
  with the surface at rest. Later pulses start at another water level and are not looked at.
- With a physics module that moves particles up or down, or with diffusion, such a particle is put onto the bed and goes on from there.

### Cells that fall dry

Runs made with `WET_DRY` (tidal flats, marshes) are read in 2-D and 3-D. The reader knows them by `wetdry_mask_rho` (in the grid file, the files of the speeds or those of `data.ncinput_scalars`) or by `CPP_options`; `kelp info` then says `cells can fall dry` in the line `mesh layout:`.
There is nothing to set.

- **What the model does, the tracks do too.** The model keeps a thin film of water (`Dcrit`, for example 10 cm) in a dry cell and lets no water out of it. A particle in such a cell waits, almost at rest, and goes on when
  the water returns. In 3-D it keeps its place among the layers, now very thin.
- **Ground above the zero of the model.** `h` is negative there. The depth at rest is then no water depth, and KELP measures against 1 m where `h` is less. So `J` in the line `moving layers:` is `(h + zeta) / max(h, 1 m)`.
  Depths of seeds and tracks count from the moving surface as everywhere.
- **Averages.** Where a cell was dry the whole time, `zeta` may be missing or lie below the ground. KELP takes a film of 1 cm there.
- **Which particles lie dry?** Without beaching they stay `alive`. To mark them, let KELP strand them while the cell is dry, with the mask the reader makes (`dry_rho` is 1 where `wetdry_mask_rho` is 0):

  ```yaml
  numerics:
    beaching:
      enabled: true
      criteria: [on_failure, depth]
      dry_mask_var: dry_rho       # made by the reader
      resuspension: auto          # free again when the water returns
      min_wet_steps: 1
  ```

  They then have the status `beached` until the water is back ([beaching.md](../beaching.md) §6). Wind and random steps do not move a stranded particle; without beaching they move one in a dry cell.
- **Seeds**: `FlowSampler.bed_depth` gives the film of a cell that is dry at the start, so ask for a depth of some decimetres to leave these cells out.
- **Time step**: cells of a marsh model are small, and the flow in narrow creeks is fast. Look at the warning on `numerics.dt`.

The comparison on a real marsh is in [validation.md](validation.md) §10.

### Vertical velocity

KELP computes the flow through the layers from the flow through the sides of each cell, as the model does for its own tracers. It is zero at the sea surface and at the bed.

**`w` of the files is another quantity.** It is the full vertical speed in metres per second. It holds the motion along the sloping layers and the rise and fall of the surface. KELP has both already,
because the layers of the particle do them. With `w` of the files they would count twice. In four records of Hood Canal that error is 44 to 81 % of `w` (rms, all cells). So `data.ncinput_w`, `mode.var_w`
and `mode.w_source: file` are refused. `mode.w_source: zero` is allowed: then the water does not flow through the layers.

The way back was checked too: the computed flow plus the motion of the layers gives `w` of the files to 1 to 3 % ([validation.md](validation.md) §10).

The output variable `vel_w` is the flow through the layers, positive down. It is not `dz/dt` of the particle.

### Speeds between the centres of the layers

By default `u` and `v` are constant within a layer. `mode.uv_vertical: linear` draws straight lines between the centres of the layers ([vertical/uv_in_depth.md](../vertical/uv_in_depth.md) §2.1 says when to
take which). It is refused together with `windage`, `stokes` and `oil`. It was not compared on real ROMS files.

### 2-D runs

With `mode.Fdrift2D: true` a run takes the top layer and stays in it. Nothing about the layers is read, so `zeta`, `Vtransform` and `Cs_w` may be missing, and
output with cells that fall dry is read as in 3-D. `mode.sigma_layer` and `mode.sigma_mean` are refused, `sigma_layer: 0` too: layer 0 of the files is the one at the bed.

**Reference**

- Shchepetkin, A. F., & McWilliams, J. C. (2005). The regional oceanic modeling system (ROMS): a split-explicit, free-surface, topography-following-coordinate
  oceanic model. *Ocean Modelling*, 9(4), 347-404. https://doi.org/10.1016/j.ocemod.2004.08.002
