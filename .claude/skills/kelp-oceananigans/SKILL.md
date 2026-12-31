---
name: kelp-oceananigans
description: Use when KELP is to track particles on Oceananigans output (Julia ocean model, NetCDFWriter; LatitudeLongitudeGrid, TripolarGrid, rotated grids) — what the model must write, eta and moving layers (z-star), dates for a clock in seconds, averages against snapshots, open boundaries, comparison with the model's own LagrangianParticles — or when a run with `mesh.type: oceananigans` is refused or warns.
---

# Oceananigans output

The page is **`docs/oceananigans.md`**: what the model writes (§2), keys (§3), moving layers (§4), clock and means (§5), every message and what to do
(§6), differences from the model's own particles (§7), limits (§8). The run setup follows **kelp-run**, the YAML mechanics **kelp-config**.
`numerics.uv_interp` becomes `side` by itself, and w is computed from the flow through the sides.

## Input checklist

Look at the header (`ncdump -h FILE`):

1. **Format and grid**: NetCDF of version 0.96 or later. A `LatitudeLongitudeGrid` has axes with a Greek lambda and phi; a `TripolarGrid`, a rotated or another
   curvilinear grid has the dimensions `i_caa`, `j_aca` and places of two dimensions. All are read, nothing is to be set for the fold; for a tripolar grid
   set `mesh.rotation: fesom2` (an ocean without Greenland: three angles, §3). JLD2, boxes in metres and files of single ranks (`_rank0.nc`) are not read.
2. **`bottom_height` and the side lengths** (names with a Greek Delta): written by default. A model without an immersed boundary has no `bottom_height`
   and is refused.
3. **`u` and `v` on the sides, all layers**, no halos, no `indices`.
4. **Vertical axis `r_aac` or `z_aac`?** With `r_` the layers move with the sea surface, and the files must hold `eta`.
5. **`schedule`** (global attribute): `AveragedTimeInterval` means averages, everything else snapshots.
6. **`start_date`** (global attribute). Without it, ask the user for the date of second 0 (`mesh.time_origin`), or run without dates.

If the output is still to be written, give the user these lines (on a curvilinear grid `eta` needs the form in §2):

```julia
outputs = merge(model.velocities, model.tracers, (; eta = model.free_surface.displacement))
simulation.output_writers[:kelp] = NetCDFWriter(model, outputs;
    filename = "ocean3d.nc", schedule = TimeInterval(1hour),
    global_attributes = Dict("start_date" => "2024-01-01T00:00:00"))
```

## Minimal configuration (3-D)

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
numerics:
  dt: 600.0
  integrator: rk4
  temporal_interp: true
mesh:
  type: oceananigans
  meshpath: ocean3d.nc            # an output file with the grid
  # time_origin: "2024-01-01T00:00:00"   # only without start_date in the file
data:
  ncinput: ocean3d.nc             # or a glob over all parts
  inicloud: seeds.dat             # lon lat depth_m (positive down)
  output_path: tracks.zarr
  time_averaging: instant         # snapshots; mean for AveragedTimeInterval
time:
  start_time_idx: 0
  n_steps: 288
  on_exhausted: stop
```

A complete file: `examples/config_oceananigans.yaml`.

## Traps

- **`eta` is missing with moving layers.** The run warns and takes the layers at rest; transports are off by about `eta / H`. In shallow water write the output
  again with `eta`. It is searched in `data.ncinput` only.
- **Averages are stamped at the end of their window**: `data.time_averaging: mean`. The first record of such a file is a snapshot of the start, not a mean;
  the reader leaves it out and says so. Give all parts of split output, else the first good mean of the later part is left out.
- **Averages shorter than the interval between them** (one day every five days): `mean` is right for them too; the file declares its window.
- **Wall or open boundary?** The file does not say. A side is open when water crosses it in one of up to six records of `mesh.meshpath`.
  Read `walls:` and `open:` in the `mesh layout:` line and compare them with the model setup. A file from a time without flow makes walls, and
  a run is refused at the first record in which water crosses one: give as `mesh.meshpath` a file with that flow; one record is enough.
- **No dates**: `time.start_date`, `data.time_stamp` and forcing from other files need `start_date` or `mesh.time_origin`.
- **Depth** is counted from the moving surface when the layers move.
- **Sampled `T` and `S` are those of the cell of the particle**, in 3-D linear in depth between the centres of its layers, not interpolated from cell to cell.
  Leave `numerics.sample_interp` unset; `nearest` gives the value of the layer, `barycentric` and `idw` only a warning.
- **u, v inside a layer (3-D)**: constant by default. `mode.uv_vertical: linear` (straight lines between the centres of the layers) for tracks near
  the surface and in strong shear, `layer` for transports and volumes (`docs/vertical/uv_in_depth.md` §2.1).
- **TEOS-10** in the model: `data.ts_convention: teos10` for modules and statistics that need the density.
- **Comparison with `LagrangianParticles`**: single tracks differ, because the model interpolates in another way (`docs/oceananigans.md` §7). Set
  `mode.uv_vertical: linear`, which is much closer near the surface, and compare clouds and statistics.
- **Mixing in 3-D**: horizontal `uniform` (equal `kh_zonal`/`kh_meridional`) or `hastings1970` with a cell-centre `var_kh` from `data.ncinput` or `data.ncinput_scalars` (`docs/diffusion/varying_in_3d.md`); vertical `az_const` or `diffusion.var_az` (`κc` or `κᶜ` at `(Center, Center, Face)` on `z_aaf`/`r_aaf`, from `data.ncinput` or `data.ncinput_scalars`; a separate constant background closure is not in it; layer centres refused, viscosities `κu`/`κᵘ`/`ν` warn; `docs/oceananigans.md` §8).
- **Keys that are refused**: `data.ncinput_w`, `mode.var_w`, `mode.w_positive`, `mode.w_source: file`, `mode.sigma_layer`, `mode.sigma_mean`, `mode.max_levels` below the full count in 3-D, `rk45`, `pchip`, diffusion `em`/`m1`, `mesh.crop_bbox`. `mode.w_source: zero` is allowed.
- **Sea ice**: `modules.sea_ice` and the ice options of `oil` and `iceberg` do not run on this mesh.

## Before the run

`kelp info config.yaml`: read `mesh layout:`, `Velocity:`, `moving layers:`, the time range and `Seeds:`. Then follow the launch gate of `kelp-run`.
Its script `w_sign.py` has nothing to check here: w is computed, `mode.w_positive` stays unset. `record0.py` prints the speeds of the first,
middle and last record. Whether the model starts from rest, the user knows: then start the particles after the spin-up.
