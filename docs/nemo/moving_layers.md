# NEMO: layers that move with the sea surface

> **Covers:** 3-D C-grid runs on output whose layer thickness `e3t` changes in time (z\*, "vvl"): what KELP does, what depth means, the two options, the thickness of the cell sides per NEMO version, messages, limits, cost.
> **Does not cover:** the numerics inside the step ([dev/numerics/side_velocity.md](../dev/numerics/side_velocity.md)), the comparison with model output ([validation.md](validation.md) §7).
> **Index of the guide:** [nemo.md](../nemo.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/nemo/reader.py:_decide_moving_layers`, `src/kelp/readers/_sides.py:cell_stretch`, `src/kelp/readers/_sides.py:side_stretch`, `src/kelp/readers/_sides.py:close_surface`, `src/kelp/numerics/side_velocity.py:side_step_3d`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 4a. Moving layers

**What to do.** Keep `e3t` in the `grid_T` files, and `e3u`, `e3v` in the `grid_U` and `grid_V` files. KELP then moves the
layers by itself. Without `e3u` and `e3v`, set `mesh.nemo_side_thickness` from the table below. Read the line
`moving layers:` that `kelp info` prints.

### What moves

In most NEMO setups the layers become thicker when the sea surface rises and thinner when it falls. The **stretch** `J` of a
column is its thickness now divided by its thickness at rest:

`J = (sum of e3t over the wet levels) / H0 = (H0 + eta) / H0`

`H0` is the depth of the sea floor at rest, partial bottom cell included, and `eta` the elevation of the surface. KELP uses
one `J` per column and record. All layers of a column are stretched by it: that is the z\* coordinate.

- **Transport.** The velocity of a side is multiplied by the thickness of that side now over its thickness at rest. The
  flux through each side is then that of the model.
- **Vertical flow.** W comes from the continuity of these fluxes. What only lifts and lowers the layers is taken out. The
  rest is the flow *through* the moving layers. It is exactly zero at the surface and at the floor.
- **Between records.** Fluxes and `J` are blended linearly in time, at every stage of the integrator.

Without moving layers the reader keeps the layers at rest, and the transports are wrong by about `eta / H0`: a few percent on a
shelf with tides, more in shallow water, very little in the open ocean.

### What depth means

**Every depth in metres is the depth below the moving surface**: in the seeds, in the output variable `z`, in `depth_bins`, for
the physics modules. The sea floor lies at `J * H0`.

- A particle that stays in its layer keeps its share of the column. Its `z` rises and falls with the tide.
- A seed depth is measured from the surface at the instant of release.
- KELP counts the seeds below the floor with the sea surface of the first record of the run. Where the surface stands low in that
  record, the warning says how many of them would lie in the water with the layers at rest.
- A seed placed below the floor at a low surface stays at rest and keeps its share of the column. It does not come back
  into the water by itself. A physics module or a diffusion kick puts it onto the bed ([vertical/bounds.md](../vertical/bounds.md) §4).

### The two options

| Key (`mesh:`) | Values | Meaning |
|---|---|---|
| `moving_layers` | `auto` (default) | the layers move when `e3t` of the `grid_T` files changes in time |
| | `off` | layers at rest, whatever the files hold |
| `nemo_side_thickness` | `layer` (default), `column` | how thick a side is when the files have no `e3u` and `e3v` |

Both are options of 3-D runs with `mesh.nemo_grid: cgrid`. A 2-D run never moves its layers.

`auto` looks at up to six records of `e3t`: the first, the last, two in the middle, and those at a third and a fifth of the file.
The layers move when `J` differs from 1 by more than 0.0001 anywhere in them. The decision holds for the whole run, and the run
prints it (`moving layers: J from ... to ...`, or `moving layers: at rest`). The variable must be named `e3t`, have a time axis and lie in the
files of `data.ncinput`; `data.ncinput_scalars` is not searched for it. A run whose surface is exactly at rest in all six records and moves only
between them is taken as at rest: compare the printed line with what you know of the model.

### How thick a side is

The thickness of a side is needed for the flux through it. There are three sources:

1. **`files`**: `e3u` and `e3v` of the `grid_U` and `grid_V` files. KELP takes them when both are there. This is the best source.
2. **`layer`**: the change of thickness of a side is the mean over the same level of its two cells, weighted by their areas.
3. **`column`**: the change of the whole column is averaged over the two cells and shared out over the levels of the side in
   proportion to their thickness at rest.

The two rules agree over a flat bottom. They differ where the two cells have different depths. Take the rule of the model
version that made the output:

| NEMO version | What the source does | `nemo_side_thickness` |
|---|---|---|
| 3.6, 4.0, 4.0.2 to 4.0.6 | `domvvl.F90`, routine `dom_vvl_interpol`: mean of the change of the same level | `layer` |
| 4.0.7 and 4.2 without `key_qco` | the same routine, chosen by `nn_vvl_interp` in the namelist `nam_vvl`; the reference namelist sets 2 | 0: `layer`; 2: `column` |
| 4.2 with `key_qco` | `domqco.F90`: one factor per side from the mean elevation (`r3u`, `r3v`) | `column` |
| 5.0 | only `domqco.F90` | `column` |

With `nn_vvl_interp = 1` NEMO corrects the lowest level of the `layer` rule. Neither rule of KELP is exactly that: keep `e3u` and
`e3v`. The sources were read at the release tags 3.6, 4.0, 4.0.2 to 4.0.7, 4.2.0, 4.2.2, 4.2.3 and 5.0. A setup may have its
own code: the namelist and the keys of the run decide.

### What KELP prints and warns

```
  moving layers: J from 0.52115 to 1.38272 (6 of 72 records), side thickness: layer rule (surface residual 4.0e-06 m/s; column rule 3.5e-05); J = thickness of the layers over that at rest
```

The **surface residual** compares the flow through the surface, computed from the sides, with the change of `J` between two
records (rms over the cells). The smaller it is, the better the rule fits the model. With `e3u` and `e3v` the line ends
with `side thickness: files`. With one record, or without a readable time, the rules are not compared and the line says so.

| Message | Meaning | What to do |
|---|---|---|
| `no thickness (e3t) in the grid_T files; the layers are taken at rest` | the output has `ssh` but no `e3t` | fine in the open ocean; on a shelf write `e3t` from the model |
| `... the model seems to use that one` | the other rule leaves less than half the residual | set `mesh.nemo_side_thickness` as the message says |
| `... not stretched evenly ...` | in some columns a layer differs by more than 0.1 % from the factor of its column | see the limits below |
| `particles are where the layers are ... thinner than in the records looked at ...` | the sub-steps of the modules were chosen for layers more than 5 % thicker | take a shorter `numerics.dt` |
| `z*/vvl detected. The layers are taken at rest` | `moving_layers: off` on output with moving layers | intended, or remove the key |
| error `wet cells have no thickness above 0 in e3t` | a wet cell without a thickness; the run stops | repair the file, or `moving_layers: off` |

### What changes elsewhere

| Subject | Page |
|---|---|
| Output: comment of `z`, attributes `moving_layers` and `side_thickness`, `vel_w` as flow through the layers | [io_and_time/output_details.md](../io_and_time/output_details.md) §5.4, §5.8 |
| Statistics: `w` is refused; particles cross fixed depth edges with the tide | [statistics/limits.md](../statistics/limits.md) |
| Physics modules: bed, layer thickness, settled grains, icebergs | [cgrid_modules.md](../cgrid_modules.md) §2, §4 |
| Vertical mixing with an `A_z` field | [diffusion.md](../diffusion.md) §7 |

### Limits

- **One factor per column.** Coordinates that stretch the layers of a column differently (z-tilde, `ln_vvl_ztilde`; layer,
  `ln_vvl_layer`) are not reproduced. KELP warns and uses the mean factor of the column.
- **Means over time.** The file holds the mean velocity and the mean thickness. Their product is not the mean transport, which
  leaves a small error with tides. Shorter means make it smaller.
- **A line between two records.** Fluxes and `J` are blended linearly, but a flux that changes linearly moves the surface along a curve. Within an
  interval an even cloud is therefore not exactly even: up to 4 % in a test with a jagged hourly tide, nothing measurable with a smooth one, and it
  does not add up over the tides. The speed of a layer between two records, and with it the stress on the bed, has the same error.
- **`J` and the fluxes are not made consistent.** `J` comes from `e3t`, W from the fluxes. A wrong side rule shows as the
  surface residual, not as a flow through the surface.
- **Areas.** The volume of a layer uses the cell area of the model, the way of a particle within a cell the lengths at its latitude. While a
  layer gets 3 % thicker, an even cloud is therefore off by up to 0.2 % at the rim of a cell of 2 degrees at 77° N and 0.03 % for
  a quarter of a degree. It comes back with the surface.
- **Rain and evaporation** count as motion of the surface. No particle leaves or enters through it.
- **Other models.** The Oceananigans reader moves its layers in the same way, from `eta` ([oceananigans.md](../oceananigans.md) §4), the MOM6 reader from `ssh` ([mom6.md](../mom6.md) §4), and
  the MITgcm reader from `ETAN` when `mesh.moving_layers: rstar` is set ([mitgcm/moving_layers.md](../mitgcm/moving_layers.md) §11).
  In the ROMS reader they always move with `zeta`, on layers that follow the bottom ([roms/layers.md](../roms/layers.md) §4).
  `lonlat_centre` and `icon` keep their layers at rest.

### Cost

A step with moving layers takes about 1.0 to 1.1 times as long as a step at rest (100 000 particles, RK4, 4 threads; mesh of
200 x 250 cells: 98 to 101 ms at rest, 105 to 108 ms moving). Each record needs `e3t` besides u and v, so 1.5 times as much is
read, and 2.5 times with `e3u` and `e3v`. With few particles and short records the reading decides: in a run with 20 000
particles on 150 x 150 x 40 cells, hourly records and a step of 300 s, a step took about twice as long. Both were timed on shared machines, so take them as rough numbers.
