# Spatially varying horizontal diffusivity in 3-D (`hastings1970`)

> **Covers:** `numerics.diffusion.scheme: hastings1970` and `numerics.diffusion.var_kh` in 3-D runs: the acceptance rule, accuracy, long kicks, moving layers, backward runs, density surfaces, per-reader field rules, refusals, real-data checks, and references.
> **Does not cover:** the general random-walk model, spherical kicks, `uniform`, `em`, `m1`, and vertical `A_z` mixing ([diffusion.md](../diffusion.md)), or the full configuration key table ([configuration/diffusion_and_beaching.md](../configuration/diffusion_and_beaching.md) §3.1).
> **Index of the guide:** [diffusion.md](../diffusion.md).
> **Code:** `src/kelp/numerics/varying_kh.py:node_kick`, `src/kelp/numerics/varying_kh.py:cell_kick`, `src/kelp/numerics/diffusion.py:hastings_ratio`, `src/kelp/numerics/diffusion.py:horizontal_kick_accepted`, `src/kelp/numerics/diffusion.py:scan_kh`, `src/kelp/readers/_kh.py:check_kh_source`, `src/kelp/side_checks.py:kick_size_line`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 1. The walk

After the flow of a step, a particle at `x` gets the horizontal kick of size `sqrt(2 K dt)` along each axis (on the great circle, [diffusion.md](../diffusion.md) §2) with the diffusivity `K(x)` of its place, at constant depth. The kick to `y` (at distance `r`) is done with the probability (Hastings, 1970)

$$
\alpha(x, y) = \min\!\left(1,\;\frac{K(x)}{K(y)}\,\exp\!\left(-\frac{r^2}{4\,|\Delta t|}\left(\frac{1}{K(y)} - \frac{1}{K(x)}\right)\right)\right),
$$

and otherwise the particle stays where the flow has left it. No spatial derivative of `K` is needed, and water that is filled evenly stays even at any time step.

A kick is also not done when:

- its end lies on land, outside the mesh, below the sea bed (on z-levels, the bed of the cell, [vertical/bounds.md](../vertical/bounds.md) §4), in the ice of an ice shelf, or where `K = 0`;
- it starts or ends where the nearest node is dry: not deeper than `numerics.Dmin` with the tide (sigma layers only);
- its straight line meets a coast or an open edge of the mesh, unless the water leads round it ([beaching.md](../beaching.md) §7).

Because both rules are symmetric between a kick and the return kick, this walk ends no particle and strands none; only the flow and the physics modules carry particles out of the domain or onto a coast. Note that this differs from `uniform`, which lets a kick cross an open edge and end the particle as `OUTSIDE`.

`K` is the value of the layer the particle is in, without interpolation in depth, of the nearest node (FESOM2, FESOM 1.4, FESOM-C, FVCOM, HEALPix) or of the containing cell (C-grids). The scheme also accepts one constant number (`kh_zonal == kh_meridional`, with `var_kh` unset), in which case it differs from `uniform` only at coasts and open edges (and reduces to the exact same bits as `uniform` away from them).

**Composition, vertical mixing, and random numbers.** `hastings1970` always uses `composition: split` and runs with `euler`, `rk2`, and `rk4` (and with `temporal_reconstruction: pchip` on node and element meshes). It composes with vertical `A_z` mixing (`az_enabled: true`), physics modules, velocity locks, and ice-shelf cavities. The proposal kick uses the horizontal component (`COMP_HORIZONTAL = 0`) and the acceptance uniform uses `COMP_HORIZONTAL_ACCEPT = 3` (`numerics/rng.py`), so parallel runs, shards, and restarts stay bit-identical.

## 2. Accuracy, long kicks, time, and density surfaces

- **Accuracy.** The walk solves the diffusion equation for the field as it is given, one value per column and layer. At a jump of `K` from 100 to 1000 m²/s the error was 0.075, 0.040, and 0.021 at steps of 14 400, 3600, and 900 s (observed, not a proven order). A cloud spreads too little by about 4 % in variance at kicks of 2.7 km; a quarter of the time step halves that. What the mesh does to a narrow front is a separate matter: it is the resolution of the field.
- **Long kicks.** Bed, ice, and `K = 0` are tested only where a kick ends, not along the way. `kelp info` and the run log print the largest kick beside the median width of a column:

  ```text
  Horizontal kicks:  up to ... m along each axis (standard deviation, Kh = ... m2/s); median width of a column ... m
  ```

  and warn when the standard deviation exceeds half that width: kicks may then pass over sills, ridges, or narrow strips without mixing. Shortening `numerics.dt` shrinks the kicks (a quarter of `dt` halves them).
- **Time and moving layers.** `var_kh` shares the records of the velocity. With interpolation in time (`numerics.temporal_interp: true`), `K` is blended linearly to the start of the step; otherwise it is the value of the step's record. With moving layers, depth below the moving surface is kept, and the bed and layers are evaluated at the end of the step; that is exact for evenly filled water and of first order in time for `K`.
- **Backward runs.** Runs backward in time (`mode.time_dir: -1.0`) mix with a positive diffusion in backward time; the splitting error differs from that of a forward run.
- **Density surfaces.** A horizontal walk crosses tilted density surfaces: at small slopes `S`, that produces an effective vertical diffusivity `K S^2` across the surface. Compare `K S^2` with `A_z`. The mixing coefficient of an ocean model for mixing *along* density surfaces (isopycnal mixing) is another closure; below the mixed layer, do not use it as `var_kh` without making this comparison.

## 3. Configuration, readers, and refusals

```yaml
numerics:
  diffusion:
    enabled: true
    scheme: hastings1970
    var_kh: Kh              # one value per node or cell, per column or per layer (m2/s)
    seed: 1
```

`var_kh` must hold one finite value `>= 0` (m²/s) per node (FESOM2, FESOM 1.4, FESOM-C, FVCOM, HEALPix) or per cell (C-grids), either one value for the whole column or one for each layer (`0` means no mixing). Fields located on layer interfaces, cell sides, or corners are refused: average them onto nodes or cell centres first. `var_kh_factor` multiplies the field by a number.

Before any output is written (in `kelp run`, `kelp info`, and `FlowSampler`), KELP checks the records read by the first step of every realization (both ends of the bracket, plus the next record in discrete runs and one more on each side under `pchip`), and checks later records as they enter the cache. A missing, infinite, or negative value in a wet layer stops the run with the variable name, location (longitude, latitude, node or cell index), layer, and record. Dry slots are ignored.

**Readers and model-specific notes:**

| Reader (`mesh.type`) | `var_kh` supported | Notes |
|---|---|---|
| `fesom2` | yes | Column or layer field on nodes. FESOM2 writes a fill value for exact zeros; in a field of one value per column a missing value is therefore read as 0, no mixing. In a field with layers a missing value in the water stops the run. |
| `fesom14` | yes (column only) | One value per column only; a field with a depth lies on the levels (interfaces) and is refused. |
| `healpix` (`dual`) | yes | From `data.ncinput` or `data.ncinput_scalars`. Values are continued downward on reading, so a missing `var_kh` in the lowest water of a pixel is not reported; the value above holds. |
| `nemo` (`nemo_grid: cgrid`) | yes | Cell-centre field from `data.ncinput` or `data.ncinput_scalars`. Requires `nemo_partial_cells: shrunk`. Refused with `nemo_grid: tpoint`. |
| `mitgcm`, `oceananigans`, `mom6`, `icon`, `roms`, `lonlat_centre` | yes | Cell-centre (or triangle-centre for ICON-O, rho-point for ROMS) field from `data.ncinput` or `data.ncinput_scalars`. |
| `fesomc`, `fvcom` | yes | On sigma layers; the kick keeps the depth in metres and takes the bed and the layers of both ends at the end of the step. `viscofh` of FVCOM needs `var_kh_factor`: [fvcom.md](../fvcom.md) §6. |

**Refusals and warnings:**

- Refused at load: `var_kh` with `enabled: false`, with another scheme, or beside `kh_zonal > 0` or `kh_meridional > 0`; `var_kh_zonal`, `var_kh_meridional`, or `dres_m` with `hastings1970`; `kh_zonal != kh_meridional`; `var_kh_factor` `<= 0`, non-finite, or without `var_kh`.
- Refused before output (and in `kelp info` and `FlowSampler`): `composition` other than `split`, 2-D runs (`mode.Fdrift3D: false`; use `em` in 2-D), `numerics.periodic_lon` or `periodic_lat`, `nemo_grid: tpoint`, `nemo_partial_cells: porous`, `integrator: rk45`, and any field on interfaces, sides, or corners or with missing/negative wet values.
- Warning: `mode.max_levels` with a layered `var_kh` warns that below the last kept layer its value holds.
- Output and resume: `kelp info` and the run log print `Kh=var '<name>'` (or `Kh=<value> m^2/s` for a constant); when `var_kh` is set, trajectory output records the global attribute `diffusion_var_kh` (and `diffusion_var_kh_factor` when `var_kh_factor` is set) and the run record stores them when set for resume checks.

## 4. Real-data checks and cost

Evenly filled water stayed even on output of FVCOM (the mixing of the model itself, [fvcom.md](../fvcom.md) §8), and of FESOM2, HEALPix, NEMO (SalishSeaCast), and ROMS (Hood Canal, https://doi.org/10.5281/zenodo.10810102), with a diffusivity computed from the shear of the current; kicks that ended beside a coast or slope followed the rule. Against `uniform`, `hastings1970` cost about 20 % more per step on HEALPix and ROMS and about 5 % more on NEMO.

## 5. References

- Hastings, W. K. (1970). Monte Carlo sampling methods using Markov chains and their applications. *Biometrika*, 57(1), 97–109. https://doi.org/10.1093/biomet/57.1.97
