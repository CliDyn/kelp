# ROMS and CROCO: vertical mixing from the files

> **Covers:** `numerics.diffusion.var_az` with `AKs` or `AKt`, what was checked on real files, horizontal mixing.
> **Does not cover:** the numerical scheme of the kick ([diffusion.md](../diffusion.md) §7).
> **Index of the guide:** [roms.md](../roms.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/roms/reader.py:RomsReader`, `src/kelp/readers/_sides.py:az_at_interfaces`, `src/kelp/numerics/diffusion.py:az_field_kick`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 6. Vertical mixing

### Switch it on

The model writes its vertical diffusivity in m2/s on the interfaces of the layers: `AKs` for salinity, `AKt` for temperature. Take `AKs` if you have both.

```yaml
numerics:
  dt: 60.0
  diffusion:
    enabled: true
    scheme: uniform
    kh_zonal: 0.0
    kh_meridional: 0.0
    az_enabled: true
    var_az: AKs
```

- The variable is read from `data.ncinput`, else from `data.ncinput_scalars`. `kelp info` then prints `A_z kick: 1 sub-step of 60 s in each step, A_z = AKs`.
- **`az_enabled: true` switches the mixing on.** `var_az` alone does nothing; a warning says so.
- **Do not take `AKv`.** It is the viscosity, the mixing of momentum. It lies at the same points, so the run accepts it, with a warning. In Hood Canal it is twice `AKs` (median).
- The files need no change. The value at the bed is not read, there the mixing goes to 0.
- Without such a variable in the files use a constant, `az_const`, in place of `var_az`. History files of ROMS hold `AKs` only if the output of it was switched on.
- Mixing to the side: `kh_zonal` and `kh_meridional` with the same value (`scheme: uniform`), or a spatially varying diffusivity field `var_kh` at the rho points (one value per column or per layer, from `data.ncinput` or `data.ncinput_scalars`) with `scheme: hastings1970` ([diffusion/varying_in_3d.md](../diffusion/varying_in_3d.md)).

### When you need it

The files hold the flow, not the turbulence below the size of a cell. Without mixing a particle stays in its layer except for the slow flow through the layers. Switch mixing on for everything whose depth
matters: larvae, sinking and rising particles, the spread of a dissolved substance. One particle is then one random case, so look at clouds, not at single tracks.

### What was checked on real files

Hood Canal, 23 hours, `AKs` of the files between 5e-6 and 0.98 m2/s, step 60 s, 5000 particles spread evenly over the water.

- **Even stays even.** Water that is evenly mixed must stay so. With the currents set to zero every tenth of the water column kept its tenth of the particles: 474 to 531 in place of 500, where chance
  alone gives 21 (one standard deviation). The same holds for 5000 particles in water shallower than 20 m, with a step of 600 s, and with the currents of the model.
- **The check can fail.** The same walk without the correction for a diffusivity that changes with depth left 319 in place of 500 particles in
  the top tenth of the shallow water, and put 3.6 % of all into the lowest 2 % of the column.
- **Nothing leaves.** No particle crossed the sea surface or the bed.
- **The speed of the mixing is right.** Clouds of 1000 particles from one depth, in five columns 8 to 130 m deep, were compared with a numerical solution of the diffusion equation after 1, 6 and 23 hours. Their mean depth
  and their width agree within what 1000 particles can tell.

The cost stands in [time_step.md](time_step.md) §5.
