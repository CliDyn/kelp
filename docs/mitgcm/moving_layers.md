# MITgcm: layers that stretch with the sea surface (r\*), and UVELMASS

> **Covers:** `mesh.moving_layers` of MITgcm runs (`rstar`, `off`), how to find out what the model did, `ETAN`, the transport form `UVELMASS`/`VVELMASS`, what depth means, 2-D runs, messages and limits.
> **Does not cover:** what is common to all models with moving layers ([nemo/moving_layers.md](../nemo/moving_layers.md) §4a), a complete recipe ([ecco_v4r4.md](ecco_v4r4.md)).
> **Index of the guide:** [mitgcm.md](../mitgcm.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/mitgcm/reader.py:MitgcmReader`, `src/kelp/readers/mitgcm/_declare.py`, `src/kelp/readers/_sides.py:stretch_of_height`, `src/kelp/readers/_sides.py:side_stretch`, `src/kelp/readers/_sides.py:close_surface`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 11. Moving layers

### Which value

**No file tells how the layers of a run moved.** `UVELMASS` and `ETAN` are written by all kinds of runs. Look into the namelist
`data` of the model run, or into its description, and set the key:

| The model ran with | `mesh.moving_layers` | Velocities |
|---|---|---|
| r\* (`select_rStar` above 0): all layers of a column stretch with the sea surface. ECCO v4 does | `rstar` | `UVELMASS`, `VVELMASS` or `UVEL`, `VVEL` |
| a linear free surface (the default of the model) | `off` | either |
| a free surface that changes the thickness of the top layer alone (`nonlinFreeSurf` above 0, `select_rStar: 0`) | `off` | `UVEL`, `VVEL` |

Without the key the layers are at rest and `UVELMASS` is refused. If the files hold `ETAN`, a line says that the layers are at rest
because the key is not set, or because it is `off`.

A wrong value gives no error. With ECCO v4r4 and `off` in place of `rstar`, a tenth of the particles was more than 9.1 km away
after up to 365 days in the flow of one month; with `rstar` it was 1.6 km ([validation.md](validation.md) §9).

### What `rstar` does

The stretch of a column is `J = 1 + ETAN / H`, with the depth `H` of the floor at rest. One factor holds for all layers of the
column (Adcroft and Campin, 2004). It is used in 3-D runs.

- **`ETAN`** is read from `data.ncinput` or `data.ncinput_scalars`; `Eta` of state files is taken too, another name goes into
  `mode.var_eta`. It must have the times of U. `SSH`, `SSHIBC` and `SSHNOIBC` of ECCO are refused: they are corrected for steric
  change, ice load or air pressure and are not the surface of the layers.
- **Vertical velocity** comes from the flow through the sides, and is the flow through the moving layers. It is 0 at the surface
  and at the floor. MITgcm lets rain, rivers and melt water through the surface; KELP counts them as motion of the surface.
- **The line** `moving layers: J from ... to ...` gives the smallest and largest `J` in up to six records.

### `UVELMASS` and `VVELMASS`

They are the speed times the open part of the side at that moment. KELP divides them by `hFacW` and `hFacS` of the grid file, which
are the open parts at rest. With `rstar` this gives the transport of the model exactly, for time means too. Where
the files hold both kinds, name these in `mode.var_u` and `mode.var_v`; otherwise `UVEL` and `VVEL` are read.

`UVEL` and `VVEL` are speeds. With `rstar` KELP multiplies them by the stretch of the side, the mean of the change of its two
cells weighted by their areas. **This way was tested on synthetic files only**, not on real output with r\*.

### What depth means

**Every depth in metres counts from the moving surface**, in the seeds and in the output variable `z`. The floor lies at `J * H`.

- A seed that you know as a depth in the layers at rest has the depth `J` times that value, with `J` of its cell at the release.
- To compare the output with the levels of the grid file, divide `z` by `J` of the cell at that time.
- What else changes (seeds near the floor, statistics, physics modules) is the same as for NEMO:
  [nemo/moving_layers.md](../nemo/moving_layers.md) §4a, "What depth means" and "What changes elsewhere".

### 2-D runs

A 2-D run has no layers, so `ETAN` is not read. With `UVELMASS` the tracks then move with `J` times the speed of the surface water.
In ECCO v4r4 that is up to 30 % too slow in the shallowest cells and hardly any difference in the deep ocean. A line of the run says
so. For surface tracks take `UVEL` and `VVEL` if you have them.

### Messages

| Message | What to do |
|---|---|
| `mesh.moving_layers is not set, the layers are taken at rest; the files hold ETAN` | set the key as in the table above |
| error `UVELMASS is the velocity times hFac of that moment ... set mesh.moving_layers` | the same |
| error `UVELMASS is the velocity times hFac, VVEL the velocity` | name two variables of one kind in `mode.var_u` and `mode.var_v` |
| error `rstar needs the sea surface height of the model, ETAN` | give the file with `ETAN` in `data.ncinput_scalars` |
| error `ETAN ... All variables of a run must have the same times` | the means of U beside snapshots of `ETAN`: make the mean of the two snapshots at the ends of each month ([ecco_v4r4.md](ecco_v4r4.md) §12) |
| error `mode.var_eta: SSH is the sea level corrected ...` | use `ETAN` |

### Limits

- A free surface in the top layer alone is not followed. Stretching such a run with `rstar` would put particles near an interface into
  the wrong layer.
- `J` and the fluxes are blended linearly between two records.
- Runs with ice shelves are refused.

**References**

- Adcroft, A., & Campin, J.-M. (2004). Rescaled height coordinates for accurate representation of free-surface flows in ocean
  circulation models. *Ocean Modelling*, 7(3-4), 269-284. https://doi.org/10.1016/j.ocemod.2003.09.003
