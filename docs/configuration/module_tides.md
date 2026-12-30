# Configuration: `modules.tides`

> **Covers:** the keys of the module that adds the tidal current of an atlas, and its refusals.
> **Index of the guide:** [configuration.md](../configuration.md); the sections keep their numbers over all its pages.
> **The guide of the feature:** [tides.md](../tides.md).
> **Code:** `src/kelp/modules/tides.py:Tides`, `src/kelp/engine/harmonics.py:load_run_harmonics`.

## 8.11 `modules.tides` — tidal currents from an atlas

```yaml
modules:
  tides:
    atlas: fes2014
    path: atlases/fes2014
    constituents: [m2, s2, n2, k2, k1, o1, p1, q1]
```

| Key | Default | |
|---|---|---|
| `atlas` | required | the format of the files: `fes2014` or `tpxo9_atlas` |
| `path` | required | the folder of the atlas; relative to the folder of the configuration file. The files are yours: KELP brings none |
| `constituents` | the eight above | names in any case, each once: `m2 s2 n2 k2 k1 o1 p1 q1 m4 mn4 ms4 2n2 mu2 nu2 l2 t2 mf mm` |

Module id 42. Output: `tides_missing_steps` (`int32`, one number per trajectory: steps that started where the atlas has no
value) and the global attributes `tides_atlas`, `tides_constituents`, `tides_reference`, `tides_velocity_caveat`. The folder
is not in the output.

The run and `kelp info` refuse, before any output:

| Message | Remedy |
|---|---|
| `path: the folder ... does not exist` | the folder that holds the two subfolders (FES2014) or the `u_*.nc` files (TPXO9) |
| `constituents: no file for ... valid here: ...` | write out the names given after `valid here`, or get the file |
| `atlas: ...; valid: ...`, `constituents: ... is not known` | a name of the tables above |
| `the tide needs the date of every record` | a time axis with units `seconds since <date>` |
| `the time axis of the data has the calendar 360_day` | a run with real dates; `noleap` is accepted |
| `a 3-D run needs the depth of the nodes` | the `fesom.mesh.diag.nc` of the run as `mesh.meshpath` |
| rule `masked_primary_add` (with `sea_ice` in `mode: pure`) | leave out `tides`: the particles follow the ice, not the water |
| row `rk45` | `integrator: rk4`, `rk2` or `euler` |
| row `tides_other` of [capabilities.md](../capabilities.md) | `mesh.type: fesom2` |
| rule `iceberg_tides`, `refused with buoyancy.resuspend` | see [tides.md](../tides.md) §7 |

A step longer than 1/12 of the shortest period gives a warning.
