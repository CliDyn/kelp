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
    constituents: [m2, s2, k1, o1]   # leave the key out for all of the folder
```

| Key | Default | |
|---|---|---|
| `atlas` | required | the format of the files: `fes2014`, `tpxo9_atlas` or `tpxo10` |
| `path` | required | the folder of the atlas; relative to the folder of the configuration file. The files are yours: KELP brings none |
| `constituents` | all of the folder | names in any case, each once: `m2 s2 n2 k2 k1 o1 p1 q1 m4 mn4 ms4 2n2 mu2 nu2 l2 t2 mf mm m6 m8 n4 mks2 eps2 la2 j1 s1 r2 s4 ssa sa msf mtm msqm m3 2q1 oo1` |
| `on_missing` | `zero` | what holds where the atlas has no value (land there, sea in the mesh): `zero`, no tide, or `nearest`, the tide of its nearest point with one ([tides.md](../tides.md) §4) |

The current of the atlas is used as it is, also where the mesh has another depth than the atlas: see the warning in
[tides.md](../tides.md) §6.

Module id 42. Output: `tides_missing_steps` (`int32`, one number per trajectory: steps that started where the atlas has
no value, with either `on_missing`) and the global attributes `tides_atlas`, `tides_on_missing`, `tides_constituents`
(those the run took), `tides_reference`, `tides_velocity_caveat`. The folder is not in the output.

The run and `kelp info` refuse, before any output:

| Message | Remedy |
|---|---|
| `path: the folder ... does not exist` | the folder that holds the two subfolders (FES2014) or the `u_*.nc` files (TPXO) |
| `path: ... holds 2 files of currents` | one version of TPXO10 in the folder |
| `constituents: no file for ... valid here: ...` | take the names given after `valid here`, or leave the key out, or get the file |
| `path: ... has only land over the mesh`, `... has no value at any node of the mesh` | an atlas that resolves these waters; for the second message also `on_missing: nearest` |
| `atlas: ...; valid: ...`, `constituents: ... is not known` | a name of the tables above |
| `the tide needs the date of every record` | a time axis with units `seconds since <date>` |
| `the time axis of the data has the calendar 360_day` | a run with real dates; `noleap` is accepted |
| `a 3-D run needs the depth of the water` | a mesh file that holds it; for FESOM2 the `fesom.mesh.diag.nc` of the run as `mesh.meshpath` |
| rule `masked_primary_add` (with `sea_ice` in `mode: pure`) | leave out `tides`: the particles follow the ice, not the water |
| row `rk45` | `integrator: rk4`, `rk2` or `euler` |
| row `tides_other` of [capabilities.md](../capabilities.md) | with NEMO `mesh.nemo_grid: cgrid` in place of `tpoint` ([tides.md](../tides.md) §7) |

A step longer than 1/12 of the shortest period among the constituents that matter gives a warning.
