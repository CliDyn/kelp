# `tides`: tidal currents of an atlas

The guide is `docs/tides.md`, the keys `docs/configuration/module_tides.md`. `mesh.type: fesom2` only.

1. **Ask or look up whether the model run had tides** (FESOM2: `use_global_tides` in `namelist.oce`). With tides in the model
   and output every few hours the section would count them twice. Daily means hold only a few per cent of the default
   constituents, so the section is a fair approximation there; leave out `mf` and `mm`, which such means keep.
2. **Ask the owner for the folder of the atlas and whether they have the permission to use it.** KELP brings none. Do not
   download one for them, do not copy its files, and do not put numbers from it into a repository or a report.
   Files with heights only cannot be used.
3. Write the section and give `constituents` only what the folder holds (a missing one stops the run and the message
   lists the rest):

```yaml
modules:
  tides:
    atlas: fes2014            # or tpxo9_atlas
    path: atlases/fes2014
    constituents: [m2, s2, n2, k2, k1, o1, p1, q1]   # shallow seas: add m4, mn4, ms4
```

4. `numerics.temporal_interp: true`, `numerics.dt` 3600 s or less (600 to 1200 s in shelf seas; it must hit the records), `integrator: rk4` or `rk2`.
5. `kelp info`: the block `Tides` says how much memory the atlas takes and how many release points have no value. Many such points
   mean a coast the atlas does not resolve: tell the owner.
6. Compare with the same run without the section. For a mean drift take positions 24.84 h apart (or a
   multiple), else the ellipse is taken for drift. 12.42 h is not enough: the daily tide is then half-way round.
7. A configuration to copy: `examples/config_tides.yaml`.
8. Say in the result: the atlas and its citation (`tides_reference` in the output), one current for the whole depth, no friction at
   the bed, no tidal mixing, `tides_missing_steps`.
