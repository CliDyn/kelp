# `tides`: tidal currents of an atlas

The guide is `docs/tides.md`, the keys `docs/configuration/module_tides.md`. It runs on `fesom2`,
`fesom14`, `healpix`, `nemo` (`cgrid`), `mitgcm`, `mom6`, `icon`, `oceananigans`, `lonlat_centre` and `fesomc`, in 2-D and 3-D; not in
3-D on ROMS or CROCO, and not on FVCOM. Runs of FESOM-C have tides of their own as a rule: ask.

1. **Ask or look up whether the model run had tides** (the switch of each
   model is in `docs/tides.md` §1, e.g. `ln_tide` for NEMO, `TIDES` for MOM6). With tides in the
   model and output every few hours the section would count them twice. Daily means hold only a few per cent of the
   daily and shorter tides, so the section is a fair approximation there; then write `constituents` out without `mf mm
   msf mtm msqm ssa sa`, which such means keep.
2. **Ask the owner for the folder of the atlas and whether they have the permission to use it.** KELP brings none. Do
   not download one for them, do not copy its files, and do not put numbers from it into a repository or a report. Files
   with heights only cannot be used.
3. Write the section. Without `constituents` the run takes all of the folder; with a list these alone, e.g. to see the
   effect of one of them. A name without a file stops the run, and the message lists the rest:

```yaml
modules:
  tides:
    atlas: fes2014            # or tpxo9_atlas, tpxo10
    path: atlases/fes2014
    # constituents: [m2, s2, k1, o1]
    # on_missing: nearest     # default zero: no tide where the atlas has land
```

4. `numerics.temporal_interp: true`, `numerics.dt` 3600 s or less (600 to 1200 s in shelf seas; it must hit the
   records), `integrator: rk4` or `rk2`.
5. `kelp info`: the block `Tides` says how much memory the atlas takes and how many release points have no value. Many
   such points mean a coast the atlas does not resolve: tell the owner, and offer `on_missing: nearest` (the tide of the
   nearest water of the atlas; a guess in fjords, wrong in lakes).
6. On a C-grid the tide can push particles onto land, where they end as `outside`: a fifth to a third within a month of
   those released closer than 25 km to it. For such releases propose the closed coast: `numerics.beaching` with `enabled:
   true`, `criteria: [on_failure]`, `resuspension: auto`, `min_wet_steps: 1` (`docs/tides.md` §4).
7. Compare with the same run without the section. For a mean drift take positions 24.84 h apart (or a multiple), else
   the ellipse is taken for drift. 12.42 h is not enough: the daily tide is then half-way round.
8. A configuration to copy: `examples/config_tides.yaml`.
9. **Warn the owner that the speed is not adapted to the depth of the mesh.** Where the mesh is shallower or deeper than
   the atlas (straits, banks, the shelf edge, coarse meshes, below ice shelves) the true current is faster or slower by
   the ratio of the depths. Compare the depths where the result hangs on it.
10. With `buoyancy.resuspend` and `iceberg` the tide is in the stress on the bed and in the water around the berg. Set
   `slip_background` of a berg without the tides then.
11. **Say what the sum cannot do.** A model with tides has another slow current too, in shallow seas above all. There the
    section gives the speed, the length of the way and the place within hours, not a better place after days: for that the
    owner needs a model run with tides (`docs/tides.md` §6, numbers in §8).
12. Say in the result: the atlas and its citation (`tides_reference` in the output), one current for the whole depth, no
    friction at the bed, no tidal mixing, the speed as in the atlas, `tides_missing_steps`.
