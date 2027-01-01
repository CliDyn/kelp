# `tides`: tidal currents of an atlas

The guide is `docs/tides.md`, the keys `docs/configuration/module_tides.md`. It runs on every mesh
in 2-D and 3-D, NEMO as `cgrid` and HEALPix as `dual`. Runs of FESOM-C, FVCOM, ROMS and CROCO have tides of their own as a rule.

1. **Find out whether the model run had tides.** With a record every few hours look into the files: the sea level or the
   current at one place on the shelf over two days. Two highs a day, or one, are the tide: do not add the section, and
   tell the owner. With daily means the files do not show it: ask, or look up the switch of the model (`docs/tides.md` §1,
   e.g. `ln_tide` for NEMO, `TIDES` for MOM6). A header proves tides and never their absence: `SSH_TIDES`, `UV_TIDES`,
   `POT_TIDES` in `CPP_options` of ROMS and CROCO mean tides, but `Tidal_Forcing: ... OFF` of FVCOM also stands in nested
   runs full of tides. KELP warns for every file with several records a day; it does not look itself. With tides in the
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
6. **Near a coast: explain the risk and let the owner choose** (next section). Do it when any release point lies within
   about 25 km of land, or the question is about straits, bays, strandings or how many particles stay in a region.
7. Compare with the same run without the section. For a mean drift take positions 24.84 h apart (or a multiple), else
   the ellipse is taken for drift. 12.42 h is not enough: the daily tide is then half-way round.
8. A configuration to copy: `examples/config_tides.yaml`.
9. **Warn the owner that the speed is not adapted to the depth of the mesh.** Where the mesh is shallower or deeper than
   the atlas (straits, banks, the shelf edge, coarse meshes, below ice shelves) the two do not fit: the current of the
   same tide goes with one over the depth. Compare the depths where the result hangs on it, and say which one is right. Is
   the mesh right, the true current differs from the atlas by about the ratio of the depths. Is a coarse mesh wrong (a
   bank it does not have), the atlas is nearer to the sea: do not scale.
10. With `buoyancy.resuspend` and `iceberg` the tide is in the stress on the bed and in the water around the berg. Set
   `slip_background` of a berg without the tides then.
11. **Say what the sum cannot do.** A model with tides has another slow current too, in shallow seas above all. There the
    section gives the speed, the length of the way and the place within hours, not a better place after days: for that the
    owner needs a model run with tides (`docs/tides.md` §6, numbers in §8).
12. Say in the result: the atlas and its citation (`tides_reference` in the output), one current for the whole depth, no
    friction at the bed, no tidal mixing, the speed as in the atlas, `tides_missing_steps`.

## Near a coast: what the owner has to know and choose

KELP does not change the coast rule by itself when `tides` is on. `kelp info` says nothing about it, and the hint that a
run prints at its end for particles that are `outside` does not name the tide. So say it before the run.

**What to tell the owner, in plain words:** "The atlas does not know the coastline of your model. Near land its current
can push a particle onto land. KELP then ends that particle there, and it is missing in everything after. On real grids
of NEMO, MITgcm, MOM6 and ICON-O this was a fifth to a third of the particles released within 25 km of land, in 28 days;
without the tide none was lost. Released anywhere on the shelf it was 0 to 2 % in 10 days. Such a loss comes from the
atlas and the coastline not fitting together. It is not a count of what washes ashore."

| The owner wants | Setting under `numerics.beaching` | What happens to a particle that is pushed onto land |
|---|---|---|
| to follow the water (the usual case: transport, connectivity, residence times) | `{enabled: true, criteria: [on_failure], resuspension: auto, min_wet_steps: 1}` | its step is taken back and it goes on from where the step began: none was lost in the runs above where this was tried |
| to see where they reach land | `{enabled: true, criteria: [on_failure], resuspension: never}` | it stays there as `beached`; an upper limit, not a forecast of strandings |
| to leave it as it is | no section | it ends as `outside`; the share of them belongs in the result |

Advise the first one for releases near a coast, show the lines in the configuration, and wait for the choice. An owner
who has already set `numerics.beaching` keeps that.

- **A regional mesh of triangles or HEALPix pixels** (`fesom2`, `fesom14`, `fesomc`, `healpix`): KELP cannot tell its cut
  edge from a coast there, and the first two settings hold particles at the open edge too. In a test, 80 of 83 released
  within 4 km of the open edge left the region in 2 days; with the first setting none left, with the second the 80 were
  counted as `beached`. Say so, and keep the region so large that few reach its edge. On C-grids the open edge stays open.
- **On these meshes the current alone loses particles at the coast as well.** With the setting those stay too, so give
  the run without tides the same setting, or the two cannot be compared.
- **A particle that is held at the coast stands still until a step leads it away.** Residence times at the shore come out
  too long with the first setting. In a test with releases within 30 km of a coast, 3 days, particles stood still for 13 %
  of the time (median), the worst for half of it; without the tide for 44 %. Name this beside a residence time.
- A step longer than a cell can still end as `outside`: make `numerics.dt` smaller.
- `on_missing` is another question: it says which tide holds where the atlas has land, not what happens at the coast.
- **After the run** count `outside` and `beached` by the distance of the release from land, and give the numbers with the
  setting used.
