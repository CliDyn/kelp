# ROMS and CROCO: open edges, rivers, coasts

> **Covers:** which sides of the grid are open, what `outside` means at the end of a run, rivers, periodic models, particles at the coast.
> **Does not cover:** stranding ([beaching.md](../beaching.md) §6) and the coast rule of the physics modules ([cgrid_modules.md](../cgrid_modules.md) §3).
> **Index of the guide:** [roms.md](../roms.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/roms/_grid.py:load_grid`, `src/kelp/readers/roms/_grid.py:build_mesh`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 8. Edges, rivers, coasts

Read the layout line of `kelp info` and compare it with what you know of the model:

```
mesh layout: 332 x 246 cells (rows x columns); 30 layers that follow the bottom (transform 2, hc = 10 m); open edges: north (23 sides); rivers: 12 sides of land with a flow
```

### What `outside` means

**A particle that is `outside` at the end has left the grid through an open edge.** Every side between a cell at the edge and a wet rho point behind it is open. The water flows out and in there, but a particle that
is out does not come back: its last position is that of the step before. It is no loss at a coast. No current crosses a coast.

- If many particles leave, the region is too small for the question, or the release is too near to the edge. Report the share that left.
- **Around an open edge the water that flows in carries no particles.** Counts per volume are too low there. Keep the region of interest further inside than the way the tide takes in one cycle.
- A seed outside the grid is `outside` from the start. The line `Seeds:` counts these before the run.
- With wind, waves or mixing to the side a particle can also end at the coast ([cgrid_modules.md](../cgrid_modules.md) §3).
- An island or a coast is never an open edge, also where it lies at the edge of the grid.

### Rivers

The model lets a river in either through a side between land and water, or from above into a cell.

- **Through a side** (`LuvSrc`): the files hold a speed there although the mask says land. KELP looks for such sides in up to six records of `data.ncinput` and up to six
  of `mesh.meshpath`, and opens them. When a record that the run reads shows water through another side of land, the run stops and tells it: give as `mesh.meshpath` a history
  file in which all rivers flow; one record is enough. The layout line counts the sides. If the model has such rivers and the line says nothing of them, look at the sources in the set-up. A particle that is carried into a river side against its flow, in a backward run for example, ends `outside`.
- **From above** (`LwSrc`): the river is not in the speeds at the sides. KELP takes its water as motion of the sea surface in that cell, like rain. No particle is pushed by it.

To follow river water, release particles in the first cells of the water in front of the river sides.

### Periodic models

A model that is periodic is read with open edges, and the layout line says `periodic in the model, its edges taken as open`. A particle that would come in again on the other side ends `outside`.

### Coasts

Water does not cross a coast. A step of finite length can still cut a corner of it. Such a particle stands still on land from then on. **It keeps the status `alive`**, so a count of `alive` includes it. The end of the run says how many there are:

```
Particles at end:  alive 5000
  alive: 2 are on land or below the floor of their cell, where the velocity is zero
```

Look for it above all after a release in shallow cells. In Hood Canal it happened to none of the 2000 particles of the test with steps of 120 s and less
([time_step.md](time_step.md) §5). Of 5000 particles released in cells less than 5 m deep it happened to 2 in 12 hours with 120 s and with 60 s, and to none with 30 s. What to do:

- **Take a shorter step** for a release in shallow cells, and look at the line again.
- **Or let the coast hold them**: `numerics.beaching` with `enabled: true`, `criteria: [on_failure]`, `resuspension: auto`, `min_wet_steps: 1`
  ([beaching.md](../beaching.md) §6). With `resuspension: never` they end as `beached` and can be counted.

With a physics module such a particle ends as `outside`.
