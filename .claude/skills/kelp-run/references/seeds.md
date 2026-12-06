# Seed shapes, sorting and delayed release

Read when the seeds are not a plain box or cloud at one depth, when the run is large or 3-D (sorting),
or when particles are released over time.

- A cloud around a point → the in-repo helper (geographic mesh; on a mesh loaded with
  `mesh.rotation` use the rotate-in / unrotate-out recipe of SKILL.md step 2 — the helper
  works in the mesh frame):
  ```python
  from kelp.core.particles_gen import generate_around_point
  st = generate_around_point(mesh, lon0, lat0, n=1000, radius_km=80, seed=42)
  st.save("seeds.dat")            # writes "lon lat" (+ depth if any non-zero)
  ```
- **At depth** (for 3D vertical-distribution runs) the helper seeds at the
  surface, so add a depth column yourself — the writer/loader treats column 3
  as depth in metres, positive-down:
  ```python
  import numpy as np
  lonlat = np.loadtxt("surface_cloud.dat")           # (N,2)
  depth  = np.random.default_rng(42).uniform(10, 1000, len(lonlat))
  np.savetxt("seeds.dat", np.column_stack([lonlat, depth]),
             fmt="%.8f %.8f %.3f")
  ```
- A regular grid over the mesh → `generate_grid(mesh, nx, ny, margin)` (mesh-frame extents and
  coordinates: unrotate before saving on a rotated mesh). It drops the points outside
  the mesh, so its output is no complete lattice.
- **A lattice for `statistics.seed_grid`** (FTLE from positions at an age) → write every
  node in C order, rows slowest and columns fastest (`[levels, rows, columns]`: levels
  slowest), e.g. `lon2, lat2 = np.meshgrid(lons, lats)` then `ravel()`; check that the
  written row count equals the product of the shape. Do not sort or filter this file.

- **Sort seeds spatially** (`utils/sort_seeds.py`) before a big or 3-D run:
  +17 % on the fused 3-D step (shuffled seeds cost +6 %); sort FIRST, then
  shard. Exception: a lattice declared in `statistics.seed_grid` is never sorted
  (the sort breaks the lattice order silently); `utils/split_seeds.py` keeps it.
- **Released over time (delayed/staggered)?** Three ways; the seed column composes with either of the other two:
  - *Regular pulses* (same place, fixed cadence) → **config only, no seed
    work**: set `time.n_pulses` + `time.pulse_interval` (seconds). The seed
    set is re-released `n_pulses` times; total particles = seeds ×
    `n_pulses`. E.g. `n_pulses: 5, pulse_interval: 86400` = once a day for
    5 days.
  - *Individual birth times* → add a **4th seed column** `release_sec`
    (offset in seconds from the run start; column 3 is depth, so include a
    depth even if 0):
    ```python
    import numpy as np
    lonlat = np.loadtxt("cloud.dat")                  # (N,2)
    depth  = np.zeros(len(lonlat))                    # column 3 (metres), 0 = surface
    rel    = my_release_seconds_per_particle          # column 4: each particle's own offset (s)
    np.savetxt("seeds.dat", np.column_stack([lonlat, depth, rel]),
               fmt="%.8f %.8f %.3f %.1f")
    ```
    (For a regular cadence at the same place, prefer the `n_pulses` config
    keys above — no seed work. Use the column for irregular/individual times.)
  - *The whole seed set at chosen calendar instants* (the 1st of each month, a
    list of event days) → **config only**: `time.release_dates: ["2005-01-01T12:00",
    "2005-02-01T12:00", ...]`, one pulse per date. By default use dates when the
    instants are calendar dates or unevenly spaced (months of unequal length), and
    `n_pulses` + `pulse_interval` for a fixed cadence in seconds. Each date lies on
    the dataset's calendar, is a whole number of steps of `dt` from the run start
    (under `time_averaging: mean` in discrete mode that start is a window centre,
    e.g. 12:00 for daily means), and the dates are strictly ordered along the run
    direction; `n_pulses` and `pulse_interval` stay unset. The 4th column composes
    with the dates as with an interval. `kelp info config.yaml` prints the release
    step of each date and refuses an off-grid one with the two nearest valid
    instants.
  Frozen particles are written as NaN (status `not_released`) until they
  activate. **Size the window:** `n_steps · dt` must cover the LAST release
  time **plus** the drift you want to see after it — otherwise late pulses
  never activate (the run warns) or barely move.
- **A fixed follow-up per particle** → `time.max_age_days`: every particle stops
  that many days after its own release and turns status 5 `expired` (the value
  must be a whole number of steps of `dt`). By default set it on a long pulsed
  run (many pulses over years) when each pulse needs only a fixed follow-up:
  every pulse then gets the same tracking length, and expired particles leave the
  integration kernels. They still hold their memory and their output rows, so the
  key does not make a run fit into less memory. With it the window is the last
  release plus the maximum age; a longer run moves no particle in its last steps.
- **Pulsed releases are never sharded through the seed file.** A shard file's
  `# kelp particle_offset N` header (written by `utils/split_seeds.py`) or a
  `data.particle_offset` next to `n_pulses > 1` or more than one release date is
  refused, shard 0 with offset 0 included: run a pulsed release unsharded, or
  shard it through its restart (`kelp-experiment`).
- **A weight per particle** (a transport, a volume, a mass) for in-run statistics
  with `statistics.weights` → a **5th seed column** `weight`; columns 3 (depth)
  and 4 (`release_sec`) must then be written, 0 allowed:
  ```python
  np.savetxt("seeds.dat", np.column_stack([lonlat, depth, rel, weight]),
             fmt="%.8f %.8f %.3f %.1f %.9g")
  ```
  Write the weight with enough digits for the chosen quantum (`%.9g`, not `%.1f`).
  Every pulse of `n_pulses` carries the weight of its row. Without
  `statistics.weights` the column is ignored; with it, a row without the column is
  refused. `utils/sort_seeds.py` and `utils/split_seeds.py` keep the column with
  its particle. Mechanics: `kelp-config` (`references/statistics.md`).
- **Particle pairs** for `pair_separation` (relative dispersion, FSLE) with
  `statistics.pairs` → a **6th seed column**, the cluster id: the same positive whole
  number on the 2 to `max_cluster` rows of one cluster (2 = pairs), 0 for an unpaired
  particle; columns 3 to 5 must then be written on every row (the weight is read only with
  `statistics.weights`, so 0 is fine without it). By default seed each pair as two points a
  small fixed distance apart, below the smallest `scales_km` (a scale at or below the release
  separation counts as passed at release and gives no exit time); give every cluster its own id:
  ```python
  pid = np.repeat(np.arange(1, n_pairs + 1), 2)            # 1 1 2 2 3 3 ...: two rows per cluster
  np.savetxt("seeds.dat", np.column_stack([lon, lat, depth, rel, np.zeros_like(lon), pid]),
             fmt="%.8f %.8f %.3f %.1f %.9g %d")
  ```
  A pulsed release repeats the column per pulse; pairs never span pulses. Sort and shard
  such a file only with `--keep-pairs` on `utils/sort_seeds.py` and `utils/split_seeds.py`
  (a shard cut without it is refused). `kelp info config.yaml` reads the column and refuses
  a cluster of one member or more than `max_cluster` as the run does.
