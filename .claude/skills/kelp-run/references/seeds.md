# Seed shapes, sorting and delayed release

Read when the seeds are not a plain box or cloud at one depth, when the run is large or 3-D (sorting),
when particles are released over time, or when they carry weights (a transport through a section).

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
  Keep only seeds above the bed. Near the bed on any 3-D mesh (and always on
  C-grids), take the bed of each cell from `FlowSampler.bed_depth` (SKILL.md
  step 2; `docs/vertical/bounds.md` §4); a 50 m margin with `mesh.depth[nn]`
  stays fine as a coarse filter on z-level node/element meshes. Where the layers
  move with the sea surface it is the bed under the surface at the start of the
  run; for a later pulse pass `release_sec`, the seconds after the start.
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
- **A weight per particle** (a transport, a volume, a mass) for static in-run
  statistics with `statistics.weights` (without `property`) or as the optional
  initial weight of a module property declaring `initial_from="seed_weight"`
  (such as `bgc_n` of `modules.bgc_traits`) → a **5th seed column** `weight`;
  columns 3 (depth) and 4 (`release_sec`) must then be written, 0 allowed:
  ```python
  np.savetxt("seeds.dat", np.column_stack([lonlat, depth, rel, weight]),
             fmt="%.8f %.8f %.3f %.1f %.9g")
  ```
  Write the weight with enough digits for the chosen quantum (`%.9g`, not `%.1f`).
  Every pulse of `n_pulses` carries the weight of its row. With static
  `statistics.weights` a row without the column is refused; with dynamic
  `statistics.weights` (`property` set) no fifth column is required by the
  statistics, while a module with `initial_from="seed_weight"` reads the fifth
  column when present on every row (refusing mixed rows) and falls back to its
  initial value (e.g. `n0`) when absent; without either, the column is ignored.
  `utils/sort_seeds.py` and `utils/split_seeds.py` keep the column with its
  particle. Mechanics: `kelp-config` (`references/statistics.md`).
- **Seeds weighted by the volume transport through a section** (for `face_transports`
  or weighted `crossings`) → by default `utils/seed_by_transport.py job.yaml [--force]`
  instead of a script of your own; the job file (`utils/seed_by_transport_example.yaml`,
  paths relative to it) names the run configuration, the `section` (as `crossings`
  `lines`, without `depth_range`), `max_piece_km` (default 5.0), `depth_edges` (3-D, m,
  from 0 or deeper) or `thickness` (2-D), `release_sec` (offsets from the run's start,
  whole steps of `numerics.dt`, before the last step), `max_transport` (m³ s⁻¹; write
  `1.0e+4` or `10000.0`: YAML reads `1e4` as text), `direction` (`positive | negative |
  both`, toward the "+" side, the left of the section's vertex order) and `output`.
  - It takes the velocity the run itself reads (`kelp.statistics.FlowSampler`: the run's
    mesh, interpolation, time axis and start) at the centre of every piece × depth cell ×
    release instant, splits each cell into the smallest `N × N` sub-cells (`N` along the
    piece in 2-D) with `|T| / N² ≤ max_transport`, and writes one seed per sub-cell with
    the weight `|T|` of its own sub-cell. **Weights are never negative:** the sense in which
    a particle crosses a face or line gives its transport the sign. No seed where the
    velocity is NaN (dry, outside the mesh) or exactly zero; in 3-D each depth cell is
    clipped to the run's bed (on a sigma mesh — FESOM-C, FVCOM — the deepest interface the run
    keeps, so it follows `mode.max_levels` where levels are shared). When no seed remains, the error message
    counts the sub-cells without velocity, with zero transport and below the bed.
  - On the NEMO C-grid path in 3-D the tool refuses `mesh.nemo_partial_cells: porous`
    before any data are opened, because the depth of a partial bottom cell then spans
    the full reference layer and would overstate its transport; switch to `shrunk`,
    which carries the same fluxes.
  - It prints per release instant the rows, the sum of the weights and the net transport
    toward the "+" side, and the largest `N`; check the net against an independent number
    for the section before a campaign, and shrink `max_transport` until the number you
    report no longer moves (the transport of one sign converges more slowly than the net
    where the flow changes sign along the section). The weights are a quadrature of the
    run's interpolated velocity, not the model's own face transports.
  - **The release instants are rows:** the run that reads the file keeps
    `time.n_pulses: 1`, sets no `time.release_dates` and has one realization (the tool
    refuses the others); it needs `time.start_date` and `numerics.dt`. Read the file with
    `data.inicloud`, `statistics.weights: {quantum, units: m3 s-1}` and `weighted: true`
    on the items. With K release instants every weighted sum holds K section transports: divide by K for
    their mean.
    The file may be sorted and sharded like any seed file (`sort_seeds.py`,
    `split_seeds.py` keep each row whole).
  - For weights of another shape (a release area, a volume per particle) the same
    sampler is open to a script: `from kelp.statistics import sample_velocity`;
    `u, v = sample_velocity("config.yaml", lon, lat, z, release_sec=0.0)` gives the
    geographic east and north velocity (m/s) the run's first step sees at the points
    (NaN without velocity; `z` only in 3-D); keep `kelp.statistics.FlowSampler(config)`
    open for many calls (`.velocity(...)`, `.bed_depth(lon, lat)`). It refuses a
    configuration without `numerics.dt` or `time.start_date`, or whose time axis cannot be
    decoded into dates, one with a module that moves particles (`windage`, `stokes`, `oil`, `iceberg`, `sea_ice`), and every configuration the run refuses before its first step.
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
- **Per-particle values for physics modules (columns 7 and beyond)** — e.g. `modules.buoyancy`
  with `w_sink: {source: seed_column, column: 7}` (settling velocity in m/s, positive down) or
  `particle.<p>: {source: seed_column, column: k}` (size/density/shape parameters for a settling
  law), or `modules.windage` with `wind_factor: {source: seed_column, column: 7}` (fraction in `[0, 0.1]`):
  columns 1–6 belong to the seed file (`lon lat depth release_sec weight cluster`; write `0`
  for unused columns 4–6 so every row has at least `column` fields), and column `k >= 7` holds
  each particle's finite `float64` value (tiled across pulses when `time.n_pulses > 1`).
  `utils/sort_seeds.py` and `utils/split_seeds.py` carry extra columns verbatim with their row;
  `kelp info config.yaml` checks the column and refuses missing or non-finite values.
