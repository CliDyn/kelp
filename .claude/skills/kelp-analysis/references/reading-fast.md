# Reading a trajectory store fast

**Why — how the writer chunks the file.** The Zarr output (`writers.py`) stores
each `(trajectory, time)` variable (format 1: `(trajectory, obs)`) with

    chunks = (traj_chunk, obs_chunk)
    traj_chunk = n_particles if n_particles <= 500_000 else 500_000   # TODO 5.4, 2026-08-16
    obs_chunk  = clamp( 4_000_000 // (traj_chunk * 8 bytes), 1, 256 )

**Outputs written BEFORE 2026-08-16** (and any run ≤ 500k particles): the
particle (trajectory) axis is a single chunk — it is never split. Only
the record axis (`time`; format 1 `obs`) is chunked, and at large particle counts `obs_chunk` hits
its floor of 1. So **one chunk = one full time column of ALL particles**
(e.g. ~7.9 M particles → a 63 MB chunk per time step) — everything below
applies fully.

**Outputs written after that, with > 500k particles**: the trajectory axis is
split into 500k-particle blocks (~4 MB chunks). A particle SUBSET then only
reads the blocks it touches — up to blocks-count× less I/O for compact
cohorts — but a column read still touches all blocks, so the column-major
rule below stays the right default; the block layout just stops punishing
subset reads. Check `ds["lon"].encoding["chunks"]` (or `zarr .chunks`) to see
which layout a given store has.

**Consequence (measured on the real 7.9 M-particle output):**

- Selecting a subset of particles — `ds["lon"].isel(trajectory=[...])` — **cannot
  read less than the whole column.** Zarr reads the entire 63 MB column for each
  time and discards the rest. **Fancy particle indexing buys ZERO I/O.**
- Reading 5000 scattered particles over a time window took **1.76 s**; reading
  the *whole* column (all particles) took **1.82 s** — identical. ~101 ms per
  time column (63 MB). The histogram + matplotlib for that same data ≈ **0.25 s**
  — i.e. compute is noise; **time is ~100% reading.**
- Therefore, **on single-block stores** (`chunks[0] == n_particles` — all
  pre-2026-08-16 outputs and every run ≤ 500k): **read each time column once**
  (`isel(time=k)`, or a contiguous `time=slice(...)` block; format 1: `obs`), pull **all**
  particles, and index the ones you want **in memory**. Fan one column out to
  *all* consumers — every cohort, every product — in a **single pass**. Never
  loop per-cohort (that re-reads the same columns N times), and never
  fancy-index particles hoping to "read less" — on THIS layout it buys zero.
  Inside the block loop the masks are VECTORISED over the block
  (`inside = (status_blk == ALIVE) & in_box(lon_blk, lat_blk)`; `np.add.at` /
  `bincount` by cohort id) — never a `for i in range(n_particles)` loop inside
  the column loop (7.9 M × 4 600 columns is 3.6 × 10¹⁰ Python iterations).
- **On split stores** (`chunks[0] == 500_000 < n_particles`): a COMPACT cohort
  (ids inside one or a few 500k blocks) genuinely reads less — slice the
  trajectory axis by whole blocks (`isel(trajectory=slice(b*500_000,
  (b+1)*500_000))`) and subset in memory within the block. A SCATTERED cohort
  still touches all blocks per column — fall back to the single-pass
  column-major pattern above; it remains the right default for global
  statistics either way.

```python
# ONE pass over the time window; every consumer is fed per column.
REC = ds["lon"].dims[1]                                 # record dimension: "time" (format 2) or "obs" (format 1)
for b0 in range(klo, khi, block):                       # block of record columns
    lon = ds["lon"].isel({REC: slice(b0, b0 + block)}).values   # (P, nb) — reads nb chunks
    lat = ds["lat"].isel({REC: slice(b0, b0 + block)}).values
    st  = ds["status"].isel({REC: slice(b0, b0 + block)}).values
    for j in range(lon.shape[1]):                       # loop over COLUMNS, never over particles
        k = b0 + j
        at_tau = (k_tau == k)                           # (P,) particles whose own +τ record is THIS column
        inside = (st[:, j] == ALIVE) & in_box(lon[:, j], lat[:, j])
        n_alive_tau  += np.bincount(cohort_id[at_tau], minlength=n_cohorts)
        n_inside_tau += np.bincount(cohort_id[at_tau & inside], minlength=n_cohorts)
        presence[decade_of[k]] += np.bincount(cell_of(lon[:, j], lat[:, j])[inside], minlength=n_cells)
```

Pick `block` so `n_particles * block * 8 * (#vars)` is a few GB (≈ 16–24 columns
at ~8 M particles, 4 variables).

This chunk shape is **good** for streaming writes (a whole chunk is compressed
once) and for whole-timeslice reads (`isel(time=k)` = exactly one chunk on a
single-block store, one chunk per 500k block on a split store — how the
statistics tables read). It is only a mismatch for *per-trajectory* reads on
single-block stores, which is why you read column-major there. (The
particle-axis chunking shipped 2026-08-16 — TODO 5.4; existing outputs keep
their old layout, do NOT re-chunk them.)
