---
name: kelp-analysis
description: Use when reading or computing anything from KELP trajectory output (a .nc or .zarr store, or a directory of part_*.zarr chain segments) or from a run's statistics store (*_stats.zarr, the statistics: section) — presence or +N-year maps, cohort or region fractions, section crossings and other events, comparisons of two runs, reversibility, dt ladders, cost or timing numbers from run logs — or when such a read is slow or a statistic looks wrong.
---

# Reading KELP trajectory output

What a run wrote: the trajectory file and, for a run with a `statistics:` section, its statistics store. (The forcing
the run read is not the subject here.)

## Which page for which question

| Question | Read |
|---|---|
| The run had a `statistics:` section: read a map, a rate, a residence time from its store | [references/in-run-statistics.md](references/in-run-statistics.md) (index of the store pages) |
| What `status`, `time`, `release_*`, `vel_*`, module properties and 1-D summaries hold; stores of format 1 | [references/output-arrays.md](references/output-arrays.md) |
| A big store, a slow read, how the chunks lie | [references/reading-fast.md](references/reading-fast.md) |
| A run resumed in several jobs, a folder of `part_*.zarr` segments, merged shards | [references/runs-across-jobs.md](references/runs-across-jobs.md) |
| Fractions by release cohort, presence or +N-year maps, survival, uncertainty | [references/cohorts-and-denominators.md](references/cohorts-and-denominators.md) |
| Section crossings, event counts, the age of an event | [references/events-and-crossings.md](references/events-and-crossings.md) |
| Two runs or two methods against each other | [references/comparing-runs.md](references/comparing-runs.md) |
| Forward and backward round trip | [references/reversibility.md](references/reversibility.md) |
| Convergence of an event statistic with the time step | [references/dt-ladder.md](references/dt-ladder.md) |
| Cost and timing numbers from logs, store or re-run | [references/timing-and-cost.md](references/timing-and-cost.md) |

## Read by time column, never by particle

The store is chunked in time columns: one chunk holds all particles (or a block of 500 000) at one record or a few.
Picking particles from the file reads the same bytes as reading all of them, so read blocks of columns once, feed every
statistic in that one pass, and pick particles in memory. Inside the block everything is vectorised, never a loop over
particles:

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

Pick `block` so that `n_particles * block * 8 * (number of variables)` is a few GB. Open Zarr stores with
`consolidated=False`. The reads move tens of GB: the first line of the plan is the command that runs them on a compute
node, never on the login node (`srun --partition=<CPU partition> --cpus-per-task=8 --mem=64G python stats.py …`).

## The arrays in short

- `lon`, `lat`, `z`, `status` have the shape `(trajectory, time)`; `z` is depth, positive down, in metres. `trajectory`
  holds the global particle numbers: join a seed row or a pulse by them, never by position.
- `status`: 1 alive, 2 beached, 3 outside, 4 not released, 5 expired (only with `time.max_age_days`), 6 surfaced,
  7 settled, 8 retired (only when a module of the run declares them). Dead, beached and settled particles keep their last
  position: take `status == 1` for live paths and maps. Icebergs are 6 (drifting) or 7 (aground), never 1; surface oil
  slicks are 6, while 3-D entrained oil droplets are 1.
- `time` decodes to dates at the END of each recorded step; for seconds open with `decode_times=False`. The first record
  is one output interval after the release: the origin is `release_lon`, `release_lat`, `release_z`, `release_time`.
- No attribute `kelp_output_format` means the old format 1: other `time`, no `release_*`; read
  [references/output-arrays.md](references/output-arrays.md) before using it.
- A `.nc` file is locked until the run closes it; a `.zarr` store can be read during the run.
- **Bed end line** (3-D z-level node, element, and HEALPix runs): `bed: N particles met a step of the bed (M steps, K of them held back), ... came onto the bed (...)` counts wall slides, steps returned to the start ("held back"), and particles placed on the cell bed (`docs/vertical/bounds.md` §4). Many held steps indicate a long `numerics.dt` against the cells or particles sitting in bed corners.

## Rules that hold for every number

**Defaults and checks.** Which tables to write, how an event is defined and which
uncertainty to quote are DEFAULTS below. When the owner asks for another definition, a
different statistic or another interval, compute what was asked, reuse the reading
pattern and the masks, and add one line on how it differs from the default and why the
default exists, if that matters for the number. The CHECKS hold for any statistic:
column-major reading; the status mask the product needs (live positions and both
records of a crossing: `status == ALIVE`; state counts keep every status; `ALIVE|BEACHED`
is the beaching sensitivity); time from each particle's own release; a denominator on
every number; cohorts the run does not cover are dropped or censored; for a claim about
the whole run, an `assert` (never a warning) that the last record matches the run's own
end — a live partial product instead stamps `data through <date> — PARTIAL`.
The handback has a section `Defaults not used / checks skipped`, one line each:
`<default> — owner's choice: <what>` or `<check> — <condition not met>`.

- **Hand over only numbers the script printed**: quote them from its pasted output.
  Before the run, each is a `<file: column>` placeholder naming one value the script
  writes — never an illustrative value, a remembered one, or a peak read off a map.
  A sentence with a comparison word (dominate, rare, peak, stronger, earlier) is a
  claim: it gets its `<file: column>` placeholder too, or it is cut. Interpretation (a
  mechanism, "dominated", "most", "earlier") goes to a separate "to discuss" list in the
  handback, not into the caption file. Hedging ("may", "consistent with") does not turn a claim
  into a non-claim; a number typed into a string, or a unit changed by hand, counts as typed.
- **Every handed-over number gets a provenance row** in a table the script writes, five fields,
  `NOT RECORDED` where the source does not say; a number worked out interactively is first saved
  as a script. The engine commit comes from the data's own metadata (run store attributes, the
  metrics file, the ledger), never from the clone that reads it:
  ```python
  PROV_COLS = ["value", "producing_script_at_commit", "file_key_or_column", "command", "engine_commit_of_data"]   # one row per handed-over number
  ```
- **Round once; average raw values; read the table back.** Round at print time, once, from the
  stored full-precision value (a value already rounded is never rounded again). Means and ratios
  come from raw values (Σ passed / Σ items, or unrounded per-row values), never from a rounded
  column. Every table file is read back in the same script, by VALUES — an unquoted comma in a
  label shifts the columns and keeps the shape:
  ```python
  import io
  df.to_csv(out_csv, index=False)        # pandas / csv quote labels with commas; a "# data through …" line above the header is fine
  body = "".join(l for l in open(out_csv) if not l.startswith("#"))      # stamp lines above the header; a "#" inside a cell stays
  pd.testing.assert_frame_equal(pd.read_csv(io.StringIO(body), dtype=str, keep_default_na=False),
                                df.astype(str).where(df.notna(), "").reset_index(drop=True), check_names=False)   # numeric, text, mixed, wide (unstack/crosstab) tables; NA = empty cell
  ```
- **Four traps, each with its page.** A presence map (every record from the release to τ) is not a map at age τ. A
  particle that has not reached age τ is censored, not "retained". Every fraction names its denominator, by default all
  released. Ages count from each particle's own release
  ([references/cohorts-and-denominators.md](references/cohorts-and-denominators.md)).

## Provenance and partial runs (output contract)

Every table and figure this plan produces carries the literal line
`data through <YYYY-MM-DD> — PARTIAL` until the chain is finished. A value used only for a stamp
(the data-through date, the forcing's first timestamp, a released count in a title) is optional:
read it from the store or its config, or stamp `NOT GIVEN` — it never stops the script. Three more
obligations, each in its own shape in the PLAN:
```
[ ] chain-smoke: the pipeline was run end-to-end on <path of a chain-smoke trajectory> BEFORE real output existed
| provenance | counts/histograms: ALL particles | per-particle tracks: SUBSAMPLE (cache_every = <N>) |
Domain review of this PLAN (not only the code): <name>, <YYYY-MM-DD>
```
never infer the statistical sample size from the cached tracks.

- A cache's per-particle tracks are a **subsample** (`cache_every`); its
  counts/histograms are all-particle — never infer the statistical sample size
  from the spaghetti density. Before re-deriving a suspected shortcut, check
  provenance by counts (the "2 M subsample" worry was wrong; the caches were
  all-particle).
- Build the analysis **partial-safe from day one**: skip the segment being
  written, stamp every table/figure `data through <date>` + `PARTIAL`. Smoke
  the whole pipeline on a chain-smoke trajectory before real output exists.
- Get a **domain review of the analysis plan** (not only the code); keep the
  old product as an appendix when the question changes (e.g. an Eulerian
  "where at τ" product superseded by event-based fates).
