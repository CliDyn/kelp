# Cohorts, denominators, uncertainty

## Cohorts are arithmetic, not bookkeeping

- **Pulsed release** (`time.n_pulses`, or `time.release_dates` with one pulse per date
  and `n_pulses` = the number of dates; the dates are the store's global attribute
  `release_dates`, comma-joined): pulses are contiguous id blocks in release
  order, so particle `i` has `pulse = i // n_seed`, `seed = i % n_seed`
  (`n_seed` = rows of the seed file):
  ```python
  P = n_seed * n_pulses; i = np.arange(P); pid = i // n_seed; sid = i % n_seed   # vectorised, never per particle
  # a store stamped independent_shards = 1 is SHARD-major: apply the formula per shard block
  # (attribute shard_counts; each shard is pulse-major over its own seed block), or read
  # each particle's release_time (format 1: its first non-NaN record)
  z0 = ds["release_z"].values   # per particle (format 2); format 1: seeds[sid, 2] — seed metadata by sid, never by the particle id
  ```
  Decade/season come from the pulse's release
  date (`release_time`), the depth band from the release depth (`release_z`; format 1:
  seed-file column 3, the same in every pulse). No cohort table is needed; carry seed metadata (`kind`,
  `pair_of`) next to the seed file and **exclude illustrative seeds** from every
  statistic — when such metadata exists; without it the handback says "no seed metadata:
  none excluded" and the script runs (never a required file, never a refused extra column).
- **Release** of a particle = `release_time` / `release_lon/lat/z` of the store (format 2);
  format 1: its first non-NaN record (dormant `NOT_RELEASED` positions are written as NaN —
  up to one record interval after the true release); a restart file gives the step directly
  (`restart_release_step`).
- **Derive the time axis from the data, never from the cadence.** A resumed
  chain written before 2026-09-22 has *segment-local* record cadence: one chain wrote
  18 records per 91-step segment at 5 days with a **6-day interval at every one of its
  hundreds of seams** (since then the cadence follows the global step; the rule below
  holds for both).
  `k = k0 + years·365/cadence` is wrong there; use
  `np.searchsorted(time, t_release + tau)` per particle (`time` and `release_time` in seconds:
  `decode_times=False`; a backward run counts DOWN — with `sgn = np.sign(time[-1] - time[0])`,
  `np.searchsorted(sgn * time, sgn * t_release + tau)`), and print the REALISED lag
  next to every table (median and range of `sgn * (time[k] - t_release) - tau`). The calendar
  anchor is `time.attrs["units"]` + `calendar` (format 2; to dates:
  `cftime.num2date(t, units, calendar)`); format 1 — see [output-arrays.md](output-arrays.md).

## Two products, three denominators

- **Presence integral vs snapshot — the biggest correctness trap.** `PROB`
  accumulates density at *every* record in each particle's 0→τ window and is
  dominated by slow early residence near the source ("everyone stays home");
  `PROB10` takes *one point per particle* at exactly +τ from its own release.
  They gave opposite conclusions on the same run. Keep
  both, label them, never use the presence integral for a dispersal claim.
- **State the denominator on every number.** `export_frac = N_exited / N_born`,
  `region_frac = n_R / N_born` ("where they go": dead and exited particles are rows of their own, so
  the rows add to 1), `alive_frac = N_alive / N_born`; the share among survivors `n_R / N_alive` goes
  beside it, labelled "of survivors".
  Born-only denominators mean later pulses never retro-change an earlier cohort.
  A particle that has not yet reached lead time τ is **censored**
  (Kaplan–Meier), not "retained"; drop cohorts whose +τ window the run does not
  cover — check the availability matrix before a table row (the cohorts released
  within τ of the end of the run once showed a spurious 8–9 % in every band
  because only their earliest releases had reached +τ and the rest were
  silently counted as not-retained).
- **Mask by status, always.** A dead (`OUTSIDE`) particle keeps its frozen last
  valid position — inside the box, it counts as "inside" unless you require
  `status == ALIVE`. `BEACHED` is the one reversible status (resuspension);
  report `ALIVE` and, when beaching was on, `ALIVE|BEACHED` as a sensitivity.
  `EXPIRED` (status 5, runs with `time.max_age_days`) is an end of its own: the
  particle reached its maximum age, it neither left the domain nor stranded, so
  count it as a separate row ("expired") in a fate table, not as `outside`. A lead
  time τ beyond the maximum age is never reached: keep τ ≤ `max_age_steps · dt`.
- **Before any table row, fill the lines that apply to the statistic in the plan**
  (`n/a — <reason>` for one that does not apply):
  ```
  N_born = <…>;  N_alive = <…>;  export_frac = N_exited/N_born;  region_frac = n_R/N_born (n_R/N_alive beside it, "of survivors")
  AVAILABILITY: cohorts whose latest release + tau exceeds the last record are DROPPED, not averaged
  CENSORED: a particle not yet at tau is censored (Kaplan–Meier), never "retained"
  LOOP BOUND: k_end = max over cohorts of (k0 + tau), NOT n_records of the first cohort
  UNCERTAINTY: <method> — default the spread across pulses; a requested binomial interval is given, named, with the shared-field caveat
  AGE HORIZON: H = <yr> — releases with release + H ≤ last record, events with age ≤ H; tail beyond H from releases followed <H_TAIL> yr
  DATA THROUGH: <YYYY-MM-DD> — PARTIAL until the chain is finished
  ```
  (the last cohort silently never reached its +τ once).
- **Default uncertainty on a cohort fraction: the spread across its pulses** (or a
  block bootstrap over pulses): the same seeds repeat in every pulse and share one
  velocity field, so particles within a pulse are not independent samples. If the owner
  or a reviewer asks for a binomial interval, give it, name the method (Wilson,
  Clopper–Pearson) and state in one line that it is too narrow for that reason; the
  pulse spread may go beside it as additional information.
- **Two rates in a pulsed run with outflow:** "particles/s" is ambiguous —
  quote allocated AND active particle-steps (one pulsed run: 43 % of allocated
  particle-steps were dead; max alive 57 % of allocated).
- **Events versus delayed snapshots; section crossings.** An event count is on the EVENT time
  axis, a +τ map on the RELEASE axis — every table column and caption names the decade as
  release or crossing decade. The rules, the whole crossing loop (masks, interpolation, release
  age, the default every/first tables, calendar columns), the age link to a +τ map, the AGE of
  an event in a pulsed run (one horizon H, the tail beyond H) and a calendar-year event series
  (age cut, share removed per year) are in
  [events-and-crossings.md](events-and-crossings.md) — its two blocks after
  the loop are the code for both. By default every count table keeps `dir` (S and N are not
  summed), and the script prints — the caption states — that an excursion shorter than the
  record interval is missed.
- Bin on an equal-area grid, or divide lon/lat counts by the true cell area,
  at high latitude (a 1° cell shrinks ×3 across 70–80 °N); the mesh-element
  alternative is `compute_presence_density_mesh(..., normalize="per_area")`.
