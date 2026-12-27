# Comparing two runs or two methods

- **A run invalidated by a bug is superseded, not compared.** The report gives
  the corrected run's numbers only; the old-vs-new comparison goes to a separate
  review-only file, and the report does not mention the old archive.
- **Statuses bitwise, positions statistically.** Bitwise equality is the proof
  for a "same results, faster" change (sharding, layouts, `exact_nearest`);
  anything else is compared on the **common survivors** with the survival
  difference reported separately. "Statistically equivalent" = three numbers:
  survival, a displacement quantile pair (median + p90), a presence-map overlap
  (`edge_leastsq` vs `leastsq` on one regional run: alive 31,409/31,414, median
  349.6/348.4 km, overlap 0.991 at 2° bins).
- **Ensemble statistics of two runs** (mean squared displacement, dispersion, displacement
  quantiles, FSLE pairs) are compared over the particles alive in BOTH runs at that record; each
  run's own-survivor value is at most a labelled sensitivity — its ratio measures who died, not
  how particles spread. Survival stays per run; the survival DIFFERENCE between the runs is its own
  number beside the ratio. The displacement origin is
  the release position `release_lon/lat` of each store (format 1: the seed file; the first
  record is one output interval after release). A
  statistic averaged over scales or classes is quoted with its range and the count per class.
  ```python
  sgn = np.sign(time[-1] - time[0])                                               # -1 in a backward run: its labels count down
  k = int(np.searchsorted(sgn * time, sgn * t_release + tau))                     # lead record from the time axis (seconds)
  common = np.logical_and.reduce([st[r][:, k] == ALIVE for r in runs])            # alive in every compared run
  print({r: int((st[r][:, k] == ALIVE).sum()) for r in runs}, "common:", int(common.sum()))   # beside every ratio
  msd = {r: np.mean(gc_km(rel_lon[r][common], rel_lat[r][common], lon[r][common, k], lat[r][common, k]) ** 2) for r in runs}   # origin = ds_r["release_lon"/"release_lat"].values
  surv = {r: float((st[r][:, k] == ALIVE).mean()) for r in runs}; print("survival", surv, f"difference {100 * (surv[runs[1]] - surv[runs[0]]):+.2f} pp")   # one release; pulsed: divide by the particles released by record k
  ```
  The owner may ask for each run's own-survivor value (an earlier table, FSLE pairs per run): give it,
  with the counts per run and the label "own-survivor sets — includes who died"; the common-set value
  goes beside it. A number the owner asks for is never held back for a check the owner did not ask for.
- **KELP against another program: pair the records by time, never by index.** The first record of KELP is one output
  interval after the start, and the start stands only in `release_*`; another program often writes the start as its first
  record. Paired by index, everything is one interval apart: on one real case that gave a median distance of 7 km
  where 0.23 km was right.
- **Trajectory errors:** median + p90 + p99 + max, normalized TWICE — by path
  length and by the local grid cell (median element edge); **cut by dynamical regime** — a global median hides the effect
  (a dt comparison whose global median was kilometres hid a regional median
  ten times larger and a tail of thousands of kilometres). Publish a per-trajectory error
  (paired particles of two runs) only next to its chaos floor (perturbed-seed twin) and protocol
  floor (same scheme, other frame). The ensemble ratio above is reported on its own — a
  perturbed-seed twin's ratio may go beside it as its noise level, never instead of it.
- Hold the output axis fixed across a swept parameter (`output_freq = 86400/dt`)
  so differences are element-wise; a plateau under refinement = another error
  source. On-edge ties are a bounded class: barycentric µm (max 1.2 mm/yr),
  leastsq-family metres (onset ~11 m, end max 472 m) — not a bug.
- Individual decadal trajectories are not reversible or comparable across any
  code/grid change (Lagrangian chaos); use ensembles.
- First-passage events need a dwell threshold (e.g. ≥ 30 d below the depth)
  and exits are attributed to the last in-domain gateway, not the bare status.
