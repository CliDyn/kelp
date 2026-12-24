# A run made by several jobs

## A run resumed across jobs (`kelp run --resume`) is ONE store

A run chained with `kelp run --resume` appends every job to the same trajectory store and
continues the same statistics store: nothing to concatenate or merge. Read mid-run, the
trajectory store holds the records up to the last checkpoint and possibly a few more (a
killed job may have written past it); the next resumed job truncates those extra records
before it appends, so a value read from the tail between jobs can change. Live-safe: read
only the records up to the last checkpoint — `kelp info --resume <config>` prints the
checkpoint's global step and the trajectory record count, and `load_restart(<the run's
_restart.nc>)["n_records"]` gives it exactly; the statistics store opens at its last complete
generation (`res.attrs["covered_steps"]`). A finished run's standalone restart carries
`run_complete` (`load_restart(...)["run_complete"]`); until then quote the data as PARTIAL.

## Output may be a DIRECTORY of resumable-chain segments

A long run driven by a custom leg driver writes `part_*.zarr` segments (one per checkpoint chunk) plus a
sibling `<name>_restarts/` directory. To read the whole run, concatenate along
the record dimension (`time`; format 1 `obs`) — every segment of ONE format and
ONE `time` `units`, asserted (a chain with a `statistics:` section
also holds one `stats_<step>.zarr` per chunk: keep it out of the segment glob and merge
those stores with `utils/concat_statistics.py --kind legs`, never `xr.concat` —
[in-run-statistics.md](in-run-statistics.md)):

- **Skip the segment still being written** (live-safe, partial run): keep
  segments whose start step ≤ the latest restart step (read precisely from the
  `_restarts` dir); without it, drop the newest segment.
- **A FINISHED archive that was merged or copied needs its restart marker** (a
  `_restarts` dir holding, or linking to, the final restart): without it the live-safe
  rule above silently drops the last segment (a merged multi-year archive lost its
  final segment this way). Before any statistic, assert that the last record is the run end:
  `assert abs(time[-1] - t_run_end) < cadence` (cadence = the record spacing's magnitude).
- **A merge of shards is validated against an independent run**, per particle: the
  correlation of a per-particle quantity (distance from the seed after a few days)
  with the same seeds' values in another run of the same setup (> 0.95 when the order
  is right, ~0 when it is shuffled) plus bitwise spot checks against the shards — not
  an absolute threshold picked in advance (real coastal currents exceeded a 1° limit).
  Gate the statistics job on the validation job with `afterok` — once, when the merge is
  made; an archive already recorded as validated needs only the last-record assert.
  The 0.95 gate is for shards of ONE setup. Two runs of different setups (another mesh, dt
  or forcing) are a comparison, not a merge: print the aligned correlation beside a shuffled
  control — the order is right when the aligned value is far above the shuffled one (≈ 0):
  ```python
  perm = np.random.default_rng(0).permutation(len(b)); print(f"aligned {np.corrcoef(a, b)[0, 1]:.3f} | shuffled {np.corrcoef(a, b[perm])[0, 1]:.3f}")
  ```
- **Concatenate cheaply** — and an empty `_restarts/` beside a FINISHED merged archive is
  the trap above: load every segment, then assert the end:

  ```python
  parts = [xr.open_zarr(p, consolidated=False, decode_times=False) for p in seg_paths]   # time in seconds, units kept in .attrs
  fmt = {int(p.attrs.get("kelp_output_format", 1)) for p in parts}; units = {p["time"].attrs.get("units") for p in parts}
  assert len(fmt) == 1 and len(units) == 1, f"segments mix formats {fmt} or epochs {units}"   # never merge across an engine upgrade
  ds = xr.concat(parts, dim=parts[0]["lon"].dims[1], data_vars="minimal", coords="minimal",   # "time" (format 2) / "obs" (format 1)
                 compat="override", join="override")                                          # release_* (no record dim) kept once
  cadence = float(abs(np.median(np.diff(ds["time"].values))))   # a magnitude: a backward run's labels count down
  ap.add_argument("--t-run-end", type=float, required=True)   # the `time` of the run's last record in seconds, from its config (formula in output-arrays.md); no default: a guessed end hides the missing segment
  t_run_end = args.t_run_end                                    # never read from the archive; the check below is an assert, never a warning
  assert abs(float(ds["time"][-1]) - t_run_end) < cadence, "last segment missing"   # a FINISHED run; a live partial read stamps PARTIAL instead
  ```

  A check on the final gap or on monotonic time cannot see a missing LAST segment;
  only the run's own end, given from outside the archive, can.

  Without `override`, `concat` compares/loads the full `n_particles`-long
  `trajectory` coordinate **once per segment** — at millions of particles ×
  hundreds of segments that **OOMs and is slow** (verified failure). The
  trajectory coordinate is identical across segments (same pre-allocated particle
  set), so `override` is correct.
