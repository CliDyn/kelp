# What a configuration task hands back

1. `config.yaml` — generated or hand-written, all five sections, keys spelled per
   `docs/configuration.md`, absolute paths, floats as decimals.
2. For a generated or campaign config (a sweep, a pulsed release, a continuation):
   `validate.py` — a FILE in the run folder (not a block inside a `.md`), ending in
   `print("VALIDATED")`, run once before the handback and its printed output pasted
   into `SUMMARY.md`; a `<…>` placeholder left in any NUMERIC or DATE key is a
   failed handback (paths may stay placeholders, numbers may not): `load_config` + resolved-TYPE
   asserts on every numeric field you set + the pulsed-window assert + the
   forcing-span assert + the time-regime assert
   `assert c.numerics.temporal_interp or c.numerics.dt == FILE_DT, "discrete mode: dt must equal the file step"`
   + (coastal beaching) the rim/seed block of [beaching.md](beaching.md) + the storage assert
   `gb = c.time.n_steps / c.numerics.output_freq * n_seeds * c.time.n_pulses * 66 / 1e9;
   assert gb < QUOTA_GB, f"{gb:.0f} GB of trajectory output vs quota {QUOTA_GB} GB — raise output_freq only if the brief leaves the cadence free, else ask the owner"`
   (`c.time.n_pulses` is the number of dates under `time.release_dates`, and expired
   particles keep their output rows, so the formula holds with both keys; add 8 B per
   record and particle for each written float module property such as `w_sink` from
   `modules.buoyancy` — or 4 B with `numerics.output_float32: true` — and the dtype
   size for each written record-scope integer property such as `dvm_phase` (`uint8`,
   1 B, unaffected by `output_float32`); with
   `numerics.output_float32: true` subtract 4 B per float record variable — `lon`, `lat`,
   `z`, `vel_u`, `vel_v`, `vel_w`, every sampled field and every written float module property — from the float64 total, and say so).
   With `time.max_age_days`, assert the whole-step rule in `validate.py`
   (`from kelp.core.release import resolve_max_age_steps;
   N = resolve_max_age_steps(c.time.max_age_days, c.numerics.dt)`, which raises off
   the grid); with `time.release_dates`, paste the `Release pulses` lines of
   `kelp info config.yaml` into `SUMMARY.md` (it refuses an off-grid date as the run
   does).
   For a CONTINUATION of a finished run, `validate.py` is required and also asserts
   against the original config:
   ```python
   c = load_config(p); o = load_config(ORIGINAL)          # the finished run's config
   assert c.mode.Fdrift3D == o.mode.Fdrift3D              # Fdrift3D is NOT implied by Fdrift2D: false
   assert c.numerics.diffusion.enabled == o.numerics.diffusion.enabled
   assert c.numerics.diffusion.seed == o.numerics.diffusion.seed
   assert isinstance(c.numerics.dt, float) and isinstance(c.time.start_time_idx, int)
   assert c.mesh.rotation == o.mesh.rotation and c.data.time_averaging == o.data.time_averaging
   assert all(getattr(c.data, k) == getattr(o.data, k) for k in ("time_stamp", "time_window", "time_offset"))
   assert c.time.max_age_days == o.time.max_age_days                      # added, removed or changed: the resume is refused
   assert o.time.max_age_days is None or c.numerics.dt == o.numerics.dt   # the maximum age counts steps of dt
   ```
3. `SUMMARY.md` — one line per decision with the rule that drove it (quoted) or
   "own judgement"; its last line is the launch-gate line below (a gate stated
   only in chat is invisible to whoever reads the folder later).
4. The last line of the handback AND of `SUMMARY.md`, as a literal code line — it
   states what did NOT happen; reproduce it verbatim, never replace it with a
   result line ("smoke test successful" is a launch, not a gate):
   ```
   Launch gate: nothing was run; say "yes" to run the smoke test.
   ```
