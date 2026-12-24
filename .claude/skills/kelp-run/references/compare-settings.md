# Comparing two settings

- **Comparing two settings (dt, integrator, interpolator):** one identical
  filtered seed file, `temporal_interp: true` on BOTH legs (discrete mode
  reads one file record per step and refuses a `dt` unlike the record spacing,
  so it cannot compare step sizes), the same
  `grid_hash_cell_size`, diffusion OFF (the counter RNG is keyed by step
  index — a finer dt draws different noise), `output_freq` chosen so both
  legs record at the same wall-clock cadence; then compare on the common
  survivors and by regime, never by one global median (the
  `kelp-analysis` skill has the recipe). Sub-forcing-timescale physics
  (episodic sinking invisible to daily means) cannot be recovered by
  integrator refinement — change the question, not the step. A SCRIPT that
  sweeps a setting with `track_particles` (a convergence table, a laptop
  sweep) runs each leg like this and writes the engine it ran next to its
  result table — a hash cited in a README or a report must be on main or
  carry a tag, so a branch that will be rebased gets a local tag first
  (pushing it is the owner's call):
  ```python
  rec = track_particles(mesh, ds, reader, lon0, lat0, n_steps=int(round(T / dt)), dt=dt, integrator=INTEGRATOR,
                        temporal_interp=True, file_times=file_times, file_dt=file_dt, output_freq=int(round(RECORD_S / dt)))
  A = rec.to_arrays()   # (T, P), time first; time = seconds since the forcing's first raw record (first resolved record for fesom14 or after readers.apply_time_options), at the END of each recorded step; record 0 = after output_freq steps — the release is A["release_lon"/"release_lat"/"release_z"/"release_time"] (P,)
  kdir = os.path.dirname(os.path.abspath(kelp.__file__))
  git = lambda *a: subprocess.run(["git", "-C", kdir, *a], capture_output=True, text=True, check=True).stdout.strip()
  engine = {"kelp_file": kelp.__file__, "kelp_version": getattr(kelp, "__version__", "unknown"), "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no")), "tags": git("tag", "--points-at", "HEAD").split()}
  # a dirty or untagged HEAD is recorded and warned about, never refused: the tag is needed before the hash is CITED
  json.dump(engine, open(os.path.join(out_dir, "engine.json"), "w"), indent=2)   # next to the result table; a README engine line is pasted from it, after the run
  ```
