# Start: laptop, SLURM, a chain of jobs

- **Laptop / interactive:** `NUMBA_NUM_THREADS=<cores> kelp run config.yaml -o out.nc -v`
- **SLURM (HPC):** a small sbatch — one timed run, with
  `OMP/MKL_NUM_THREADS=1` so Numba parallelism is what runs, and
  `NUMBA_NUM_THREADS` set in ONE place (never only via SLURM directives;
  a 256-logical-CPU node's default makes small kernels 25–50× slower):
  ```bash
  #SBATCH --partition=<compute partition> --account=<acct> --nodes=1 --exclusive --mem=0 --time=02:00:00
  #SBATCH --output=%x_%j.log --error=%x_%j.err        # job-id-keyed logs: two runs never overwrite each other
  export NUMBA_NUM_THREADS=128 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # see the thread rule below
  /usr/bin/time -v python -u -m kelp.cli.main run config.yaml -v  # -v prints the per-step Timing summary; -u = unbuffered log
  ```
  `kelp run` line-buffers stdout into a log file on its own, so a log is not
  lost on a wall kill; use `python -u -m kelp.cli.main run …` when
  running a pinned clone via `PYTHONPATH`, and keep `python -u` for custom Python drivers.
  **Thread rule:** 128 (= physical cores; not the 256 logical) only for the
  FUSED paths (2-D leastsq; 2-D barycentric with `temporal_interp: true`; 3-D RK2 node-layout barycentric with
  `w_interp: barycentric` or `nearest`); the UNFUSED 3-D paths (rk4, sigma, `w_interp: leastsq`,
  `walk`) are memory-bandwidth-bound and saturate at 16–32 threads — more
  cores only queue, so use the shared partition with 16–32 CPUs, or shard the particles
  into several processes (the `kelp-experiment` skill). A 20 k-particle
  run is I/O-bound at any thread count. **Partition:** the shared partition is
  the default for agent-driven legs — there memory is granted PER CPU (read
  the per-CPU default and the wall limit from `scontrol show partition
  <name>`), so `--cpus-per-task` is the RAM lever as well as the thread
  lever; an exclusive full node only for timing-sensitive or full-node work,
  with `--mem=0` always (`--hint=nomultithread` otherwise halves the node's
  memory). Extraction on the shared partition, tracking on the compute
  partition; ≤ 5 concurrent jobs, one node.

- **Run longer than one job's wall clock** (a multi-decade run vs. an 8-hour
  compute limit): submit the same command as a chain of jobs,
  `kelp run config.yaml --resume --max-wall <budget>` (jobs chained with
  `--dependency=afterany`, or one job name with `--dependency=singleton` — never
  `afterok`: a budget stop exits 75). Each job stops at a step boundary before its
  budget with a complete checkpoint and exit status 75; the next continues the same
  trajectory store and statistics store from it, bit for bit like one uninterrupted
  run; a job after the end prints one line and exits 0. The budget clock starts with
  the command (mesh load and compilation count), so size `--max-wall` from the job's
  `--time` minus what runs before `kelp` starts and your headroom, from your own
  measured times (`docs/running/resume.md`, "Sizing"). Several shards in one job: by default
  add `--stop-every N` so all stop at the same global step. A job without `--resume` replaces the existing output and
  starts again at step 0; a resumed job refuses a changed run-defining key (mesh,
  inputs, `dt`, `n_steps`, kelp version). Keep `checkpoint_freq` for hard kills. A
  custom driver with numbered kept restarts and per-chunk segments
  (`write_restart_file`) stays for chains that need them (kelp-experiment); see
  [`docs/running/resume.md`](../../../../docs/running/resume.md) and
  [`docs/io_and_time/restarts.md`](../../../../docs/io_and_time/restarts.md).
