# Worked examples

Task: *"backtrack 500 floats from the Lofoten eddy at 3°E 70°N, 3D, sampling
temperature, over the past 60 days on the Arctic monthly means."*
→ FESOM2 3D (`Fdrift3D: true`, `max_levels: null` — trim only if RAM forces it),
`mesh.rotation: fesom2` (poleward of 60°), `time_dir: -1.0`,
`sample_vars: [temp]`, `temporal_interp: true` (12 monthly snapshots),
`dt: 3600`, `n_steps: 1440` (the middles of months lie 29.5 or 30.5 days apart, so `dt`
must divide 12 h), `time_averaging: mean`; seeds = the rotate-in /
unrotate-out recipe of step 2 at (3, 70), n=500, plus a depth column if a
release depth is given; output `.nc`; command = the SLURM sbatch at 16 threads
(500 particles do not fill a node — the thread scan decides). Verify with
`kelp info` first.

Task: *"release 200 particles near 5°E 60°N every day for a week and track them
forward for a month."*
→ FESOM2 2D, `time_dir: 1.0`, `temporal_interp: true`, `dt: 3600`; seeds =
`generate_around_point` at (5, 60), n=200 (one pulse's worth); delayed release
via `time.n_pulses: 7`, `pulse_interval: 86400` (→ 1400 particles, a pulse per
day; pulses on days 0…6, last release at day 6); `n_steps` set so `n_steps·dt`
covers the last release (day 6) + 30 days of drift = 36 d, i.e. `n_steps = ((7 − 1)·86400 + 30·86400)/3600 = 864`. Frozen particles read
as NaN until their day. Adding `time.max_age_days: 30` (720 steps of 3600 s) stops
every pulse after exactly 30 days, so all seven pulses get the same follow-up
instead of the first pulse drifting 36 days. Ready template (continuous pulsed
release): `examples/config_global_2d_10yr.yaml`.

Request: *"release 200 particles near 5°E 60°N on the 1st of March, June and
September 2005 and follow each release for 60 days."*
→ as above, with `time.release_dates: ["2005-03-01T00:00", "2005-06-01T00:00",
"2005-09-01T00:00"]` (no `n_pulses`, no `pulse_interval`: three dates are three
pulses, 600 particles) and `time.max_age_days: 60`; the run starts at or before
the first date (`start_date: "2005-03-01"`), and `n_steps` reaches the last date
plus 60 days: `(92 + 92 + 60)·24 = 5,856` steps of 3600 s. With
`temporal_interp: true` the run starts at the `start_date` instant, so whole-hour
dates are on the grid; in discrete mode with `time_averaging: mean` the run starts
at a window centre (12:00 for daily means) and the dates must be at 12:00. Check
the pulse table with `kelp info config.yaml` before the launch.
