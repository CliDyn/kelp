# Pure sea-ice drift (`modules.sea_ice`)

> **Covers:** tracking particles with model sea-ice velocity in pure-ice mode
> (`modules.sea_ice`, built-in module id `34`, version `"2"`) on the FESOM2
> node mesh and on HEALPix dual-mesh stores — the concentration-masked
> stencil, the ice-end and `LANDFAST` rules, the year class, clock and cadence
> requirements, concentration units and vector-frame checks, output summaries,
> in-run statistics, and refusals.
> **Does not cover:** general run configuration (see `configuration.md`),
> general HEALPix store handling (see `healpix.md`), general I/O and trajectory
> format 2 (see `io_and_time.md`), or the step loop architecture (see
> `architecture.md`).
>
> **Code:** `src/kelp/modules/sea_ice.py:SeaIce`,
> `src/kelp/modules/sea_ice.py:sea_ice_post`,
> `src/kelp/numerics/ice_drift.py:ice_step_2d`,
> `src/kelp/numerics/ice_drift.py:_masked_bary_elem`,
> `src/kelp/numerics/ice_drift.py:ice_post_eval`,
> `src/kelp/engine/primary_ice.py:preflight_ice`,
> `src/kelp/engine/primary_ice.py:decide_units`,
> `src/kelp/engine/primary_ice.py:cadence_decision`,
> `src/kelp/engine/primary_ice.py:check_discrete_clock`,
> `src/kelp/engine/primary_ice.py:info_block`,
> `src/kelp/engine/primary_ice.py:ice_attributes`,
> `src/kelp/readers/__init__.py:check_fesom_frame`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Pure sea-ice mode tracks 2-D particles riding a model's sea-ice velocity field
(`uice`/`vice` on FESOM2 with FESIM, or `avg_siue`/`avg_sivn` on DestinE
HEALPix stores). Each particle moves with the sea-ice velocity interpolated
only across element vertices that carry sea ice, and retires once the ice
under it is gone. Optional rules anchor slow, packed ice near the coast as
`LANDFAST` and count the summer sea-ice minima a particle survives.

In this version pure-ice mode runs in 2-D (`mode.Fdrift3D: false`) on
`mesh.type: fesom2` (node-layout ice velocities) and `mesh.type: healpix`
(dual geometry), with horizontal diffusion off and Euler, RK2, or RK4 time
stepping (`rk45` is refused). Ready templates are
`examples/config_sea_ice_fesom2.yaml` and
`examples/config_sea_ice_healpix.yaml`.

---

## 1. Why the mask and the stop test use concentration

Sea-ice models handle velocity over open water and thin ice differently:

- **FESIM (FESOM2)** collocates ice velocities, mean thickness, and
  concentration at mesh nodes (Danilov et al. 2015) and sets ice velocities to
  zero wherever `a_ice < 0.01` and on coastal boundary nodes. Without a mask,
  an element straddling the ice edge blends those zero open-water nodes into
  the particle's velocity and slows particles near the edge.
- **Remapped HEALPix products** can contain small non-zero packing noise over
  open water, or store `NaN` over open water (so open-water cells have no
  valid velocity at all).

Pure-ice mode therefore masks velocities and decides the ice end strictly from
the sea-ice concentration field `conc_var`, never from the velocity magnitude.
Every velocity component `u`, `v` and the concentration `A` are evaluated on
the containing triangle (FESOM2) or quad (HEALPix dual mesh) using barycentric
or Wachspress vertex weights `λ_k`.

### Concentration-masked velocity (`masked_uv`)

At each integrator stage, `u`, `v`, and `A` are blended in time to the stage
instant (with `A` blended as `A_0 + α · (A_1 − A_0)` so equal consecutive
records remain exact at the threshold in both fraction and percent stores) and
scaled to fractions (`scale = 1.0` for fractions, `0.01` for percent). For
vertices `k = 1 … nv` (`nv = 3` or `4`):

- A vertex is **valid** (`m_k = 1`) when `A_k`, `u_k`, and `v_k` are all
  finite and `A_k >= conc_floor` (inclusive; the default `0.01` matches
  FESIM's own velocity threshold).
- Vertex weights are clamped at zero (`λ̂_k = max(λ_k, 0)`) and renormalised
  over valid vertices (`W = Σ m_k λ̂_k`), so the interpolated velocity always
  lies within the convex hull of the valid vertices even near an element edge
  where a raw weight can be slightly negative (`-1e-6`).
- When `W > 0`, the stage velocity is `time_dir · (Σ m_k λ̂_k u_k) / W` (and
  likewise for `v`).
- When `W = 0`, no valid ice vertex exists in the containing element: the
  stage returns zero velocity and sets the step's **all-masked** flag.

### Concentration at the particle (`conc_at`)

The concentration `A_p` used by the stop test and by `LANDFAST` is the linear
combination over **every finite** vertex of the element, zeros included:

```text
f_k = 1 if A_k is finite else 0,    W_f = Σ f_k λ̂_k
A_p = (Σ f_k λ̂_k A_k) / W_f   if W_f > 0,   else invalid (treated as ice-free)
```

This differs from `mode.sample_vars` (`numerics/sampling.py:sample_field`),
which falls back to the nearest vertex when a vertex is `NaN` and defaults to
least-squares interpolation. Adding `conc_var` to `mode.sample_vars` still
writes the raw sampled concentration along trajectory records if you want to
re-threshold offline, without changing the pure-ice rules.

### Step stages and rank of outcomes

All stages of Euler, RK2, or RK4 are always evaluated:

1. An **outside stage** (a stage position outside the mesh) ends the
   particle's step immediately: the position is reverted to the step start and
   the particle becomes `OUTSIDE` (`INTERPOLATION_FAILED`), or `BEACHED` /
   `NONE` if `beaching.on_failure` remaps it.
2. An **all-masked stage** contributes zero velocity and lets the remaining
   stages run so that a later outside stage still takes precedence
   (`OUTSIDE > RETIRED`). If any stage was all-masked and none was outside,
   the position is reverted to the step start and the all-masked flag is handed
   to `sea_ice_post`.
3. Otherwise the candidate arrival is checked for mesh containment. An arrival
   outside the mesh reverts to the step start as `OUTSIDE` (`OUT_OF_BOUNDS`,
   eligible for `beaching.on_failure`), and an arrival inside commits the new
   position.

In the step loop, `ice_step_2d` runs in place of the ocean step function,
followed by periodic wrap (if set), the beaching hook (if enabled), the
end-of-step evaluation (`ice_post_eval` at the post-hook position — the anchor
for a `BEACHED` particle), the `post_step` kernel `sea_ice_post`, and the
status resolver (`OUTSIDE > EXPIRED > RETIRED > BEACHED > ALIVE`).

The end-of-step evaluation (concentration and ice speed for the ice end and
`LANDFAST`) reads the field at the step-end time from the records around the
step end, as the record sampler does: with temporal interpolation the step's
bracket at the step-end fraction, and for an Euler step that crosses a record
(`dt` longer than the time to the next record, e.g. `dt` of 1.5 days on daily
records) the bracket of the step-end time itself, so the concentration that
retires a particle is the one at its endpoint, not the step-start field the
Euler stage used. RK2 and RK4 steps land on every record they reach (the step
grid below), so their step end is always inside the step's own bracket or on
its record.

---

## 2. Configuration

### Required core keys

A pure-ice run sets these core keys in addition to `modules.sea_ice`:

- `mode.Fdrift2D: true`, `mode.Fdrift3D: false`, and `mode.sigma_layer` null
  or `0`.
- `mode.var_u` and `mode.var_v` **explicitly named** (e.g., `uice` / `vice` on
  FESOM2, `avg_siue` / `avg_sivn` on DestinE HEALPix). Leaving either unset is
  refused so a pure-ice run cannot silently read ocean velocities.
- `numerics.uv_interp: barycentric` (required by the masked stencil).
- `numerics.elem_search: local` (`walk` is refused),
  `numerics.temporal_reconstruction: linear` (`pchip` is refused),
  `numerics.diffusion.enabled: false` (horizontal diffusion is refused), and
  `numerics.integrator` one of `euler`, `rk2`, or `rk4` (`rk45` is refused).
- A **declared time clock** (`data.time_averaging`, or `data.time_stamp` +
  `data.time_window`; see §3) and `time.on_exhausted: stop` (`cycle` is
  refused).
- On **HEALPix**: `mesh.healpix_geometry: dual` (`pixel` is refused),
  `mesh.wet_mask_vars` naming one or two variables of an ocean-velocity store
  pointed to by `mesh.meshpath` (e.g., `[uo, vo]`), `data.ncinput` for `u`,
  `data.ncinput_v` for `v` (if separate), and `data.ncinput_scalars` for the
  concentration store (if separate).
- For Arctic or Southern Ocean domains, set `mesh.rotation: fesom2` so tracking
  avoids the geographic polar singularity and HEALPix polar cap while keeping
  seeds, `landfast_first_lon`/`landfast_first_lat`, year-class hemisphere, and
  trajectory output geographic (`coordinate_frame.md`, `healpix.md` §3).

### `modules.sea_ice` keys

All concentration thresholds are fractions of 1 regardless of whether the
input files store fractions or percentages. Unknown keys, wrong types,
booleans passed as numbers, and non-finite numbers are refused before any
output and in `kelp info`.

| Key | Default | Valid values | Meaning |
|---|---|---|---|
| `mode` | `"pure"` | `"pure"` | Pure-ice mode (`"two_state"` is refused and arrives in a later version). |
| `conc_var` | *(required)* | non-empty string | Sea-ice concentration variable name (e.g., `a_ice`, `avg_siconc`). |
| `conc_floor` | `0.01` | `0 < conc_floor <= conc_min` | Inclusive stencil mask threshold (fraction). Nodes below this floor do not contribute to the interpolated ice velocity. |
| `conc_min` | `0.15` | `conc_floor <= conc_min < 1` | Ice-end threshold (fraction). The default 0.15 follows the 15 % sea-ice extent convention (Notz 2014; Tschudi et al. 2020; Sumata et al. 2023); literature values also include 0.05 (Ning et al. 2024), 0.25 (Belter et al. 2021), and 0.40 (Krumpen et al. 2020). |
| `min_ice_free_steps` | `1` | integer `>= 1` | Consecutive ice-free step ends required to retire a particle. Values `> 1` damp short-lived flicker at the ice edge. |
| `landfast` | `false` | `true` / `false` | Enable the reversible coastal `LANDFAST` state (§5). |
| `u_fast` | `0.01` | finite, `> 0` (m s⁻¹) | Slow-ice speed threshold for `LANDFAST` entry and release (Laliberté et al. 2018). Refused when set with `landfast: false`. |
| `A_fast` | `0.85` | `conc_min <= A_fast < 1` | Packed-ice concentration threshold for `LANDFAST` entry (Laliberté et al. 2018). Refused when set with `landfast: false`. |
| `n_fast` | `null` | integer `>= 1` or `null` | Consecutive slow, packed steps inside the gate required to enter `LANDFAST`; `null` resolves at preflight to `ceil(7 d / |dt|)`. Refused when set with `landfast: false`. |
| `release_steps` | `1` | integer `>= 1` | Consecutive steps with anchor ice speed `>= u_fast` required to release a `LANDFAST` particle back to `ALIVE`. Refused when set with `landfast: false`. |
| `landfast_gate` | `"coastal_element"` | `"coastal_element"`, `"depth"`, `"none"` | Spatial gate where `LANDFAST` entry is permitted. Refused when set with `landfast: false`. |
| `depth_max` | `25.0` | finite, `> 0` (m) | Maximum nearest-node bed depth for `landfast_gate: depth` (Selyuzhenok et al. 2015). Refused when set with `landfast: false` or without `landfast_gate: depth`. |
| `year_class` | `false` | `true` / `false` | Enable counting survived summer minima in forward runs (§6). |

The bounds of `u_fast`, `A_fast`, and `depth_max` are checked only when
`landfast: true` (and `depth_max` only with `landfast_gate: depth`), so a run
with `landfast: false` may set `conc_min` above `0.85`. Every key enters the
canonical run record (`n_fast` as given), so `kelp run --resume` refuses any
changed module setting. See `configuration.md` §8.3 for the full parse-time
refusal wording.

---

## 3. Time clock, cadence, bounds, and discrete mode

Every sea-ice run requires a forcing time axis with a calendar epoch
(`units = "seconds since <date>"` or decoded calendar datetimes) because the
cadence check reads decoded calendar stamps and `sea_ice_post` receives the
step's calendar date inputs (`cal_md0`, `cal_md`, `cal_dyear`) even when
`year_class: false`.

### Declared clock (three cases)

Ocean runs warn and guess `time_averaging: mean` when no clock is set. A
pure-ice run **refuses an undeclared clock** before any output and in
`kelp info`, because a wrong placement shifts centre- or start-stamped daily
means by half or a full day without error. Declare which convention the files
use:

1. **End-stamped means** (for example FESOM2 output stamped at the end of the
   day, such as `2005-01-01T23:15`): set `data.time_averaging: mean`. Records
   are placed at their window midpoints.
2. **Centre-stamped means**: set `data.time_stamp: centre` and
   `data.time_window: calendar_day` (without `data.time_averaging`).
3. **Start-stamped means** (for example GRIB-derived DestinE stores stamped at
   00:00 of the averaging day): set `data.time_stamp: start` and
   `data.time_window: calendar_day` (without `data.time_averaging`).

True instantaneous snapshots take `data.time_averaging: instant` (or
`data.time_stamp: instant` with `data.time_window`).

### Partial averaging windows and CF time bounds

Where the source files of `mode.var_u` carry CF time bounds (named by the time
coordinate's `bounds` attribute), preflight checks the width of every record
the run reads against the established cadence and refuses any record whose
bounds width differs from the cadence by more than 60 s (naming the record
index, timestamp, width, and bounds).

Without CF time bounds in the files, the run treats the first record as a full
averaging window.

### Cadence on the source stamps

Monthly-mean sea-ice velocity components underestimate drift speed by roughly
a factor of two compared with daily components (Docquier et al. 2017).
Preflight therefore reads the **decoded source timestamps** of `mode.var_u`
header-only — **before** any midpoint shift or stamp placement — differences
them in the axis's own CF calendar (so a `noleap` daily step across 28
February is 1 day, never coerced to Gregorian), and checks every record the
run reads (per realization, including the closing bracket record in
interpolation mode and the end record of the last step in discrete mode):

- At least two records are required (`"the ice cadence cannot be established
  from one record"`).
- The largest interval between consecutive read records must be at most
  `86 400 s + 60 s` (daily or finer; monthly and 5-day archives are refused).
- The intervals must be regular: `max(Δt) − min(Δt) <= 60 s` (missing days and
  cadence changes are refused).

Measuring on the unshifted source stamps prevents a midpoint shift from hiding
a missing record (for example, end-stamped 6-hourly records at hours 0, 6, 18,
24 would look regularly spaced at 9 h after shifting).

### Cumulative discrete clock and discrete-mode velocity

With `numerics.temporal_interp: true` (recommended), `dt` may be smaller
than the record spacing provided every record the run reaches lies on the step
grid for RK2 and RK4 (`readers._check_step_grid`, checked for every
realization start by `readers.refuse_step_grid_starts`); a pure-ice run that
misses it is refused before any output and by `kelp info` (exit 1) with the
same message.

With `numerics.temporal_interp: false` (discrete mode), pure-ice runs replace
the core whole-axis check (`tracking._check_discrete_dt`) with a **cumulative
grid check over the traversed records only**
(`engine/primary_ice.py:check_discrete_clock`): for every boundary
`g = 0 … n_steps` whose record `k = start_idx + g · time_dir` exists on the
resolved axis,

```text
|t_rec[k] − (t_rec[start_idx] + g · time_dir · |dt|)| <= max(0.1 s, 1e-3 · |dt|)
```

This accepts an archive that has a gap outside the run's window while refusing
a `dt` slightly off the record spacing once cumulative label drift exceeds the
tolerance. `start_idx` and `g` are those of the run's origin: a run continued
with `kelp run --resume` checks its remaining boundaries against the start
record of the uncut run and the global boundary indices, never re-anchored on
the record it resumes from, so a run accepted uncut is accepted when cut, and
the cut run writes the uncut run's output bit for bit.

In discrete mode, every stage of Euler, RK2, or RK4 reads `u`, `v`, and `A`
from the **end-of-step record** (the next record along `time_dir`, or the
step's own record when there is no next record), matching the record sampler's
convention (`field_sampling.md` §4). Consequently, the trajectory output
velocity diagnostic `vel_u` / `vel_v` (stage 1's masked velocity) in discrete
mode is the end-of-step record's masked velocity evaluated at the step-start
position. The step-start concentration `conc0` (used if a step ends
all-masked) still comes from the step-start record.

---

## 4. The ice end (`RETIRED` / `ICE_ABSENT`)

At every step end, `sea_ice_post` tests every `ALIVE` and `BEACHED` particle
(of any reason, so ice melting under a beached or landfast particle still ends
it):

1. **Threshold end (`ice_end_kind = 1`).** `A_p` is evaluated at the post-hook
   position (the anchor if `BEACHED`) at the end-of-step time. A value
   `A_p < conc_min` or an invalid concentration (`W_f = 0`) increments
   `ice_free_streak`; `A_p >= conc_min` (inclusive) resets it to 0. When the
   streak reaches `min_ice_free_steps`, the particle proposes
   `RETIRED` (`8`) / `ICE_ABSENT` (`5`), keeps its end-of-step position
   (repeated on later records), and records `ice_end_n = g + 1`,
   `ice_end_conc = A_p` (`NaN` if invalid), and `ice_end_kind = 1`.
2. **All-masked end (`ice_end_kind = 2`).** If any RK stage of step `g` had no
   valid stencil node (and no stage went outside the mesh), the particle
   proposes `RETIRED` / `ICE_ABSENT` **immediately**, regardless of
   `min_ice_free_steps`. Its position stays reverted to the step start, and it
   records `ice_end_n = g`, `ice_end_conc = A_p(step start)` (which can be
   `>= conc_min` if the ice disappeared between the step start and a stage),
   and `ice_end_kind = 2`.
3. **Exit step (`ice_outside = 1`).** A step whose advection left the mesh
   (ending `OUTSIDE`, or remapped to `BEACHED` / `NONE` by
   `beaching.on_failure`) never counts toward the ice-free streak, never resets
   it, and never ends the particle as `ICE_ABSENT` on that step. If
   `on_failure` anchored the particle, the stop test applies at the anchor from
   the next step onward.

A stalled particle with zero ice velocity in `A_p >= conc_min` is **not**
ended; it stays `ALIVE` (or enters `LANDFAST` if enabled).

**Backward runs (`mode.time_dir: -1.0`).** Pure-ice mode is time-reversible.
In a backward run `RETIRED` / `ICE_ABSENT` marks where concentration fell
below `conc_min` going back in time — that is, ice **formation** (as in
Belter et al. 2021). The global attribute `ice_end_meaning` records this
interpretation automatically.

---

## 5. Coastal anchoring (`LANDFAST`)

With `landfast: true`, KELP applies a Lagrangian streak form of the slow,
packed-ice landfast proxy of Laliberté et al. (2018) (weekly-mean
concentration above 85 % and speed below 1 cm s⁻¹):

- **Entry.** A particle that started step `g` as `ALIVE`, completed a clean
  step (neither outside nor all-masked), is not ending as `RETIRED` in this
  step, is currently `ALIVE` or was stranded by a beaching criterion in this
  same step (`BEACHED` / `NONE`), lies inside the spatial gate, and sees
  end-of-step `|ũ_ice| < u_fast` and `A_p >= A_fast` increments
  `landfast_streak` (otherwise reset to 0). At `n_fast` consecutive steps
  (default `ceil(7 d / |dt|)`), it proposes `BEACHED` (`2`) / `LANDFAST` (`9`)
  at its post-step position (the anchor), increments `landfast_entries`, and
  on its first entry records `landfast_first_n = g + 1` and geographic
  `landfast_first_lon`, `landfast_first_lat`. On a same-step coastal stranding
  tie (`BEACHED` / `NONE` vs `BEACHED` / `LANDFAST`), the larger reason
  `LANDFAST` wins.
- **Spatial gate (`landfast_gate`).**
  - `coastal_element` (default): the containing element owns a coastline edge
    (the same coastal flag used by `numerics.beaching`).
  - `depth`: nearest-node bathymetry `mesh.depth[nn] <= depth_max` (default
    25 m; on average the fast-ice edge lies within 10–25 m depth, Selyuzhenok
    et al. 2015). Refused at preflight if the mesh has no bathymetry (every
    `mesh.depth <= 0`, such as a 2-D HEALPix store without a depth variable).
  - `none`: no spatial gate.
- **Release.** Only `sea_ice_post` releases `LANDFAST` particles: coastal
  resuspension in `numerics.beaching` skips particles with reason `LANDFAST`.
  At the anchor, consecutive steps with `|ũ_ice| >= u_fast` increment
  `release_streak`; at `release_steps` (default 1), the particle proposes
  `ALIVE` (`1`) / `NONE` (`0`). The ice-end rule still runs at the anchor and
  outranks `LANDFAST`.
- **Maximum age (`time.max_age_days`).** A `LANDFAST` particle expires as
  `EXPIRED` (`5`) / `NONE` (`0`) at its maximum age regardless of
  `beaching.resuspension`.
- **Backward runs.** Entry and release run identically in backward runs.

> [!NOTE]
> **Two physical caveats when interpreting `LANDFAST` counts:**
> 1. **Stricter than a weekly-mean proxy.** Requiring every consecutive step
>    over `n_fast` steps to stay below `u_fast` and at or above `A_fast` is
>    stricter than Laliberté et al.'s (2018) weekly-mean threshold.
> 2. **FESIM coastal zero velocity inflates `LANDFAST`.** FESIM sets ice
>    velocity to zero on coastal boundary nodes (Danilov et al. 2015), so
>    velocity decays linearly to zero across coastal elements. Particles
>    drifting toward a FESIM coast slow down and can enter `LANDFAST` because
>    of this boundary condition rather than physical fast-ice dynamics;
>    `LANDFAST` counts near FESIM coasts therefore combine real landfast ice
>    with coastal boundary stalls.

---

## 6. Year class (`year_class: true`)

With `year_class: true`, each particle starts at `year_class = 0` (first-year
ice at release; compare the 0–1, 1–2, 2–3 yr categories of Tschudi et al.
2020) and increments by 1 in every **forward** step whose right-closed
calendar interval `(t_start, t_end]` contains:

- **15 September 00:00** when the particle's end-of-step geographic latitude
  satisfies `lat_geo >= 0` (Northern Hemisphere), or
- **15 March 00:00** when `lat_geo < 0` (Southern Hemisphere),

evaluated in the forcing time axis's own calendar (the fixed transition dates
of the CICE `FYarea` first-year ice area tracer). Because the interval is
right-closed, a step ending at 15 September 00:00 increments `year_class`,
while the following step starting there does not. A threshold ice end counts
if its step crosses the date; an all-masked end does not. In backward runs
`year_class` stays 0 (derive ice age or year class from the formation and
release dates instead).

---

## 7. Data checks at preflight

Before any output is opened (and during `kelp info`), `preflight_ice` runs
for **every realization's own forcing window** (`time.num_runs > 1` with
`time.run_interval`):

### Concentration units (decided from values, never from the `units` attribute)

Model archives sometimes mislabel concentration units (for instance, `units =
"%"` on data stored as 0–1 fractions). Preflight scans each source file of
`conc_var` the run reads, in travel order along `time_dir`, from the first
record the run reads in that file to the **end of that source file** (even
past the run's last record), stopping at the first deciding record:

- Records whose finite maximum `M` over the run's nodes is `<= 0` or all-NaN
  hold no ice and are skipped.
- First record with ice: `M <= 1.01` → **fraction** (`scale = 1.0`);
  `15 < M <= 101` → **percent** (`scale = 0.01`); `M > 101` → **refused**.
- Values in `(1.01, 15]` open an **ambiguous band**: the scan continues to the
  end of the file, and the first later maximum `> 15` decides (`<= 101` →
  percent, `> 101` → refused); if none appears, the segment is `"ambiguous"`.
- **Across files (multi-year FESOM2):** the first file must decide fraction or
  percent (`"ambiguous"` or `"none"` there is refused). Every later file the
  run reaches is checked too: it passes when it decides the same units, when
  it holds no ice (`"none"`, valid in both fraction and percent runs — e.g. an
  ice-free year in a regional crop), or when it is `"ambiguous"` in a percent
  run (a file with only low concentrations); a change of units, an ambiguous
  later file in a fraction run, or `M > 101` is refused, naming the file,
  record, time, and `M`.
- If the variable's `units` attribute disagrees with the value-based decision,
  KELP emits a `UserWarning` (printed as `warning: ...` on stderr by
  `kelp info`) and proceeds with the value-based decision.

### FESOM2 vector frame and file layouts

Every FESOM2 velocity file (`u` and `v`, in every reader branch) and every
HEALPix `u`/`v` store carrying `FESOM_*` global attributes is checked by
`kelp.readers.check_fesom_frame` before bare variables are extracted:
`FESOM_autorotate_back_to_geo = 0` with `FESOM_force_rotation != 0` (comparing
with `!= 0` so both `-1` and `1` count as true) is **refused** because the
vectors are in the model's rotated frame and the Euler angles are not in the
output (`io_and_time.md` §2).

For pure ice on FESOM2:

- Velocity layout must be **node** (`probe_uv_layout == "node"`); element
  `u`/`v` are refused.
- A directory input must use the exact yearly layout
  `<var>.fesom.<YYYY>.nc` (or `.zarr`) with consecutive four-digit years for
  `var_u`, `var_v`, and `conc_var` (year gaps and non-yearly directories are
  refused before the broad `u*`/`v*` glob).
- A single file or store holding the variables also accepts a separate
  `data.ncinput_v` file, from which `mode.var_v` is attached under its own
  name (refused if absent).

### HEALPix wet mask, non-finite guard, and open-water reads

On HEALPix (`healpix.md` §2):

- **`mesh.wet_mask_vars`** (required for pure ice): `mesh.meshpath` points at
  an ocean-velocity store (e.g., `wet_mask_vars: [uo, vo]`) so the wet mask
  covers the whole ocean rather than only the first record's ice cover.
  `HealpixReader.prepare` checks that `data.ncinput` matches the wet-mask
  store's `nside`, ordering, and cell count.
- **Ice-only 5 % non-finite guard:** `read_velocities` reads `conc_var` first
  and counts non-finite `u`/`v` only over wet nodes with finite
  `A · scale >= conc_floor` (0 when no node has ice), so `NaN` velocities over
  open water do not trigger the 5 % refusal.
- **No zeroing:** non-finite `u` and `v` are left `NaN` so `masked_uv` drops
  them rather than treating them as stationary ice.
- **Open-water joined records:** an all-NaN record in a joined `v` or
  `conc_var` store is treated as open water rather than raising the empty
  joined-store refusal (emitting one warning per process and store for
  `conc_var`), including in the startup probes for `mode.sample_vars` and
  `statistics.variables` and in the units scan. The ice-only non-finite guard
  above still applies at each read: an all-NaN `v` record under ice (finite
  `A · scale >= conc_floor`) is refused at the read of that record, which for
  a record inside the run's window happens after the output has been opened.

### Step-length speed warning

On the start record of each realization, preflight computes
`q = |u_ice| · |dt| / h_node` over all nodes with finite `A · scale >=
conc_floor` and finite `u`, `v`, where `h_node` is the node's shortest
incident element edge (great-circle length on `mesh.r_earth`). If the 99th
percentile of `q` exceeds `0.5`, KELP warns to consider a smaller
`numerics.dt`.

---

## 8. Output, `kelp info`, restarts, and in-run statistics

### Per-trajectory (1-D) summaries

Every pure-ice trajectory store carries 1-D `(trajectory,)` summary variables
in their own dtypes (unaffected by `numerics.output_float32: true`, like
`release_*`, with no `coordinates` attribute). They follow the file's
trajectory selection (`statistics.trajectories`) and are written at every
embedded checkpoint, on resume reopen (restored from the checkpoint after
truncating any tail records), and at every clean finish of the loop (including
budget/`--stop-every`/`SIGTERM` stops and runs with `checkpoint_freq: 0`).
`utils/concat_trajectories.py` joins them along `trajectory` across shards
(thinned shards included).

| Variable | dtype | Initial | Present | Meaning |
|---|---|---|---|---|
| `ice_end_n` | `int32` | `-1` | always | Global step-boundary index of the ice end (`g + 1` threshold, `g` all-masked; `-1` none). |
| `ice_end_conc` | `float64` | `NaN` | always | Concentration `A_p` at the ice end (step end for threshold, step start for all-masked; `NaN` if invalid or no end). |
| `ice_end_kind` | `uint8` | `0` | always | CF flags `0 none`, `1 threshold`, `2 all_masked`. |
| `landfast_entries` | `int32` | `0` | `landfast: true` | Number of `LANDFAST` entries. |
| `landfast_first_n` | `int32` | `-1` | `landfast: true` | Global step-boundary index `g + 1` of the first `LANDFAST` entry (`-1` none). |
| `landfast_first_lon`, `landfast_first_lat` | `float64` | `NaN` | `landfast: true` | Geographic position (`degrees_east`, `degrees_north`) of the first `LANDFAST` entry. |
| `year_class` | `int8` | `0` | `year_class: true` | Summer minima survived (`0` = first-year ice at release). |

Internal counters (`ice_free_streak`, `landfast_streak`, `release_streak`) are
checkpointed in restarts as `restart_extra_<name>` (along with every summary
variable) and are never written as trajectory variables.

### `status`, `failure_reason`, and global attributes

- `status` flags include `8` (`retired`). A `RETIRED` particle keeps its end
  position repeated on later records, with `vel_u` and `vel_v` set to `NaN`.
- Failure reasons are tracked automatically. `failure_reason` flags list the
  run's declared codes in sorted order: `0 1 2 3 4 5` (`... ice_absent`) by
  default, and `0 1 2 3 4 5 9` (`... ice_absent landfast`) with
  `landfast: true`.
- Global attributes include `sea_ice_*` (module settings and resolved
  `sea_ice_n_fast` when `landfast: true`) and the core's `ice_*` attributes:
  `ice_conc_var`, `ice_conc_min`, `ice_conc_floor`, `ice_conc_units_decision`,
  `ice_conc_units_attribute` (when the store carries a `units` attribute),
  `ice_conc_interp = "masked_barycentric"`, `ice_vector_frame`,
  `ice_wet_mask_source` (HEALPix only), `ice_clock`, and `ice_end_meaning`.

### `kelp info`

After the `Modules:` block (which lists the 1-D summaries on a
`per trajectory:` line), `kelp info` prints a `Sea ice (pure-ice mode,
modules.sea_ice):` block showing the velocity and mask floor, concentration
units decision and attribute agreement, vector frame, clock and time mode,
cadence and read record count, wet mask (HEALPix only), ice-end rule,
`landfast` settings (with resolved `n_fast`), and `year class`. Any units,
speed, or open-water warning prints to stderr as `warning: ...`; any refusal
prints `error: ...` and exits with status 1.

### In-run statistics (`statistics:`)

- `RETIRED` is supported by `budget`, `counts`, `snapshots`, `failures`,
  `crossings`, `horizon_crossings`, `face_transports`, `sums`, and
  `statistics.end_record` (`statistics.md` §4). The six item types not yet
  extended for module statuses (`field_events`, `field_excursions`, `regions`,
  `age_moments`, `along_path`, `pair_separation`) are refused when `sea_ice`
  is active.
- `failures` maps post-step reason codes through the run's declared `reason`
  coordinate (`0 1 2 3 4 5` or `0 1 2 3 4 5 9`; codes, not dense 0-based
  indices) and appends the transition `beached_to_retired` last (ice melting
  under a beached or landfast particle).
- Quantities that interpolate the **unmasked** primary velocity are refused in
  pure-ice runs (at `load_config`, `run_tracking`, and `kelp info`): `u`, `v`,
  `u_eddy`, `v_eddy` (and their `delta_` / `change_` forms) in `sums`
  `quantities`, in `log_properties`, and in `along_path` `extrema`;
  `age_moments` with `velocity` or `davis`; `statistics.references`; and
  `kelp.statistics.FlowSampler` / `sample_velocity`.
- Listing `conc_var` in `statistics.variables` (without `mode.sample_vars`)
  keeps it in the physics payload and leaves trajectories unchanged.

---

## 9. Summary of refusals

| Stage | Condition | Refusal |
|---|---|---|
| Config load (`resolve_config`) | 3-D run, diffusion enabled, `rk45`, or mesh other than `fesom2`/`healpix` | Capability rows `rk45` or `sea_ice_other`. |
| Config load (`resolve_config`) | `numerics.uv_interp != "barycentric"`, `elem_search: walk`, `temporal_reconstruction: pchip`, `mode.sigma_layer` not null/0, `mode.var_u`/`var_v` unset, no declared clock, HEALPix `pixel` geometry, `time.on_exhausted: cycle`, or HEALPix without `mesh.wet_mask_vars` | Facts refusal naming `modules.sea_ice` and the key to set (`configuration.md` §8.3). |
| Config load (`statistics`) | `u`/`v`/`u_eddy`/`v_eddy` quantities, `log_properties`, `extrema`, `references`, or items not handling `RETIRED` | Refused naming the offending key (`statistics.md`). |
| Reader open / `prepare` | FESOM2 `FESOM_autorotate_back_to_geo = 0` with `FESOM_force_rotation != 0`; non-yearly FESOM2 directory or year gap; missing `mode.var_v` in separate `v` file; HEALPix wet-mask grid mismatch | Refused before any output, naming the file or store. |
| Preflight (`preflight_modules`, `preflight_ice`) | Element-layout `u`/`v`; missing `conc_var`; time axis without calendar epoch or unsupported calendar; fewer than 2 read records, cadence `> 86 460 s`, spread `> 60 s`, or CF bounds width differing by `> 60 s`; cumulative discrete-clock drift (on the run's origin, also for a resumed run); a time-interpolated RK `dt` whose steps miss a record (step grid, every realization start); ambiguous/ice-free first file, value `> 101`, or inconsistent units across files; `landfast_gate: depth` without bathymetry | Refused before any output (and by `kelp info`, exit 1), naming the realization when `time.num_runs > 1`. |
| Direct API (`run_single_realization`, `track_particles`) | Calling with a resolved `sea_ice` module without `preflight_ice` attached (`ResolvedModules.primary_ice`) | Refused by `check_preflighted`. |

