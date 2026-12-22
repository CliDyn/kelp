# Sea-ice drift (`modules.sea_ice`)

> **Covers:** tracking particles with model sea-ice velocity in both modes of
> `modules.sea_ice` (built-in module id `34`, version `"3"`) on the FESOM2
> node mesh and on HEALPix dual-mesh stores — pure sea-ice drift (`mode: pure`),
> deterministic two-state ocean/ice switching (`mode: two_state`), the
> concentration-masked stencil and velocity lock, the ice-end, freeze-in,
> release, and `LANDFAST` rules, the year class, sampled diagnostics
> (`diagnostics: true`), clock and cadence requirements, concentration units
> and vector-frame checks, output summaries, in-run statistics, and refusals.
> **Does not cover:** general run configuration (see `configuration.md`),
> general auxiliary forcing streams (see `aux_streams.md`), general HEALPix
> store handling (see `healpix.md`), general I/O and trajectory format 2 (see
> `io_and_time.md`), or the step loop architecture (see `architecture.md`).
>
> **Code:** `src/kelp/modules/sea_ice.py:SeaIce`,
> `src/kelp/modules/sea_ice.py:sea_ice_post`,
> `src/kelp/modules/sea_ice.py:sea_ice_lock`,
> `src/kelp/modules/sea_ice.py:sea_ice_two_state_post_2d`,
> `src/kelp/modules/sea_ice.py:sea_ice_two_state_book`,
> `src/kelp/numerics/ice_drift.py:ice_step_2d`,
> `src/kelp/numerics/ice_drift.py:_masked_bary_elem`,
> `src/kelp/numerics/ice_drift.py:ice_post_eval`,
> `src/kelp/numerics/ice_drift.py:ice_post_eval_stream`,
> `src/kelp/numerics/ice_drift.py:LockTerms`,
> `src/kelp/engine/primary_ice.py:preflight_ice`,
> `src/kelp/engine/primary_ice.py:decide_units`,
> `src/kelp/engine/primary_ice.py:stream_units`,
> `src/kelp/engine/primary_ice.py:ice_stream_records`,
> `src/kelp/engine/primary_ice.py:stream_ice_inputs`,
> `src/kelp/engine/primary_ice.py:cadence_decision`,
> `src/kelp/engine/primary_ice.py:check_discrete_clock`,
> `src/kelp/engine/primary_ice.py:info_block`,
> `src/kelp/engine/primary_ice.py:ice_attributes`,
> `src/kelp/readers/__init__.py:check_fesom_frame`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

`modules.sea_ice` supports two modes on `mesh.type: fesom2` (node-layout ice
velocities) and `mesh.type: healpix` (`mesh.healpix_geometry: dual`):

- **Pure sea-ice mode (`mode: pure`, §§1–9):** 2-D runs (`mode.Fdrift3D: false`,
  horizontal diffusion off) in which the primary velocity field is the model's
  sea-ice velocity (`uice`/`vice` on FESOM2 with FESIM, or
  `avg_siue`/`avg_sivn` on DestinE HEALPix stores). Each particle moves with
  the sea-ice velocity interpolated only across element vertices that carry
  sea ice, and retires once the ice under it is gone. Optional rules anchor
  slow, packed ice near the coast as `LANDFAST`, count survived summer minima
  (`year_class`), and record sampled diagnostics (`diagnostics: true`). Ready
  templates: `examples/config_sea_ice_fesom2.yaml` and
  `examples/config_sea_ice_healpix.yaml`.
- **Two-state sea-ice mode (`mode: two_state`, §10):** 2-D or 3-D z-level
  ocean runs (`mode.uv_vertical: layer`, horizontal diffusion off or
  `split`, in 2-D also `split_rk`) in which the ocean velocity is the primary field and the
  sea-ice velocity and concentration come from an auxiliary forcing stream on
  the run's own mesh (`data.aux_streams`). Particles drift with the ocean in
  water, freeze into the sea ice where concentration reaches `A_in` (moving
  with the ice velocity at every stage with no horizontal diffusion and
  staying at the surface), and release back into the ocean where concentration
  falls below `A_out`. Ready template: `examples/config_sea_ice_two_state.yaml`.

Both modes run with Euler, RK2, or RK4 time stepping (`rk45` is refused).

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
for a `BEACHED` particle), the `post_step` kernel `sea_ice_post`, the status
resolver (`OUTSIDE > EXPIRED > RETIRED > BEACHED > ALIVE`), and the
`post_resolve` kernel `sea_ice_pure_book`, which writes the summaries of an ice
end and of a `LANDFAST` entry (§8) only where the resolved status is that end or
that entry. A particle that `modules.bgc_traits` retires in the same step
(`RETIRED` / `MORTALITY`) has neither.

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

### `modules.sea_ice` keys (`mode: pure`)

All concentration thresholds are fractions of 1 regardless of whether the
input files store fractions or percentages. Unknown keys, keys belonging to
`mode: two_state`, wrong types, booleans passed as numbers, and non-finite
numbers are refused before any output and in `kelp info`.

| Key | Default | Valid values | Meaning |
|---|---|---|---|
| `mode` | `"pure"` | `"pure"`, `"two_state"` | Pure-ice mode (§§1–9) or two-state ocean/ice mode (§10). |
| `conc_var` | *(required)* | non-empty string | Sea-ice concentration variable name (e.g., `a_ice`, `avg_siconc`). |
| `conc_units` | *(not set)* | `"1"`, `"%"` | Units of `conc_var`, used only where the files hold no ice (see "Concentration units"). |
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
| `diagnostics` | `false` | `true` / `false` | Write per-trajectory sampled diagnostics (`ice_time_in`, `ice_conc_min`, `ice_conc_release`, and with a thickness/volume variable `ice_thick_max`, `ice_thick_release`, `ice_thick_end`; §11). |
| `thickness_var` | `null` | non-empty string or `null` | Primary-dataset sea-ice thickness variable in metres (e.g. `h_ice`, `avg_sithick`). Refused without `diagnostics: true` or alongside `volume_var`. |
| `volume_var` | `null` | non-empty string or `null` | Primary-dataset sea-ice volume per unit area in metres (e.g. `m_ice`, `avg_sivol`), converted to thickness as `m / max(A, 0.001)`. Refused without `diagnostics: true` or alongside `thickness_var`. |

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
   (repeated on later records), and, once resolved, records `ice_end_n = g + 1`,
   `ice_end_conc = A_p` (`NaN` if invalid), and `ice_end_kind = 1`.
2. **All-masked end (`ice_end_kind = 2`).** If any RK stage of step `g` had no
   valid stencil node (and no stage went outside the mesh), the particle
   proposes `RETIRED` / `ICE_ABSENT` **immediately**, regardless of
   `min_ice_free_steps`. Its position stays reverted to the step start, and, once
   resolved, it records `ice_end_n = g`, `ice_end_conc = A_p(step start)` (which can be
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
  at its post-step position (the anchor); where that is the resolved outcome,
  `landfast_entries` is incremented, and the first entry records `landfast_first_n = g + 1` and geographic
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

  When particles stand still in fast ice and `landfast_entries` stays 0, the gate is
  the usual reason: the default admits only the elements along the coastline, and a
  belt of fast ice is often many elements wide. Set `landfast_gate: depth` (with
  `depth_max`) or `landfast_gate: none`.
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
- **No ice at all:** a warm year, a summer start or a small region may leave no
  ice from the first record the run reads to the end of the file. A field that is
  zero everywhere decides no units, so the run is refused and names the setting
  that solves it: `conc_units: "1"` (fraction) or `"%"` in `modules.sea_ice` for
  pure ice, `conc: {name: a_ice, units: "1"}` or `"%"` in the `variables` of the
  ice stream. With it the run is accepted (one file without ice in a series of
  start dates needs no other set-up), and the files that do hold ice must agree
  with it.
- **Across files (multi-year FESOM2):** the first file must decide fraction or
  percent (`"ambiguous"` or, without declared units, `"none"` there is refused). Every later file the
  run reaches is checked too: it passes when it decides the same units, when
  it holds no ice (`"none"`, valid in both fraction and percent runs — e.g. an
  ice-free year in a regional crop), or when it is `"ambiguous"` in a percent
  run (a file with only low concentrations); a change of units, an ambiguous
  later file in a fraction run, or `M > 101` is refused, naming the file,
  record, time, and `M`.
- If the variable's `units` attribute, or the declared units, disagree with the
  value-based decision,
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

**More ice reaches the edge of the mesh than on the native mesh.** In FESOM2 output the
ice at a coast node is at rest, so a particle does not cross the coast. In a HEALPix
remap the outermost wet pixels mix this node with moving ones: on the 51 km remap of
the CORE2 output 87 % of them move. Particles then drift over the edge and end as
`outside`, or as `beached` with `beaching.criteria: [on_failure]` (two-state mode). In
a pair of runs over the Arctic in 2005 (3000 particles, the same settings) the open ice
agreed within 3 km after 150 days, while 10 % of the particles were stranded on the
remap and 1 % on the native mesh. Count the particles lost at coasts on a finer remap
or on the native output.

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
(thinned shards included). `ice_end_*` and `landfast_*` are booked in
`post_resolve`, from the resolved status of the step.

| Variable | dtype | Initial | Present | Meaning |
|---|---|---|---|---|
| `ice_end_n` | `int32` | `-1` | always | Global step-boundary index of the ice end (`g + 1` threshold, `g` all-masked; `-1` none). |
| `ice_end_conc` | `float64` | `NaN` | always | Concentration `A_p` at the ice end (step end for threshold, step start for all-masked; `NaN` if invalid or no end). |
| `ice_end_kind` | `uint8` | `0` | always | CF flags `0 none`, `1 threshold`, `2 all_masked`. |
| `landfast_entries` | `int32` | `0` | `landfast: true` | Number of resolved `LANDFAST` entries. |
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
`landfast` settings (with resolved `n_fast`), `year class`, and — when
`diagnostics: true` — a `diagnostics:` line listing the enabled quantities and
any thickness or volume variable. Any units, speed, or open-water warning
prints to stderr as `warning: ...`; any refusal prints `error: ...` and exits
with status 1.

When `diagnostics: true` is paired with `thickness_var` or `volume_var` in pure
mode, preflight probes the thickness or volume variable on the start record of the run alongside
`conc_var` (with open-water reads allowed on HEALPix), refusing a missing
variable, an element-layout variable, or a non-node shape before any output is
opened and in `kelp info`.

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

---

## 10. Two-state sea-ice mode (`mode: two_state`)

In two-state mode a particle switches deterministically between two physical
states:

- **in water**, it rides the ocean velocity (plus any configured surface-drift
  terms such as `modules.windage` or `modules.stokes`) with full horizontal
  diffusion and, in 3-D, vertical advection, `A_z` mixing, and vertical modules;
- **in ice**, it is locked to the sea-ice velocity at every integrator stage,
  receives no horizontal diffusion, stays at the sea surface, and ignores other
  horizontal velocity terms (`windage`, `stokes`).

The ocean velocity is the run's primary field, and the sea-ice velocity (`u`,
`v`) and concentration (`conc`) come from an auxiliary forcing stream on the
run's own mesh (`data.aux_streams` with `reader: fesom2` or `reader: healpix`;
`aux_streams.md`). Ready template: `examples/config_sea_ice_two_state.yaml`.

### 10.1 Supported scope and configuration

Two-state mode runs in **2-D or 3-D z-level** (`mode.uv_vertical: layer`) on
`mesh.type: fesom2` (node-layout ice stream) and `mesh.type: healpix`
(`mesh.healpix_geometry: dual`, ice stream on the same `nside`, ordering, and
pixel set as the ocean mesh), with:

- `numerics.integrator`: `euler`, `rk2`, or `rk4` (`rk45` is refused);
- `numerics.temporal_reconstruction: linear` (`pchip` is refused);
- horizontal diffusion off, or `scheme: uniform` (`composition: split`); in 2-D
  runs with `rk2` or `rk4` also `em` / `m1` with `composition: split_rk`
  (`combined` is refused, and in 3-D every scheme but `uniform`);
- `time.on_exhausted: stop` (`cycle` is refused with auxiliary streams);
- in 2-D runs, `mode.sigma_layer` null or `0` and `mode.sigma_mean: false`
  (two-state mode follows ice at the sea surface);
- any ocean `numerics.uv_interp` accepted by the run (`leastsq`, `barycentric`,
  `edge_leastsq`); the ice velocity always uses its own concentration-masked
  barycentric/Wachspress stencil;
- `mesh.rotation` supported (stream vectors are rotated into the tracking frame
  at load, and booked switch positions are un-rotated back to geographic).

Sigma coordinates (`fesomc`), NEMO C-grid, `mitgcm`, `fesom14`, HEALPix `pixel` geometry,
`mode.uv_vertical: linear`, and `cf_latlon` ice streams are refused before any
output and in `kelp info`.

```yaml
data:
  ncinput: path/to/fesom2_ocean_output
  time_averaging: mean
  aux_streams:
    ice:
      reader: fesom2
      path: path/to/fesom2_ice_output
      variables:
        u: uice
        v: vice
        conc: a_ice
        # volume: m_ice          # optional, with diagnostics: true and thickness_source: volume
      time_averaging: mean
modules:
  sea_ice:
    mode: two_state
    stream: ice
    conc_floor: 0.01
    A_in: 0.40
    A_out: 0.15
    n_in: 1
    N_out: 1
    N_res_water: 1
    N_res_ice: 1
    initial_state: water
    backward: refuse
```

On HEALPix, `mesh.meshpath` points at the ocean store (which already provides
the ocean wet mask) and `data.aux_streams.ice` points at the ice store with
`reader: healpix` and its declared clock (for example `time_stamp: start` and
`time_window: calendar_day` for start-stamped daily means).

| Key | Default | Valid values | Meaning |
|---|---|---|---|
| `mode` | `"pure"` | `"two_state"` | Selects deterministic two-state ocean/ice switching. |
| `stream` | *(required)* | non-empty string | Name of a `data.aux_streams` entry with `reader: fesom2` or `healpix` and roles `u`, `v`, `conc`. |
| `conc_floor` | `0.01` | `0 < conc_floor <= A_out` | Inclusive stencil mask threshold (fraction) for the ice velocity (FESIM threshold `a_ice >= 0.01`). |
| `A_in` | `0.40` | `A_out <= A_in < 1` | Entry threshold (fraction). Setting `A_in == A_out` emits a parse-time warning because particles near the threshold may switch at every step; setting `A_in > A_out` creates a hysteresis band. The 0.40 default follows Krumpen et al. (2020); published values also include 0.20 (Krumpen et al. 2019) and 0.25 (Belter et al. 2021). |
| `A_out` | `0.15` | `conc_floor <= A_out <= A_in` | Release threshold (fraction; Notz 2014; Peeken et al. 2018; Tschudi et al. 2020). |
| `n_in` | `1` | integer `>= 1` | Consecutive step ends meeting the entry test before proposing freeze-in. |
| `N_out` | `1` | integer `>= 1` | Consecutive ice-free step ends (`A_p < A_out` or invalid) before proposing release. |
| `N_res_water` | `1` | integer `>= 1` | Minimum number of steps in water before a particle may enter ice. |
| `N_res_ice` | `1` | integer `>= 1` | Minimum number of steps in ice before a particle may release into water. |
| `z_entrain` | `null` (`mesh.z_levels[1]` in 3-D) | finite `>= 0` (m, positive down) or `null` | Deepest particle depth eligible to freeze in (inclusive: `z <= z_entrain`; `0` admits only particles at the surface). Defaults to the first layer interface (`mesh.z_levels[1]`, the bottom of the top model layer; compare Mountford & Morales Maqueda 2021). Refused in 2-D runs when set. |
| `H_entrain` | `null` | finite `> 0` (m) or `null` | Optional bed-depth gate: entry occurs only where the nearest-node water depth satisfies `H_p <= H_entrain` (e.g. `30` m for shelf sediment suspension freezing, Krumpen et al. 2019, 2020 and Harms et al. 2000; 20–50 m in Pfirman et al. 1997 and Wang et al. 2014). Refused at preflight if the mesh has no bathymetry (every `mesh.depth <= 0`). |
| `z_release` | `0.0` | `0 <= z_release <= z_entrain` (m, positive down) | Target depth upon release from ice in 3-D, clamped to the local bed `min(z_release, z_bot)`. Refused in 2-D runs when explicitly set (even to `0`). |
| `initial_state` | `"water"` | `"water"`, `"ice"` | State at particle activation. `"ice"` starts every particle frozen in (`SURFACED` / `FROZEN_IN`) at the sea surface (`z = 0`), with its first step already locked to the ice; `release_z` still records the seed depth. |
| `backward` | `"refuse"` | `"refuse"`, `"symmetric"` | Backward-tracking policy (`mode.time_dir < 0`). Refused by default; `"symmetric"` applies the same thresholds in reverse time (§10.4). |
| `landfast`, `u_fast`, `A_fast`, `n_fast`, `release_steps`, `landfast_gate`, `depth_max` | as in pure mode | as in pure mode, with `A_out <= A_fast < 1` | Optional reversible coastal `LANDFAST` state inside the ice state (§10.2). |
| `diagnostics` | `false` | `true` / `false` | Write per-trajectory sampled diagnostics (`ice_time_in`, `ice_conc_min`, and with `thickness_source` also `ice_thick_max`; §11). |
| `thickness_source` | `null` | `"thickness"`, `"volume"`, or `null` | Stream role read for thickness diagnostics (`thickness` in m, or `volume` per unit area in m converted as `m / max(A, 0.001)`). Refused without `diagnostics: true`. |
| `counts` | `false` | `true` / `false` | Write per-particle switch counts (9 `int32` trajectory summaries, 36 B per particle) and print their sums to the run log at the end of each leg (§10.6). |

Pure-mode keys (`conc_var`, `conc_min`, `min_ice_free_steps`, `year_class`,
`thickness_var`, `volume_var`) are refused in two-state mode. In 3-D runs, the
mesh level table must start at the sea surface (`mesh.z_levels[0] == 0`), else
preflight refuses the run because a frozen-in particle sits at `z = 0`.

### 10.2 Residence times, terms, and switching rules

**Residence times and streaks are counted in steps, not seconds.** Because
`N_res_water`, `N_res_ice`, `n_in`, `N_out`, `n_fast`, and `release_steps` are
step counts, their physical durations depend on `numerics.dt`:

```text
T_res = N_res * |dt|        <=>        N_res = round(T_res / |dt|)
```

For example, a 1-day minimum residence requires `N_res = 4` at `dt = 21600 s`
(6 h), `N_res = 24` at `dt = 3600 s` (1 h), and `N_res = 1` at `dt = 86400 s`
(1 d). Adjust these step counts whenever you change `numerics.dt`.

**What the four switching terms mean:**

- **Entry** (WATER → ICE): a particle moving in water freezes into the sea ice,
  becoming `SURFACED` (`6`) / `FROZEN_IN` (`11`) at `z = 0`. In a backward
  symmetric run, an entry marks a **possible melt-out site** where ice drift
  begins when stepping back in time.
- **Release** (ICE → WATER): a particle in ice leaves the ice for the ocean,
  becoming `ALIVE` (`1`) / `NONE` (`0`) at `min(z_release, z_bot)` in 3-D. In a
  backward symmetric run, a release (exit from ice) marks **ice formation**.
- **Forced release**: an immediate release from ice to water when the particle
  has no valid ice velocity to ride — either a `FROZEN_IN` particle hit an
  all-masked integrator stage (position reverted to the step start), or a
  `LANDFAST` particle has no valid ice vertex at its anchor at the step end.
  A forced release bypasses both `N_res_ice` and `N_out` so a particle never
  sits immobile on a zero velocity for lack of ice nodes; it is still subject
  to status resolution (for instance, a failed stage outside the mesh outranks
  it).
- **Deferred entry / deferred release**: a step end on which the entry or
  release streak reached its threshold (`s_in >= n_in` or `s_out >= N_out`),
  but the particle has not yet spent enough steps in its current state
  (`res < N_res_water` or `res < N_res_ice`). No switch is proposed on that
  step, the streak continues counting, and with `counts: true` the deferral is
  recorded in `ice_deferred_entries` or `ice_deferred_releases` if the particle
  is still in the water (or in the ice) once the step is resolved: a step that
  strands or retires it is not one it waited.

**States.** Two-state mode reads the resolved `(status, reason)` pair directly
instead of keeping a separate boolean flag:

| State | `(status, reason)` | Velocity & diffusion | Vertical column (3-D) |
|---|---|---|---|
| **WATER** | `ALIVE / NONE`, or `SURFACED` with any reason other than `FROZEN_IN` (e.g. `SURFACE_HIT` from `modules.buoyancy`) | ocean velocity + any `velocity_add` terms (`windage`, `stokes`); full horizontal `Kh` | `ALIVE` only (`SURFACED` slicks sit at `z = 0`) |
| **ICE (mobile)** | `SURFACED` (`6`) / `FROZEN_IN` (`11`) | `time_dir · masked_uv` of the ice stream at every stage; no horizontal `Kh`; `windage`/`stokes` discarded | none; stays at `z = 0` |
| **ICE (fast)** | `BEACHED` (`2`) / `LANDFAST` (`9`) | immobile at its anchor; no horizontal `Kh` | none |
| **OTHER** | `BEACHED / NONE`, `SETTLED`, `NOT_RELEASED`, `OUTSIDE`, `EXPIRED`, `RETIRED` | standard core behaviour | standard core behaviour |

**Per-step switching order (`post_step`).** After horizontal advection,
diffusion, any 3-D column step, periodic wrap, and the beaching hook, the core
evaluates `A_p` (`conc_at`), the masked ice speed `|ũ_ice|`, the coastal flag,
and `ice_end_all_masked` on the ice stream at the post-hook position and
step-end time `t_end`:

1. A particle in **OTHER** at step start resets `ice_res_steps` and all four
   streaks to `0` and proposes nothing.
2. Otherwise `ice_res_steps` increments by `1` (counting the current step).
3. **WATER at step start:** resets `ice_free_streak`, `landfast_streak`, and
   `release_streak` to `0`. If inside the depth window (`z <= z_entrain` in
   3-D, always true in 2-D), inside the bed-depth gate (`H_p <= H_entrain` at
   the nearest node when set), and `A_p` is valid with `A_p >= A_in`, then
   `ice_entry_streak` increments (else resets to `0`). When
   `ice_entry_streak >= n_in` and `ice_res_steps >= N_res_water`, the particle
   proposes `(SURFACED, FROZEN_IN)` with `z = 0` (3-D); if
   `ice_res_steps < N_res_water`, the entry is deferred.
4. **ICE at step start:** resets `ice_entry_streak` to `0`.
   - *Forced release:* if `FROZEN_IN` with `ice_all_masked = 1`, or `LANDFAST`
     with `ice_end_all_masked = 1`, proposes `(ALIVE, NONE)` with
     `z = min(z_release, z_bot)` (3-D), resets `ice_free_streak` and the
     `LANDFAST` streaks to `0`, and sets the per-step transient flag
     `ice_forced = 1`.
   - *Concentration release:* otherwise, if `A_p` is invalid or `A_p < A_out`,
     `ice_free_streak` increments (else resets to `0`). When
     `ice_free_streak >= N_out` and `ice_res_steps >= N_res_ice`, proposes
     `(ALIVE, NONE)` with `z = min(z_release, z_bot)` (3-D) and resets the
     `LANDFAST` streaks; if `ice_res_steps < N_res_ice`, the release is
     deferred. A `LANDFAST` particle releases into water at its anchor.
   - *`LANDFAST` inside ICE (`landfast: true`, whenever no release is proposed,
     including when a release is deferred):* a `FROZEN_IN` particle that is
     still `SURFACED / FROZEN_IN` after the beaching hook (not remapped to
     `BEACHED / NONE` by `on_failure` and not `OUTSIDE`), inside
     `landfast_gate` (`coastal_element`, `depth`, or `none`), with
     `|ũ_ice| < u_fast` and valid `A_p >= A_fast` for `n_fast` consecutive
     steps proposes `(BEACHED, LANDFAST)`. A `LANDFAST` particle whose anchor
     ice speed stays `>= u_fast` for `release_steps` consecutive steps proposes
     `(SURFACED, FROZEN_IN)` at `z = 0` — returning to drifting ice, not water.
     No entries in a wide belt of fast ice: see the note on `landfast_gate` in §5.
     Moving between `FROZEN_IN` and `LANDFAST` stays in the ICE state, so
     `ice_res_steps` keeps counting.

### 10.3 Velocity lock, diffusion, and module interactions

- **Fixed state per step:** `sea_ice_lock` runs once at step start on mobile
  particles (`ALIVE`, `SURFACED`) from their real `(status, reason)` after
  activation and expiry, setting `(alpha, kh_scale) = (1, 0)` in ICE and
  `(0, 1)` in WATER. `alpha` is never recomputed mid-step from stage
  concentration.
- **Stage velocity:** at every RK stage, the ice velocity is evaluated only for
  particles with `alpha = 1`, using the masked stencil on the ice stream at the
  stage position and stage time. Per vertex, `u` and `v` blend as
  `(1 - α_s) x_a + α_s x_b` and `A` (and any thickness or volume) blends as
  `x_a + α_s (x_b - x_a)` on the stream's own linear record bracket (in both
  interpolated and discrete modes of the ocean primary). A water particle
  (`alpha = 0`) never reads the ice stream during integration and is
  bit-identical to a run without `sea_ice` until its first freeze-in. An
  all-masked stage contributes zero velocity while remaining stages still run
  so an out-of-mesh stage still wins (`OUTSIDE`); if no stage fails, the
  particle reverts to its step-start position with `ice_all_masked = 1` for
  forced release.
- **Vertical motion and surface holding:** in 3-D, ocean `w` is zeroed at every
  stage for locked particles (`alpha = 1`), the mobile wrapper restores
  `z = 0` for `SURFACED` particles, and the vertical column step and `A_z` kick
  act on `ALIVE` particles only. After release into water, ocean `w`, `A_z`,
  and any vertical module (`buoyancy`, `dvm`) act from `min(z_release, z_bot)`
  starting on the next step.
- **Horizontal diffusion:** the horizontal kicks (`uniform` with `split`; in 2-D
  also `em` and `m1` with `split_rk`) run as normal on water particles (`kh_scale = 1`); for locked
  particles (`kh_scale = 0`), every array modified by the horizontal kick
  (`lon`, `lat`, `z`, `status`, `nearest_node`, `elem`, `failure_reason`) is
  restored bit-identically from the pre-kick deterministic state (preserving
  `-0.0`) before any vertical `A_z` kick runs. Because `kh_scale` is a state
  flag (two populations, as in Mountford & Morales Maqueda 2021) rather than a
  spatially varying diffusivity along one path, no `Kh ∇kh_scale` drift term
  exists. `diffusion.composition: combined` is refused.
- **`windage` and `stokes`:** allowed alongside two-state `sea_ice` (only pure
  sea-ice mode is refused by `masked_primary_add`). Their velocity terms apply
  to water particles and are discarded by `select` for frozen-in particles.
- **Beaching and `buoyancy`:** coastal beaching criteria (`depth`,
  `coastal_element`, `stochastic`) skip `SURFACED / FROZEN_IN`, while
  `beaching.on_failure` still remaps an out-of-mesh stage failure to
  `BEACHED / NONE` (OTHER). Coastal resuspension skips `BEACHED / LANDFAST`.
  `buoyancy` re-entrainment owns `SURFACED / SURFACE_HIT` only and leaves
  `FROZEN_IN` untouched; a buoyancy slick (`SURFACED / SURFACE_HIT`) is in
  WATER and can freeze into ice at `z = 0`.
- **Maximum age (`time.max_age_days`):** a `FROZEN_IN` or `LANDFAST` particle
  expires as `EXPIRED / NONE` at its maximum age and is booked as ICE → OTHER.

### 10.4 Backward runs (`backward: symmetric`)

Two-state switching with hysteresis and minimum residence is not
time-reversible, so backward runs (`mode.time_dir < 0`) are refused by default
(`backward: refuse`). Setting `backward: symmetric` applies the same
thresholds (`A_in`, `A_out`), streaks, residence counts, and `LANDFAST` rules
in reverse time:

- a backward **entry** (`WATER → ICE`, recorded in `ice_entry_*`) marks a
  **possible melt-out site** where the backward trajectory enters the ice;
- a backward **exit / release** (`ICE → WATER`, recorded in `ice_exit_*`) marks
  **ice formation** where the backward trajectory leaves the ice into open
  water.

The global attributes `sea_ice_entry_meaning` and `sea_ice_exit_meaning` record
`"freeze-in"` / `"release"` in forward runs and `"possible melt-out site"` /
`"formation"` in backward runs. Do not expect a backward run started from a
forward run's final positions to retrace the forward path.

### 10.5 Ice stream data rules (units, cadence, and HEALPix open water)

The ice auxiliary stream obeys the general `data.aux_streams` rules
(`aux_streams.md`) plus three ice-specific checks. They run before any output is
opened, except the HEALPix 5 % guard, which runs when each record is read:

- **Units from values:** concentration units (fraction vs percent) are decided
  from the concentration values by the same scan as pure mode (§7), per source
  file in travel order across the union of all realizations' read records.
  **The first file of the ice stream must contain some ice** (at least one
  finite value `> 0` that decides fraction or percent); if the first file has
  no ice or stays in the ambiguous band `(1.01, 15]`, its units cannot be
  decided and the run is refused. The decision is stamped in the core global
  attribute `ice_conc_units_decision` (naming the deciding file by its base
  name) and, when the variable carries a `units` attribute,
  `ice_conc_units_attribute`.
- **Cadence and coverage:** the ice stream requires source-stamp intervals
  `<= 86 400 s` (+60 s tolerance) and plans every step end `t_end` in addition
  to the RK stage times, so coverage, caching, and read-ahead include the
  end-of-step post evaluation (even for Euler or RK2 where no stage hits
  `t_end`).
- **HEALPix open water and FESOM2 frame:** on HEALPix ice streams, `u`, `v`,
  `conc`, and any thickness/volume role are read with open-water support (an
  all-NaN ice-free record is accepted with one warning per stream and role, and
  non-finite values are never zeroed), and the 5 % non-finite guard runs on
  `(u, v, conc)` over wet pixels with `A * scale >= conc_floor` at each record
  read. A record that fails it stops the run at that read, so `kelp info` does not
  see it and the output written so far stays on disk. On FESOM2 ice streams, `check_fesom_frame` checks the `u`/`v` files as
  for primary velocities.

### 10.6 Booking (`post_resolve`), output, `kelp info`, and in-run statistics

All switch records and counters that depend on the resolved outcome are booked
in the `post_resolve` hook (Stage 7b, right after status resolution and before
statistics and trajectory output), comparing the resolved `(status, reason)`
against the step-start baseline taken before activation and expiry, at
geographic end-of-step positions. A switch on the final step of a run is booked
and appears on that step's output record.

**Per-trajectory (1-D) summaries in two-state mode:**

| Variable | dtype | Initial | Present | Meaning |
|---|---|---|---|---|
| `ice_entry_n`, `ice_exit_n` | `int32` | `-1` | always | Global step-boundary index `g + 1` of the last WATER→ICE / ICE→WATER switch (`-1` none). |
| `ice_entry_lon`, `ice_entry_lat`, `ice_exit_lon`, `ice_exit_lat` | `float64` | `NaN` | always | Geographic position (`degrees_east`, `degrees_north`) of the last entry / exit. |
| `landfast_entries` | `int32` | `0` | `landfast: true` | Number of resolved `LANDFAST` entries. |
| `landfast_first_n`, `landfast_first_lon`, `landfast_first_lat` | `int32` / `float64` | `-1` / `NaN` | `landfast: true` | Global step-boundary index `g + 1` and geographic position of the first resolved `LANDFAST` entry. |
| `ice_entries`, `ice_releases`, `ice_forced_releases`, `ice_deferred_entries`, `ice_deferred_releases`, `landfast_exits`, `water_to_other`, `ice_to_other`, `other_to_water` | `int32` | `0` | `counts: true` | Per-particle switch counts, all booked in `post_resolve` from the resolved pair; a deferred entry counts only while the particle is still in WATER, a deferred release only while it is still in ICE. |

With `counts: true`, the run log prints one leg summary line at the end of each
leg over all particles in the run (regardless of trajectory thinning):

```text
sea_ice: entries <n>, releases <n>, forced <n>, deferred in <n>, deferred out <n>
```

The numbers are totals since the start of the run, not of the leg alone: a resumed
leg takes the counts from the restart file and goes on from them.

Summing the per-particle counts over all particles (with `n_init_water` /
`n_init_ice` equal to the number of activated particles under `initial_state`)
obeys exact state conservation at every step end:

```text
N_ICE      = n_init_ice   + sum(ice_entries) - sum(ice_releases) - sum(ice_to_other)
N_WATER    = n_init_water + sum(ice_releases) + sum(other_to_water) - sum(ice_entries) - sum(water_to_other)
N_LANDFAST = sum(landfast_entries) - sum(landfast_exits)
```

Internal properties (`ice_res_steps`, `ice_entry_streak`, `ice_free_streak`,
`landfast_streak`, `release_streak`) are checkpointed in restarts as
`restart_extra_<name>` and never written as trajectory variables. The transient
flags `ice_forced` and, with `counts: true`, `ice_deferred` (1 entry, 2 release;
both `uint8`, `restart=False`) are written by `post_step`, read and cleared by
`post_resolve` in the same step, and omitted from checkpoints.
Per-particle memory is **85 B** (checkpoint **84 B**) with default options,
**122 B** (checkpoint **120 B**) with `counts: true`, plus **16 B** with
`diagnostics: true` (**24 B** with `thickness_source`).

**`status`, `failure_reason`, and `kelp info`:** `status` flags include `6`
(`surfaced`), and `failure_reason` flags include `11` (`frozen_in`), plus `9`
(`landfast`) when `landfast: true`. On a trajectory record, a particle in ice
has `(status, failure_reason)` equal to `(6, 11)` (`surfaced` / `frozen_in`) or
`(2, 9)` (`beached` / `landfast`). `kelp info` prints six `modules.sea_ice:`
note lines showing the thresholds, residence and streak counts, ice stream and
units decision, entrainment window and release depth, lock rule, initial state
and backward policy, and per-particle bytes (memory and checkpoint).

**In-run statistics in two-state mode:**

- **`failures`:** `reason` coordinate includes `11` (`frozen_in`) and, with
  `landfast: true`, `9` (`landfast`). When both `LANDFAST` (`9`) and
  `FROZEN_IN` (`11`) are declared alongside `SURFACED` (`6`), `failures`
  appends the transition **`beached_to_surfaced`** last (counting `LANDFAST`
  breakouts back into drifting ice).
- **Five definitional differences between `counts: true` and `failures`:**
  1. `failures` bins status transitions without splitting `SURFACED` by reason,
     so `surfaced_to_outside` and `surfaced_to_expired` combine frozen-in ice
     particles with any surface slicks (`SURFACE_HIT`), whereas `ice_to_other`
     and `water_to_other` separate ice from water.
  2. `beached_to_alive` combines a release from `LANDFAST` into water (booked
     in `ice_releases`, and `ice_forced_releases` when forced) with coastal
     resuspension of a `BEACHED / NONE` particle (booked in `other_to_water`).
  3. `beached_to_expired` includes `LANDFAST` particles (booked in
     `ice_to_other`) alongside coastal strandings when `beaching.resuspension`
     allows expiry.
  4. Activation (`NOT_RELEASED` → initial state) is never counted by
     `failures`, whereas `post_resolve` counts from the activated initial state
     so a particle activated and lost in the same step still books
     `water_to_other` or `ice_to_other`.
  5. `failures` splits by the post-step reason only, so it cannot distinguish
     a `LANDFAST` release (`NONE`) from a coastal resuspension (`NONE`).
- **`budget`:** `surfaced` holds frozen-in ice particles and any surface slicks
  (for example `modules.buoyancy` `SURFACE_HIT`) together; `budget` is not
  split by reason. `beached` holds both `LANDFAST` and coastal strandings.
- **`end_record`:** `ALIVE ↔ SURFACED` switches (freeze-in and release) are not
  ends; `LANDFAST` is recorded as `beached` with `end_reason = landfast` and
  cleared on breakout or release; `FROZEN_IN → OUTSIDE` ends as `outside`.
- **Refused velocity statistics:** because a locked particle moves with the ice
  velocity rather than the ocean velocity sampled by the statistics endpoint
  sampler, every horizontal-velocity consumer (`u`, `v`, `u_eddy`, `v_eddy` and
  their `delta_`/`change_` forms in `sums`, `log_properties`, and
  `along_path.extrema`; `age_moments` velocity/davis; `statistics.references`;
  and `statistics.quantities.change_u`/`change_v`) is refused at `load_config`,
  `kelp info`, and run start with:

  ```text
  <path>: the run locks particles to the ice velocity, so <u|v|u and v> would report another velocity than the run's (modules: <writers>); remove u and v here
  ```

  `kelp.statistics.FlowSampler` and `sample_velocity` are likewise refused with:

  ```text
  FlowSampler: the run locks particles to the ice velocity, so u and v would report another velocity than the run's (modules: <writers>); not available with a velocity lock in this version
  ```

---

## 11. Sampled diagnostics (`diagnostics: true`, both modes)

Setting `diagnostics: true` in either `mode: pure` or `mode: two_state` enables
per-trajectory (`scope="trajectory"`, `float64`, checkpointed) diagnostics
updated in `post_resolve` from the resolved state and concentration/thickness
samples evaluated with the NaN-aware `conc_at` stencil:

| Variable | Units | Initial | Modes | Rule |
|---|---|---|---|---|
| `ice_time_in` | `s` | `0.0` | both | Adds `dt` for each step that began in ice (`ALIVE` or `LANDFAST` in pure mode; `FROZEN_IN` or `LANDFAST` in two-state mode), had no all-masked stage (`ice_all_masked == 0`), and, in pure mode, did not leave the mesh (`ice_outside == 0`; a step stranded by depth, coastal element or chance adds its time) or, in two-state mode, resolved to `{WATER, ICE}` (so not outside or stranded). A release step (ICE → WATER) and a pure-mode threshold end (`RETIRED / ICE_ABSENT`) count their time. |
| `ice_conc_min` | `1` | `-1.0` | both | Smallest valid concentration `A_p` met at step ends where the particle is resolved in ice. The finite sentinel `-1.0` means "no sample in ice"; mask values `< 0` in analysis. |
| `ice_thick_max` | `m` | `-1.0` | both (with thickness or volume) | Largest valid sea-ice thickness `h_p` met at step ends where the particle is resolved in ice. Sentinel `-1.0` means "no sample in ice". |
| `ice_conc_release` | `1` | `NaN` | `pure` only | Concentration `A_p` at the release point and time (recorded in the particle's first step `g == release_g` when valid). |
| `ice_thick_release` | `m` | `NaN` | `pure` only (with thickness or volume) | Thickness `h_p` at the release point and time (`g == release_g` when valid). |
| `ice_thick_end` | `m` | `NaN` | `pure` only (with thickness or volume) | Thickness `h_p` on the step resolved `RETIRED / ICE_ABSENT` (step end for a threshold end, step start for an all-masked end; stays `NaN` on an open-boundary exit, stranding, or expiry). |

In pure mode with `diagnostics: true`, the per-trajectory variable
`ice_conc_min` (the smallest sea-ice concentration met by a particle in ice) is
not the core global attribute `ice_conc_min` (the configured ice-end
threshold).

**Thickness vs volume per area.** Supply thickness directly (`thickness_var` in
pure mode; `thickness_source: thickness` with stream role `thickness` in
two-state mode) or, when the model writes ice volume per unit area (`m_ice`,
`avg_sivol`), supply it as a volume (`volume_var` in pure mode;
`thickness_source: volume` with stream role `volume` in two-state mode). For a
volume source, the core evaluates `m_p` and `A_p` with `conc_at` at the same
point and time and converts to thickness in metres using FESOM2's concentration
floor (`ice_setup_step.F90`):

```text
h_p = m_p / max(A_p, 0.001),       valid iff both m_p and A_p are valid
```

Because vertex volume `m` and concentration `A` are each blended linearly in
time between records, their ratio `m_p / max(A_p, 0.001)` at intermediate step
ends is slightly nonlinear in time.

---

## 12. Summary of refusals (`mode: two_state`)

| Stage | Condition | Refusal |
|---|---|---|
| Config load (`parse_config`) | Missing `stream`, pure-mode key in two-state (or vice versa), `A_in < A_out`, `conc_floor > A_out`, count `< 1` or non-integer, `z_release > z_entrain` (both set), `thickness_source` without `diagnostics: true`, invalid `initial_state` or `backward` | `ValueError` prefixed `modules.sea_ice: ` naming the key and valid range. |
| Config load (`for_run`, `resolve_modules`) | `z_entrain` or `z_release` set in 2-D; 2-D with `mode.sigma_layer` not null/0 or `mode.sigma_mean: true`; `stream` missing from `data.aux_streams` or not `fesom2`/`healpix`; missing stream role (`u`, `v`, `conc`, or `thickness_source` role); unsupported mesh, integrator (`rk45`), `pchip`, `mode.uv_vertical: linear`, HEALPix `pixel`, `diffusion.composition: combined`, or `time.on_exhausted: cycle` | Refused before any output and in `kelp info`. |
| Config load (`statistics`) | Any horizontal-velocity consumer (`u`, `v`, `u_eddy`, `v_eddy`, `references`, `FlowSampler`/`sample_velocity`) or item types not extended for module statuses (`field_events`, `field_excursions`, `regions`, `age_moments`, `along_path`, `pair_separation`) | Refused naming the offending key with the velocity-lock or status message. |
| Stream open / preflight (`resolve_streams`, `preflight`) | Stream grid mismatch or rotated FESOM2 vector frame; missing coverage at any stage time or step end `t_end`; source-stamp cadence `> 86 460 s`; first stream file holds no ice (or ambiguous `(1.01, 15]`) or units change across files; 3-D mesh with `z_levels[0] != 0`; resolved `z_release > z_entrain`; `H_entrain` or `landfast_gate: depth` on a mesh without bathymetry; backward run with `backward: refuse` | Refused before any output and in `kelp info` (exit 1). |
| Record read (HEALPix stream) | More than 5 % non-finite `u` or `v` over wet pixels with `A * scale >= conc_floor` | Refused at that record's read naming `data.aux_streams.<name>` and the record. |

## 13. References

- Belter, H. J., Krumpen, T., von Albedyll, L., Alekseeva, T. A., Birnbaum, G., Frolov, S. V., Hendricks, S., Herber, A., Polyakov, I., Raphael, I., Ricker, R., Serovetnikov, S. S., Webster, M., & Haas, C. (2021). Interannual variability in Transpolar Drift summer sea ice thickness and potential impact of Atlantification. *The Cryosphere*, 15(6), 2575-2591. https://doi.org/10.5194/tc-15-2575-2021
- Danilov, S., Wang, Q., Timmermann, R., Iakovlev, N., Sidorenko, D., Kimmritz, M., Jung, T., & Schröter, J. (2015). Finite-Element Sea Ice Model (FESIM), version 2. *Geoscientific Model Development*, 8(6), 1747-1761. https://doi.org/10.5194/gmd-8-1747-2015
- Docquier, D., Massonnet, F., Barthélemy, A., Tandon, N. F., Lecomte, O., & Fichefet, T. (2017). Relationships between Arctic sea ice drift and strength modelled by NEMO-LIM3.6. *The Cryosphere*, 11(6), 2829-2846. https://doi.org/10.5194/tc-11-2829-2017
- Harms, I. H., Karcher, M. J., & Dethleff, D. (2000). Modelling Siberian river runoff – implications for contaminant transport in the Arctic Ocean. *Journal of Marine Systems*, 27(1-3), 95-115. https://doi.org/10.1016/S0924-7963(00)00062-2
- Krumpen, T., Belter, H. J., Boetius, A., Damm, E., Haas, C., Hendricks, S., Nicolaus, M., Nöthig, E.-M., Paul, S., Peeken, I., Ricker, R., & Stein, R. (2019). Arctic warming interrupts the Transpolar Drift and affects long-range transport of sea ice and ice-rafted matter. *Scientific Reports*, 9, 5459. https://doi.org/10.1038/s41598-019-41456-y
- Krumpen, T., Birrien, F., Kauker, F., Rackow, T., von Albedyll, L., Angelopoulos, M., Belter, H. J., Bessonov, V., Damm, E., Dethloff, K., Haapala, J., Haas, C., Harris, C., Hendricks, S., Hoelemann, J., Hoppmann, M., Kaleschke, L., Karcher, M., Kolabutin, N., Lei, R., Lenz, J., Morgenstern, A., Nicolaus, M., Nixdorf, U., Petrovsky, T., Rabe, B., Rabenstein, L., Rex, M., Ricker, R., Rohde, J., Shimanchuk, E., Singha, S., Smolyanitsky, V., Sokolov, V., Stanton, T., Timofeeva, A., Tsamados, M., & Watkins, D. (2020). The MOSAiC ice floe: sediment-laden survivor from the Siberian shelf. *The Cryosphere*, 14(7), 2173-2187. https://doi.org/10.5194/tc-14-2173-2020
- Laliberté, F., Howell, S. E. L., Lemieux, J.-F., Dupont, F., & Lei, J. (2018). What historical landfast ice observations tell us about projected ice conditions in Arctic archipelagoes and marginal seas under anthropogenic forcing. *The Cryosphere*, 12(11), 3577-3588. https://doi.org/10.5194/tc-12-3577-2018
- Mountford, A. S., & Morales Maqueda, M. A. (2021). Modeling the accumulation and transport of microplastics by sea ice. *Journal of Geophysical Research: Oceans*, 126(2), e2020JC016826. https://doi.org/10.1029/2020JC016826
- Ning, C., Xu, S., Zhang, Y., Wang, X., Fan, Z., & Liu, J. (2024). Lagrangian tracking of sea ice in Community Ice CodE (CICE; version 5). *Geoscientific Model Development*, 17(17), 6847-6866. https://doi.org/10.5194/gmd-17-6847-2024
- Notz, D. (2014). Sea-ice extent and its trend provide limited metrics of model performance. *The Cryosphere*, 8(1), 229-243. https://doi.org/10.5194/tc-8-229-2014
- Peeken, I., Primpke, S., Beyer, B., Gütermann, J., Katlein, C., Krumpen, T., Bergmann, M., Hehemann, L., & Gerdts, G. (2018). Arctic sea ice is an important temporal sink and means of transport for microplastic. *Nature Communications*, 9, 1505. https://doi.org/10.1038/s41467-018-03825-5
- Pfirman, S. L., Colony, R., Nürnberg, D., Eicken, H., & Rigor, I. (1997). Reconstructing the origin and trajectory of drifting Arctic sea ice. *Journal of Geophysical Research: Oceans*, 102(C6), 12575-12586. https://doi.org/10.1029/96JC03980
- Selyuzhenok, V., Krumpen, T., Mahoney, A., Janout, M., & Gerdes, R. (2015). Seasonal and interannual variability of fast ice extent in the southeastern Laptev Sea between 1999 and 2013. *Journal of Geophysical Research: Oceans*, 120(12), 7791-7806. https://doi.org/10.1002/2015JC011135
- Sumata, H., de Steur, L., Divine, D. V., Granskog, M. A., & Gerland, S. (2023). Regime shift in Arctic Ocean sea ice thickness. *Nature*, 615(7952), 443-449. https://doi.org/10.1038/s41586-022-05686-x
- Tschudi, M. A., Meier, W. N., & Stewart, J. S. (2020). An enhancement to sea ice motion and age products at the National Snow and Ice Data Center (NSIDC). *The Cryosphere*, 14(5), 1519-1536. https://doi.org/10.5194/tc-14-1519-2020
- Wang, S., Bailey, D., Lindsay, K., Moore, J. K., & Holland, M. (2014). Impact of sea ice on the marine iron cycle and phytoplankton productivity. *Biogeosciences*, 11(17), 4713-4731. https://doi.org/10.5194/bg-11-4713-2014
