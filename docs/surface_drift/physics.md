# Surface drift: equations and depth profiles

> **Covers:** wind drag and its taper, floating objects in 3-D, Stokes drift and its profiles, the fixed fraction of the wind, coupled wave models, backward runs and densities.
> **Index of the guide:** [surface_drift.md](../surface_drift.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/modules/windage.py:windage_2d_absolute`, `src/kelp/modules/windage.py:windage_2d_relative`, `src/kelp/modules/windage.py:windage_taper_absolute`, `src/kelp/modules/windage.py:windage_taper_relative`, `src/kelp/modules/windage.py:windage_surface_only_absolute`, `src/kelp/modules/windage.py:windage_surface_only_relative`, `src/kelp/modules/windage.py:init_wind_factor`, `src/kelp/modules/stokes.py:stokes_phillips_zero`, `src/kelp/modules/stokes.py:stokes_exponential_zero`, `src/kelp/modules/stokes.py:stokes_monochromatic_zero`, `src/kelp/modules/stokes.py:stokes_surface_zero`, `src/kelp/modules/stokes.py:stokes_wind_fraction`.

## 1. Physics and equations

All velocities are horizontal `(east, north)` components in `m s-1` in the
tracking frame. External vectors are geographic east/north; the core rotates
them into the tracking frame under `mesh.rotation` before passing them to the
modules ([aux_streams.md](../aux_streams.md) §6). Both modules apply only to the mobile set
(`ALIVE` and `SURFACED`); `BEACHED`, `SETTLED`, `OUTSIDE`, `EXPIRED`, and
`RETIRED` particles receive no added drift.

Depth `d >= 0` is the particle's depth below the sea surface in metres:

- in a 2-D run, `d = 0` (the particle state's `z` is not read);
- in a 3-D run, `d = 0` for `SURFACED` particles and `d = max(z, 0)` for
  `ALIVE` particles.

`z` is the depth below the sea surface on every KELP mesh, so the mesh's
first vertical level (`z_levels[0]`) is **never** subtracted.

Under an ice shelf (3-D runs on a FESOM2 mesh with cavities) wind and waves are 0. A floating particle does not get there
from the open sea: the front of the shelf stops it, with `surface_outcome` `to_surfaced` and `clamp_alive` alike and also
where the ice is thin, and it drifts along the front with the part of the push that points along it
([ice_shelves.md](../vertical/ice_shelves.md) §6.4, §6.5).

### 1.1 Windage (`modules.windage`)

From a balance of air and water drag (Wagner et al. 2022, Eq. 6), the added
horizontal drift velocity at every integrator stage is:

```text
Δu_w = time_dir · α · w(d) · (U10 − u_rel)              [m s⁻¹]
```

where `U10 = (u10, v10)` is the 10-m wind vector and `α` is the dimensionless
windage factor (a fraction: `0.03` is 3 %):

- **Absolute vs relative wind (`relative_wind`):** by default
  (`relative_wind: false`), `u_rel = (0, 0)` (absolute wind, matching the
  convention behind empirical fitted windage factors). With
  `relative_wind: true`, `u_rel = (u_base, v_base)` is the stage's **physical**
  ocean velocity before any added terms (OpenDrift's `relative_wind` form,
  `oceandrift.py` and `physics_methods.py`). Other added terms such as Stokes
  drift are not subtracted.
- **Depth weight `w(d)` (`depth`):**
  - linear taper (default `depth: 0.1` m, finite `0 < D <= 10` m; OpenDrift
    `oceandrift.py`, `physics_methods.py`): `w(d) = clip(1 - d / D, 0, 1)`;
  - surface only (`depth: surface_only`): `w(d) = 1` where `d <= 0`, else `0`;
  - 2-D run: `w = 1` unconditionally (`depth` is parsed and recorded, and the
    2-D surface kernel reads neither `z` nor `status`).

#### What a floating object needs in 3-D

A passive particle in a 3-D run follows the water and does not stay at the
surface; a few centimetres of downward motion already weaken a wind drift with
the default taper of `0.1 m`, and with `depth: surface_only` the wind is lost in
the first steps on every mesh. Placing seeds at `z = 0` without a lifting
module is therefore not enough in a 3-D run.

For floating objects, use a 2-D run, or pair `windage` with a rising speed in
`modules.buoyancy` (`w_sink` below 0):

```yaml
modules:
  buoyancy:
    w_sink: {source: constant, value: -0.004}   # rises 4 mm/s
    surface_outcome: to_surfaced                # stays at z = 0 with the full wind
    bed_outcome: clamp_alive
  windage:
    stream: atmos
    wind_factor: 0.03
```

Without vertical diffusion, a negative `w_sink` with `surface_outcome: clamp_alive`
(or `to_surfaced`) keeps the particles at the surface and gives practically the
2-D tracks. With vertical diffusion enabled, `surface_outcome: clamp_alive` lets
mixing take particles down again (giving the full wind only from about `|w_sink| = 0.05 m/s`
on), whereas `to_surfaced` holds them at `z = 0`: with `A_z = 0.01 m^2/s`, 3 %
of a 10 m/s wind over a 0.1 m/s current moved passive particles 14 km in two
days instead of 69 km (68 km with the `to_surfaced` block above).

When no module lifts the particles in a 3-D run, the run and `kelp info` emit
up to two of three warnings from `modules.windage` (`src/kelp/modules/windage.py:_warn_below`):
1. seeds placed below the reach of the wind (`<below> of <n> seeds lie below the reach of the wind, ...`);
2. vertical diffusion enabled (`the vertical diffusion mixes the particles down and the wind acts only <reach>, ...`);
3. seeds within the reach of the wind (including `z = 0`) with vertical
   diffusion off:
   ```text
   modules.windage: nothing keeps the particles at the surface: where the water moves down it takes them along, and the wind acts only <reach>; valid: modules.buoyancy with a w_sink below 0 and surface_outcome: to_surfaced, or a 2-D run
   ```
   where `<reach>` is `at the surface (z = 0)` for `depth: surface_only` or
   `in the top <depth> m` for a taper. A 2-D run needs no buoyancy module
   because every particle stays at the surface.

An object at the surface has the status `surfaced`, not `alive`. **In-run statistics count
`alive` particles by default, so the presence map of such a run stays empty** unless its
item names the status:

```yaml
statistics:
  grids:
    boxes: {lonlat: {lon: [-10.0, 10.0, 0.25], lat: [50.0, 60.0, 0.25]}}
  items:
    - name: presence
      type: counts
      by: [cell]
      grid: boxes
      status: [alive, surfaced]                 # without it: 0 in every cell
```

The run and `kelp info` name the items that leave surfaced particles out (`without the
surfaced particles: presence (status: [alive, surfaced] includes them)`).

Typical windage factors in the literature span `0.01–0.05` (Onink et al.
2019; De Dominicis et al. 2013; Wagner et al. 2022: ~3 % for thin objects,
1.8 % for icebergs, 7.4 % for a cork-density block). A fitted windage factor
is empirical and depends on the ocean model's top-layer thickness and on
whether Stokes drift was modelled explicitly: Dagestad & Röhrs (2019) fitted
3 % for iSphere drifters with Stokes drift included and 4 % without it (and
1 % in more controlled experiments; see also van der Mheen et al. 2020).
Because adding Stokes drift on top of a factor that already absorbed it
double-counts wave drift, pairing `windage` with `stokes` (`source: waves`)
requires declaring `stokes_attribution` ([§3.1](setup.md)).

### 1.2 Stokes drift from a wave stream (`modules.stokes`, `source: waves`)

Given the surface Stokes vector `u_s0 = (ust0, vst0)` (`m s-1`), significant
wave height `H_s` (`m`), and first-moment mean wave period `T` (`s`, role
`tm01` by default), the Stokes transport (Breivik et al. 2014, Eq. 35, with
the directional-spreading reduction factor `c_V = 0.86` of their Sect. 7;
Breivik & Christensen 2020) is:

```text
V_s  = c_V · (2π / T) · H_s² / 16                       [m² s⁻¹]
Δu_s = time_dir · u_s0 · F(d)                           [m s⁻¹]
```

Breivik et al. (2014, 2016) write the vertical coordinate `z <= 0` upward;
here `d = -z >= 0`.
Three unidirectional depth profiles are available (`profile`), each choosing
its inverse length scale `k` so that `∫_0^∞ F(d) dd = V_s / |u_s0|` (all
three carry the same depth-integrated transport `V_s` and point along `u_s0`
at every depth):

- **`phillips` (default)** — Breivik et al. (2016), Eqs. 19, 22–23 with
  `β = 1` (Sect. 5; also OpenDrift's default):
  ```text
  k = |u_s0| · (1 − 2β/3) / (2 V_s) = |u_s0| / (6 V_s)
  x = min(2 k d, 700)
  F(d) = max(exp(−x) − β · sqrt(π x) · erfc(sqrt(x)), 0)
  ```
  The cap `x <= 700` keeps `F` finite and positive (`F(700) ≈ 7.03e-308`); in
  float64 the closed form agrees with arbitrary-precision evaluation to
  `8.1e-13` relative for `2 k d <= 60` and `1.3e-10` up to `700`.
- **`exponential`** — exponential-integral approximation of Breivik et al.
  (2014), Eqs. 16, 18–19:
  ```text
  k_e = C_E · |u_s0| / V_s,    C_E = exp(1/4) · E1(1/4) / 8 ≈ 0.16761068060392414
  F(d) = exp(−2 k_e d) / (1 + 8 k_e d)
  ```
- **`monochromatic`** — single-wavenumber decay of Breivik et al. (2014),
  Eqs. 7–8:
  ```text
  k_m = |u_s0| / (2 V_s)
  F(d) = exp(−2 k_m d)
  ```

All three profiles use the surface Stokes direction at every depth; crossing
wind sea and swell are not separated into two components. About one third of
the surface Stokes drift originates in the high-frequency tail and decays
within `0.1–0.5 m` (Breivik et al. 2014, Sect. 5.1; Durgadoo et al. 2021,
p. 6); KELP applies the full surface value `F(0) = 1` at `d = 0`.

**2-D height-free wave archives.** In a 2-D run, `d = 0` and every profile
gives `F(0) = 1`. `modules.stokes` therefore requests **only** `ust0` and
`vst0` in 2-D — `hs` and the period role are neither read nor required, so a
2-D wave archive containing only the surface Stokes vector runs directly. (If
the stream mapping also lists `hs` or a period role in a 2-D run, KELP emits
one unused-role warning and does not open those variables.)

**Transport guards (3-D).** A calm sea (`|u_s0| = 0`) produces zero drift and
never fails, even when `H_s` or `T` is missing. Where `u_s0` is finite and
`|u_s0| > 0`, the transport `V_s` is valid only when `H_s` and `T` are
present, `0 <= H_s <= 100 m`, `T >= 0.1 s` (chosen bounds against unphysical
values), and `V_s > 0` (so a valid zero height `H_s = 0` with `|u_s0| > 0` is
also invalid). An invalid transport gives `F = 1` at `d = 0`, `F = 0` below
(the `k -> ∞` limit), and fails the particle (`fail = 1`) under both
`on_missing: zero` and `on_missing: fail`.

**Using `period_kind: tm02` or `tp`.** Breivik et al.'s (2014) transport
formula (Eq. 35) is defined for the first-moment mean period `T_m01 = m_0 / m_1`
(role `tm01`). When a wave product lacks `tm01`, you may set
`period_kind: tm02` (second-moment zero-crossing period `T_m02 = sqrt(m_0 / m_2)`)
or `period_kind: tp` (peak period). Setting `period_kind` changes the required
stream role name to `tm02` or `tp` (preventing a stream from silently passing
another period under the role `tm01`) and records `stokes_period_kind` in the
trajectory attributes, **without converting the period**:

- By the Cauchy–Schwarz inequality (`m_1² <= m_0 m_2`), `T_m02 <= T_m01` for
  every wave spectrum; substituting `tm02` for `tm01` therefore yields an
  **equal or larger** Stokes transport (`V_s ∝ 1 / T`) and slower depth decay.
- The peak period `tp` has no fixed ordering relative to `tm01`, so the error
  from using `tp` has no fixed sign.

### 1.3 Wind-fraction Stokes drift (`modules.stokes`, `source: wind_fraction`)

In 2-D runs only, when no wave product is available, `stokes` can estimate
surface Stokes drift as a fixed fraction of the 10-m wind (roles `u10`,
`v10`):

```text
Δu_s = time_dir · c_s · U10,     0 < c_s <= 0.03        [m s⁻¹]
```

Typical equilibrium values are `0.01–0.02` (~1.25–1.5 %, Durgadoo et al.
2021, p. 11; Sutherland et al. 2024, p. 238). This approximation assumes
waves in equilibrium with the local wind and does not represent remote swell
or fetch-limited seas (Onink et al. 2019, Sect. 3.4, found the largest errors
in `30–60°` and near the poles). It has no depth scale and is refused in 3-D
runs, and it is refused alongside `modules.windage` because both add a fixed
fraction of `U10` along the wind.

### 1.4 Coupled-wave caveat

Every trajectory store written with `modules.stokes` stamps the global
attribute `stokes_velocity_caveat` ([§6.2](output.md)):

- An Eulerian-mean ocean velocity does not contain the wave-induced Stokes
  drift added by `modules.stokes`.
- If the ocean model was **coupled** to a wave model (including the
  Stokes–Coriolis and wave-stress forcing), its Eulerian currents already
  contain the wave-driven response that partly opposes the Stokes drift (Rühs
  et al. 2025).
- If the ocean model was **not** coupled to a wave model, that opposing
  Eulerian response is missing, and adding Stokes drift on top of the
  uncoupled currents overstates the net wave-induced transport.

### 1.5 Side-velocity (C-grid) meshes in 3-D

On a 3-D side-velocity mesh (`mesh.nemo_grid: cgrid`, `mesh.type: mitgcm` / `oceananigans` / `mom6` / `icon` / `roms` / `lonlat_centre`;
[cgrid_modules.md](../cgrid_modules.md)), `windage` and `stokes` (`source: waves`) enter
every Runge-Kutta stage right after the ocean velocity is interpolated:

- **Depth below the sea surface.** The depth `d` passed to the windage
  taper and the Stokes profile is the depth `z` of the particle: below the sea
  surface at rest on fixed z-levels, below the moving surface where the layers move
  with it (always with ROMS). At every stage, `d` is converted from the stage's fractional level
  `s` in the cell containing the stage position, so a partial bottom cell uses
  its own thickness. With `mesh.nemo_partial_cells: porous`, the depth inside a
  partial bottom cell is measured on the full reference layer.
- **Vertical coordinate and bottom steps.** As for the ocean current alone, the
  fractional level `s` is kept across cell sides and the added horizontal drift
  receives no vertical velocity of its own (the same approximation as on node
  meshes). A side where the neighbouring cell lacks the particle's layer is a
  wall ([vertical/bounds.md](../vertical/bounds.md) §4): a step pushed against
  one keeps its layer and goes along the closed side (or returns to the start
  in a corner), rather than lifting a particle over a bottom step. Between two
  cells with the same number of layers (partial bottom cells) there is no wall.
  At the end of a step with velocity terms, any alive particle still below its
  wet cell's bed (`floor - 1 mm`, including a seed below the floor) is placed
  on that bed (`numerics/side_velocity.py:into_column`, before any diffusion
  kick and before the column step).
- **Coasts and trial points.** A trial point of an intermediate Runge-Kutta
  stage on land or below the floor does not end the particle (it sees zero ocean
  velocity plus the added drift). At the end of the step, a particle in a dry
  cell or whose step crossed land ([beaching.md](../beaching.md) section 7) ends
  `OUTSIDE` (`OUT_OF_BOUNDS`) at its step-start position without beaching, or
  strands as `BEACHED` with `numerics.beaching` enabled
  ([missing_data.md](missing_data.md) section 4.2, [beaching.md](../beaching.md) section 6).

## 5. Backward runs and particle densities

Both `windage` and `stokes` declare `BackwardPolicy.ALLOW`:

- Every kernel multiplies its physical drift by `time_dir` (`-1` backward),
  while `relative_wind: true` subtracts the **physical** ocean velocity
  `u_base` before multiplying by `time_dir`.
- Auxiliary streams are sampled at the physical stage times
  `t_k = t_start + time_dir · c_k · step_len`, and stream coverage is checked
  over the full backward window before any output.
- The `stokes_missing_steps` counter (`update_state`) runs in backward runs
  just as in forward runs.

**Backward densities.** Individual trajectories are time-reversible (on smooth
analytic fields, a 24 h forward + 24 h backward RK4 round trip returns within
`~1e-8 m`). Where the total horizontal velocity is divergent
(`∇_h · (u_ocean + Δu) != 0`, for instance in a convergent wind or Stokes
field), a backward particle density differs from the normalised forward
density by the Jacobian `exp(∫ ∇_h · u dt)`.
