# Figures from a statistics store

No trajectory is read here. How to open the store and what each number is divided by: skill `kelp-analysis`,
`references/in-run-statistics.md`.

- **Tables and summary curves from a statistics store** (no trajectory read; every
  denominator and censoring rule in `kelp-analysis` `references/store-denominators.md`):
  - *Region residence, connectivity and transit* (`regions`, plus `counts`/`snapshots`):
    plot Kaplan–Meier survival curves from `first_stay_survival` (state `n` and
    `censored_open` / `censored_beached` / `censored_outside` in the caption — never
    plot completed stays alone as uncensored residence time); draw connectivity
    matrices from `connectivity(res, item, kind=...)` (`first_entry`, `time`, `at_age`,
    naming the kind and denominator); quote `n_exited` and `censored_fraction` of
    `not_arrived` beside any `transit_times` histogram or table.
  - *Dispersion, diffusivity and autocovariance vs age* (`age_moments`): plot vs
    `ages_days` from `dispersion`, `diffusivity` (never clip negative values at 0; mark
    `plateau_days` when shown), `davis_diffusivity`, and `velocity_autocovariance`
    (quote `n_*` — or the minimum across plotted ages — and state `reached_zero` beside
    any integral time scale).
  - *Pair separation* (`pair_separation`): plot `mean_d2` (or `mean_dx2`, `mean_dy2`)
    from `relative_dispersion` against `pair_age` on log–log axes, with the open-pair
    count `n` and `closed` in the caption; a separation histogram is the item's `hist`
    over `separation` at one `pair_age`, divided by its row sum (`hist` summed over
    `separation` plus `hist_outside`: the open pairs at that age) and drawn as steps
    on the bin edges (`separation_lo_km`, `separation_hi_km`), never as a smooth curve. An FSLE curve plots
    `fsle_per_s` (per day: `× 86400`) against `scale_km` from `fsle`, one marker per scale,
    the last scale left out (no next scale); the caption names the estimator (`mean_tau`
    or `mean_inverse_tau`), the scale ratio and `completed` / `censored` per scale.
  - *Transports and streamfunctions* (`face_transports`): a barotropic map is
    `psi_north` (or `psi_east`) from `barotropic_streamfunction` drawn on the grid CORNERS
    (`lon_corner`, `lat_edge`: `pcolormesh` takes them as the edges of cells centred on the
    corners, or contour on the corners), a diverging palette centred on 0 when ψ changes
    sign; an overturning section is `psi` from `overturning_streamfunction` over
    (`lat_edge`, `vertical_edge`) with depth increasing downward. Draw or quote the
    `residual` (barotropic) and the `outside` of `face_divergence` beside the map: a
    non-zero residual marks where open tubes start or end, and the caption names the
    reading (transport-weighted seeds in m³ s⁻¹, or a volume over the run), the units
    attribute and the anchor (ψ = 0 at the first corner, or the first meridian or
    parallel with one family).
  - *Windowed time series from a store:* a store's `window` axis holds only covered
    windows — reindex to the full calendar before plotting and leave uncovered windows
    missing, never zero. A `budget` item gives stacked status curves per window
    (`not_released`, `alive`, `beached`, `outside`, and `expired`, `surfaced`, `settled`, `retired` where the run has them); divide by the per-window sum over
    `status`, not by the number released.
  - *Uncertainty from hash classes* (`by: class`): draw `class_spread` totals or ratios
    with their `standard_error` as error bars or a shaded band, and say in the caption
    that it is the sampling error of the particles, not the variability of the flow.
- **Maps from per-particle tables** (`along_path`, the end record in `_set`, `snapshots`
  positions; no trajectory read): plot each particle at its release position
  (`positions_at_age(res, item, age)` gives `release_lon` / `release_lat`; without a
  per-particle `snapshots` item, the seed file row of each global particle index)
  coloured by a column (`path_m`, `max_z`, `exposure_s`, `end_status`), or its end or
  age position (`end_lon` / `end_lat`, the positions' `lon` / `lat`), as a scatter
  for a few thousand particles and binned on a grid above that (for example
  `np.histogram2d` of the positions with the column as weights, divided by the count,
  or `bin_table` by an integer cell index); mask cells with few particles and state
  `n`; leave `NaN` and `-1` rows (no sample, no contact, not reached) out and say how
  many. A map of positions at an age shows the particles whose `state` is `alive` (1) or, for oil, icebergs and floes, `surfaced` (its number in the
  attribute `position_states`), and counts
  the not-reached and ended ones in the caption.
- **FTLE fields** (`kelp.statistics.analysis.ftle(res, item, age_days)`, a `DataArray`
  `(pulse, [level,] row, column)` in `s-1` on the seed lattice): draw one pulse (and
  level) with `pcolormesh` on the lattice's release longitudes and latitudes (the
  `release_lon` / `release_lat` of `positions_at_age` reshaped to the lattice shape),
  a sequential colour map from 0, `NaN` nodes (particles not alive at the age) left
  blank; units per day (`× 86400`) when the owner reads days. The caption names the
  age, forward or backward (a backward run gives attracting structures of the forward
  flow; `attrs["direction"]`), the lattice spacing, and says that ridges are an indicator of attracting or
  repelling structures, not a rigorous identification of material lines.
