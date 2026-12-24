# Oil: properties from a record file

> **Covers:** the record file, distillation cuts and boiling fractions, density and viscosity with temperature and evaporation, uptake of water, the pour point.
> **Index of the guide:** [oil.md](../oil.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/modules/oil_record.py:OilRecord`, `src/kelp/modules/oil_record.py:Fractions`, `src/kelp/modules/oil_record.py:read_record`, `src/kelp/modules/oil_record.py:derive`, `src/kelp/modules/oil_record.py:record_fractions`, `src/kelp/modules/oil.py:oil_stage2_v2_surface`, `src/kelp/modules/oil.py:oil_stage2_v2_column`, `src/kelp/modules/oil.py:oil_stage2_v3_surface`, `src/kelp/modules/oil.py:oil_stage2_v3_column`, `src/kelp/modules/oil.py:oil_init_rho`, `src/kelp/modules/oil.py:oil_init_mu`.

### 2.6 Oil records, density, viscosity, and emulsification

**Without a record: give the properties of the weathered oil.** `rho_kgm3`, `mu_pas`
and `sigma_ow` stay the same for the whole run, while a real crude thickens within hours
to days, as its light part evaporates and it takes up water. A thin fresh oil kept for
weeks is beaten into small droplets by every sea and hardly comes up again: in a month
of North Sea weather almost all of an oil of 0.01 Pa s was under water, while an
oil of 1 Pa s was mostly at the surface. For a run longer than about a day set the density
and viscosity the oil has after the first day or two, or use a record, which computes
them.

When `oil.record` is set, the module replaces the fixed properties (`rho_kgm3`,
`mu_pas`, `sigma_ow`) with temperature-dependent fits and emulsification
parameters derived from a JSON oil record file (`src/kelp/modules/oil_record.py`).

**Obtaining a record and licence notice.** KELP does not bundle any oil record
files because the redistribution licence of the public generic oil data
collection is not settled. To use `oil.record`, obtain an oil record JSON file
in the NOAA `adios_db` schema from the NOAA ADIOS Oil Database and verify its
licence before use. Set `oil.record` to the file path (relative paths are
resolved against the configuration file's folder, and a leading tilde is
expanded).

**What a record file must contain.** KELP parses the JSON with the Python
standard library once when loading the configuration (no `adios_db` dependency
is required) and derives all parameters in SI units (temperatures in K,
reference temperature 288.15 K):

- `metadata.product_type` (non-empty string) and `metadata.API` (finite API
  gravity);
- `sub_samples[0].physical_properties.pour_point.measurement` (`value`, or
  `max_value` when given as a range, or `min_value` alone, in `C`, `K`, or `F`);
  optional: without it
  the counter of particles below the pour point stays 0;
- `sub_samples[0].physical_properties.densities` (`kg/m^3`, `g/cm^3`, `g/cm³`,
  `g/mL`):
  values at two or more temperatures are fitted by least squares to
  `rho_oil(T_K) = rho_a + rho_b * T_K`; `rho15` is interpolated linearly at
  288.15 K (extrapolated with `rho_b` outside the data), several densities at
  one temperature being averaged first. Most records give the density at one
  temperature only; the line then has a usual slope by the rule of `adios_db`: `rho_b = -0.9`
  kg m-3 K-1 below 875 kg m-3 and `-0.8` above for a value within 5 K of 15 °C,
  `-0.85` for one at another temperature;
- `kinematic_viscosities` (`cSt`, `mm^2/s`, `m^2/s`) or `dynamic_viscosities`
  (`cP`, `mPa.s`, `mPa s`, `mPas`, `Pa.s`, `Pa s`, `kg/(m s)`, divided by `rho_oil(T_K)` when more dynamic
  entries than kinematic entries are present): values at two or more
  temperatures are all fitted by least squares to
  `ln(nu(T_K)) = ln(nu_a) + nu_k / T_K`; `mu15 = rho15 * nu(288.15 K)`. Several
  values at one temperature are allowed; their mean must decrease from each
  temperature to the next. From one temperature only, `nu_k = max(s * rho15 + i,
  m)` with the fits of `adios_db` to the oils of its database by product type
  (`KVIS_SLOPES`; crude oil: `s = 23.99`, `i = -15357`, `m = 149` K); a product
  type without such a fit (`Refinery Intermediate`, `Refined Product NOS`,
  `Other`, `Bitumen`, ...) needs two temperatures;
- interfacial tension `sigma_ow`: `interfacial_tension_seawater` nearest 15 °C
  (ties to the lower temperature), else `interfacial_tension_water`, else the
  API correlation `0.001 * (39 - 0.2571 * API)` (`N/m`, `mN/m`, `dyne/cm`);
- maximum emulsion water content `y_max` and onset evaporated fraction `f_bull`
  from measured `Stable`, `Mesostable`, or `Entrained` emulsions across all
  `sub_samples` (`y_max` from all three stabilities; `f_bull` from `Stable` or
  `Mesostable`). When no qualifying emulsion measurement is present, crude oils
  and bitumen blends (`Crude Oil NOS`, `Bitumen Blend`) use the `adios_db`
  correlations (`y_max = 0.9` for `mu15 <= 0.05 Pa s`, else
  `max(0.9 - 0.0952 * ln(mu15 / 0.05), 0)`; `f_bull` from `nickel`/`vanadium`
  in `bulk_composition`, `SARA.asphaltenes`, and `API`), while other product
  types get `y_max = 0` and `f_bull = 1`. Records whose emulsion entries are
  marked with unknown stability ignore those entries and fall back to the
  product-type rule (so non-crude oils do not emulsify unless `oil.y_max` and
  `oil.f_bull` are set explicitly). With `oil.f_bull` set, the record's
  asphaltenes and metals are not read;
- `distillation_data`: read **only** when the evaporation law needs it:
  - For `evaporation: fingas_log` without an explicit `oil.pct_d`, the record
    must give `type: "mass fraction"` (case-insensitive) and `cuts` linearly
    interpolated at 180 degC for `%D`. Volume-fraction cuts or 180 degC outside
    the cuts (unless fixed at 0 % below or 100 % above) are still refused for
    `fingas_log` with instructions to set `oil.pct_d`.
  - For `evaporation: fractions`, the record must give `type: "mass fraction"`
    or `"volume fraction"` (case-insensitive) and at least two `cuts`
    (`vapor_temp` in `C`, `K`, or `F`, and `fraction` in `fraction`, `1`, or
    `%`). Fewer than two cuts, any other `distillation_data.type`, a cut
    fraction outside `[0, 1]`, or a distilled fraction that decreases with
    temperature are refused naming the record and field.

**Boiling fractions from the distillation cuts (`evaporation: fractions`,
`record_fractions`).** The cuts are sorted by temperature (converted to K). If
the first cut has fraction `> 0` and the second cut has a strictly larger
fraction, the start of the curve is found by extrapolating the line through the
first two cuts back to fraction `0`; otherwise the start is the first cut's
temperature. Seven bins of equal width span `[low, high]`, where:

    low     = clip(start, 266, 640)        (K)
    high    = clip(last_cut, low + 10, 650) (K)
    tb_step = (high - low) / 7             (K)
    Tb_i    = low + (i - 0.5) * tb_step    (K, i = 1 ... 7; tb_0 = Tb_1)

The cumulative curve is linearly interpolated at the upper edge of each bin. The
first bin also collects whatever boils below `low`. The non-evaporating residue
`w_res` collects everything above `high`, including any part of the oil above
the last cut that the record did not distil (when the last cut lies below
250 degC and below 100 %, `kelp info` prints a note that the rest of the oil is
counted as not evaporating). When `distillation_data.type` is `"volume
fraction"`, the seven bin volumes and the residue volume are multiplied by
`rho_raw_i = 1000 * (1.8 * Tb_i)^(1/3) / 11.8` kg m-3 (Riazi, 2005) and
`1050` kg m-3 (residue), then normalized so `sum(w_i) + w_res = 1`. Note that
these seven equal-width bins up to 650 K differ from the fixed bin edges of
`adios_db`. For choosing between `fingas_log`, `medslik`, and `fractions`, see
[physics.md](physics.md) §2.2.

The run log and `oil_density_fit_source` / `oil_viscosity_fit_source` (`densities` /
`viscosities`, or `default`) say where the two slopes come from. A measurement
without a value is left out. Of the 1460 records of the database (December 2026)
1347 are read when `oil.pct_d` is set; most of them give no distillation cuts by
mass, so set `oil.pct_d` or choose another evaporation law for these.

Any unrecognised unit string or failed fit is refused at load, naming the
record file and field. So are a temperature at or below absolute zero, a
viscosity not above 0, a fitted density not above 0 at the temperature of a
dynamic viscosity, and an API gravity not above 0 where the onset correlation
for `f_bull` needs it. At release, `oil_rho` and `oil_mu` start at `rho15` and
`mu15`.

**Weathering update of density, viscosity, and emulsion.** At step start (for
`SURFACED` and `ALIVE` particles with a usable temperature and salinity sample,
from step-start `F = oil_f_evap`, `Y = oil_y`, and under `fractions` the
step-start fractions `c_1 ... c_7`):

    rho_line = rho_a + rho_b * T_K
    rho_oil  = rho_line                                                     (fingas_log, medslik, none)
    rho_oil  = rho_line * V_raw(w) * (w_res + sum(c_i)) / V_raw(c)          (fractions)
    mu_oil   = rho_oil * nu_a * exp(nu_k / T_K)
    mu       = mu_oil * exp(4 * F) * exp(2.5 * Y / (1 - 0.65 * Y))
    rho      = (1 - Y) * rho_oil + Y * rho_w

where `V_raw(c) = w_res / 1050 + sum(c_i / rho_raw_i)` and `V_raw(w)` is its
value at the fresh fractions `w` ([physics.md](physics.md) §2.2). Under
`fractions`, `rho_oil` equals `rho_line` exactly at release (`c = w`) and grows
as lighter fractions evaporate; because `mu_oil` uses `rho_oil`, the viscosity
in the sea grows with that heavier density as well (in comparisons against
measured weathered oils, the density after days lies about 20 kg m-3 above the
measured one; [physics.md](physics.md) §2.2). Under `fingas_log`, `medslik`, and
`none`, dry oil density does not vary directly with evaporation `F`.

The factor `exp(4 * F)` follows De Dominicis et al. (2013, Eq. B7), and the
emulsion viscosity factor follows Mooney (1951; De Dominicis et al., 2013,
Eq. B14). These `rho` and `mu` values enter entrainment and droplet rise in the
same step; new `F`, `Y`, and fractions computed later in Stage 2 act on
entrainment on the following step. Without a usable temperature and salinity
sample, `oil_rho` and `oil_mu` keep their previous values bit for bit.

**Emulsification** (`emulsification: true`, default with a record; De Dominicis
et al., 2013, Eq. B15, after Mackay, 1980). For `SURFACED` slicks with
`emulsification: true`, `y_max > 0`, a usable wind sample, and step-start
`F >= f_bull`, water content `Y` advances over `dt` by the exact constant-wind
solution of `dY/dt = 1.6e-6 * (U10 + 1)^2 * (1 - Y / y_max)`:

    Y_new = y_max - (y_max - Y) * exp(-1.6e-6 * (U10 + 1)^2 * dt / y_max)

Otherwise `Y` keeps its bits. The pour point (`pour_c`) is a diagnostic only:
`SURFACED` steps with usable `T < pour_c` increment `oil_n_below_pour_point`
without stopping the slick.
