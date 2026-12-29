# Auxiliary forcing streams (`data.aux_streams`)

> **Covers:** auxiliary forcing streams (`data.aux_streams`) — YAML
> configuration, stream clocks, the stream readers (`cf_latlon`, `fesom2`,
> `fesom14`, `fvcom`, `healpix`, and the readers of C-grid meshes for sea ice), calendars, coverage, cadence, units, vector frames,
> the `kelp info` block, memory and read-ahead, limits, and how physics
> modules declare stream requirements, `update_state`, and `velocity_add`
> kernels.
> **Does not cover:** general run configuration (see `configuration.md`),
> general I/O and trajectory format 2 (see `io_and_time.md`), the step loop
> architecture (see `architecture.md`), or internal module-author contracts
> (see `dev/engine.md`, `dev/integrators.md`, `dev/readers.md`).
>
> **Code:** `src/kelp/core/config.py:AuxStreamConfig`,
> `src/kelp/core/config.py:parse_aux_streams`,
> `src/kelp/core/config.py:refuse_unread_streams`,
> `src/kelp/readers/streams.py:combine_source_variables`,
> `src/kelp/readers/cf_latlon.py:CfLatLonReader`,
> `src/kelp/numerics/stream_sampling.py:latlon_locate`,
> `src/kelp/numerics/stream_sampling.py:latlon_value`,
> `src/kelp/numerics/stream_sampling.py:sample_latlon`,
> `src/kelp/numerics/stream_sampling.py:sample_latlon_vector`,
> `src/kelp/numerics/stream_sampling.py:rotate_record_vectors`,
> `src/kelp/engine/streams.py:resolve_streams`,
> `src/kelp/engine/streams.py:place_stream`,
> `src/kelp/engine/streams.py:stream_records`,
> `src/kelp/engine/streams.py:check_coverage`,
> `src/kelp/engine/streams.py:check_mean_stamps`,
> `src/kelp/engine/streams.py:check_cadence`,
> `src/kelp/engine/streams.py:records_bound`,
> `src/kelp/engine/streams.py:stream_attributes`,
> `src/kelp/engine/streams.py:info_lines`,
> `src/kelp/engine/units.py:check_units`,
> `src/kelp/engine/velocity_terms.py:VelocityTerms`,
> `src/kelp/engine/velocity_terms.py:stage_terms`,
> `src/kelp/backends/numba/rk_driver.py:generic_step`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

An **auxiliary stream** lets a run read forcing fields that do not live in the
ocean velocity output — such as atmospheric shortwave radiation on a regular
latitude-longitude grid or biogeochemical chlorophyll on the run's own mesh —
from their own files, on their own grid, time axis, and cadence. Physics
modules ask for fields of a stream by **role** name (for example `swr`, `par`,
`chl`, or wind components) and consume them either once per step at Stage 2
(`passive_step`, for `update_state`, `vertical_velocity`, and `post_step`
kernels) or at every Runge–Kutta stage (`active_stage`, for `velocity_add`
kernels integrated by the generic RK driver).

Runs without `data.aux_streams` and without an `update_state` or `velocity_add`
kernel import none of the stream machinery and stay byte-identical. Ready
example: `examples/config_dvm_field_light.yaml`.

---

## 1. Configuration (`data.aux_streams`)

`data.aux_streams` is `null` by default (omitted from every run and
compatibility record while `null`, and an empty mapping `{}` is treated as
`null`). When set, it maps each stream name to its settings. The parser is
strict: any unknown key is refused naming the valid keys, and every refusal
starts with `data.aux_streams.<name>: `.

```yaml
data:
  ncinput: path/to/fesom2_output
  inicloud: path/to/seeds_3d.dat
  output_path: tracks_dvm_field_light.zarr
  time_averaging: mean
  aux_streams:
    atmos:                          # hourly mean shortwave flux on a lat-lon grid
      reader: cf_latlon
      path: forcing/ssr_2005_*.nc
      variables:
        swr: {name: avg_snswrf, units: W m-2}
      time_stamp: end
      time_window: 1 h
    bgc:                            # monthly REcoM chlorophyll on the run's FESOM2 mesh
      reader: fesom2
      path: path/to/bgc_output
      variables:
        chl: [PhyChl, DiaChl]       # summed elementwise at load
      time_stamp: end
      time_window: calendar_month
```

### Keys of each stream

| Key | Default | Valid values and refusals |
|---|---|---|
| *(stream name)* | — | `[a-z][a-z0-9_]{0,31}`, never `primary` (reserved for the run's own velocity data); never both `x` and `x_time` (their trajectory attributes `aux_stream_x_time` would collide; refused naming both). |
| `reader` | *(required)* | `cf_latlon` (CF rectilinear lat-lon), `healpix` (any resolution, any mesh), `fesom2`, `fesom14`, or `fvcom` (run's own mesh), `nemo`, `mitgcm`, `icon`, `mom6`, `roms`, or `lonlat_centre` (sea ice on run's C-grid mesh only; any other registered reader with `open_stream` is accepted). Other registered readers are refused as `"not a stream reader in this version"`. |
| `path` | *(required)* | File, directory, glob, Zarr store, kerchunk reference (`.json`, `.parq`, `.parquet`), or list of these. Relative paths resolve against the config directory; `~` expands. GRIB files (by suffix or leading `GRIB` bytes) are refused: convert to NetCDF or Zarr first. |
| `variables` | *(required)* | Non-empty mapping from role (`[a-z][a-z0-9_]*`) to a variable name, a non-empty list of names (summed elementwise, `NaN` if any member is `NaN`), or `{name: <str or list>, units: <str>}`. |
| `time_averaging` | — | `mean` (end-stamped means shifted to window midpoints) or `instant`. Refused next to `time_stamp`, `time_window`, or `time_offset`, and `none` is refused. |
| `time_stamp`, `time_window`, `time_offset` | — | Same syntax and rules as `data.time_stamp`, `data.time_window`, and `data.time_offset` (`configuration/data.md` §5): places each record at its exact window centre. `time_stamp` and `time_window` come together; `time_offset` requires them. Refused next to `time_averaging`. |
| `vector_frame` | `geographic` | Only `geographic` is accepted; `grid` is refused (`"grid-relative vectors are not rotated in this version"`). |
| `lon_name`, `lat_name`, `time_name` | `null` | Explicit coordinate variable names; `cf_latlon` only. |
| `healpix_zoom` | `null` | Non-negative integer zoom level (`nside = 2**zoom`) when a HEALPix store lacks `crs`; `healpix` only. |

### Use checks before any output

Every stream check runs at `load_config`, in `kelp info`, and before any output
is created:

- **Unused stream:** a stream no module requests is refused
  (`data.aux_streams.<name> is read by no module; remove it`), including when
  `modules:` is absent or empty, so unused inputs never enter run records.
- **Unused role:** the roles listed under `variables:` that no module requests
  are never opened; one warning per stream names them, once per run
  (`data.aux_streams.<name>: no module reads the variables <roles>; they are not
  opened`).
- **Missing stream or role:** a stream or role requested by a module that is
  absent from `data.aux_streams` is refused naming the module, stream, and
  role.

---

## 2. The record clock

A stream must always declare what its timestamps represent; the primary run's
`data.time_*` settings do **not** apply to streams. Omitting both clock forms
is refused with guidance naming the common cases:

1. **Means stamped at the window end** (FESOM2, MITgcm and most other model
   output, but not NEMO):
   - fixed-cadence means: `time_averaging: mean` shifts each timestamp to the
     midpoint between consecutive stamps (the first record half an interval
     earlier), or declare the exact window with `time_stamp: end` and
     `time_window: 1 h` (or `6 h`, `1 d`, …).
   - **calendar monthly or yearly means** (such as monthly chlorophyll output):
     prefer `time_stamp: end` with `time_window: calendar_month` (or
     `calendar_year`), plus `time_offset` if stamps sit at the last model step
     rather than midnight. Every record gets its exact calendar window centre
     and any missing month is refused. Under `time_averaging: mean`, regular
     calendar months or years are accepted with one warning pointing to the
     stamp options (because the first record's midpoint is extrapolated from
     the first interval, which can be up to 1.5 days off for a calendar month).
2. **Means stamped at the window centre** (NEMO, whose XIOS server writes the
   centre into `time_counter`, and CMIP6 output):
   - set `time_stamp: centre` and `time_window: <window>` (such as `5 d` or
     `calendar_month`). `time_averaging: mean` would place every record half a
     window early; KELP warns of that where the time bounds of the files show
     the centre or, without bounds, where the reader is `nemo`.
3. **Means stamped at the window start** (for example stores written from GRIB
   using the reference time):
   - set `time_stamp: start` and `time_window: <window>` (such as `1 h` or
     `calendar_day`). Using `time_averaging: mean` on start-stamped data would
     place every record a whole window early.
4. **Instantaneous snapshots**:
   - set `time_averaging: instant` (or `time_stamp: instant` with
     `time_window`). Each record stays at its decoded timestamp.

### Record selection and time interpolation

Stream record instants are placed on the run clock (`seconds since` the
primary's first raw record) as `T[0] < ... < T[n-1]`. For any sample time `s`
and tolerance band `band = 1e-5 · max(|dt|, 1 s)` (the run's own snapshot
band):

- **On a record** (`|s − T[k]| <= band` for the nearest `k`): that record alone
  is read and sampled (`ia = ib = k`, `alpha = 0`). No neighbouring record is
  touched, so a `NaN` in an adjacent record cannot leak in (`0 · NaN` is never
  formed) and a sample on the last record requires no record beyond it.
- **Between records** (`T[a] + band < s < T[a+1] − band`): both enclosing
  records `a` and `a + 1` are sampled in space first, then blended linearly in
  time with `alpha = (s − T[a]) / (T[a+1] − T[a])` as `(1 − alpha) · f_a +
  alpha · f_b`. If either spatial sample is invalid (`ok = 0`), the result has
  `ok = 0`.

A stream is always interpolated linearly in time between its records, whether
the primary run uses `numerics.temporal_interp: true` or discrete mode, and
regardless of tracking direction (`mode.time_dir`). Stream records do not need
to lie on the primary step grid.

### The stage clock

All sample times of a stream come from the same step-clock walk shared by
preflight, cache planning, and the integrator: each step starts at the loop's
`t_start` and has length `step_len` (the configured `|dt|`, or the snapped
distance to the next primary record when a time-interpolated step ends within
the snapshot band). Passive fields (`passive_step`) are sampled once at
`t_start` and held over the step; active fields (`active_stage`) are sampled at
stage times `t_k = t_start + time_dir · c_k · step_len` (`c = (0)` for Euler,
`(0, 1/2)` for RK2, `(0, 1/2, 1/2, 1)` for RK4).

---

## 3. Stream readers

Streams reuse the reader registry through a three-method stream protocol
(`open_stream`, `stream_grid`, `read_stream_record`). All stream readers
share one file-combining path (`readers/streams.py:combine_source_variables`):

- Each file's raw time numbers are decoded with `cftime` using that file's own
  `units` and `calendar` (so multi-file series with different epochs join
  cleanly).
- All source variables of a stream are unified onto one calendar before
  ordering and matching.
- Each source variable's files are ordered by first timestamp, verified
  strictly increasing with no overlap or duplicate across files, and
  concatenated by position (never aligned with an outer join, so a missing
  record is never silently padded with `NaN`).
- Every source variable of a stream must share identical spatial coordinates
  and the exact same decoded instants (within 1 ms, and identical averaging
  windows under `time_stamp`/`time_window`); otherwise the stream is refused
  naming the variable and the first differing instant (variables at different
  cadences or with different records belong in separate streams).
- Stream arrays are always held in `float64`; `numerics.velocity_float32` does
  not apply to streams.

### `cf_latlon` — CF rectilinear latitude-longitude grids

`cf_latlon` is a stream-only reader (`mesh.type: cf_latlon` is refused).

- **Formats and decoding:** NetCDF, Zarr, or kerchunk reference stores (no
  GRIB). Fill values, `missing_value`, `scale_factor`, and `add_offset` (such
  as packed ERA5 `int16` files) are decoded by xarray. Size-1 dimensions other
  than time, latitude, and longitude (such as ERA5 `number`, `expver`,
  `surface`, or a single-level vertical axis) are squeezed.
- **Coordinate discovery:** longitude from `lon_name`, else `standard_name:
  longitude` or CF `degrees_east` units; latitude from `lat_name`, else
  `standard_name: latitude` or CF `degrees_north` units; time from
  `time_name`, else dimension `time` or `valid_time`, else a coordinate with
  `axis: T` or `standard_name: time` (renamed to `time`). CF bounds variables
  are never mistaken for coordinates.
- **Grid normalisation:** descending latitude or longitude axes (such as ERA5
  latitudes `90 -> -90`) are flipped once together with the records. Uneven
  spacing (such as Gaussian latitudes) is supported — the locator uses binary
  search, never a fixed step. A duplicated cyclic longitude column
  (`lon[-1] - lon[0] = 360` within `1e-9 * 360`) is dropped; the grid is
  treated as periodic in longitude when `lon[0] + 360 - lon[-1] <= (1 + 1e-9) *
  max(diff(lon))`, with one wrap cell between the last column and column 0 at
  `lon[0] + 360`. Otherwise the grid is regional and points outside
  `[lon[0], lon[-1]]` have no value (`ok = 0`).
- **Bilinear sampling:** latitude is never periodic; points outside
  `[lat[0], lat[-1]]` have `ok = 0`. Points lying exactly on a closed upper
  endpoint (`lon[-1]` on a regional grid, or `lat[-1]`) use the preceding cell
  with weight `1`, so no out-of-range index is formed. Spatial interpolation is
  bilinear in `(lon, lat)` per record, followed by linear interpolation in time.
  **If any of the four corners of the located cell is non-finite, the sample is
  invalid (`ok = 0`)** even if that corner has weight 0; no renormalisation
  over the remaining finite corners is performed.
- **Vertical levels:** a 3-D variable (vertical dimension named `depth`, `lev`,
  `level`, `z`, `deptht`, `plev`, `height`, or carrying `axis: Z` or
  `positive`) is read only when the module requests `level="top"`, selecting the
  index whose numeric coordinate has the smallest absolute value. Full 3-D
  sampling on `cf_latlon` is refused.

### `fesom2` — streams on the run's FESOM2 mesh

- Allowed only in a `mesh.type: fesom2` run. Every requested variable must be a
  node field (`nod2` equal to `mesh.n_nodes`); element-layout (`elem`) stream
  variables are refused.
- Accepts the yearly `<var>.fesom.<YYYY>.nc` / `.zarr` directory layout or
  explicit files/stores, combined by `combine_source_variables` (never
  `xarray.open_mfdataset`).
- **Vertical layout:** in a 3-D run, each 3-D variable's vertical axis
  (`nz1`, `nz`, `depth`, `level`) is checked against the mesh's **full**
  interface table (`K` entries, before `mode.max_levels`): `nz1` must have
  `K - 1` layers, `nz` `K` interfaces, and `depth`/`level` either `K - 1` or
  `K`. Records are then read through `Fesom2Reader.read_scalar_fields` and
  trimmed to the run's `mode.max_levels`, matching sampled scalars. In a 2-D
  run no vertical table is checked and index `mode.sigma_layer` (default `0`)
  is read. When a module requests `level="top"`, source index `0` (surface) is
  read regardless of `mode.sigma_layer` or `mode.max_levels`.
- **Near the bed (3-D `passive_step` fields):** below the mid-depth of a node's
  last wet layer the value of that layer holds, as for the scalars of the run's
  own output; nothing stored below the bed enters (`field_sampling.md` §2, "The
  scalars a module reads"). `active_stage` fields keep the plain sampler; no
  built-in module reads a 3-D field at the stages.
- Vector roles pass `check_fesom_frame` on every source file before bare
  variables are extracted.

### `fesom14` — streams on the run's FESOM 1.4 mesh

- `mesh.type: fesom14` only; 2-D, level-wise, or 3-D `(time, nodes_3d)` fields (the last needs an ASCII mesh; 3-D fields sit on levels).
- Uses the stream's own clock (`output_schedule` is ignored). Mean-output vectors are east/north; restart, `oce.mean.nc`, and `oce.diag.nc` files are refused. Sea-ice missing-value rules match FESOM2 (missing conc/volume and open-water speeds become 0; thickness stays missing; residual speeds are left for the mask).

### `fvcom` — wind and ice of the FVCOM files

- Allowed only in a `mesh.type: fvcom` run, with files of the same mesh; `path` may be the files of the run itself.
- A variable at the nodes is taken as it is. A variable at the centres of the triangles (`uwind_speed`, `vwind_speed`, `uuice`,
  `vvice`) becomes a value at each node: the mean over the triangles around it, weighted by their area. The speed of the ice takes only
  the triangles that hold ice, by the rule of the model.
- In files of a run in a projection the two components are turned to east and north, as the current is ([fvcom.md](fvcom.md) §1).
- The variables and a ready block: [fvcom.md](fvcom.md) §6.

### `healpix` — HEALPix pixels of any resolution, on any mesh

A run on any mesh reads plain fields (wind, waves, light) from a HEALPix store of any
`nside` and ordering, the whole sphere or a regional extract. The value comes from
the four pixel centres around the particle, on the two rings to the north and south
of it. On the dual mesh of a HEALPix run at the same `nside` and ordering the values
are node fields of that mesh. Interpolation, vectors near the poles, extracts, levels
and refusals: [aux_streams/healpix.md](aux_streams/healpix.md).

### `nemo`, `mitgcm`, `icon`, `mom6`, `roms`, `lonlat_centre` — sea ice on the run's own C-grid mesh

- Provided by the `readers._sides.SideStreams` mixin (`writing_a_cgrid_reader/declaration.md`
  §11). Allowed only when the stream's `reader` matches the reader of the run's
  own mesh and that mesh has velocities on the cell sides (a `nemo_grid: tpoint` mesh or
  another reader's mesh is refused).
- **Sea ice only:** these streams carry sea-ice fields
  (`masked_uv` and `conc_at` evaluators: `u`, `v`, `conc`, and optional
  `thickness` or `volume`) on the run's own cells and sides. Reading any plain
  field (such as wind or waves) from such a stream is refused:
  use `reader: cf_latlon` for atmospheric and wave fields.
- **Layout and checks:** `u` and `v` must each be a single 2-D variable (a
  length-1 level dimension such as MITgcm `mnc` diagnostics is dropped; more
  levels are refused) on the run's own horizontal raster, storing the normal
  ice speeds at the U and V points (`sea_ice/cgrid.md` §14). With `icon`, `lonlat_centre` and `mom6`
  they may lie at the cell centres and are taken to the sides (`sea_ice/more_models.md` §15.2). Missing speeds on
  open sides stay `NaN`, closed sides are zeroed, and finite non-zero speeds on
  closed sides are refused at open (first record with any non-zero speed) and
  at every subsequent record read. Non-velocity roles (`conc`, `thickness`,
  `volume`) sit on the cell centres (`(E,)`). Side speeds need no vector
  rotation under `mesh.rotation`.

---

## 4. Calendars, coverage, and cadence

### Calendar classes

Both the primary dataset and every auxiliary stream must have a calendar epoch
(`units: "seconds since ..."` or equivalent CF time units); epochless axes are
refused. Calendars are compared by CF §4.4.1 class:

| Class | Accepted calendar names |
|---|---|
| Gregorian | `standard`, `gregorian`, `proleptic_gregorian` (unified when all instants are on or after `1582-10-15`) |
| No-leap | `noleap`, `365_day` |
| All-leap | `all_leap`, `366_day` |
| 360-day | `360_day` |
| Julian | `julian` |

Mixing calendars from different classes (for example `noleap` and `standard`),
or mixing `standard`/`gregorian` with `proleptic_gregorian` across an origin or
record before `1582-10-15`, is refused naming both calendars.

**A no-leap ocean with a standard reanalysis** is a common pair. Convert the stream to the
calendar of the run once, for example with xarray, and give the run the new file:

```python
import xarray as xr

wind = xr.open_dataset("wind_2004.nc")
wind.convert_calendar("noleap").to_netcdf("wind_2004_noleap.nc")
```

The dates stay, 29 February is dropped, and the run blends from the last record of
28 February to the first of 1 March. The other way round (a no-leap wind for a standard
ocean) leaves 29 February without records in leap years, a gap that KELP interpolates
over with a warning or, under `time_averaging: mean`, refuses: add that day to the
converted file, for example as the mean of the two days beside it. A `360_day` calendar on either side needs `align_on`
(`convert_calendar("360_day", align_on="date")`; see the xarray documentation for what is
dropped or repeated).

### Coverage

For every realization (`time.num_runs`, staggered starts included), every
planned sample time (`t_start` for `passive_step`; every stage time `t_k` for
`active_stage`) must fall in the closed span `[T[0] - band, T[n-1] + band]`.
Otherwise the run is refused before any output, naming the stream, its span, the needed
span, and the first possible start and last possible end of a run with these records. Means
count from the middle of their window: a stream of 5-day means that begins on 1 January
gives 3 January 12:00, monthly means 16 January 12:00; for a run of a whole calendar year
add the last file of the year before and the first of the year after.

### Streams that repeat with the ocean (`time.on_exhausted: cycle`)

Under `cycle` every stream repeats with the period of the run's own records, so it stays in phase
with the ocean. Its file must hold a whole period; which records are used, what is refused and what
`kelp info` prints: [aux_streams/repeating.md](aux_streams/repeating.md).

### Regularity and cadence

Cadence and regularity are checked on the **decoded source stamps before any
midpoint shift or window placement** (so a missing record cannot be masked by
midpoint averaging), over the index range of records the run needs (starting
one record earlier under `time_averaging: mean` when that record exists):

- **Regularity under `time_averaging: mean`:** source stamps in the needed
  range must follow one regular cadence determined by the first interval —
  **fixed** (first interval `< 28 d - 60 s`, all intervals within `60 s` of the
  first), **calendar month** (consecutive calendar months with intervals 28–31
  days `± 60 s`), or **calendar year** (consecutive years with intervals
  360–366 days `± 60 s`). Any gap (such as a missing month) is refused
  regardless of module limits. Calendar month and year series under
  `time_averaging: mean` also emit one warning recommending `time_stamp` +
  `time_window`.
- **Records far apart:** source records further apart (by more than `60 s`)
  than the interval a module sets give a warning, and the run goes on; the
  fields are interpolated linearly in time as always. Roles and realizations
  that meet the same length of interval in one stream (or one file key of the
  run's own output) share one warning per module. The interval is a key of
  the module, and a higher value silences the warning:
  `max_forcing_interval_h` (`windage`, `stokes`, `oil`, `iceberg`; 6 h),
  `ice_max_interval_d` (`oil`, `iceberg`; 1 day), `ocean_max_interval_d`
  (`iceberg`, the run's own output; 1 day) and `max_bgc_interval_s`
  (`biofouling`, `regulated_sinking`; 5 days). `sea_ice` has no key and warns
  above one day; `buoyancy` with `resuspend` has none either and warns above 3 h, for the current
  of the run and for the waves. What longer means lose stands with the modules:
  [wind](surface_drift/setup.md) §3.3, [sea ice](sea_ice/pure.md) §3,
  [icebergs](iceberg/inputs.md) §4.
- **Light is the exception:** `modules.dvm` refuses light records more than 3 h
  apart and warns above 1 h; it sets no interval for chlorophyll.
- If every planned sample lands on a single record, the check looks at the
  record's adjacent source intervals instead. A stream with only one record in
  total has no interval: `dvm` refuses it as light, for the other modules the
  coverage rule above decides, which needs every sample at that instant.


---

## 5. Units

**KELP converts no units.** When a module requirement names a units class, the
role's units must match one of the accepted spellings for that class. Exponents may be
written `m**-2`, `m^-2` or `m-2` and the micro sign in either form everywhere; the leading
`W`/`w` in `W m-2` is case-insensitive:

| Units class | Accepted spellings |
|---|---|
| `W m-2` | `W m-2`, `W m**-2`, `W m^-2`, `W/m2`, `W/m^2`, `W.m-2`, `watt m-2` |
| `umol m-2 s-1` | `umol m-2 s-1`, `µmol m-2 s-1`, `umol/m2/s`, `micromol m-2 s-1`, `uE m-2 s-1`, `µE m-2 s-1`, `umol photons m-2 s-1` |
| `mg m-3` | `mg m-3`, `mg/m3`, `mg m**-3`, `mg m^-3`, `mg Chl m-3`, `mg chl m-3`, `mg Chl/m3` |
| `m s-1` | `m s-1`, `m/s`, `m s**-1`, `m s^-1`, `m.s-1` |
| `m` | `m`, `meter`, `metre`, `meters`, `metres` |
| `s` | `s`, `second`, `seconds`, `sec` |

Rules:

- The units of a role come from `variables.<role>.units` when set, otherwise
  from the source variable's `units` attribute.
- For a list role (summed variables such as `chl: [PhyChl, DiaChl]`), without a
  `units:` override every listed variable must carry the same `units` attribute
  (refused unconditionally if they differ).
- When `units:` is set and differs from a source variable's `units` attribute,
  the override wins and emits a warning naming both. `W m-2` for `W m**-2` is the same
  unit and draws none.
- An accumulated energy per area (`J m-2`, `J m**-2`, `J m^-2`, `J/m2`,
  `J/m^2`, `J.m-2`, such as ERA5 accumulated radiation) is refused with a
  message to divide by the accumulation period first or use the mean-rate
  parameter.
- Missing units or an unknown spelling is refused when the module requires a
  units class.

---

## 6. Vector frames

A vector requirement names an east component (`var`) and a north component
(`north`) from the same stream. Only `vector_frame: geographic` (east/north on
the geographic sphere) is accepted; `vector_frame: grid` is refused.

Every module receives vector components in the **tracking frame** — modules
never rotate vectors themselves:

- **Without `mesh.rotation`:** arrays are used as read.
- **Mesh streams (`fesom2`, `fesom14`, `fvcom`, `healpix` on the run's nodes) under `mesh.rotation`:** each record's
  vector pair is rotated once into the tracking frame when loaded into the
  stream cache (`numerics/stream_sampling.py:rotate_record_vectors`), using the
  mesh nodes' geographic coordinates and the same rotation as the primary
  readers. On C-grid sea-ice streams (`grid.mesh.sides` set),
  side speeds are normal to the cell sides and are not rotated.
- **Streams on a grid of their own (`cf_latlon`, `healpix` on other pixels) under
  `mesh.rotation`:** the sampler un-rotates each sample position to
  geographic coordinates, samples both components there, and rotates the vector
  into the tracking frame at that sample position.
- **Scalars:** sampled at geographic coordinates on a grid of its own and at
  tracking-frame coordinates on mesh streams (whose nodes live in the tracking
  frame).
- **FESOM2 vector-frame rule:** vector roles in FESOM2 files and in HEALPix
  stores carrying `FESOM_*` attributes are checked with
  `readers.check_fesom_frame` (`io_and_time/finding_files.md` §2).

---

## 7. `kelp info`, output attributes, and restarts

### `kelp info` output

For a run with `data.aux_streams`, `kelp info config.yaml` opens, places, and
checks every stream exactly as `kelp run` does, printing an
`Auxiliary streams (data.aux_streams):` block after the `Modules:` summary:

```text
Auxiliary streams (data.aux_streams):
  atmos: cf_latlon, ssr_2005_*.nc (12 files)
    grid:      1440 x 721 latitude-longitude, periodic in longitude; latitudes flipped (descending in the files)
    clock:     time_stamp: end, time_window: 1 h; 8760 records, 2005-01-01T00:30:00 .. 2005-12-31T23:30:00, 3600 s
    calendar:  proleptic_gregorian (the run: standard; one class after 1582-10-15)
    coverage:  covered: the run samples it at 2005-01-01T00:30:00 .. 2005-01-10T23:30:00
    variables: swr <- avg_snswrf [W m-2, units: entry], passive_step (dvm)
    resident:  up to 2 records, 16.6 MB
  bgc: fesom2, bgc_output (4 files)
    grid:      the run mesh (126858 nodes), 3-D on 47 levels
    clock:     time_stamp: end, time_window: calendar_month; 24 records, 2005-01-16T12:00:00 .. 2006-12-16T12:00:00, irregular, min 2419200 s .. max 2678400 s
    calendar:  standard (the run's)
    coverage:  covered: the run samples it at 2005-01-16T12:00:00 .. 2005-01-26T12:00:00
    variables: chl <- PhyChl + DiaChl [mg m-3, units attribute], passive_step (dvm)
    resident:  up to 2 records, 95.4 MB
```

When a run includes a `velocity_add` module, `kelp info` and the run summary
also print:

```text
  Velocity terms:    <modules> through the generic RK driver (the family is chosen per step; fused families in blocks of 16384, unfused paths on the whole array)
```

Stream refusals print as `error: data.aux_streams.<name>: <message>` on stderr
and exit with status `1`. Before the block, a time-interpolated RK2/RK4/RK45
run whose steps do not land on the primary records is refused with the run's
step-grid message (`error: numerics.dt = ... does not land on the records`,
exit `1`), as `kelp run` refuses it. Without `numerics.dt` or a step count, `kelp info`
still validates files, grids, calendars, and units, and notes that coverage and
cadence need `dt` and the step count.

### A file smaller than the ocean mesh

Where the grid of a `cf_latlon` stream or a HEALPix extract does not hold every node
of the ocean mesh, the block has one more line:

```text
    area:      longitude -9 .. -7.5, latitude 50.5 .. 51.5: smaller than the ocean mesh (79.6 % of the mesh nodes lie outside, 12 of 50 particles start outside); a particle that leaves the area is stopped by windage and gets the status 'outside'
```

The last part stands only where a module of the run stops a particle without a
value (`windage`, the wind drag of `oil`, `stokes` with `on_missing: fail` or
`source: wind_fraction`); then seeds outside the area draw a warning, and the end
of the run counts the particles stopped (`surface_drift/missing_data.md` §4.1).

### Output attributes, run records, and restarts

- **Trajectory global attributes:** runs with streams write
  `aux_stream_<name>` (canonical JSON of the stream's settings, with each
  `path` entry reduced to its file or pattern basename so shards and resumed
  legs reading identical files from different folders compare equal in
  `utils/concat_trajectories.py`) and `aux_stream_<name>_time` (`"<clock>;
  <first> .. <last>; <interval>"`; under `time.on_exhausted: cycle` the first
  and last record used, and `"; repeats every <period>"`). Runs with
  `velocity_add` kernels also write
  `velocity_add_modules` (module names in run order), and backward runs with
  `FREEZE_STATE` modules whose `update_state` kernel is skipped write
  `backward_frozen_modules`. The `aux_stream_` prefix is reserved so no module
  may write an attribute under it. The per-step integrator family is logged on
  changes (`velocity terms: step <g>: family <f>`) and never persisted.
- **Run record and compatibility record:** `kelp_run_record` and the statistics
  compatibility record include `data.aux_streams` (canonical settings with
  resolved paths) and `data_stat["aux_streams.<name>"]` (file names, sizes, and
  modification times). Resuming with changed stream settings or modified stream
  files is refused.
- **Restarts:** no stream cache state is stored in restart files; the cache is
  rebuilt from the clock on resume.

---

## 8. Memory and background read-ahead

- **Resident records (`_StreamCache`):** each stream has its own record cache
  holding the records needed for the current step (and any read-ahead steps)
  and evicting older ones. The `resident:` line prints the upper bound
  `records_bound` (`min(n_records, ceil(L / I) + 2, 2 * len(offsets) * steps)`,
  where `steps` is 1 without background reads, else 2 + `numerics.prefetch_background`) and its `float64` memory on
  the run's grid (after dropping a cyclic column or applying `mode.max_levels`
  to 3-D mesh fields). For example, an RK4 step with `dt` equal to three stream
  intervals holds at most 5 records synchronously, or 11 with
  `prefetch_background: 1`.
- **Background read-ahead:** auxiliary streams reuse the primary's single
  background reader thread (`numerics.prefetch_background: 1` or `2`): reads run
  one after the other in the order they are queued, so reader calls never
  overlap. The streams are read one step further ahead than the setting says
  (2 steps for `1`, 3 for `2`): otherwise the small records of the next step
  would wait behind a large ocean record that is needed only later. When writing NetCDF trajectories or checkpoints,
  background reads are fenced unless **both** the primary dataset and every
  stream are HDF5-free.
- **Not shared / not in statistics cap:** streams are never stored in
  `numerics.shared_fields_dir` (each process reads its own streams, and the
  shared-fields cache tag does not change), and stream resident bytes are not
  counted against `statistics.max_memory_gb`.

---

## 9. Limits

- **No GRIB files:** convert GRIB products to NetCDF or Zarr before use.
- **No rotated-pole or curvilinear 2-D grids:** `cf_latlon` requires 1-D
  rectilinear latitude and longitude coordinates (`grid_mapping` other than
  `latitude_longitude` is refused).
- **No grid-relative vectors:** `vector_frame: grid` is refused; supply
  geographic (`east`/`north`) components.
- **Sea ice only on the run's own mesh:** the ice of `sea_ice` (`mode: two_state`),
  `iceberg` and `oil` is refused on HEALPix pixels that are not the nodes of the run.
- **No FESOM2 element-layout streams:** `fesom2` streams read node fields
  (`nod2`) only.
- **No full 3-D sampling on a grid of its own:** 3-D variables on `cf_latlon` streams
  and on HEALPix pixels that are not the nodes of the run are read only at their top
  level (`level="top"`: the smallest `|coord|`; HEALPix: index `0`).
- **Gaussian polar cap:** on a `cf_latlon` grid whose outermost latitude rows
  stop short of `±90°` (such as a Gaussian grid), points poleward of the
  outermost row are outside the grid (`ok = 0`) and are not extrapolated or
  filled.
- **Under an ice shelf** (3-D, FESOM2 with cavities) every stream field without a depth is 0, a
  surface temperature too (`vertical/ice_shelves.md` §6.5).
- **No trajectory output of stream fields:** `mode.sample_vars` samples primary
  fields only; stream fields are not written to trajectory stores.
- **No period of its own:** under `time.on_exhausted: cycle` a stream repeats with
  the period of the ocean records (§4), not with another one.
- **Scope with `velocity_add` kernels:** supported on `fesom2`, `fesom14`, `fesomc`, `fvcom`, `healpix`
  (`dual`), and side-velocity C-grid meshes (`cgrid_modules.md`) in 2-D and 3-D
  (`mode.uv_vertical: layer` or `linear`; unset on `fesom14`), with `euler`/`rk2`/`rk4`,
  `temporal_reconstruction: linear`, and diffusion off or `split`/`split_rk`
  (`uniform`, or 3-D `hastings1970`; isotropic `kh_zonal == kh_meridional` and optional `A_z`
  in 3-D on C-grids; not `combined`, `rk45`, `pchip`, NEMO T-point, or a masked primary sea-ice
  velocity). In runs with a `velocity_add` kernel, every in-run statistics consumer of primary
  horizontal velocity (`u`, `v`, `u_eddy`, `v_eddy`, `delta_u`/`delta_v`, `change_u`/`change_v`,
  `statistics.references`, `age_moments` `velocity`/`davis`, `log_properties`/`along_path.extrema`
  naming `u`/`v`, and `FlowSampler`/`sample_velocity`) is refused before output because the
  sampler reads the primary velocity rather than the drifted velocity; `w` keeps its normal rules.

---

## 10. For module authors: requirements, `update_state`, and `velocity_add`

Physics modules interact with auxiliary streams and the two driven hooks
through `kelp.api` (full developer contracts, signatures, and traps live in
[`docs/dev/engine.md`](dev/engine.md), [`docs/dev/integrators.md`](dev/integrators.md),
and [`docs/dev/readers.md`](dev/readers.md)):

- **Declaring a stream or primary field (`FieldRequirement`):** return
  `FieldRequirement(stream, var, role, evaluator=None, params=None, north=None,
  level=None, units=None, max_interval_s=None, warn_interval_s=None,
  source_var=None, depth_from=None, offset_const=None, cadence_key=None)` from
  `required_fields()`, where `role` is `"passive_step"` (Stage 2, step start,
  held over the whole step) or `"active_stage"` (Stage 3, every RK stage). On
  `stream="primary"`, `source_var` reads a scalar from the run's own ocean
  output (at the particle's depth or at a `float64` property named by
  `depth_from`). Five evaluators read the run's own output over a depth or at it:
  `column_mean` gives the mean of the velocity or of a scalar from the surface
  down to `depth_from`, `column_anomaly` the mean of the velocity minus its top
  layer, `column_at` the velocity of the layer that holds `depth_from`, `column_bottom` the velocity of the last layer above the bed, and `column_top` the velocity of the top layer (`dev/engine.md`,
  `dev/numerics.md`). Every declared requirement must
  be read by at least one kernel of the module (`field.<v>` and `field_ok.<v>`,
  or `field_ok.<v>` alone). The driver guarantees finite values: where a sample
  is missing or invalid, `field.<v> = 0.0` and `field_ok.<v> = 0.0` (both
  components of a vector share one `ok`). Any kernel reading
  `field.<v>` must also read `field_ok.<v>`.
- **`update_state` (Stage 2):** runs once per step after activation, expiry,
  and `init_particles`, before the integrator, on particles whose step-start
  status is in `KernelSpec.statuses` (default `("ALIVE",)`). Writes the
  module's own properties (record-scope float or integer, or trajectory-scope,
  with optional `write_when` masks); supports counter-based random draws keyed
  by `(seed, real_id, pid, g)`, the step-start `status` and `reason`,
  `n_j2000`, `lon_geo`/`lat_geo` (with `needs_geo_pos=True`), `layer`/`layer_dz` on
  3-D runs, and `on_bed` (1 for a particle at or below the bed of its column at the
  step start, else 0) on 3-D runs with z-levels or ROMS layers.
  Diagnostic record properties that need not persist across restarts can set
  `PropertySpec(..., restart=False)` (e.g. `dvm_phase` in `modules.dvm`): they
  are omitted from checkpoints and hold the record fill wherever the kernel did
  not write them on that step. In a backward run, a `FREEZE_STATE` module skips
  its `update_state` kernel and is listed in `backward_frozen_modules`.
- **`velocity_add` (Stage 3):** runs at every RK stage inside the generic RK
  driver (`backends/numba/rk_driver.py:generic_step`, `architecture.md` §2).
  The core passes **physical** ocean velocity `u_base = time_dir · U`,
  `v_base = time_dir · V`, stage time `t_k`, stage age `age0 + c_k · step_len`,
  step length `dt = step_len`, `time_dir`, stage position, and active or held
  passive stream fields (already rotated to the tracking frame). The kernel
  returns signed `du`, `dv` (`time_dir · Δu_phys`, in the tracking frame) and
  optionally `fail` (`0`/`1`). Terms from multiple writers sum in module run
  order and combine with the ocean velocity via `select(S == 0, U, U + S)`, so
  a zero term preserves `U` and its sign bit (bit-identical to a run without
  terms). A nonzero `fail` triggers the integrator's standard failed-stage
  handling (revert to step start, `OUTSIDE` / `INTERPOLATION_FAILED`, subject
  to any configured beaching `on_failure` remap and resuspension).
