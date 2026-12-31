# MITgcm: vertical coordinate, output, and sampling

> **Covers:** 3-D z-levels and partial bottom cells, continuity W, what a moving sea surface does, 3-D mixing, output longitudes, scalar sampling, and equation of state.
> **Index of the guide:** [mitgcm.md](../mitgcm.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/mitgcm/reader.py:MitgcmReader`, `src/kelp/numerics/side_velocity.py:interp_side_velocity_3d`, `src/kelp/numerics/side_velocity.py:side_step_3d`, `src/kelp/numerics/side_velocity.py:apply_side_kicks`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 4. Vertical (3-D, `mode.Fdrift3D: true`)

- **Levels and partial bottom cells.** Reference interface depths are
  `zw = [0, cumsum(drF)]` in metres, positive down. Each cell's bottom layer
  has thickness `hFacC[kb] * drF[kb]` and each open side's lowest open layer
  has thickness `hFacW[kb] * drF[kb]` or `hFacS[kb] * drF[kb]`, using the
  `shrunk` depth convention (`cell_metres = "shrunk"`). Particles step in the
  fractional level coordinate `s`, exactly as described in [nemo/vertical_and_mixing.md](../nemo/vertical_and_mixing.md) §4.
- **Jumps of the depth.** A particle that passes the side of a cell keeps `s`, so its depth in metres jumps where the lowest
  layers of the two cells differ in thickness. In ECCO v4r4 a sinking grain went 90 m deeper within one record of 6 h, where the
  sea floor steps down by 72 m; at its sinking speed it would have been 25 m
  ([nemo/vertical_and_mixing.md](../nemo/vertical_and_mixing.md) §4).
- **Vertical velocity W.** W is never read from the files (`data.ncinput_w`,
  `mode.w_source: file`, `mode.var_w`, and `mode.w_positive` other than `auto` are refused). With `mode.w_source: zero` it is 0; otherwise the reader computes W at every 3-D record from discrete continuity
  of the open-side fluxes `U * dyG * drF * hFacW` and `V * dxG * drF * hFacS`
  integrated upward from `W = 0` at each column's floor and divided by `rA`,
  negated to KELP's positive-down convention.
- **Moving sea surface.** The grid file holds `hFacC`, `hFacW`, and `hFacS` at rest. If
  the model ran with r\* (`select_rStar > 0`), set `mesh.moving_layers: rstar` and give
  `ETAN`: the layers then stretch with the sea surface as in the model
  ([moving_layers.md](moving_layers.md) §11). With layers at rest, transports made from
  `UVEL` and `VVEL` differ from the model's by roughly `eta / H` in such a run, and by
  `eta / drF[0]` in the top layer of a run with `nonlinFreeSurf > 0` and `select_rStar: 0`,
  which KELP cannot follow; W near the surface then carries a small error.
- **u and v inside a layer.** They are constant in a layer by default; `mode.uv_vertical: linear` draws straight
  lines between the centres of the layers ([vertical/uv_in_depth.md](../vertical/uv_in_depth.md) §2.1, with the choice between the two).
- **Levels required.** A 3-D run requires all `K` levels of the grid file; a
  subset of levels is refused. A 2-D run uses the top level only
  (`mode.sigma_layer` other than `null`/`0` and `mode.sigma_mean: true` are
  refused), and accepts either full 3-D velocity files or surface-only files
  (level 1, size-1 vertical axis, or no vertical axis).
- **3-D mixing.** Uniform isotropic horizontal mixing (`diffusion.scheme:
  uniform`, `kh_zonal == kh_meridional`), spatially varying 3-D horizontal
  mixing (`diffusion.scheme: hastings1970` with a cell-centre `var_kh` from
  `data.ncinput` or `data.ncinput_scalars`,
  [diffusion/varying_in_3d.md](../diffusion/varying_in_3d.md)), and vertical
  mixing (`diffusion.az_enabled: true`) with constant `diffusion.az_const` or a
  model diffusivity field `diffusion.var_az` run in 3-D under the same
  wet-column, kick-rejection (including kicks across land,
  [beaching.md](../beaching.md) section 7), and surfaced-particle rules as NEMO
  `cgrid` ([nemo/vertical_and_mixing.md](../nemo/vertical_and_mixing.md)
  section 4b).
  - **`diffusion.var_az`** reads a diffusivity field (m²/s) at the cell centres
    on the upper faces of the layers (or all interfaces), on the times and tiles
    of U, from `data.ncinput` or `data.ncinput_scalars`. Model diagnostics:
    `KPPdiffT`, `KPPdiffS`, `GGL90Kr` (also `PPdiffKr`, `KLdiffKr`, `MYDIFFKR`,
    `KPPdiffKzT`, `KPPdiffKzS`). The background diffusivity is included in them;
    convective adjustment (`ivdc_kappa`) is not included in `GGL90Kr`. Vertical
    axis: `Zl` or `k_l` (or `Zp1`, `k_p1`) in `xmitgcm` files, `Zld...` in
    `mnc` diagnostics. With moving layers (`mesh.moving_layers: rstar`), the
    field stays on the interfaces at rest and the kick scales each column by `J`
    ([diffusion.md](../diffusion.md) §7).
  - Values on layer centres (`Z`, `k`) or cell sides, or missing values at wet
    interfaces above the sea floor in starting records, are refused before any
    output ([refusals.md](refusals.md) §8); viscosities (`KPPviscA`,
    `KPPviscAz`, `GGL90ArU`, `GGL90ArV`, `PPviscAr`, `KLviscAr`, `MYVISCAR`)
    emit a `RuntimeWarning`; `A_z` falls linearly to 0 at each cell's floor,
    partial cells included.

## 5. Output and sampling

**Longitudes.** `lon` is written in -180 .. 180 whatever the range of the grid,
and `release_lon` as it stands in the seed file. Wrap a difference of the two:
`(lon - release_lon + 180) % 360 - 180`. The first record is one output interval
after the release; the release position is in `release_lon`, `release_lat` and
`release_z` ([io_and_time/output.md](../io_and_time/output.md) §5.3).

`mode.sample_vars` (as well as `statistics.variables`) returns the value of the containing cell at the depth of the
particle, linear between the centres of its layers
(`numerics.sample_interp: nearest`: the value of the layer; 2-D: the top layer),
with no horizontal interpolation between cells, and `NaN` on land, at or below the column floor, and outside the mesh. A physics module
that reads a scalar gets the value of the lowest wet layer at the floor and below it ([nemo/vertical_and_mixing.md](../nemo/vertical_and_mixing.md) §5,
[field_sampling.md](../field_sampling.md)).

- Sampled variables must sit at **cell centres** (not sharing the x dimension
  of U or the y dimension of V) and either carry the same vertical layers as U
  or have no vertical dimension.
- Surface diagnostics from `pkg/diagnostics` stored as 4-D arrays with a
  singleton vertical dimension `(T, Zd000001, Y, X)` are accepted when
  `diag_levels` is absent or equals `1`.
- Components of vectors at the cell centres (wind, stress) come out along the axes of
  the grid or tile, not east and north ([inputs.md](inputs.md) §2).
- Variables on cell sides or corners (`UVEL`, `VVEL`), on vertical interfaces
  (`WVEL`), or on a single non-surface level are refused.
- **Equation of state.** Most MITgcm runs write potential temperature and
  practical salinity (`data.ts_convention: eos80`, the default). If the model
  ran with TEOS-10 Conservative Temperature and Absolute Salinity, set
  `data.ts_convention: teos10` ([configuration/data.md](../configuration/data.md) §5) when using
  `statistics.derived` or seawater physics modules.

**Physics modules.** MITgcm inherits the physics-module allow-list, cell-scalar,
bed, coast, beaching, and auxiliary-stream rules common to every C-grid mesh;
see [cgrid_modules.md](../cgrid_modules.md) (and [sea_ice/cgrid.md](../sea_ice/cgrid.md) §14,
[oil/setup.md](../oil/setup.md) §6.5, and [iceberg/inputs.md](../iceberg/inputs.md) §7 for
MITgcm variable names and YAML recipes).
