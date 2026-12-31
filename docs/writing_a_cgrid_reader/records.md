# Writing a C-grid reader: records, vertical velocity, and `reader_data`

> **Covers:** `open_dataset` and `read_velocities` contracts, computing continuity W with `w_from_side_fluxes`, building interface diffusivity `az` with `az_at_interfaces`, records of layers that move with the sea surface, and storing private reader state in `mesh.reader_data`.
> **Index of the guide:** [writing_a_cgrid_reader.md](../writing_a_cgrid_reader.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/_sides.py:gather`, `src/kelp/readers/_sides.py:w_from_side_fluxes`, `src/kelp/readers/_sides.py:az_at_interfaces`, `src/kelp/readers/_az.py:AzField`, `src/kelp/readers/_az.py:with_az`, `src/kelp/readers/_az.py:record_az`, `src/kelp/readers/_az.py:check_az`, `src/kelp/readers/_sides.py:refuse_other_times`, `src/kelp/readers/_sides.py:cell_stretch`, `src/kelp/readers/_sides.py:side_stretch`, `src/kelp/readers/_sides.py:close_surface`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 7. Velocity and scalar records

`open_dataset(path, v_path=None, w_path=None, mode_cfg=None)` must accept `v_path`, `w_path`, and `mode_cfg` (plus `u_path` if the reader supports `data.ncinput_u`, `diffusion` if the reader reads `diffusion.var_az`, `scalar_paths, scalar_names` if the reader declares `scalar_files`, and `mesh` if the reader must know the mesh to open the data), and return an `xarray.Dataset` with a `time` dimension. When variables are opened from `data.ncinput_scalars`, store `{variable: [file, ...]}` as JSON in `ds.attrs["scalar_sources"]` so `kelp.readers.scalar_sources(ds)` exposes them to `kelp info` and `engine/primary_cadence.py`. Use `kelp.readers._sides.refuse_other_times(reader, what, times, u_what, want)` to verify that every variable from a separate file shares U's exact timestamps.

`read_velocities(ds, timestep, mesh, mode_cfg=None, diffusion=None, sample_vars=None, velocity_float32=False)` returns a `kelp.core.io.VelocityField` with `uv_layout="side"`:

- **`u`**: `float64` or `float32` (when `velocity_float32=True`) array of shape `(S,)` in 2-D or `(K, S)` in 3-D, gathered in the order of `used` from `compact_sides` (using `kelp.readers._sides.gather`). Closed sides and closed levels **must be `0.0`, never `NaN`**. A `NaN` on a side is not checked per step and ends the run with an unrelated message once a particle meets it, for example `'x' must be finite, check for nan or inf values` from SciPy. Many models write `NaN` or a fill value on land, so this is the first thing to look at.
- **`v`**: an empty 1-D array of the same dtype as `u`, `np.empty(0, u.dtype)` (not `None`: temporal interpolation, the shared cache, and prefetch inspect `v.shape` and `v.dtype`).
- **`w`**: `None` in 2-D; in 3-D, `(K + 1, E)` in m/s **positive downward** (same dtype as `u`), `0.0` at and below each cell's floor and in dry cells.
- **`eta`**: `np.zeros(mesh.n_nodes, dtype=np.float64)`.
- **`az`**: `None` unless the reader supports `diffusion.var_az` and the vertical kick is active (`kelp.core.config.az_kick_runs(diffusion)` with `diffusion.var_az` set); when populated, an `(M, E)` `float64` array (always `float64`, even with `velocity_float32=True`) built with `kelp.readers._sides.az_at_interfaces` (§8).
- **`stretch`**: `None` with layers at rest; otherwise the stretch of every cell (§8, "Layers that move with the sea surface").
- **`scalars`**: `None` unless `sample_vars` is non-empty, in which case `read_scalar_fields` returns `{name: array}` of shape `(E,)` in 2-D or `(K, E)` in 3-D (matching the cell order of `elem_nodes`), with `NaN` in dry cells and at or below each column's floor (`k >= cell_levels`). A 2-D surface scalar read in a 3-D run can be returned with shape `(1, E)` or `(E,)`.

Note that `mesh.sides.vertical` describes the mesh, not the run. When a 2-D run reads a 3-D mesh file (`mode.Fdrift3D: false`), `read_velocities` returns 1-D `u (S,)` and `w=None`; the kernel then skips the 3-D thickness ratios and uses the plain surface speeds.

---

## 8. Vertical velocity `w` from continuity

For 3-D meshes, with z-levels or with layers that follow the bottom, `kelp.readers._sides.w_from_side_fluxes(u, mesh.sides)` computes `w` of shape `(K + 1, E)` (`float64`, positive downward) from the side speeds `u (K, S)`:

```python
w = w_from_side_fluxes(u, mesh.sides).astype(u.dtype, copy=False)
```

It integrates the outward volume fluxes `u * side_width * thickness` upward from `w = 0` at each wet column's floor and divides by `cell_area`, leaving `0.0` at and below the floor and in dry cells. Call it on the rounded speeds (after casting `u` to `float32` when `velocity_float32=True`) so the vertical velocity matches the discrete horizontal divergence of the stored record. It requires `sides.vertical`, `sides.side_width`, and `sides.cell_area` to be present.

Do this only for velocities that conserve volume in every cell, as those of the model itself do. Velocities that were averaged to the cell centres do not; `lonlat_centre` reads w from the files and puts it onto the interfaces, 0 at the surface and at the floor. With `mode.w_source: zero` return zeros instead (`kelp.readers._w_source.no_water_w(mode_cfg)`).

### Vertical diffusivity `az` at layer interfaces

When a 3-D reader supports `diffusion.var_az`, `kelp.readers._sides.az_at_interfaces(a, sides, name, record)` turns the model's interface diffusivity `a` of shape `(K, n_wet)` (layer tops) or `(K + 1, n_wet)` (all interfaces) into `VelocityField.az` of shape `(M, E)` `float64` on `sides.az_columns` (with `TerrainSides` the interfaces of each cell):

- It verifies that every wet interface above a column's sea floor (`k < cell_levels[e]`) is finite (raising `ValueError` naming `name`, the count of wet cells, and `record` otherwise) and clips negative values above the floor to `0.0`.
- Values stored in the file at or below the floor are ignored; every row `k >= cell_levels[e]` stores the linear continuation `lowest * (floor - z[k]) / (floor - zw[n - 1])` so linear interpolation in `az_field_kick` (`numerics/diffusion.py`) reaches `0.0` at each cell's exact `floor` (including partial bottom cells and bottom cells thicker than their reference layer). Dry cells hold `0.0`.

**Shared reader helper (`kelp.readers._az`).** A C-grid reader that opens scalars with `readers._records.open_scalars` needs only four calls:

1. Declare `var_az=lambda options: None` in `ReaderDeclaration` and accept `diffusion=None` in `open_dataset`.
2. In `open_dataset`, when `name = wanted(mode_cfg, diffusion)` is set, construct `az = AzField(HEAD, name, raws, s_raws, usual, off, momentum=...)` (where `off(raw, var)` returns a refusal reason or `None`, typically via `off_levels`) and wrap `(names, take)` with `with_az(az, names, sampled, take, cells, dims)` before calling `open_scalars` (flipping the vertical axis top-first afterward if the model writes bottom-first). `AzField` refuses missing variables, refuses fields on layer centres or wrong horizontal grids, and warns on viscosities.
3. On the reader class, set `check_var_az = staticmethod(check_az)` to probe-read every starting record before output.
4. In `read_velocities`, pass `az=record_az(ds, timestep, mesh, mode_cfg, diffusion)` to `VelocityField`.

### Layers that move with the sea surface

What moving layers mean for a run is described in [nemo/moving_layers.md](../nemo/moving_layers.md). The core knows them by two things: `mesh.sides.moving` for the run and `VelocityField.stretch` for each record. `mesh.sides.vertical` stays the state at rest. The core allows one factor `J` per cell and record: a model in which only the top layer changes its thickness does not fit.

**When the data are opened.** Give `open_dataset` a parameter `mesh=None`; KELP then hands the mesh over. Decide there, once, whether the layers move, and set the answer at every opening, also the answer "at rest" (the mesh may have served another dataset before):

```python
moving = MovingLayers(side_thickness="layer", least=least, most=most) if moves else None
mesh.sides = dataclasses.replace(mesh.sides, moving=moving)
```

`side_thickness` is written into the output and the run record; `least` and `most` are the smallest and largest `J` in the records looked at (the sub-steps of the modules follow from `least`). Set `in_scalar_files=True` when `J` is read from the files of `data.ncinput_scalars`: they then move the particles and belong to the record of the run. Declare the option that switches this off with `MeshOption(..., record_default=False)`, so that records of runs without it stay as they were.

**In `read_velocities`**, when `mesh.sides.moving` is not `None`:

```python
stretch, uneven = cell_stretch(e3, mesh.sides, record)              # J of every cell from its layer thicknesses e3 (K, n_wet)
u = u * side_stretch(stretch, mesh.sides, "layer")                  # or: thickness of the side now / at rest, from the files
w = close_surface(w_from_side_fluxes(u, mesh.sides), mesh.sides)    # the flow through the moving layers
return VelocityField(u=u, v=np.empty(0, u.dtype), w=w.astype(u.dtype), eta=np.zeros(mesh.n_nodes),
                     uv_layout="side", stretch=stretch)
```

- `stretch` is `(E,)` `float64`, above 0, and exactly 1 in dry cells. Every record of the run must have it.
- `u` carries the flux of the model through the side at rest: the speed times the thickness now over that at rest.
- `w` is 0 at the surface. `surface_residual` in `kelp.readers._sides` measures how well the thickness of the sides fits the change of `J` between two records; use it to check the rule for a new model.
- Take the rule for the side thickness from the source code of the model, never from a good-looking result.

---

## 9. What to keep in `mesh.reader_data`

`Mesh.reader_data` is an opaque slot reserved for the reader that built the mesh. Nothing outside `src/kelp/readers/` may read it (enforced by `tests/test_import_boundaries.py`).

Store in a frozen dataclass or `NamedTuple` on `mesh.reader_data` everything `read_velocities`, `read_scalar_fields`, and optional hooks need on every record so they never rebuild topology at read time:

- the `used` side indices returned by `compact_sides` (or separate U/V raster index lists) for `gather`;
- the raster indices of the wet cells (in `0 .. n_wet - 1` order) for gathering scalars;
- `side_levels` `(S,)` `int32` so closed sides and levels are zeroed directly from the mesh mask;
- any grid layout or validation metadata needed by `check_run`, `prepare`, or `mesh_layout`.
