# Writing a C-grid reader: declaration and optional methods

> **Covers:** `ReaderDeclaration`, registering a reader outside the package, optional reader methods (`read_scalar_fields`, `probe_uv_layout`, `check_scalar_fields`, `prepare`, `check_run`, `mesh_layout`, `variable_files`, `check_var_az`), and the `SideStreams` mixin for sea-ice streams.
> **Index of the guide:** [writing_a_cgrid_reader.md](../writing_a_cgrid_reader.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/_declare.py:ReaderDeclaration`, `src/kelp/readers/_declare.py:MeshOption`, `src/kelp/readers/_sides.py:SideStreams`, `src/kelp/readers/_sides.py:refuse_speeds_on_land`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 10. Reader declaration (`ReaderDeclaration`)

A reader declares what the core needs before opening any file using `kelp.readers._declare.ReaderDeclaration` and `MeshOption`. Place `DECLARATION` in a light module that imports neither `xarray` nor the reader itself, and register the pair in `kelp.readers._KNOWN_READERS` (or pass `declaration=` to `@kelp.readers.register(name, declaration=...)`).

For a reader whose velocities always sit on cell sides, the minimal declaration is:

```python
from kelp.readers._declare import ReaderDeclaration

DECLARATION = ReaderDeclaration(velocity_layout=lambda options: "side")
```

**A reader outside the package.** `kelp run` finds the readers of the package by itself. The module of any other reader has to be imported before the configuration is read. Put the reader, decorated with `@register("mymodel", declaration=DECLARATION)`, into a file `mymodel_reader.py`, and start KELP through a small script beside it:

```python
# my_kelp.py
import sys
import mymodel_reader                   # registers mesh.type: mymodel
from kelp.cli.main import main
sys.exit(main())
```

`python my_kelp.py info run.yaml` and `python my_kelp.py run run.yaml` then work like the `kelp` command with `mesh.type: mymodel`. A reader that becomes part of the package gets one row in `_KNOWN_READERS` and needs no script.

Fields of `ReaderDeclaration`:

- `mesh_options` (`tuple[MeshOption, ...]`, default `()`): model-specific keys accepted in the YAML `mesh:` section and stored in `MeshConfig.options` in Python (`MeshOption(name, default, valid=(), in_every_record=False, record_default=True)`). With `record_default=False` the run record holds the option only where it differs from its default: use it for an option added to an existing reader.
- `velocity_layout` (`(options) -> "side" | None`, default returns `None`): returns `"side"` when the configured options select velocities on cell sides, which sets `numerics.uv_interp` to `"side"` automatically and tells the module engine that `RunFacts.mesh == "side"`.
- `vertical` (`(options) -> "z_level" | "terrain"`, default returns `"z_level"`): the form of the layers of a 3-D run; `"terrain"` for a mesh with `TerrainSides` ([mesh.md](mesh.md) §2). The capability table is asked with it before the mesh is loaded, and `side_checks.check_layout` refuses a mesh of the other form.
- `normalise_yaml` (`(raw_dict) -> dict`, optional): rewrites deprecated spellings in a raw YAML dictionary before validation.
- `needs` (`(config) -> None`, optional): raises `ValueError` before opening data if velocity times depth in metres does not equal transport (asked by `utils/seed_by_transport.py`).
- `time_averaging_default` (`"mean" | "instant" | None`, optional): default assumed when `data.time_averaging` is omitted (`None` uses the registry default `"instant"`).
- `time_stamp_hint` (`(str, str) | None`, optional): two sentences for the warning emitted when `data.time_averaging` is omitted (how the model stamps records, and closing advice with leading space).
- `stamps_centred` (`bool`, default `False`): set `True` when the model stamps its means at the centre of the averaging window, as NEMO does. `kelp run` and `kelp info` then warn about `data.time_averaging: mean` for files without time bounds, quoting the first sentence of `time_stamp_hint`; where the first file has time bounds, these decide for every reader.
- `always_instant` (`bool`, default `False`): with `stamps_centred`, set `True` when `data.time_averaging: instant` is right for means and snapshots alike, as for ROMS. The warning then names this value, for a single record too, in place of `data.time_stamp` and `data.time_window`.
- `var_az` (`Optional[Callable[[Mapping[str, Any]], Optional[str]]]`, default `None`): called by `kelp.core.config.var_az_refusal(mesh_type, options)` when `diffusion.var_az` is set with the vertical kick active. Return `None` when the reader reads `var_az` for those options, or a refusal reason string (without the `"diffusion.var_az: "` prefix) when it does not. Leaving `var_az` as `None` refuses `diffusion.var_az` with the default message.
- `var_kh` (`Optional[Callable[[Mapping[str, Any]], Optional[str]]]`, default `None`): called by `kelp.core.config.var_kh_refusal(mesh_type, options)` when `diffusion.var_kh` is set under `scheme: hastings1970`. Return `None` when the reader delivers a cell diffusivity field `(E,)` or `(K, E)` through `read_scalar_fields` for those options, or a refusal reason string (without the `"numerics.diffusion.var_kh: "` prefix) when it does not. Leaving `var_kh` as `None` refuses `diffusion.var_kh` with the default message.
- `scalar_files` (`Callable[[Mapping[str, Any]], bool]`, default returns `False`): returns `True` when the reader accepts `data.ncinput_scalars` for those mesh options (and its `open_dataset` accepts `scalar_paths` and `scalar_names`). Returning `False` causes `kelp.readers._open_run_dataset` to refuse `data.ncinput_scalars` before calling `open_dataset`.
- `eddy_velocity` (`EddyVelocityNames(var_u, var_v, var_w, axes)`, optional): the reader can add the eddy-induced velocity of the model to the current (`data.eddy_velocity`); the names of its variables, and the frames the model may write u and v in with their Euler angles. `None` refuses `data.eddy_velocity`. No C-grid reader declares it yet.
- `computes_w` (`Callable[[Mapping[str, Any]], bool]`, default returns `False`): returns `True` when the reader computes the vertical velocity from the flow through the sides and reads none. `mode.w_source: file` is then refused. `mode.w_source: continuity` changes nothing there. Every 3-D reader obeys `mode.w_source: zero`: where `kelp.readers._w_source.no_water_w(mode_cfg)` is true, it looks for no w and returns zeros of the usual shape and type.

Two readers may declare an option of the same name (`time_origin` belongs to `oceananigans` and `roms`): each brings its own default and valid values, and the message for another mesh type names both.

---

## 11. Optional reader methods

Besides `load_mesh`, `open_dataset`, and `read_velocities`, a reader may define any of these optional `@staticmethod`s:

- **`read_scalar_fields(ds, timestep, mesh, varnames, mode_cfg=None) -> dict`**: required for `mode.sample_vars`, `statistics.variables`, and physics modules that read scalars of the run's own output; returns `{name: (E,) or (K, E)}` with `NaN` on dry cells and below each column's floor. For a 3-D scalar read by a physics module (`PreflightContext.field_has_depth` / `engine/preflight.py:primary_depths`), its vertical dimension in `ds` must be named `z` or one of the standard depth dimension names in `kelp.readers._VERTICAL_DIM_HINTS`.
- **`check_scalar_fields(ds, mesh, varnames, mode_cfg=None) -> None`**: refuses the variables that `read_scalar_fields` cannot read, by their names and dimensions, without reading a value; `read_scalar_fields` calls it first, so `kelp info` (`kelp.readers.check_scalars`) refuses with the text of the run. Needed only when `open_dataset` does not refuse a name of `mode.sample_vars` that no file has.
- **`probe_uv_layout(ds, mode_cfg=None, mesh=None) -> str`**: metadata-only layout probe called before any output file is created. For a side-velocity mesh it **must return `"side"`**. `kelp.side_checks.check_layout` verifies that the declaration's `velocity_layout`, `mesh.sides is not None`, and `probe_uv_layout` (when present) all agree, and in 3-D that `mesh.sigma` equals `sides.vertical.nominal` (`zw` of z-levels).
- **`prepare(mesh, ds[, *, mode_cfg=None][, keep_gaps=False]) -> None`**: check-only validation of the opened dataset against the mesh, run by `run_tracking` and `kelp info` before output files are created. If `prepare` accepts `keep_gaps`, `_prepare_dataset` passes `keep_gaps=True` in a pure sea-ice run so missing ice speeds on open sides are kept as `NaN` rather than refused (and `refuse_speeds_on_land` checks the closed sides).
- **Sea-ice auxiliary streams (`kelp.readers._sides.SideStreams`)**: mix `SideStreams` into the reader class to provide `open_stream`, `stream_grid`, and `read_stream_record` for `modules.sea_ice` (`mode: two_state`), `modules.oil` (`ice_ramp: true`), and `modules.iceberg` on the run's own cells and sides. The reader must provide:
  - `read_velocities(ds, timestep, mesh, mode_cfg=..., keep_gaps=False[, cover=None])`: reads variables named `u` and `v` from `ds`; when `keep_gaps=True`, leaves missing speeds on open sides as `NaN`, calls `kelp.readers._sides.refuse_speeds_on_land(out[closed], velocity_names(mode_cfg))`, and zeroes closed sides afterwards. A model that writes ice speeds at the cell centres instead sets `ICE_AT_CENTRES = True` on the reader class, accepts `cover` (`kelp.readers._sides.IceCover`), and brings speeds to the sides from cells with ice alone via `kelp.readers._sides.ice_from_centres` or `side_of_ice`;
  - `read_scalar_fields` returning cell arrays `(E,)` with `NaN` on dry cells (and where a wet cell has no number, e.g. missing ice thickness);
  - `_open_stream_file(path) -> xr.Dataset`: opens one file with `decode_times=False` and its time dimension named `time`;
  - `_stream_shapes(mesh, role) -> list of tuple`: returns the allowed trailing raster shapes for `role` (`"u"`, `"v"`, or cell scalars), or an empty list when `mesh` was not built by this reader.
- **`check_run(mesh, config) -> None`**: raises `ValueError` or `NotImplementedError` for unsupported run combinations before the dataset is opened (called by `kelp.side_checks.refuse_run` in `run_tracking`, `kelp info`, and `FlowSampler`).
- **`mesh_layout(mesh) -> Optional[str]`**: returns a short description printed as `mesh layout: <text>` by the run and `kelp info` and written to the trajectory global attribute `mesh_layout`.
- **The line `Velocity:`** of a run and `kelp info` takes the names from the attribute `name_in_files` that `open_dataset` sets on `u`, `v` (and `w`) when it renames them, and the file from `encoding["source"]`.
- **`variable_files(config, var) -> list[(path, opener)]`**: returns the files and openers carrying the time axis of `var` when a reader reads a variable outside `data.ncinput` (including `data.ncinput_scalars`; used by `engine/primary_cadence.py`). It **must recognise `"u"` as the run's velocity** (when `mode.var_u` is unset, `primary_cadence.py` queries `"u"` for modules such as `iceberg`; map `"u"` to the file's U names, such as `UVEL`/`U`/`uVeltave` in MITgcm).
- **`check_var_az(mesh, ds, var_az, records[, mode_cfg=None]) -> None`**: validates a `diffusion.var_az` variable before any output file is created. Called by `kelp.readers.check_az_source(config, reader, mesh, ds)` in `run_tracking`, `kelp info`, and `FlowSampler` with `records = kelp.readers.start_records(config, ds)` (the deduplicated starting record indices of all realizations, computed even when `numerics.dt` is unset), and with `mode_cfg=config.mode` when the signature includes `mode_cfg`. Readers using `kelp.readers._az` bind `check_var_az = staticmethod(check_az)` directly ([records.md](records.md) §8).
