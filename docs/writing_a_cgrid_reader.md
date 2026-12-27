# Writing a reader for an Arakawa C-grid model: start here

> **Covers:** how a structured C-grid ocean model maps onto an unstructured quadrilateral `Mesh` with `Mesh.sides`, the shortest path to a working reader, and the index of the pages of this guide.
> **Does not cover:** the interpolation equations ([velocity_interpolation.md](velocity_interpolation.md) §8), the user guides of the shipped readers ([nemo.md](nemo.md), [mitgcm.md](mitgcm.md), [oceananigans.md](oceananigans.md), [mom6.md](mom6.md), [icon.md](icon.md), [roms.md](roms.md), [lonlat_centre.md](lonlat_centre.md)), the shared C-grid physics-module rules ([cgrid_modules.md](cgrid_modules.md)), or the general configuration schema ([configuration.md](configuration.md)).
> **Code:** `src/kelp/core/side_grid.py:SideGrid`, `src/kelp/readers/_sides.py:compact_sides`, `src/kelp/readers/_declare.py:ReaderDeclaration`, `src/kelp/side_checks.py:refuse_run`, `tests/_side_reader.py:SideReader`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

A structured C-grid ocean model becomes an ordinary unstructured quadrilateral mesh in KELP. (The interpolation needs four sides per cell. The triangles of ICON-O are therefore cut into three quadrilaterals each, [dev/readers/icon.md](dev/readers/icon.md); there is no reader for the polygons of MPAS-Ocean.) Each cell is a quadrilateral element defined by its four corner nodes, and each normal velocity sits on one of its four sides. Nothing outside `src/kelp/readers/` knows rows, columns, halos, seams, folds, tiles, or model index order; those exist only while the reader builds the mesh and gathers each record.

**Shortest path to a working reader:** copy `tests/_side_reader.py`, declare `ReaderDeclaration(velocity_layout=lambda options: "side")`, build `Mesh` and `SideGrid` so `validate_quad_convexity` and `check_side_grid` pass, store your index maps in `mesh.reader_data`, and mirror `tests/test_side_reader_contract.py` plus `tests/test_import_boundaries.py`.

**Ask the model first.** Find the answers in the source code or the manual of the model, never by a guess from the numbers:

- On which side of a cell do U and V with the index `i`, `j` lie, and what does the model write on land: 0, a fill value or `NaN`? What does it write in the water where a value is zero? Some models leave out such values, and the file then holds a fill value in open water.
- Is a speed or a transport stored, a snapshot or a mean, and does the time stamp give the start, the centre or the end of the mean?
- How thick is a layer at a cell and at a side, at rest and when the sea surface moves?
- Is a vertical velocity stored, at which interfaces, and is it positive up or down?

| Question | Page |
|---|---|
| Step-by-step `load_mesh`, `SideGrid` and `ZLevelSides` fields, sign conventions, seams/folds/tile joints, shore vs open edges and dry ring | [writing_a_cgrid_reader/mesh.md](writing_a_cgrid_reader/mesh.md): §1 to §3, §5, §6 |
| Complete runnable 2 x 2 worked example with partial cells and continuity W | [writing_a_cgrid_reader/example.md](writing_a_cgrid_reader/example.md): §4 |
| Velocity and scalar records (`open_dataset`, `read_velocities`), continuity W, interface `A_z`, layers that move with the sea surface, `mesh.reader_data` | [writing_a_cgrid_reader/records.md](writing_a_cgrid_reader/records.md): §7 to §9 |
| `ReaderDeclaration`, readers outside the package, optional reader methods and `SideStreams` | [writing_a_cgrid_reader/declaration.md](writing_a_cgrid_reader/declaration.md): §10, §11 |
| What `check_side_grid` catches and misses, refused core options, keys the reader must handle, contract test and template, files to test a reader with | [writing_a_cgrid_reader/checks_and_tests.md](writing_a_cgrid_reader/checks_and_tests.md): §12 to §16 |

The sections keep their numbers over all pages.
