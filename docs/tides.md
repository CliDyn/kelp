# Tidal currents from an atlas (`modules.tides`)

> **Covers:** adding the tidal current of an atlas to the current of a FESOM2 run that has no tides: when to use it, how to
> get an atlas, a complete configuration, how to check it, what it leaves out, what does not run with it, how it is
> computed.
> **Does not cover:** the keys one by one ([configuration/module_tides.md](configuration/module_tides.md)), models that have
> tides of their own (nothing is needed: their output holds them).
> **Code:** `src/kelp/modules/tides.py:Tides`, `src/kelp/engine/harmonics.py:HarmonicSource`,
> `src/kelp/numerics/tides.py`, `src/kelp/readers/tides/`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Many ocean models run without tides, or their output is stored as daily means in which the tide is averaged away. A
tidal atlas holds, for every place, how strong and at what phase each part of the tide is. From these numbers the tidal
current can be computed for any instant. The module does this at the place and the time of every particle and adds it to
the current of the model.

**To set up a run:**

1. Make sure that the model had no tides (§1). KELP cannot see it, and with them the tide would count twice.
2. Get an atlas (§2). KELP does not bring one: every atlas has its own terms, and the permission is yours to get.
3. Write the section (§3) and run `kelp info config.yaml` (§4).
4. Run the experiment with and without the section. The difference tells how much the tide matters.

| Question | Where |
|---|---|
| Does it make sense for my run? | §1 |
| Which atlas, which files, which terms? | §2 |
| What does the configuration look like? | §3, all keys in [configuration/module_tides.md](configuration/module_tides.md) |
| Did it work? | §4 |
| What happens with the depth of a particle? | §5 |
| What is not in it? | §6 |
| What does not run together with it? | §7 |
| How is it computed, what was compared? | §8 |

## 1. When to use it

- **The model has no tides.** Look into the settings of the model run, not into the output. In FESOM2 the switch is
  `use_global_tides` (tidal potential) in `namelist.oce`.
- **The model has tides, but its output holds daily means.** Such means hold 4 % of M2 and 8 % of O1, so the default list of constituents can be added as an approximation. Leave out `mf` and `mm`: a daily mean keeps
  tides of two and four weeks almost whole, and they would count twice. What the tide leaves behind after averaging (a mean
  current over banks, stronger mixing) is in such output already. Means over a few hours or snapshots of a model with tides
  still hold the tide: do not use the section with them.
- **The question is about shelf seas, straits, coasts or days.** In the open ocean the tidal current is some centimetres
  per second and a particle goes round an ellipse of a few hundred metres. In the North Sea it is up to 1 m/s and the
  ellipse is 10 km long.

After 24.84 h (two tides of the moon) a particle in an even tidal current is nearly back where it was; after 12.42 h the
daily tide still holds it away. What stays is what the ellipse makes of the
differences on its way: other currents, a coast, a slope. Spreading by this is real, but only as good as the atlas and
the mesh near the coast.

## 2. The atlas

| `atlas` | Files in `path` | Grid | Constituents | Terms |
|---|---|---|---|---|
| `fes2014` | `eastward_velocity/<name>.nc`, `northward_velocity/<name>.nc` | 1/16° | 34 | registration with AVISO+; read the licence there |
| `tpxo9_atlas` | `u_<name>_tpxo9_atlas_30_v<n>.nc` and `grid_tpxo9_atlas_30_v<n>.nc` | 1/30° | as in your folder; often without `k2`, `p1`, `q1`: write the list out, e.g. `[m2, s2, n2, k1, o1]` | registration with the authors; free for academic use only |

- **The permission is your own matter.** KELP reads the files where they are and copies nothing. Do not pass the files
  on, and cite the source in your work: `kelp info` prints it, and the output holds it in `tides_reference`.
- **The currents are needed, not only the heights.** Files with elevations (`ocean_tide`, `h_*`) cannot be used.
- Data of FES2014: "FES2014 was produced by Noveltis, Legos and CLS and distributed by Aviso+, with support from Cnes".

| Name in `constituents` | Kind |
|---|---|
| `m2` `s2` `n2` `k2` | half-daily, the largest |
| `k1` `o1` `p1` `q1` | daily |
| `2n2` `mu2` `nu2` `l2` `t2` | half-daily, small |
| `m4` `mn4` `ms4` | quarter-daily, in shallow water |
| `mf` `mm` | two weeks and a month |

The default are the first eight. A constituent that the folder does not hold stops the run, with a list of those it holds.
In shallow seas take `m4`, `mn4` and `ms4` too.

## 3. The configuration

A surface run over 30 days, daily currents without tides on the nodes (with comments: [examples/config_tides.yaml](../examples/config_tides.yaml)):

```yaml
mode:
  Fdrift2D: true
  var_u: unod
  var_v: vnod
numerics:
  dt: 1200.0                      # 1/12 of the shortest period or less: see section 4
  integrator: rk4
  temporal_interp: true
  uv_interp: barycentric
mesh:
  type: fesom2
  meshpath: mesh/fesom.mesh.diag.nc
data:
  ncinput: output
  time_averaging: mean
  inicloud: seeds.txt
  output_path: with_tides.nc
modules:
  tides:
    atlas: fes2014
    path: atlases/fes2014         # your folder
    constituents: [m2, s2, n2, k2, k1, o1, p1, q1]
time:
  start_time_idx: 0
  n_steps: 2160
```

- **The time of the data must be real dates in UTC.** The phase of the tide hangs on them. A calendar of 360 days is refused.
- **`temporal_interp: true`** with a step well below one hour is the normal case. The tide itself is computed at the exact
  time of every stage of the integrator and is not interpolated between records.
- **`time.on_exhausted: cycle`**: when the data are repeated the tide goes on with the clock of the run and does not repeat.
- **`numerics.output_freq`**: with one record a day the path looks jagged, as each record hits another phase of the tide.
  Take a record every hour or two when the ellipse matters.
- **The step must hit the records** of the data, as in every run ([running.md](running.md)). A step of 1200 s fits FESOM2 files with
  stamps at 23:40; 3600 s does not. The refusal names the steps that fit.
- **In 3-D** nothing changes in the section (§5). A mesh with ice shelves needs `numerics.w_interp: barycentric`, as without tides.

## 4. Checks

`kelp info config.yaml` prints a block like this:

```text
Tides (modules.tides):
  atlas:         FES2014, folder fes2014, 2123.4 MB over the mesh
  constituents:  m2 s2 n2 k2 k1 o1 p1 q1
  note:          the model must not contain tides of its own; the permission to use the atlas and its terms are the user's matter
  cite:          Lyard et al. (2021), ...
  release:       12 of 2000 points without a value (no tide there)
```

- **MB over the mesh**: only the part of the atlas over the mesh is read, and it is held once. A global mesh with eight
  constituents takes about 2 GB with `fes2014` and three to four times as much with `tpxo9_atlas`. For a region cut the mesh
  and the output first (`utils/extract_fesom_region.py`).
- **release**: near the coast the atlas can have land where the mesh has water. There the tide is 0. The run goes on and
  counts such steps per particle in `tides_missing_steps`. Many steps there mean that the atlas does not know the
  region. In 3-D the line also counts the points below an ice shelf.
- **warning**: a step longer than 1/12 of the shortest period of the list (about 3600 s with the default list, 1800 s with `m4`) follows the tide badly. The
  run goes on.

In the output `vel_u` and `vel_v` hold the current plus the tide. In 3-D `vel_w` stays the vertical velocity of the model;
the up and down of §5 shows in `z` alone. The tide by itself is not written. The attributes `tides_atlas`, `tides_constituents` and `tides_reference` name the source. A run can be stopped and resumed
([running.md](running.md)). It goes on only with the same files of the atlas, which may lie in another folder by then.

## 5. In 3-D

The atlas gives one current for the whole depth. Every particle gets it, whatever its depth.

The water that moves up a slope with the tide is squeezed, and it moves down again when the tide turns. A particle that
only went sideways would run into the slope. The module therefore keeps the share of the depth: a particle half-way
between surface and bed stays half-way while the tide carries it. The depth comes from the nodes of the mesh, linear in
the triangle.

- Only the way of the tide counts. The current of the model has its own vertical velocity.
- The bed of a step in KELP is that of the nearest node, with and without tides. On a steep slope this node can be much shallower than
  the triangle at the particle, which is then lifted to that bed and keeps the smaller share of the depth. The tide carries
  particles to such places more often: on the European slope 5 of 150 particles, released half-way down, were lifted by
  more than 20 m in three days, without tides none. Look at `z` along the track before you use depths at a steep slope.
- **KELP adds no tide below an ice shelf in 3-D**, although the atlas may have one there: all added velocities follow this rule. These steps
  are not counted as missing. The place at the start of a step decides. A 2-D run knows no ice shelves and adds the tide.

## 6. What is not in it

- **No change of the sea level**, and no drying of flats.
- **No friction at the bed.** The real tidal current gets weaker and turns in the last metres to tens of metres above the bed.
- **No internal tides**, which move water at depth in the opposite direction to the water above.
- **No tidal mixing.** Add it with [diffusion.md](diffusion.md) when it matters.
- **The current of the atlas is used as it is**, also where the depth of the atlas and that of the mesh differ. Near coasts and
  over banks the flow across the mesh is then not closed: particles can come closer to the coast than water would, and
  the coast rule of the run decides ([beaching.md](beaching.md)).

## 7. With other parts of KELP

The module runs on `mesh.type: fesom2`, in 2-D and 3-D, forward and backward, with `euler`, `rk2` and `rk4`.

| Together with | |
|---|---|
| `windage`, `stokes`, `oil`, `dvm`, `buoyancy`, `bgc_traits`, random walk, `data.eddy_velocity` | runs, the velocities add up |
| `sea_ice` in two states | runs; a particle that is frozen in moves with the ice and gets no tide |
| `sea_ice` with pure ice | refused: the particles follow the ice, not the water |
| `iceberg` | refused: the drag of the water is computed from the current of the model alone |
| `buoyancy` with `resuspend` | refused: the stress at the bed is computed from the current of the model alone, and the tide is a large part of it |
| `biofouling`, `regulated_sinking` in 3-D | refused: they need to be the only ones that move a particle up and down |
| in-run statistics of `u`, `v` | refused, as with every added velocity: they would show the current without the tide |
| `rk45`, other meshes | refused in this version |

## 8. How it is computed

For the constituents `k` the current at the place `x` and the time `t` is

$$u(x,t)=\sum_k f_k(t)\,A_k(x)\,\cos\bigl(V_k(t)+u_k(t)-G_k(x)\bigr)$$

with the amplitude `A` and the phase lag `G` (Greenwich) of the atlas, the astronomical argument `V`, and the slow corrections `f` and
`u` for the 18.6-year cycle of the moon after Schureman (1958), as the makers of FES do. The longitudes of sun and moon
are those of Meeus (1998). The programs of the TPXO authors use shorter formulas for `f` and `u`. Over the 18.6 years the two differ by
up to 0.7 % for Q1, 0.2 % for O1 and less than 0.15 % for the others of the default list.

- **In space**: linear between the four nodes of the atlas, on the real and the imaginary part and not on amplitude and
  phase, which jump. Near land the nodes with water share the weight. The files of TPXO9 hold transports; they are divided
  by the depth of the same node, east and north each on their own nodes.
- **In time**: at the instant of every stage. Nothing is stored between steps.
- **The slope** (§5): the rate is `ln(H(x + d) / H(x)) / dt`, with `d` the way of the tide alone during the step,
  computed with the integrator of the run.
- **On a mesh with `mesh.rotation`** the vector is turned into the frame of the mesh.

Compared:

- the arguments and corrections with two other programs, UTide 0.4 and pyTMD 3.1, at four dates: with the latter to
  0.03° and 0.0002 for all 18 constituents;
- the current from FES2014 with the hourly tidal current that the Copernicus Marine Service computes from the same atlas
  (product GLOBAL_ANALYSISFORECAST_PHY_001_024), over 15 days in seven seas. With all 18 constituents the correlation is
  0.996 to 0.9997 and the rms difference 0.04 cm/s (open Atlantic) to 1.6 cm/s (North Sea, at 30 cm/s). With the
  default eight the correlation is 0.988 to 0.998. The rest is what the service adds: more constituents.

## 9. References

- Egbert, G. D., & Erofeeva, S. Y. (2002). Efficient inverse modeling of barotropic ocean tides. *Journal of Atmospheric and Oceanic Technology*, 19(2), 183-204. https://doi.org/10.1175/1520-0426(2002)019<0183:EIMOBO>2.0.CO;2
- Lyard, F. H., Allain, D. J., Cancet, M., Carrère, L., & Picot, N. (2021). FES2014 global ocean tide atlas: design and performance. *Ocean Science*, 17(3), 615-649. https://doi.org/10.5194/os-17-615-2021
- Meeus, J. (1998). *Astronomical Algorithms* (2nd ed.). Willmann-Bell.
- Schureman, P. (1958). *Manual of Harmonic Analysis and Prediction of Tides*. U.S. Coast and Geodetic Survey, Special Publication 98.
