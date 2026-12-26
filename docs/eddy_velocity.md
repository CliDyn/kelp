# Eddy-induced velocity (`data.eddy_velocity`)

> **Covers:** adding the eddy-induced ("bolus") velocity of a FESOM2 run to the current: when a run needs it, what the
> model must have written, a complete configuration, how to check it, what is still missing, what is refused.
> **Does not cover:** the keys one by one ([configuration/data.md](configuration/data.md) §5.4), how `w` of the current is
> read ([vertical/w.md](vertical/w.md)), random walks ([diffusion.md](diffusion.md)).
> **Code:** `src/kelp/readers/_eddy.py:attach_eddy_velocity`, `src/kelp/readers/fesom2.py:read_eddy_record`,
> `src/kelp/core/config.py:EddyVelocityConfig`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

An ocean model on a coarse mesh has no eddies of its own. It adds their effect to the transport of heat and salt as an
extra velocity, the **eddy-induced velocity** (Gent and McWilliams 1990; in FESOM2 after Ferrari et al. 2010). The
model writes this velocity apart from the current. A particle that follows the current alone therefore does not go
where the model carried its own heat and salt. With the block `data.eddy_velocity` it follows the sum of both.

**To set up a run:**

1. Decide whether the run needs it (§1).
2. Look for `bolus_u`, `bolus_v` and `bolus_w` in the output of the model (§2).
3. Find out on which axes `bolus_u` and `bolus_v` were written, and ask when you do not know:
   [eddy_velocity/axes.md](eddy_velocity/axes.md). A wrong choice gives a wrong direction, mostly without a message.
4. Look at the time stamps of the files: [eddy_velocity/time.md](eddy_velocity/time.md).
5. Write the block (§3), run `kelp info config.yaml` and read the line `Eddy velocity:` (§4).
6. Run the experiment with the block and without it. The difference tells how much the eddy part matters; how to
   compare two runs: [comparing-runs.md](../.claude/skills/kelp-analysis/references/comparing-runs.md) of the skill
   `kelp-analysis`.

| Question | Where |
|---|---|
| Does my run need it? | §1 |
| Which files must be there? | §2 |
| What does the configuration look like? | §3, all keys in [configuration/data.md](configuration/data.md) §5.4 |
| Which value of `axes`? | [eddy_velocity/axes.md](eddy_velocity/axes.md) |
| Which records are used when? A refusal about time | [eddy_velocity/time.md](eddy_velocity/time.md) |
| Did it work? | §4 |
| Do the particles now spread as the heat and salt of the model? | §5: no, not completely |
| What does not run together with it? | §6 |
| How is it computed, what was compared? | §7 |

## 1. When a run needs it

It is needed when all three hold:

- **The question is where water goes over years**, for example the spread of deep water or of a water mass.
- **The mesh is too coarse for eddies**, so that the model ran with this parameterization.
- **The run is 3-D.**

The velocity is small beside the current, but it has a direction of its own and adds up. At 1 mm/s water moves 32 km
in a year and 320 km in ten years. Rousselet et al. (2021) followed deep water through a state estimate with cells of
about 1° and used the sum of both velocities for this reason.

It is not needed

- for days to weeks: in a run of ten days on a global FESOM2 mesh the eddy part moved the particles by about 100 m in
  8 days at the median, and by 0.9 km or more for one in ten;
- on a mesh that resolves eddies: they are in the current already, and a model with this parameterization switched off
  writes no such files;
- for objects at the surface, such as debris, oil, ice and icebergs. The velocity describes the transport of heat and
  salt.

The statistics of KELP know the names `u_eddy` and `v_eddy`. They are something else: the velocity of a particle minus
a mean velocity ([statistics/quantities_and_sums.md](statistics/quantities_and_sums.md) §6.4).

## 2. What the model must have written

The block works with `mesh.type: fesom2`. FESOM2 writes the variables when `Fer_GM = .true.` in `namelist.oce` and the
three names stand in the output list of `namelist.io`.

| Variable | Where | |
|---|---|---|
| `bolus_u`, `bolus_v` | triangles, middles of the layers | averaged to the nodes when the current is on the nodes |
| `bolus_w` | nodes, interfaces, positive up | required |

- **`bolus_w` cannot be left out.** The flow closes only with its vertical part. Without it the water would be pushed
  through the bed and the surface. KELP has no tool that computes `bolus_w` from `bolus_u` and `bolus_v`.
- **The mesh is that of the run**, with all levels. With the currents on the nodes (`unod`, `vnod`) and the eddy part
  on the triangles, `mesh.meshpath` must be a file with `nlevels`, such as the `fesom.mesh.diag.nc` of the run.
- **The files may lie in another folder** and have another interval than the currents, for example yearly means beside
  daily currents. `path` is a folder with `<name>.fesom.<year>.nc`, a file, a pattern or a list. Output split by month
  (`<name>.fesom.<year>_<month>.nc`) needs a pattern: `path: output/bolus_*.nc`.
- **On a mesh cut out of a larger one** the outermost nodes have lost some of their triangles, so the mean there is
  taken over fewer.

## 3. The configuration

Daily currents on the nodes, yearly means of the eddy-induced velocity in a folder of their own:

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  var_u: unod
  var_v: vnod
  var_w: w
numerics:
  dt: 3600.0
  integrator: rk2
  temporal_interp: true
  uv_interp: barycentric          # the currents are on the nodes
  w_interp: barycentric
mesh:
  type: fesom2
  meshpath: mesh/fesom.mesh.diag.nc
data:
  ncinput: output                 # daily unod, vnod, w
  time_averaging: mean            # of the currents
  inicloud: seeds.txt
  output_path: with_eddies.nc
  eddy_velocity:
    path: eddy                    # yearly bolus_u, bolus_v, bolus_w; left out: the files of the currents
    axes: fesom2                  # no default: see eddy_velocity/axes.md
time:
  start_time_idx: 0
  n_steps: 240
```

The example runs 10 days, which tries out the setup. The eddy part matters over years (§1). For about ten years with
daily currents, for example: `numerics.dt: 21600.0`, `numerics.output_freq: 40` (a record every 10 days) and
`time.n_steps: 14600` (3650 days). Check that a particle moves less than one cell in a step of this length. The files
of the currents and of the eddy part must cover these years.

The currents of this example are stamped at the end of the day. Newer versions of FESOM2 stamp the middle, for the
currents as well as for the eddy part: see [eddy_velocity/time.md](eddy_velocity/time.md) §1. `mode.uv_vertical`
([configuration/mode.md](configuration/mode.md)) acts on the sum of both velocities and changes long paths as well:
use the same value in the run with the block and in the run without it.

`path` is taken from the folder of the configuration, as every path. For the run without the eddy part remove the
block and give another `output_path`. Without the block a run is the same as before the block existed, byte for byte.

## 4. Check it before and after the run

`kelp info` and the run print one line, for example (here in three lines):

```
Eddy velocity:     added to the current: bolus_u, bolus_v (elements, mean to the nodes), bolus_w;
  axes [50, 15, -90] turned to geographic; time_averaging: mean, 3 records 2009-07-02 .. 2011-07-02;
  first record: median 5.00, largest 5.00 cm/s
```

- **`3 records 2009-07-02 .. 2011-07-02`** are the middles of the first and the last window. For yearly means of 2009
  to 2011 they lie in July. When they lie in January, the stamps were misread
  ([eddy_velocity/time.md](eddy_velocity/time.md) §1).
- **`median`, `largest`** are speeds of the first record, over all layers in the water. Expect values far below those
  of the current; the numbers above are from a test file. A median of 0 means that the model computed no such
  velocity. The speeds do not show wrong axes, because a turn does not change them.
- **`axes`** are the ones you gave. KELP cannot confirm them.

In the output:

- The global attribute `eddy_velocity` holds the settings and `eddy_velocity_time` the time of the records
  ([io_and_time/output_details.md](io_and_time/output_details.md) §5.8). A file without them was made without the eddy
  part.
- `vel_u`, `vel_v`, `vel_w`, the statistics of a run and `FlowSampler` hold the **sum**. Seeds weighted by transport
  ([statistics/velocity_and_seeds.md](statistics/velocity_and_seeds.md) §6.19) count the transport of the sum.
- A stopped run goes on only with the same settings and the same files of the eddy part. Otherwise it is refused.

## 5. What is still not in the run

The eddy-induced velocity is one part of what a coarse model does to its heat and salt. Say in the result that the
others are missing:

- **Mixing along density surfaces** (Redi 1982). The model spreads heat and salt along these surfaces as well, in
  FESOM2 by default with the same largest coefficient as for the eddy-induced velocity. This is not a small part: a
  random walk with 1000 m² s⁻¹ spreads by 250 km in a year (√(2·K·t) in each direction), while 1 mm/s moves the water
  by 32 km.
- **Vertical mixing and convection.**
- **The seasons**, when the files hold yearly means.

`numerics.diffusion` adds a random walk ([diffusion.md](diffusion.md)). Its horizontal part goes along the levels, not
along the density surfaces, so where these surfaces slope it also carries particles across them. Make it a second
experiment, after the run without it.

## 6. What is refused, and what warns

Refused before any output, by `kelp info` with the same words. Every text begins with `data.eddy_velocity`:

| Refused | Because |
|---|---|
| `mode.Fdrift3D: false` | a 2-D run stays in one layer of a flow that closes only over the whole depth |
| `mode.w_source: zero` | the vertical part would be missing |
| any other `mesh.type` | only the FESOM2 reader adds it in this version |
| `modules.iceberg` | an iceberg does not follow this velocity |
| `modules.buoyancy.resuspend` | the bed feels the current alone, but its stress is computed from the velocity of the run |
| `bolus_u`, `bolus_v` on the nodes, currents on the triangles | use `unod`, `vnod` as currents |
| a record in which a variable has no value at all | the record was not written; where the velocity is really zero everywhere (the first record of an idealized run), start at the next record |
| a run outside the time of the records, a gap between them | [eddy_velocity/time.md](eddy_velocity/time.md) |

`modules.windage`, `modules.stokes` and `modules.oil` run, with a warning: bodies at the surface get a velocity that
is meant for heat and salt. Remove the block unless this is wanted. Sinking and swimming particles, mortality,
statistics, backward runs, repeating currents (`time.on_exhausted: cycle`), restarts and shards run as without the
block. A backward run needs `mode.time_dir: -1` and a start late in the files: `time.start_time_idx` is by default 0,
the first record, from which there is nothing to go back to. Give the index of the record to start from (for the last
record the number of records minus 1) or `time.start_date` ([configuration/time.md](configuration/time.md) §6).

## 7. How it is computed

For each record of the current:

1. The two eddy records around it are taken with their weights in time
   ([eddy_velocity/time.md](eddy_velocity/time.md)).
2. A missing value counts as 0. Some versions of FESOM2 write a fill value where the number is zero, and this velocity
   is exactly zero at many places inside the water. A gap in the current itself is still refused.
3. With currents on the nodes, `bolus_u` and `bolus_v` become the mean of the triangles around the node that have the
   layer, weighted by their area. FESOM2 makes `unod`, `vnod` from `u`, `v` in the same way. On a mesh cut out of a
   larger one the nodes on the cut have lost the triangles outside, so this velocity is wrong in the outermost row of
   triangles; the run warns. Cut the region at least one triangle larger than the particles need.
4. The mean is turned once to east and north. This order matters near the pole, where the axes differ from one
   triangle to the next.
5. The result is added to the current, before anything else is done with it. So every integrator and every
   interpolation in time and depth works on the sum.

Tests on synthetic data show that a run with the two parts in two files gives the same bytes as a run with the sum in
one file, and that particles in a closed eddy-induced flow stay between their streamlines
(`tests/test_eddy_velocity_run.py`). On output of a global FESOM2 run the mean of step 3, made from the triangle
velocities, agreed with the model's own velocity at the nodes.

**Memory and time.** Two eddy records stay in memory: `2 · (2·layers + interfaces) · nodes · 8` bytes with currents on
the nodes, about 290 MB for 127 000 nodes and 47 layers, half of it with `numerics.velocity_float32: true`. With
`numerics.shared_fields_dir` every process that prepares a record holds its own two. Reading an eddy
record, its mean and its turn are done once for each eddy record. Measured on such a mesh (CORE2 size, 8 threads): 1.4 s for an
eddy record, half of it reading, beside 0.7 s for a record of the current; 0.7 GB more memory at the peak. A run of 8 days on
daily records of both took 26 s in place of 13 s. With monthly eddy records and daily currents that makes about 7 % more
time for reading, and one sum of two fields for each record of the current.

## 8. References

- Ferrari, R., Griffies, S. M., Nurser, A. J. G., & Vallis, G. K. (2010). A boundary-value problem for the parameterized mesoscale eddy transport. *Ocean Modelling*, 32(3-4), 143-156. https://doi.org/10.1016/j.ocemod.2010.01.004
- Gent, P. R., & McWilliams, J. C. (1990). Isopycnal mixing in ocean circulation models. *Journal of Physical Oceanography*, 20(1), 150-155. https://doi.org/10.1175/1520-0485(1990)020<0150:IMIOCM>2.0.CO;2
- Redi, M. H. (1982). Oceanic isopycnal mixing by coordinate rotation. *Journal of Physical Oceanography*, 12(10), 1154-1158. https://doi.org/10.1175/1520-0485(1982)012<1154:OIMBCR>2.0.CO;2
- Rousselet, L., Cessi, P., & Forget, G. (2021). Coupling of the mid-depth and abyssal components of the global overturning circulation according to a state estimate. *Science Advances*, 7(21), eabf5478. https://doi.org/10.1126/sciadv.abf5478
