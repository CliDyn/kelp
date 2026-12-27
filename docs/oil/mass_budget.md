# Oil: the mass budget

> **Covers:** mass in whole quanta, weights of the statistics, the total of a budget, and the table of what became of the oil.
> **Index of the guide:** [oil.md](../oil.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/modules/oil.py:oil_init_status`, `src/kelp/modules/oil.py:oil_init_q0`, `src/kelp/modules/oil.py:oil_init_mass`, `src/kelp/modules/oil.py:oil_book_surface`, `src/kelp/modules/oil.py:oil_book_surface_ice`, `src/kelp/modules/oil.py:oil_book_column`, `src/kelp/modules/oil.py:oil_book_column_ice`.

## 3. Mass budget in whole quanta and statistics weights

Oil masses are stored as exact integer multiples of a configured mass quantum
`q = mass_quantum_kg` (default `mass_max_kg * 2^-24`), so mass conservation
holds exactly in any summation order across threads, shards, and restarts.

1. **Setup (`NOT_RELEASED` included).** `oil_mass` declares
   `initial_from="seed_weight"`: when the seed file (`data.inicloud`) has a
   fifth column of release masses in kg, every slot receives its seed mass (and
   `mass_max_kg` is required so every shard shares one quantum); without a
   fifth column, every slot receives `min(particle_mass_kg, mass_max_kg)`
   (where `mass_max_kg` defaults to `particle_mass_kg`). Preflight refuses
   any mass that is non-finite, `<= 0`, above `mass_max_kg`, rounds to `0`
   quanta, or exceeds `mass_max_kg` after rounding to whole quanta.
2. **Release (`init_particles`).** At each particle's release,
   `oil_q0 = rint(oil_mass / q)` (ties to even, stored as `int64`, internal
   `to_write=False`) and `oil_mass = oil_q0 * q` bit for bit.
3. **Each step (`update_state`, `SURFACED` only).** After updating `oil_f_evap`:

       E = min(floor(oil_q0 * oil_f_evap + 0.5), oil_q0)
       oil_mass      = (oil_q0 - E) * q
       oil_mass_evap = E * q

   All non-`SURFACED` statuses keep their bits unchanged. Because `E` is
   computed from the cumulative fraction `oil_f_evap` rather than summing
   rounded per-step increments, slow late evaporation continues to advance
   accurately, and `oil_mass + oil_mass_evap == oil_q0 * q` on every particle
   at every step.
4. **Exact round-trip bound.** Preflight requires `N_max = rint(mass_max_kg /
   q)` to be `< 2^53` when `q` is an exact power of two (`math.frexp(q)[0] ==
   0.5`) and `< 2^51` otherwise, and `q >= sys.float_info.min`. This guarantees
   that `rint((n * q) / q) == n` recovers the exact integer count of quanta
   from the `float64` mass.

### Coupling with `statistics.weights` and computing the budget total

To accumulate an exact mass budget by status inside the run, pair `modules.oil`
with dynamic statistics weights on `oil_mass` and a weighted `budget` item
([statistics/weights.md](../statistics/weights.md) §6.2, [statistics/per_particle.md](../statistics/per_particle.md) §6.9):

```yaml
statistics:
  output_path: spill_statistics.zarr
  weights:
    property: oil_mass
    quantum: 1.1920928955078125e-07   # must match oil's mass_quantum_kg (printed by kelp info)
    max: 2.0                          # must match oil's mass_max_kg
    units: kg                         # required: must be kg
  windows:
    day: {every: 1D}
  items:
    - name: fate
      type: budget
      by: [window]
      window: day
      weighted: true
```

When `statistics.weights.property` is `oil_mass`, `oil`'s preflight checks that
`quantum` equals `oil`'s effective `mass_quantum_kg`, `max` equals `oil`'s
effective `mass_max_kg`, and `units` is `"kg"` (omitting `units` or setting
another unit is refused).

Because the `budget` item includes the `surfaced` status bin alongside
`not_released`, `alive`, `beached`, `outside` (and `expired` with
`time.max_age_days`), every particle is accounted for at every sampled step
end. The statistics store does not store the initial total `M_tot` for dynamic
weights, so compute it from the seed file (or `particle_mass_kg`):

- **with a seed weight column `w` (kg),** tiled across pulses:
  `M_tot_quanta = n_pulses * int(np.sum(np.rint(w / q).astype(np.int64)))`,
  and `M_tot_kg = M_tot_quanta * q`;
- **without a seed weight column** (`P` total particles across pulses):
  `M_tot_quanta = P * int(np.rint(particle_mass_kg / q))`,
  and `M_tot_kg = M_tot_quanta * q`.

For any window `w` with `S = steps_in_window[w]` sampled step ends, dividing
the `budget` `weight` array by `S` gives the window-mean remaining oil mass by
status, and:

    evaporated_mass(w) = M_tot_kg - sum_status(weight(w) / S)
    released_mass(w)   = M_tot_kg - weight(w, status="not_released") / S

In raw integer quanta (`read_generation`), `S * M_tot_quanta -
sum_status(weight_raw(w))` equals the exact sum of evaporated quanta across all
sampled steps, independent of summation order, threads, shards, or restarts.

Note on headroom and precision: with the default quantum `mass_max_kg * 2^-24`,
`max_term = 2^24`, which fits roughly `5.5e11` particle-steps in a weighted
`budget` (for example `10^7` particles over 30 days at 600 s). Weighted `sums`
items multiply `max_term` by the summed quantity's bound and may require a
coarser `mass_quantum_kg`. Under `numerics.output_float32: true`, trajectory
records store `oil_mass` in `float32`, whereas the simulation state and
statistics always compute and quantise from `float64`.

**The stranded mass is an upper limit.** Oil on the coast (`beached`) keeps the
mass with which it arrived: it stops evaporating, and it never floats again. Real
stranded oil goes on losing its light fractions and is partly washed off by later
tides and waves. State the stranded mass as an upper limit.

### The mass budget as a table

Where is the oil, and how much has evaporated? The trajectory file and the
statistics store both answer, and the two snippets below print the answer. The
example is a small spill of 100 kg in 50 particles, followed for 3 days at
`dt = 600` s with a record at every step, in a wind of 8 m/s and waves of 1.2 m
near a coast to the east (`beaching: {enabled: true, criteria: [coastal_element],
resuspension: never}`).

**From the trajectory file, at an instant.** The file must hold every particle
(`statistics.trajectories: all`, the default). Particles not released yet have no
mass in it and are missing from the total.

```python
import numpy as np
import xarray as xr

ds = xr.open_dataset("tracks_oil.nc")                 # of a Zarr store: xr.open_zarr
flags = ds["status"].attrs
code = dict(zip(flags["flag_meanings"].split(), np.atleast_1d(flags["flag_values"])))
where = ["surfaced", "alive", "beached", "outside"]   # slick, droplets, ashore, left the mesh

print("kg at the end of" + "".join(f"{w:>10s}" for w in where) + "  evaporated   total")
for day in (1, 2, 3):
    now = ds.isel(time=day * 144 - 1)                 # 144 records a day
    mass, status = now["oil_mass"].values, now["status"].values
    kg = [np.nansum(mass[status == code[w]]) for w in where]
    evaporated = np.nansum(now["oil_mass_evap"].values)
    print(f"day {day}           " + "".join(f"{x:10.2f}" for x in kg)
          + f"{evaporated:12.2f}{sum(kg) + evaporated:8.2f}")
```

```text
kg at the end of  surfaced     alive   beached   outside  evaporated   total
day 1                25.61     60.06      0.00      0.00       14.33  100.00
day 2                28.46     41.90     13.54      0.00       16.10  100.00
day 3                23.11     29.80     30.16      0.00       16.93  100.00
```

**From the statistics store, as daily means.** This needs no trajectories. The item
sums the mass at every step end of a day, so it is divided by the number of step ends;
what is missing from the mass of the seed file has evaporated:

```python
import numpy as np
from kelp.statistics import open_statistics

fate = open_statistics("spill_statistics.zarr").items["fate"]
quantum = fate.attrs["weight_quantum"]
seeds = np.loadtxt("seeds.dat", ndmin=2)[:, 4]        # the release masses, kg
total = np.rint(seeds / quantum).sum() * quantum      # times time.n_pulses in a pulsed release
mean = fate["weight"] / fate["steps_in_window"]       # kg, mean over the step ends of the day
where = ["not_released", "surfaced", "alive", "beached", "outside"]

print("kg, mean of" + "".join(f"{w:>13s}" for w in where) + "  evaporated   total")
for day in mean["window"].values:
    kg = [float(mean.sel(window=day, status=w)) for w in where]
    print(f"{day}   " + "".join(f"{x:13.2f}" for x in kg)
          + f"{total - sum(kg):12.2f}{total:8.2f}")
```

```text
kg, mean of not_released     surfaced        alive      beached      outside  evaporated   total
20050101            0.00        35.39        52.36         0.00         0.00       12.25  100.00
20050102            0.00        32.80        46.76         5.10         0.00       15.34  100.00
20050103            0.00        24.89        36.25        22.30         0.00       16.55  100.00
20050104            0.00        23.11        29.80        30.16         0.00       16.93  100.00
```

The last line is the single step end at midnight that closes the third day: there the
mean is the value itself, the same as in the first table. Shorter fixed
windows (`day: {every_days: 0.25}`) come closer to instants.
