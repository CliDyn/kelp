# Icebergs: drift, melt, capsize and grounding (`modules.iceberg`)

> **Covers:** the built-in `iceberg` physics module (`kelp.modules.iceberg`,
> module id `41`, version `"1"`) — what an iceberg is in KELP and its statuses,
> the current over the draft, the wind drift, the drift with sea ice, melt at the
> base and at the sides, erosion by waves, the mass budget, capsize, grounding,
> coasts, ice shelves and regional meshes, every configuration key, the fields the
> module reads, sizes in the seed file, runs on 2-D output, output variables,
> statistics, common mistakes, and limits.
> **Does not cover:** the setup of forcing streams in general
> (`aux_streams.md`), in-run statistics in general (`statistics.md`), HEALPix
> stores (`healpix.md`), or the internals for module authors (`dev/engine.md`,
> `dev/numerics.md`, `dev/tracking.md`).
>
> **Code:** `src/kelp/modules/iceberg.py:Iceberg`,
> `src/kelp/modules/iceberg.py:iceberg_drift`,
> `src/kelp/modules/iceberg.py:iceberg_lock`,
> `src/kelp/modules/iceberg.py:iceberg_lock_strong`,
> `src/kelp/modules/iceberg.py:iceberg_step`,
> `src/kelp/modules/iceberg.py:iceberg_step_2d`,
> `src/kelp/modules/iceberg.py:iceberg_book`,
> `src/kelp/engine/coast.py:shelf_elements`,
> `src/kelp/engine/coast.py:slide_along_edge`,
> `src/kelp/engine/coast.py:hold_at_coast`,
> `src/kelp/numerics/column_mean.py:ColumnTable`,
> `src/kelp/numerics/column_mean.py:column_table`,
> `src/kelp/numerics/column_mean.py:column_uv`,
> `src/kelp/numerics/column_mean.py:column_top_uv`,
> `src/kelp/numerics/column_mean.py:column_scalar_mean`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

With `modules.iceberg` every particle of a run is an iceberg, from a small berg of
some tens of metres to a giant one. It drifts with the current, the wind and the
sea ice. It melts, may capsize, and may run aground and float again. The run
records its size and mass, and the meltwater of each process.

The module needs three kinds of input: the ocean output of the run (currents,
temperature, salinity), the 10-m wind, and the sea ice. One particle can also stand
for several equal icebergs that are released together.

Ready template: `examples/config_iceberg.yaml`.

---

## 1. What an iceberg is and what its statuses mean

An iceberg is a block of ice with the horizontal length `L`, the width `W` and the
thickness `H`, in metres. The length is always the longer side. The thickness is
that of the whole berg. The draft `D`, the part below the water line, follows from
the densities of the berg and of the water:

    D = (rho_berg / rho_water) * H

The mass `berg_mass` is that of all bergs of the particle (`berg_scale` bergs).

The variables `status` and `failure_reason` tell what the iceberg is doing at each
record. A reason does not have to be a failure here.

| Status (code) | Reason (code) | Meaning |
|---|---|---|
| `NOT_RELEASED` (`4`) | `NONE` (`0`) | Not released yet. |
| `SURFACED` (`6`) | `ICEBERG` (`12`) | Drifting. The iceberg also melts, and may capsize or run aground at the end of a step. |
| `SETTLED` (`7`) | `GROUNDED` (`10`) | Aground. The iceberg rests, goes on melting, and drifts again as soon as it floats. |
| `RETIRED` (`8`) | `MELTED` (`6`) | Melted. Mass and sizes are 0, and the position stays where the iceberg ended. |
| `OUTSIDE` (`3`) | `INTERPOLATION_FAILED` (`1`) or `OUT_OF_BOUNDS` (`2`) | Released on land, outside the mesh or under an ice shelf. It never moves or melts. |
| `EXPIRED` (`5`) | `NONE` (`0`) | Reached `time.max_age_days`, drifting or aground. |

An iceberg is never `BEACHED`. At a coast it slides along or stays, and it may drift away later (§7).

The depth of an iceberg is always 0, also when it is aground, because `z` is the
depth of its water line. All seeds must therefore start at depth 0.

---

## 2. Processes, equations, and sources

Temperatures are in degrees Celsius; output in kelvin is converted. The melt rates
are losses of ice thickness in metres per day.

In each time step the iceberg first moves, with the size it has at the start of the
step. Then it melts, then it may capsize, and at the end the module tests whether it
is aground.

### 2.1 The current over the draft

The keel of a large iceberg reaches a few hundred metres down. With `current:
draft_mean` (the default) the iceberg therefore feels the current averaged from the
surface down to its draft. Where the draft is deeper than the bed, the current
below the bed counts as zero (Merino et al., 2016, Appendix Eq. 1;
https://doi.org/10.1016/j.ocemod.2016.05.001).

KELP forms this mean at every node (or element) of the interpolation stencil and
then interpolates it horizontally as the run interpolates the velocity. It adds the
difference from the top layer to the current of the top layer. For one column with
the layer interfaces `z_0 = 0 < z_1 < ...`, the layer currents `u_0, u_1, ...`, the
last wet layer `m` and the bed `b`:

    o_k = max(0, min(z_{k+1}, b, D) - z_k)     for 1 <= k < m
    o_m = max(0, min(b, D) - z_m)              the last wet layer reaches the bed
    u_D = u_0 + ( sum_{k=1..m} o_k * (u_k - u_0) + max(D - b, 0) * (0 - u_0) ) / D

The mean is taken again at every stage of the time integration. In a current that
does not change with depth, and without wind and ice, an iceberg follows exactly
the path of a passive particle in the surface current.

With `current: surface` the iceberg moves with the current of the top layer.

### 2.2 Wind drift

The wind pushes the iceberg relative to the water. KELP uses the solution of Wagner
et al. (2017a, Eqs. 6-9; https://doi.org/10.1175/JPO-D-16-0262.1). It balances the
Coriolis force, the drag of the water and the drag of the air, and neglects the
acceleration of the iceberg. With the 10-m wind `(u_a, v_a)`:

    u = u_D + gamma * ( s * a * v_a + b * u_a)
    v = v_D + gamma * (-s * a * u_a + b * v_a)

    f      = 2 * Omega * sin(latitude),   Omega = 7.2921e-5 s-1
    s      = +1 in the northern hemisphere, -1 in the southern one
    gamma  = sqrt( rho_air * (rho_water - rho_berg) * c_air / (rho_water * rho_berg * c_water) )
    S      = L * W / (L + W)
    Lambda = gamma * c_water * |u_a| / (pi * |f| * S)

`a` and `b` are the shares of the drift across and along the wind (`-alpha` and
`beta` in Eq. 8 of that article). KELP writes them in a form that is accurate for
every `Lambda`:

    Lambda <= 1:  q = sqrt(1 + 4 * Lambda^4)
                  a = 2 * Lambda / (1 + q)
                  b = Lambda^3 * sqrt( 2 / ((1 + Lambda^4) * q + 1 + 3 * Lambda^4) )
    Lambda > 1:   m = 1 / Lambda,  t = sqrt(m^4 + 4)
                  a = 2 * m / (m^2 + t)
                  b = sqrt( 2 / ((m^4 + 1) * t + m^6 + 3 * m^2) )

- **Small bergs or strong wind** (`Lambda` much larger than 1) move with the wind at
  the speed `gamma * |u_a|`, about 1.9 % of the wind speed.
- **Large bergs or weak wind** (`Lambda` much smaller than 1) move with the current
  and slowly across the wind, to its right in the northern hemisphere and to its left
  in the southern one.

`rho_air` is 1.2 kg m-3. Two lower limits keep `Lambda` finite: `|f|` is at least
`1e-7` s-1 (at the equator) and `S` at least 1 m. The Coriolis parameter always uses
the geographic latitude, also with `mesh.rotation`.

**The drag coefficients.** The preprint of Wagner et al. (2017a) prints `0.9` for the
air and `1.3` for the water. These numbers give `gamma = 0.0130`, not the `0.018`
stated there. Exchanged, as in the iceberg code of NEMO, they fit. KELP therefore uses
`c_air = 1.3` and `c_water = 0.9`, which gives `gamma = 0.018659` with the default
densities. `gamma: 0` switches the wind drift off.

### 2.3 Drift with the sea ice

In dense and strong sea ice an iceberg moves with the ice (Rackow et al., 2017,
pp. 3173-3174, https://doi.org/10.1002/2016JC012513; the strength criterion goes back
to Lichey and Hellmer, 2001, https://doi.org/10.3189/172756501781832133). The share
`alpha` of the ice velocity grows from 0 to 1:

    ramp(x, x0, x1) = (x - x0) / (x1 - x0), cut to the range 0 to 1
    P        = 20000 * h * exp(-20 * (1 - A))                        ice strength, N m-1
    alpha    = ramp(A, 0.86, 0.90) * ramp(P, 7000, 10000)
    velocity = (1 - alpha) * (current and wind drift) + alpha * (ice velocity)

`A` is the ice concentration. `h` is the ice **volume per area**, in metres: the mean
thickness over the whole cell, such as `m_ice` of FESOM2 or `sivolu` of NEMO. The
second ramp starts at 7000 N m-1 as in the iceberg code of FESOM2; Rackow et al.
(2017) print 8000 N m-1.

**Thin ice does not hold an iceberg.** At a concentration of 90 % the ice must have a
volume of 2.6 m per area before it takes the iceberg along at all, and 3.7 m before
the iceberg moves fully with the ice. At 100 % concentration, 0.5 m are enough. With
`lock_strength: false` the concentration alone decides.

With `thickness_source: thickness` the module reads the thickness of the ice floes
and multiplies it with the concentration.

**A limit for giant icebergs.** `lock_max_length_m` sets a length in metres.
An iceberg whose present length (`berg_length`) is greater takes no share of the ice velocity
(`alpha = 0`): it drifts with the current and the wind as with `lock: false`, and the ice still
damps the waves at its sides. An iceberg of exactly this length or a shorter one moves with the
ice as described above, and one that melts below the limit does so from the next step on. The
limit is a plain threshold without a transition. By default there is none, and dense, strong ice
carries icebergs of every length. §3.1 says when a limit helps.

### 2.4 Melt and erosion

The rates use the ocean and the wind at the start of the step, the size of the iceberg
at the start of the step, and the ice concentration at its end. `decay: false` switches
all three processes off. §3.1 shows how to choose the laws and the strength of each process.

**Melt at the base** thins the iceberg. `basal_law` chooses between two laws. With
`weeks_campbell1973` (the default) the melt grows with the speed of the water past the
iceberg and with its temperature. Weeks and Campbell (1973,
https://doi.org/10.3189/S0022143000032044) derived the formula from the turbulent flow
along a flat plate, for the sides of a towed iceberg. Bigg et al. (1997,
https://doi.org/10.1016/S0165-232X(97)00012-8) and the models after them, such as the
icebergs of NEMO (Marsh et al., 2015, https://doi.org/10.5194/gmd-8-1547-2015), use it for
the base:

    M_b = c_b * slip^0.8 * (T_b + 4) / L^0.2,   never below 0

- `slip` is the speed of the water that passes the base, with the background speed
  (below), and at least `slip_floor` (0.01 m s-1). With `slip_ref: keel` (the default) it
  is the difference between the velocity of the iceberg and the current of the layer that
  holds the keel, as in the option of the NEMO iceberg code that averages over the draft.
  Where the keel is below the bed, the deepest wet layer counts. With `slip_ref: current` it is the difference
  from the current of §2.1.
- An iceberg that is aground or held at a coast is at rest, so its slip is the speed of
  that current. One that slides along a coast has the velocity of the slide.
- `T_b` is the temperature at the keel, linear between the middles of the layers
  (`basal_level: keel`, the default), or that of the top layer (`surface`).
- The ice has a temperature of -4 °C.
- **Why the reference matters.** An iceberg drifts with the mean current over its draft.
  Where the current decreases with depth, the water at the keel is slower than the
  iceberg and melts its base, also without any wind. `slip_ref: current` does not see
  this difference. In a current of `0.3 exp(-z / 200 m)` m s-1 and without wind, a berg
  with a draft of 207 m has a slip of 0.08 m s-1 against the water at its keel, but only
  the least slip of 0.01 m s-1 against the mean; the melt at its base differs by a factor
  of about five.
- With `basal_gate: freezing` (the default) the base melts only where the water of the
  top layer is warmer than its freezing point. `basal_gate: none` drops this condition.

**The three equations** (`basal_law: three_equation`; Jenkins et al., 2010,
https://doi.org/10.1175/2010JPO4317.1) follow from what happens at the base. The water
there is at its freezing point, and the heat and the salt that the current brings must
balance the melt:

    T_f = -0.0573 * S_f + 0.0832 - 7.53e-4 * D
    c_w * G_T * slip * (T_b - T_f) = w * (L_i + c_i * (T_f - T_i))
    G_S * slip * (S_b - S_f) = w * S_f
    M_b = 86400 * w * rho_water / rho_berg,   never below 0

- `T_f` and `S_f` are the temperature and the salinity of the water at the base itself, `w`
  the melt in metres of water per second, `D` the draft in metres, taken as dbar. The
  three equations are solved exactly.
- `T_b` and `S_b` are the temperature and the salinity at the keel (`basal_level: keel`), or
  those of the top layer (`surface`). The law therefore needs `salt_var`. The pressure is
  that at the keel in both cases.
- `G_T` and `G_S` are the transfer coefficients of heat and salt, `heat_transfer`
  (`1.1e-3`) and `salt_transfer` (`3.1e-5`). The defaults are the values of Jenkins et al.
  (2010). `c_w = 3974` and `c_i = 2009` J kg-1 K-1 are the heat capacities of water and ice,
  and `L_i = 3.34e5` J kg-1 is the latent heat. The inside of the iceberg has the temperature
  `T_i`, `ice_temperature`. Its default of -15 °C is a choice of KELP.
- Water at or below its freezing point at the keel does not melt the base, and no ice
  grows there. The condition is part of the law, so `basal_gate` is refused beside it. In the
  same way the three keys of this law are refused with `basal_law: weeks_campbell1973`.
- The melt is proportional to `slip` and does not depend on the length `L`. The law was
  made for the base of an ice shelf, which is flat and wide as that of a giant iceberg.
- The melt at the sides and the erosion do not change. `coeffs` then sets the melt at the
  sides alone.

**The background speed** (`slip_background`, in m s-1, 0 by default) stands for the motion
of the water that the ocean output does not have, such as tides and eddies in daily means.
It is a root mean square speed. Both laws use

    slip = max((|u_berg - u_b|^2 + slip_background^2)^0.5, slip_floor)

In a run a giant iceberg moves almost with the water, so this speed decides much of its
melt. No value holds for all regions: take it from tides or currents that are known there.
It enters the melt at the base alone, not the drift, the sides or the waves. An example:

| Water 2 °C above its freezing point at a draft of 200 m, `S_b = 34.5` | slip 0.01 m s-1 | slip 0.05 m s-1 |
|---|---|---|
| `weeks_campbell1973`, `L` = 50 km | 2.4 m per year | 8.8 m per year |
| `three_equation` | 6.1 m per year | 30.5 m per year |

**Melt at the sides** by rising water makes the iceberg shorter and narrower. The key
`side_melt` chooses the form:

- `merino2016` (default): the mean over the draft of `max(b1 * T + b2 * T^2, 0)`
  (Merino et al., 2016, Appendix Eq. 3). Below the bed the deepest wet temperature is
  used.
- `neshyba_josberger1980`: the same rate from the temperature of the top layer only. The
  formula is a fit to the estimates of Neshyba and Josberger (1980) for icebergs in water of
  different temperatures.
- `rackow2017`: `(b1 + b2 * T_d) * T_d`, where `T_d` is the mean temperature over the draft
  above the freezing point at half the draft, never below 0 (Rackow et al., 2017,
  Eq. 7).

**Erosion by waves** also acts on the length and the width. The key `erosion` chooses
the form:

    martin_adcroft2010:  M_e = (T_top + 2) / 12 * (1.5 * w^0.5 + 0.1 * w) * (1 + cos(pi * A^3)),   never below 0
    england2020:         M_e = 86400 * (8.7e-6 * |u_a|^0.5 + 5.8e-7 * |u_a|) * (1 + cos(pi * A^3)) / 2

In the first form (Martin and Adcroft, 2010,
https://doi.org/10.1016/j.ocemod.2010.05.001; after Bigg et al., 1997, and Gladstone et al.,
2001) `w` is the speed of the wind relative to the
current of the top layer. The second form (England et al., 2020, Eq. 2,
https://doi.org/10.1126/sciadv.abd1273) uses the wind alone and no temperature. In
both, dense ice damps the waves; at full ice cover there is no erosion.

The coefficients of the melt at the base and at the sides (`coeffs`):

| `coeffs` | `c_b` (m^0.4 s^0.8 day^-1 °C^-1) | `b1` (m day^-1 °C^-1) | `b2` (m day^-1 °C^-2) | Source |
|---|---|---|---|---|
| `martin_adcroft2010` (default) | `0.58` | `7.62e-3` | `1.29e-3` | Martin and Adcroft (2010); `c_b` from Weeks and Campbell (1973), `b1` and `b2` from Neshyba and Josberger (1980) |
| `england2020` | `0.57888` | `7.6032e-3` | `1.296e-3` | England et al. (2020, Eqs. 2-3), converted to days |

**The freezing point** is that of UNESCO, as in NEMO, with the salinity `S` and the
pressure `p` in dbar (1 dbar per metre of depth):

    T_f = (-0.0575 + 1.710523e-3 * S^0.5 - 2.154996e-4 * S) * S - 7.53e-4 * p

### 2.5 The new size and the mass budget

The losses are taken in the order of the NEMO code: first the base from the thickness,
then the sides from length and width, then the erosion from length and width. Each
process gets its own part of the lost mass.

The masses are whole multiples of a smallest amount, the quantum `mass_quantum_kg`
(1000 kg by default). The sum of the present mass and the three melted masses
therefore equals the released mass exactly, for every iceberg at every record:

    berg_q0 = berg_mass / mass_quantum_kg + berg_melt_basal + berg_melt_side + berg_melt_erosion

`berg_q0` and the three `berg_melt_*` variables count quanta. The iceberg ends as
`RETIRED` / `MELTED` when no more than half a quantum is left.

### 2.6 Capsize

An iceberg that is too narrow for its thickness rolls over its long side. Its width and
thickness then change places (Wagner et al., 2017b, Eq. 3;
https://doi.org/10.1016/j.ocemod.2017.07.003):

    r = rho_berg / rho_water
    it rolls when  W / H < sqrt(6 * r * (1 - r))

With the default densities the limit is 0.92. The mass does not change, and the draft
becomes smaller, so an iceberg aground can float again after a roll. The older
criterion of Weeks and Mellor, still used in some models, has a sign error that lets
bergs thinner than about 730 m roll again and again (Wagner et al., 2017b). KELP does
not use it. `capsize: false` switches capsizing off.

### 2.7 Grounding

After melt and capsize the module compares the new draft with the depth of the water:
the bed at the nearest node plus the elevation of the sea surface there, both at the end
of the step. An iceberg with a larger draft is aground and rests. It floats again as
soon as its draft is no longer larger than the water depth, because it became thinner,
capsized, or the sea surface rose (Rackow et al., 2017). An output without a sea-surface
elevation counts as elevation 0. An iceberg that is released over water that is too shallow
drifts for one step before it rests. `grounding: false` switches the test off.

**The bed is that of the nearest node, not a slope between the nodes.** The depth
therefore jumps where an iceberg comes closer to the next node. A keel can then be far
below the bed in the first step aground: an iceberg with a draft of 207 m stops on a node
of 99 m with 108 m of its draft "in the ground". It has to lose these 108 m before it
floats again, unless it capsizes. On a coarse mesh the time that icebergs rest is thus
largely a property of the mesh. The variable `berg_water_depth` is the depth of the water
that the test uses. Compare it with `berg_draft`: where the draft is much larger, the
resting time says little about a real iceberg.

**HEALPix stores without a depth variable.** KELP then takes the lower interface of the
deepest level with data as the bed. Icebergs run aground on these steps. `kelp info`
says so, and the output has the attribute `iceberg_bed = "stepped"`.

---

## 3. Configuration keys (`modules.iceberg`)

An unknown key, a value of the wrong kind and a value out of range are refused, with
the valid values. A key set to `null` counts as not given.

| Key | Unit | Default | Meaning and valid values |
|---|---|---|---|
| `length_m`, `width_m` | m | required | The horizontal sides, in either order; 1 to 500000. One number for all icebergs, or `{source: seed_column, column: k}` with `k` at least 7. |
| `thickness_m` | m | required | The whole thickness, not the draft; 1 to 1000. A number or a seed column. |
| `scale` | 1 | `1.0` | Equal icebergs per particle; above 0. A number or a seed column. |
| `temp_var` | — | required with `decay` | The temperature variable of the run's own output. Its `units` must be kelvin or degrees Celsius. |
| `salt_var` | — | required with `decay` and `basal_gate: freezing`, `basal_law: three_equation` or `side_melt: rackow2017` | The salinity variable of the run's own output. |
| `atmos_stream` | — | required | The entry of `data.aux_streams` with the 10-m wind, roles `u10` and `v10` in m s-1. |
| `ice_stream` | — | required with `lock` | The entry of `data.aux_streams` with the sea ice, roles `conc`, `u`, `v`, and `volume` or `thickness`. |
| `current` | — | `draft_mean` | `draft_mean` (3-D runs) or `surface`. |
| `lock` | — | `true` | The iceberg moves with dense sea ice. |
| `lock_strength` | — | `true` | The strength of the ice counts too; `false`: the concentration alone. |
| `lock_max_length_m` | m | none | Icebergs longer than this are not carried by the ice (§2.3); above 0. Refused with `lock: false`. |
| `thickness_source` | — | `volume` | The role read for the strength: `volume` (per area) or `thickness` (of the floes). |
| `decay` | — | `true` | `false`: no melt and no erosion. Capsize and grounding still work. |
| `coeffs` | — | `martin_adcroft2010` | `martin_adcroft2010` or `england2020`: the coefficients of the melt at the base and the sides. |
| `basal_law` | — | `weeks_campbell1973` | `weeks_campbell1973` or `three_equation`: the law of the melt at the base (§2.4). |
| `basal_level` | — | `keel` | `keel` (3-D runs) or `surface`: the temperature for the base, and for the three equations also the salinity. |
| `slip_ref` | — | `keel` | The water whose speed past the iceberg melts the base: `keel` (3-D runs with `current: draft_mean`), the layer that holds the keel; or `current`, the current that moves the iceberg. |
| `slip_background` | m s-1 | `0.0` | The speed at the base that the ocean output does not have, such as tides; 0 to 0.3. Only for the melt at the base. |
| `basal_gate` | — | `freezing` | `freezing` or `none`. Only with `basal_law: weeks_campbell1973`; refused with `three_equation`. |
| `heat_transfer`, `salt_transfer` | 1 | `1.1e-3`, `3.1e-5` | The transfer of heat and of salt per speed; above 0, at most 0.1. Only with `basal_law: three_equation`; refused with `weeks_campbell1973`. |
| `ice_temperature` | °C | `-15.0` | The temperature inside the iceberg; -60 to 0. Only with `basal_law: three_equation`; refused with `weeks_campbell1973`. |
| `side_melt` | — | `merino2016` | `merino2016`, `rackow2017` (both 3-D runs) or `neshyba_josberger1980`. |
| `erosion` | — | `martin_adcroft2010` | `martin_adcroft2010` or `england2020`. |
| `slip_floor` | m s-1 | `0.01` | The least speed of the water past the iceberg; 0 to 0.1. |
| `basal_factor`, `side_factor`, `erosion_factor` | 1 | `1.0` | Multiply the melt at the base, the melt at the sides and the erosion by waves; 0 to 100. 0 switches the process off. |
| `capsize` | — | `true` | Icebergs may roll over. |
| `grounding` | — | `true` | Icebergs may run aground. |
| `boundaries_as_coast` | — | `false` | Must be `true` on a regional mesh; every edge then acts as a coast, also the open ones (§7). |
| `rho_berg` | kg m-3 | `850.0` | Density of the iceberg; between 800 and 920. |
| `rho_water` | kg m-3 | `1025.0` | Density of the water; between 1000 and 1040. |
| `c_air`, `c_water` | 1 | `1.3`, `0.9` | Drag coefficients of the wind drift; above 0. |
| `gamma` | 1 | from the densities and drag coefficients: `0.018659` | The wind drift of a small berg per wind speed; 0 to 0.1. A given value replaces the computed one, also in `Lambda`. |
| `mass_quantum_kg` | kg | `1000.0` | The smallest amount of mass; above 0. Every particle must have at least one quantum and fewer than 2^53. |
| `max_forcing_interval_h` | h | `6.0` | The longest interval between two wind records; above 0. |
| `ocean_max_interval_d` | days | `1.0` | The same for the run's own ocean output. |
| `ice_max_interval_d` | days | `1.0` | The same for the sea ice. |

### 3.1 Choosing the melt

The configuration sets the laws of the melt and their strength. Nothing in the code has to be
changed. With `decay: false` there is no melt at all, and these keys have no effect.

| To choose | Set | What it does |
|---|---|---|
| The law at the base | `basal_law` | `weeks_campbell1973`: grows with `slip^0.8` and the temperature, and is smaller for a longer iceberg. `three_equation`: from the balances of heat and salt; proportional to the slip and, nearly, to the temperature above the freezing point. |
| The water at the base | `basal_level`, `slip_ref` | The temperature and salinity, and the current, at the keel or nearer to the surface. |
| Tides and eddies at the base | `slip_background` | A speed that the ocean output does not have; more melt at the base in both laws. |
| The numbers of the three equations | `heat_transfer`, `salt_transfer`, `ice_temperature` | More transfer gives more melt; colder ice gives a little less. |
| The melt in cold water with `weeks_campbell1973` | `basal_gate` | `freezing`: none where the top layer is at its freezing point. |
| The law at the sides | `side_melt` | From the temperature over the draft, at the surface, or above the freezing point. |
| The erosion by waves | `erosion` | From the wind and the temperature (`martin_adcroft2010`), or from the wind alone (`england2020`). |
| The coefficients of the older laws | `coeffs` | `martin_adcroft2010` or `england2020`, for the sides and for the base with `basal_law: weeks_campbell1973`. |
| The strength of one process | `basal_factor`, `side_factor`, `erosion_factor` | Multiplies the rate. 0 switches this process off, 2 doubles it. |

A factor acts on the rate of melt in metres per day, not on the mass. The processes influence each
other: an iceberg that gets smaller by erosion also loses less at its base. The module reads the
fields of a process also when its factor is 0.

**As in the NEMO iceberg code.** These are the defaults, written out:

```yaml
modules:
  iceberg:
    length_m:    {source: seed_column, column: 7}
    width_m:     {source: seed_column, column: 8}
    thickness_m: {source: seed_column, column: 9}
    temp_var: temp
    salt_var: salt
    atmos_stream: atmos
    ice_stream: ice
    basal_law: weeks_campbell1973
    basal_level: keel
    slip_ref: keel
    slip_background: 0.0
    basal_gate: freezing
    side_melt: merino2016
    erosion: martin_adcroft2010
    coeffs: martin_adcroft2010
    basal_factor: 1.0
    side_factor: 1.0
    erosion_factor: 1.0
```

**The three equations with a background speed**, by default for giant icebergs (tens of
kilometres). A giant iceberg moves almost with the water, and daily means hold no tides, so the
slip alone gives far too little melt. The table compares the laws, with the daily output of one
ocean hindcast and hourly winds along the observed tracks of two icebergs, with the thinning
seen by satellites (Braakmann-Folgmann et al. 2021, 2022), in metres per year:

| | B30, Pacific sector, 2012–2018 | A68A, Weddell Sea | A68A, Scotia Sea |
|---|---|---|---|
| observed | 17.3 ± 1.8 | 7.8 ± 2.1 | 49.5 ± 6.5 |
| `weeks_campbell1973` | 3 | 2 | 4 |
| `weeks_campbell1973`, 0.03 m s-1 | 6 | 4 | 7 |
| `three_equation` | 9 | 4 | 18 |
| `three_equation`, 0.02 m s-1 | 14 | 7 | 26 |
| `three_equation`, 0.03 m s-1 | 20 | 10 | 34 |
| `three_equation`, 0.05 m s-1 | 30 | 16 | 52 |

This is a calculation along the tracks with a constant draft and without sea ice, not a run.
0.02–0.03 m s-1 fits two of the three; the Scotia Sea needs more. Runs of 90 days from observed
positions, with `three_equation` and 0.03 m s-1, gave 11 m a year for A68A in the Weddell Sea and
36 near and in the Scotia Sea, and 27 for B30 while it was free of the ice. **In dense sea ice the
melt came out much too large**: 62 m a year for B30 when the ice held it for more than half of the
time, because `lock` then moves the iceberg through the water as fast as the ice. In those runs
icebergs longer than 80 km moved nearly twice as far with the ice as observed; shorter ones moved
about as far as observed. For giant icebergs in the pack set `lock_max_length_m`, for example
`lock_max_length_m: 80000` (metres): longer icebergs then drift as with `lock: false`, and shorter
ones still move with the ice (§2.3). The value of 80 km rests on only 12 observed icebergs longer
than that, so compare a run without the limit.

Choose another speed when you know the tides of your region or your ocean output holds them:

```yaml
modules:
  iceberg:
    length_m:    {source: seed_column, column: 7}
    width_m:     {source: seed_column, column: 8}
    thickness_m: {source: seed_column, column: 9}
    temp_var: temp
    salt_var: salt
    atmos_stream: atmos
    ice_stream: ice
    basal_law: three_equation
    slip_background: 0.03          # m s-1
    heat_transfer: 1.1e-3          # Jenkins et al. (2010), the default
    salt_transfer: 3.1e-5          # Jenkins et al. (2010), the default
    ice_temperature: -15.0         # °C, the default
```

**One process switched off**, to see what it contributes. Here the waves do not erode; the base
and the sides melt as usual:

```yaml
modules:
  iceberg:
    length_m:    {source: seed_column, column: 7}
    width_m:     {source: seed_column, column: 8}
    thickness_m: {source: seed_column, column: 9}
    temp_var: temp
    salt_var: salt
    atmos_stream: atmos
    ice_stream: ice
    erosion_factor: 0.0
```

`kelp info`, the log of the run and the global attributes of the output name the laws and all
these numbers. A run that is resumed with another value is refused.

---

## 4. Fields read, when they are sampled, and cadence limits

The module asks only for the fields that the chosen options use.

| Field | Read when | Needed for |
|---|---|---|
| Current of all layers down to the draft | at every stage of the time integration; with `decay` and `slip_ref: current` also at the step start | `current: draft_mean` |
| Current of the layer that holds the keel | step start | `decay` with `slip_ref: keel` |
| Current of the top layer | step start | `decay` |
| Temperature of the top layer | step start | `decay` |
| Temperature at the keel | step start | `decay` with `basal_level: keel` |
| Temperature averaged over the draft | step start | `decay` with `side_melt: merino2016` or `rackow2017` |
| Salinity of the top layer | step start | `decay` with `basal_gate: freezing`, or with `basal_law: three_equation` and `basal_level: surface` |
| Salinity at the keel | step start | `decay` with `basal_law: three_equation` and `basal_level: keel` |
| Salinity averaged over the draft | step start | `decay` with `side_melt: rackow2017` |
| 10-m wind | at every stage and at the step start | always |
| Ice concentration | with `lock` at every stage; at the step end | `ice_stream` |
| Ice velocity, ice volume or thickness | at every stage | `lock`, and `lock_strength` for the last two; without effect on icebergs longer than `lock_max_length_m` |
| Bed depth and sea-surface elevation | step end, at the nearest node | `grounding`, `berg_water_depth` |

- **The ice volume is per area.** With `thickness_source: volume` give the mean
  thickness over the whole cell (`m_ice` of FESOM2, `sivolu` of NEMO, `avg_sivol` of
  DestinE). If the output has the thickness of the floes, map the role `thickness` and
  set `thickness_source: thickness`.
- **Intervals between the records.** Records that are further apart than the three
  limits of §3 are refused. A longer limit is a choice: with monthly means, for
  example, storms and eddies are missing from the forcing.
- **Without sea ice.** With `lock: false` the `ice_stream` may be left out. The erosion
  is then that of open water, and `kelp info` says so. An `ice_stream` that is given
  must have `conc`, `u` and `v`, also with `lock: false`, where only `conc` is used.
- **`mode.max_levels`** saves memory in 3-D runs. The levels that are kept must reach
  the deepest keel, and with `basal_level: keel` the middle of the layer below it, because
  the temperature at the keel is taken between the middles of two layers. The refusal
  names the smallest `max_levels` that is enough.
- **An ice stream without any ice.** KELP decides from the values whether a concentration
  is a fraction or a percentage. Where no record that the run reads has ice, it cannot, and
  the run is refused. State the unit then: `conc: {name: a_ice, units: "1"}`.
- **HEALPix files.** The ocean and the ice are read in the pixel order that the file states: a
  variable (usually `crs`) with the attributes `grid_mapping_name = "healpix"`, `healpix_nside`
  and `healpix_order`, which is `"nest"` or `"ring"`. Without `healpix_order` the order is
  taken as `nest` (`healpix.md` §2).

**Missing values.** A gap in a field does not stop the run. The module counts the steps
for every iceberg:

| Counter | What was missing | What the iceberg did in that step |
|---|---|---|
| `berg_n_no_wind` | the wind | no wind drift; the erosion is that of calm air |
| `berg_n_no_water` | a current, temperature or salinity that the melt needs | no melt and no erosion |
| `berg_n_no_ice` | the velocity or thickness of sea ice denser than 86 %; not counted for icebergs longer than `lock_max_length_m` | drifted freely |
| `berg_n_no_bed` | the bed depth or the elevation | no grounding test |

Where the ice concentration itself is missing, the module assumes open water and counts
nothing.

---

## 5. Seed columns and the ten size classes of the NEMO icebergs

The sizes can stand in the seed file (`data.inicloud`), from column 7 on. Columns 1 to 6
are those of every seed file:

    lon  lat  depth  release_s  weight  cluster  length_m  width_m  thickness_m  scale

Set `depth` to 0. Fill `release_s`, `weight` and `cluster` with 0 where they are not
used. Delayed and pulsed releases work as in every run (`configuration.md` §6), and
`utils/split_seeds.py` keeps all columns.

The following table has the ten size classes of the iceberg model of NEMO (Marsh et al.,
2015, Table 1). Mass, thickness and scale are given there. The sides follow from `L / W =
1.5` and a density of 850 kg m-3; the draft is `0.829 * H`.

| Class | Mass of one berg (kg) | `length_m` | `width_m` | `thickness_m` | Draft (m) | `scale` |
|---|---|---|---|---|---|---|
| 1 | `8.8e7` | `62.3` | `41.5` | `40` | 33.2 | `2000` |
| 2 | `4.1e8` | `103.9` | `69.3` | `67` | 55.6 | `200` |
| 3 | `3.3e9` | `209.3` | `139.5` | `133` | 110.3 | `50` |
| 4 | `1.8e10` | `426.0` | `284.0` | `175` | 145.1 | `20` |
| 5 | `3.8e10` | `517.9` | `345.3` | `250` | 207.3 | `10` |
| 6 | `7.5e10` | `727.6` | `485.1` | `250` | 207.3 | `5` |
| 7 | `1.2e11` | `920.4` | `613.6` | `250` | 207.3 | `2` |
| 8 | `2.2e11` | `1246.2` | `830.8` | `250` | 207.3 | `1` |
| 9 | `3.9e11` | `1659.2` | `1106.1` | `250` | 207.3 | `1` |
| 10 | `7.4e11` | `2285.5` | `1523.7` | `250` | 207.3 | `1` |

As a seed file (`bergs.dat`):

```text
# lon   lat  depth release_s weight cluster length  width  thick scale
-50.0 -66.0   0     0        0      0        62.3    41.5   40   2000
-50.2 -66.0   0     0        0      0       103.9    69.3   67    200
-50.4 -66.0   0     0        0      0       209.3   139.5  133     50
-50.6 -66.0   0     0        0      0       426.0   284.0  175     20
-50.8 -66.0   0     0        0      0       517.9   345.3  250     10
-51.0 -66.0   0     0        0      0       727.6   485.1  250      5
-51.2 -66.0   0     0        0      0       920.4   613.6  250      2
-51.4 -66.0   0     0        0      0      1246.2   830.8  250      1
-51.6 -66.0   0     0        0      0      1659.2  1106.1  250      1
-51.8 -66.0   0     0        0      0      2285.5  1523.7  250      1
```

---

## 6. Runs on 2-D output

Many archives keep only the surface fields. The defaults need all layers, so a 2-D run
with them is refused. Choose the surface options yourself:

```yaml
mode:
  Fdrift2D: true
  Fdrift3D: false
  time_dir: 1.0
  var_u: unod
  var_v: vnod
  var_eta: ssh

modules:
  iceberg:
    length_m:    {source: seed_column, column: 7}
    width_m:     {source: seed_column, column: 8}
    thickness_m: {source: seed_column, column: 9}
    scale:       {source: seed_column, column: 10}
    temp_var: temp
    salt_var: salt                 # not needed with basal_law: weeks_campbell1973 and basal_gate: none
    atmos_stream: atmos
    ice_stream: ice
    current: surface               # needed in 2-D
    side_melt: neshyba_josberger1980  # needed in 2-D
    basal_level: surface           # needed in 2-D
    slip_ref: current              # needed in 2-D, and in every run with current: surface
    grounding: false               # needed where the data have no bed depth
```

`mode.sigma_layer` must be `null` or `0`, and `mode.sigma_mean` must be `false`. The same
options also work in a 3-D run; the module then uses only the top layer. `basal_law:
three_equation` works too, with the temperature and the salinity of the top layer. At a
deep keel the water is often much colder or warmer than that.

---

## 7. Coasts, regional meshes and ice shelves

**Coast.** A coast stops only the motion against it. When the step of an iceberg would end
on land, KELP follows the straight path of this step, with the velocity at its start, to the
first edge of the mesh. From the start of the step the iceberg then goes only as far as the
part of the path that runs along this edge. It slides along the coast and keeps its distance
from it. If the coast bends into its way, the slide ends just before the bend, and the next
step follows the next piece of the coast. `berg_n_slid` counts these steps.

Where nothing is left of the motion, the iceberg is held: it stays where the step began.
This happens when it is pushed straight against the coast, and in a corner or a bay that
faces the push. `berg_n_held` counts these steps. A held iceberg goes on melting, as an
iceberg at rest, and drifts away when wind and current allow it.

The coast is that of the mesh, a line of straight pieces, on HEALPix a staircase of cell
edges. An iceberg on its way along such a coast is slower than the current, because it
follows every step of the staircase, and a pocket between two cells can hold it when the push
towards the coast is stronger than the one along it.

An iceberg that is released on land or outside the mesh becomes `OUTSIDE`.

**Ice shelves.** A FESOM2 mesh with cavities goes on under the ice shelves. The front of a
shelf acts on an iceberg as a coast does. An iceberg released under a shelf becomes `OUTSIDE`
in its first step.

**Regional meshes.** The mesh does not say which of its edges are coast and which are open
water. A run on a regional mesh is therefore refused unless `boundaries_as_coast: true` is
set. Every edge then acts as a coast, also the open ones: icebergs do not leave the region,
they collect at its edges and melt there. `berg_n_held` and `berg_n_slid` count the steps at
open edges too, so on a regional mesh they do not tell how often an iceberg met a real coast.
Keep the region large enough, and leave the melt near its open edges out of a map. A mesh counts as regional when it was cut by one of KELP's
extraction tools or by `mesh.crop_bbox`, or when it covers less than 55 % of the globe (the
world ocean covers about 71 %).

**Beaching.** `numerics.beaching` has no effect on icebergs. `kelp info` says so when it is
switched on.

---

## 8. Output, `kelp info`, and the line at the end of a job

| Variable | Written | Unit | Meaning |
|---|---|---|---|
| `berg_length`, `berg_width`, `berg_thickness` | every record | m | Present size; the length is the longer side. |
| `berg_draft` | every record | m | Present draft. |
| `berg_water_depth` | every record | m | Depth of the water at the iceberg, as the grounding test uses it: the bed of the nearest node plus the elevation. 0 where the mesh has no bed depth. |
| `berg_mass` | every record | kg | Present mass of all icebergs of the particle. |
| `berg_melt_basal`, `berg_melt_side`, `berg_melt_erosion` | every record | quanta (`units` is e.g. `1000 kg`) | Mass lost since the release at the base, at the sides and by wave erosion. |
| `berg_dmelt` | every record | kg | Mass lost in the one step that ends at the record. |
| `berg_scale` | once | 1 | Icebergs per particle. |
| `berg_q0` | once | quanta | Released mass. |
| `berg_n_grounded`, `berg_n_refloated`, `berg_n_capsized` | once | 1 | How often the iceberg ran aground, floated again, capsized. |
| `berg_n_held` | once | 1 | Steps held at a coast, an ice shelf or an open edge of a regional mesh. |
| `berg_n_slid` | once | 1 | Steps in which the iceberg slid along one of them. |
| `berg_n_locked` | once | 1 | Steps in the grip of the sea ice: the ice at the end of the step gives at least half of the velocity (`alpha` of §2.3 is 0.5 or more). Never for an iceberg that was longer than `lock_max_length_m` at the start of the step. |
| `berg_n_no_wind`, `berg_n_no_water`, `berg_n_no_ice`, `berg_n_no_bed` | once | 1 | Steps with a missing value (§4). |

The three melt variables become kilograms with the quantum, which is a global attribute:

```python
import xarray as xr

ds = xr.open_dataset("tracks_bergs.zarr", engine="zarr", consolidated=False)
quantum = ds.attrs["iceberg_mass_quantum_kg"]
melt_kg = (ds.berg_melt_basal + ds.berg_melt_side + ds.berg_melt_erosion) * quantum
```

`vel_u` and `vel_v` are the velocity of the drifting iceberg at the start of the step. They
are missing while it is aground. In a step along a coast they are the velocity of the slide,
the distance over the length of the step, and 0 for an iceberg that is held.

The state of an iceberg takes 144 bytes, all of it in the restart file. With
`numerics.output_float32: true` the variables in metres and kilograms that are written at
every record are stored in single precision. The melt in quanta stays exact.

Every setting is a global attribute `iceberg_<key>`, together with the fixed numbers of the
equations. `iceberg_basal_law`, `iceberg_slip_background` and the three `iceberg_*_factor` tell
how the iceberg melted. A key that belongs to the other law of the base is missing, for example
`iceberg_basal_gate` with the three equations.

`kelp info` prints the ranges of size and draft, the chosen processes with their numbers, and
the notes on missing sea ice, beaching and a stepped bed. At the end of a job the log has a line such as:

```text
iceberg: 812 drifting, 41 aground, 147 melted; went aground 230 times, refloated 189, capsized 96, held at a coast in 1204 steps, slid along one in 5310, in the grip of the ice in 8450 steps
```

The three numbers of steps at the end are sums over all icebergs since their release. If
almost no step is in the grip of the ice although the region is covered, the ice is thinner
than §2.3 needs.

A warning follows when wind, water or bed values were missing in more than 1 % of the steps
of the icebergs in this job.

---

## 9. In-run statistics

`statistics.md` explains the `statistics:` section. Two uses are made for icebergs. Both
need `quantum` equal to `mass_quantum_kg` and `units: kg`.

### 9.1 How much ice is left (`berg_mass`)

```yaml
statistics:
  output_path: berg_budget_stats.zarr
  weights:
    property: berg_mass
    quantum: 1000.0                 # as mass_quantum_kg
    max: 1.0e+12                    # kg, at least the largest released mass of a particle
    units: kg
  windows:
    month: {every: 1M}
  items:
    - name: mass_by_status
      type: budget
      by: [window]
      window: month
      weighted: true
```

`weight` divided by `steps_in_window` is the mean mass in each month, separately for drifting
(`surfaced`), grounded (`settled`) and other icebergs. The released mass minus the sum over
all statuses is the mass that has melted.

### 9.2 Where the meltwater goes (`berg_dmelt`)

```yaml
statistics:
  output_path: berg_melt_stats.zarr
  weights:
    property: berg_dmelt
    quantum: 1000.0                 # as mass_quantum_kg
    max: 1.0e+11                    # kg, more than one particle can lose in one step
    units: kg
  grids:
    so: {lonlat: {lon: [-180, 180, 1.0], lat: [-80, -40, 1.0]}}
  windows:
    month: {every: 1M}
  items:
    - name: melt_map
      type: counts
      grid: so
      by: [cell, window]
      window: month
      status: [surfaced, settled, retired]   # the default is [alive], which no iceberg is
      every_steps: 1
      weighted: true
```

`weight` is the mass of meltwater in each cell and month, in kilograms. `retired` must be in
the list, because the last melt of an iceberg falls in the step in which it ends. A value above
`max` stops the run, so give a generous one.

- The map must count every step. `every_steps` above 1 is refused with this weight.
- A weighted `snapshots` item adds up only the melt of the single steps that end at its ages.
- A run has one weight. The budget and the map need two runs. The map can also be made after
  the run, from the differences of the three melt variables between two records.

**Other items.** `failures` counts the changes between drifting, aground, melted and expired.
`counts` and `snapshots` count icebergs when `status` names `surfaced` or `settled`, and
`crossings` counts drifting icebergs. `sums` counts only `alive` particles and stays empty. `regions`, `age_moments`, `field_events`, `field_excursions`,
`along_path` and `pair_separation`, and statistics of the horizontal velocity, are refused in a
run with icebergs.

---

## 10. Common mistakes and what the refusal says

`kelp info` and `kelp run` refuse these before any output is written.

| Mistake | The refusal |
|---|---|
| `numerics.sample_interp` left at its default `leastsq` | `the mean of 'temp' over a depth is taken with numerics.sample_interp barycentric or nearest (got leastsq)` |
| No wind stream | `the configuration has no data.aux_streams.atmos, from which the module reads the roles 'u10', 'v10'; ...` |
| `lock: true` without `ice_stream` | `lock: true needs ice_stream, the stream of the sea ice (conc, u, v) in data.aux_streams; ...` |
| A limit of the length for a lock that is off | `lock_max_length_m: 80000.0 belongs to lock: true, and this run has lock: false; valid: no lock_max_length_m, or lock: true` |
| No ice volume in the stream | `data.aux_streams.ice has no variable for the role 'volume', which the module reads; ...` Add it, or set `lock_strength: false`. |
| 2-D run with the default settings | `current: draft_mean averages the current over the draft and needs all layers; ...` |
| Seed file without the size columns | `seed file 'bergs.dat': line 1 has 3 columns, no column 7; valid: at least 7 columns on every row` |
| A wrong name for the temperature or the salinity | `temp_var: the variable 'temp' is not in the run's dataset (...); valid: a variable of data.ncinput or data.ncinput_scalars (there: so, thetao, uo, vo, wo, zos)` |
| `current: surface` with the default `slip_ref` | `slip_ref: keel takes the speed of the water past the base from the current at the keel, and current: surface leaves the run with that of the top layer; valid: slip_ref: current, or current: draft_mean (3-D runs)` |
| A key of the other law of the base | `basal_gate: freezing belongs to basal_law: weeks_campbell1973, and this run has basal_law: three_equation; valid: no basal_gate, or basal_law: weeks_campbell1973` |
| Sizes in kilometres | `width_m of 1 of 1 bergs is outside [1, 500000] m, the first in seed row 1 (0.8); sizes are in metres; ...` |
| A seed below the surface | `release depth 5 m in seed row 1; valid: 0 (an iceberg floats at the sea surface)` |
| Daily wind | `... is 1 day (86400 s), longer than the limit of 21600 s of modules.iceberg; ... or raise modules.iceberg.max_forcing_interval_h` |
| Regional mesh | `the mesh covers 4.1 % of the globe, so some of its edges are open water and not coast, and the mesh does not say which; valid: a global mesh, or boundaries_as_coast: true to hold bergs at every edge` |
| Mesh without a bed depth | `grounding needs the bed depth and the mesh has none ...; valid: a mesh with depths, or grounding: false` |
| `mode.max_levels` too small | `mode.max_levels 12 ends at 100 m and the deepest keel is at 207.3 m; valid: max_levels of at least 17, or no max_levels` |
| Diffusion switched on | `numerics.diffusion.enabled: true; a random walk stands for unresolved eddies acting on water parcels, not on a berg of hundreds of metres; ...` |
| `numerics.elem_search: walk` | `numerics.elem_search: walk keeps the element of a particle, which goes stale when it is held at a coast; ...` |
| Backward run | `a berg cannot be un-melted or un-grounded: backward runs are refused; ...` |
| Weight `max` below the largest iceberg | `statistics.weights.max 100000000000.0 is below the mass of the largest berg, 740013474000.0 kg; ...` |

**A warning, not a refusal:** when icebergs are narrower than a tenth of their thickness, the
run says how many, and gives the three sizes of the first one with its row in the seed file.
Such an iceberg rolls over again and again and melts within days. The usual cause is a length
and a width in kilometres beside a thickness in metres: 2.3 and 1.5 km pass as 2.3 and 1.5 m.
All three sizes are in metres.

In YAML write a large number as `1.0e+12`. Without the plus sign it is read as a text and
refused.

---

## 11. Scope and limits

**Where it runs.** FESOM2 meshes with node or element velocities and HEALPix meshes with
`mesh.healpix_geometry: dual`, in 2-D or 3-D. `numerics.integrator` is `euler`, `rk2` or `rk4`,
`numerics.uv_interp` `barycentric` or `leastsq`, `numerics.temporal_reconstruction` `linear`,
`mode.uv_vertical` `layer`, `numerics.elem_search` `local`, and `time.on_exhausted` `stop`. The
time step is at most one day. `mesh.rotation`, resumed jobs, restarts, shards and any number of
threads work as in every run.

**Limits of this version:**

1. **No breakup.** Large icebergs also break apart (England et al.,
   2020). This process is missing, so large icebergs live too long.
2. **Icebergs that stand still in reality often drift away in the model.** Observed Antarctic icebergs
   (tracking database of Budge and Long, 2018) were compared with 90-day runs on a global ocean
   hindcast, 2000–2020, with an assumed thickness of 250 m. Icebergs that really moved more than 90 km went
   about as far as observed (medians 343 km observed, 305 km in the model), with a median position error
   of 200 km. Of 1,569 starts at which the real iceberg moved less than 5 km, only 15 % stayed within
   10 km in the model; the median way was 213 km. Three causes are likely, and they add up:
   - *The bed.* A coarse mesh smooths the banks on which icebergs rest. At the 98 icebergs that stood
     still, the shallowest ground under the iceberg was 336 m deep in the ETOPO 2022 relief and the bed of
     the mesh 557 m (medians). The reverse also happens: at 8 of them the mesh had its minimum depth of
     30 m where the relief has 420 m or more, so the model held them for the wrong reason.
   - *The thickness.* It is seldom known. A thickness of 250 m reaches the shallowest real ground at
     13 % of these icebergs, 350 m at 40 %.
   - *Fast ice.* Ice that is fixed to the coast holds icebergs. The module knows no fast ice: it holds an
     iceberg only as far as the sea ice of the forcing itself stands still.

   Do not read grounding places, residence times on the shelf, or the melt there from such a run without
   a check of the bed. Compare `berg_water_depth` with a real relief first.
3. **Only icebergs in a run.** Diffusion and all other physics modules are refused. For icebergs
   and passive particles make two runs.
4. **Forward runs only**, because melt and grounding cannot be undone.
5. **A 3-D run needs the vertical velocity `w`**, although icebergs do not use it. For a HEALPix
   store without `w`, see `w_reconstruction.md` §6.
6. **`numerics.sample_interp` must be `barycentric` or `nearest`** when temperature or salinity is
   averaged over the draft (`side_melt: merino2016` or `rackow2017`).
7. **`berg_dmelt` in the trajectories is the melt of one step.** With `numerics.output_freq` above
   1 the steps between the records are not in it. Use the three cumulative melt variables.
8. **The melt at the base of a giant iceberg depends on `basal_law` and `slip_background`.** The
   law of Weeks and Campbell gives little melt when the iceberg moves with the water. Compare both laws, and
   say which one and which background speed a result has.
9. **The freezing point uses practical salinity.** With the Absolute Salinity of TEOS-10 output it
   is about 0.01 °C off.
10. **Thin sea ice does not hold icebergs** (§2.3). Set `lock_strength: false` if the
   concentration alone should decide.
11. **`ocean_max_interval_d` is checked only when the module reads the ocean itself.** With
    `current: surface` and `decay: false` it does not.
12. **The bed is that of the nearest node**, one depth for the whole iceberg, however long it is. Where an
    iceberg runs aground, and how long it rests, therefore depend on the resolution of the mesh (§2.7 and
    point 2).
13. **The coast is that of the mesh.** Icebergs slide along its edges without friction (§7).
14. **An iceberg is a rectangle.** Its mass is length × width × thickness × density. Real giant icebergs
    fill less than the rectangle around them: for A68A it gives 7,030 km² instead of the observed 5,719 km².
    Where the area is known, give the length and `width_m` = area / length; the mass and the meltwater are
    then right.

---

## 12. References

- Bigg, G. R., Wadley, M. R., Stevens, D. P., & Johnson, J. A. (1997). Modelling the dynamics and thermodynamics of icebergs. *Cold Regions Science and Technology*, 26(2), 113–135. https://doi.org/10.1016/S0165-232X(97)00012-8
- Braakmann-Folgmann, A., Shepherd, A., & Ridout, A. (2021). Tracking changes in the area, thickness, and volume of the Thwaites tabular iceberg "B30" using satellite altimetry and imagery. *The Cryosphere*, 15, 3861–3876. https://doi.org/10.5194/tc-15-3861-2021
- Braakmann-Folgmann, A., Shepherd, A., Gerrish, L., Izzard, J., & Ridout, A. (2022). Observing the disintegration of the A68A iceberg from space. *Remote Sensing of Environment*, 270, 112855. https://doi.org/10.1016/j.rse.2021.112855
- Budge, J. S., & Long, D. G. (2018). A comprehensive database for Antarctic iceberg tracking using scatterometer data. *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*, 11(2), 434–442. https://doi.org/10.1109/JSTARS.2017.2784186
- England, M. R., Wagner, T. J. W., & Eisenman, I. (2020). Modeling the breakup of tabular icebergs. *Science Advances*, 6(51), eabd1273. https://doi.org/10.1126/sciadv.abd1273
- Gladstone, R. M., Bigg, G. R., & Nicholls, K. W. (2001). Iceberg trajectory modeling and meltwater injection in the Southern Ocean. *Journal of Geophysical Research: Oceans*, 106(C9), 19903–19915. https://doi.org/10.1029/2000JC000347
- Jenkins, A., Nicholls, K. W., & Corr, H. F. J. (2010). Observation and parameterization of ablation at the base of Ronne Ice Shelf, Antarctica. *Journal of Physical Oceanography*, 40(10), 2298–2312. https://doi.org/10.1175/2010JPO4317.1
- Lichey, C., & Hellmer, H. H. (2001). Modeling giant-iceberg drift under the influence of sea ice in the Weddell Sea, Antarctica. *Journal of Glaciology*, 47(158), 452–460. https://doi.org/10.3189/172756501781832133
- Marsh, R., Ivchenko, V. O., Skliris, N., Alderson, S., Bigg, G. R., Madec, G., Blaker, A. T., Aksenov, Y., Sinha, B., Coward, A. C., Le Sommer, J., Merino, N., & Zalesny, V. B. (2015). NEMO–ICB (v1.0): interactive icebergs in the NEMO ocean model globally configured at eddy-permitting resolution. *Geoscientific Model Development*, 8(5), 1547–1562. https://doi.org/10.5194/gmd-8-1547-2015
- Martin, T., & Adcroft, A. (2010). Parameterizing the fresh-water flux from land ice to ocean with interactive icebergs in a coupled climate model. *Ocean Modelling*, 34(3–4), 111–124. https://doi.org/10.1016/j.ocemod.2010.05.001
- Merino, N., Le Sommer, J., Durand, G., Jourdain, N. C., Madec, G., Mathiot, P., & Tournadre, J. (2016). Antarctic icebergs melt over the Southern Ocean: climatology and impact on sea ice. *Ocean Modelling*, 104, 99–110. https://doi.org/10.1016/j.ocemod.2016.05.001
- NOAA National Centers for Environmental Information (2022). ETOPO 2022 15 Arc-Second Global Relief Model. https://doi.org/10.25921/fd45-gt74
- Neshyba, S., & Josberger, E. G. (1980). On the estimation of Antarctic iceberg melt rate. *Journal of Physical Oceanography*, 10(10), 1681–1685. https://doi.org/10.1175/1520-0485(1980)010<1681:OTEOAI>2.0.CO;2
- Rackow, T., Wesche, C., Timmermann, R., Hellmer, H. H., Juricke, S., & Jung, T. (2017). A simulation of small to giant Antarctic iceberg evolution: differential impact on climatology and oceanography. *Journal of Geophysical Research: Oceans*, 122(4), 3170–3190. https://doi.org/10.1002/2016JC012513
- Wagner, T. J. W., Dell, R. W., & Eisenman, I. (2017a). An analytical model of iceberg drift. *Journal of Physical Oceanography*, 47(7), 1605–1616. https://doi.org/10.1175/JPO-D-16-0262.1
- Wagner, T. J. W., Stern, A. A., Dell, R. W., & Eisenman, I. (2017b). On the representation of capsizing in iceberg models. *Ocean Modelling*, 117, 88–96. https://doi.org/10.1016/j.ocemod.2017.07.003
- Weeks, W. F., & Campbell, W. J. (1973). Icebergs as a fresh-water source: an appraisal. *Journal of Glaciology*, 12(65), 207–233. https://doi.org/10.3189/S0022143000032044
