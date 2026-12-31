# Icebergs: equations, breakup schemes and sources

> **Covers:** the current over the draft, wind drift, drift with the sea ice, melt and erosion,
> the mass budget, capsize, grounding, the breakup schemes `england2020` and `huth2022`, and
> the references.
> The sections keep their numbers over all pages of this guide; the index is in [iceberg.md](../iceberg.md).
>
> **Code:** `src/kelp/modules/iceberg.py:iceberg_drift`,
> `src/kelp/modules/iceberg.py:iceberg_lock`,
> `src/kelp/modules/iceberg.py:iceberg_lock_strong`,
> `src/kelp/modules/iceberg.py:iceberg_step`,
> `src/kelp/modules/iceberg.py:iceberg_step_2d`,
> `src/kelp/modules/iceberg.py:iceberg_book`,
> `src/kelp/modules/iceberg.py:iceberg_book_england`,
> `src/kelp/modules/iceberg.py:iceberg_book_huth`,
> `src/kelp/modules/iceberg.py:fragment_factor`,
> `src/kelp/modules/iceberg.py:fragment_length`,
> `src/kelp/modules/iceberg.py:foot_factor`,
> `src/kelp/numerics/column_mean.py:ColumnTable`,
> `src/kelp/numerics/column_mean.py:column_table`,
> `src/kelp/numerics/column_mean.py:column_uv`,
> `src/kelp/numerics/column_mean.py:column_top_uv`,
> `src/kelp/numerics/column_mean.py:column_scalar_mean`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

---

## 2. Processes, equations, and sources

Temperatures are in degrees Celsius; output in kelvin is converted. The melt rates
are losses of ice thickness in metres per day.

In each time step the iceberg first moves, with the size it has at the start of the
step. Then it melts, then it may capsize, then the module tests whether it is aground,
and last, when a breakup scheme is configured (§10), a drifting iceberg may lose
fragments.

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

**On FESOM 1.4 (values on the levels).** Horizontal currents, temperature and salinity sit on
the levels `z_0 = 0 < z_1 < ...` rather than at layer mid-depths, joined by straight lines
between consecutive levels as in the 3-D step ([vertical/uv_in_depth.md](../vertical/uv_in_depth.md) §2.1).
The draft-mean current and the draft-mean temperature or salinity are the integral of that
piecewise-linear profile from `0` to `D` divided by `D`: the value of the last wet level holds
down to the column's bed, and below the bed the current counts as zero while a scalar holds the
value of the last wet level.

**On sigma layers (FVCOM, FESOM-C).** The draft `D` is divided by the local water depth
`H` at the iceberg (the bed plus sea-surface elevation blended in the containing element, or
at the nearest node outside every element), so the mean is taken over shares of the water
column from `0` at the surface to `1` at the bed; where sigma levels differ from node to
node, each iceberg uses the levels blended at its position (`numerics/column_mean.py:_as_shares`).
Element-centred currents are fitted by a least-squares plane over the triangles around the
nearest node, and scalars follow `numerics.sample_interp` (`barycentric` or `nearest`).

**On C-grid meshes** ([iceberg.md](../iceberg.md) §13 lists them). The one column is the
containing cell `c` itself, whose layers end at the cell floor `B` (partial bottom cells
included, and each cell's own layer thicknesses where layers follow the bottom). At the iceberg's position `(x, y)` in cell `c`, the velocity `U_k` of each wet
layer `k` is computed from the normal speeds on the four sides of the cell with the flux
scheme of Delandmeter and van Sebille (2019), including the side-to-cell thickness weights
`e3_side / e3_cell`. The draft-mean current adds to the top-layer velocity `U_0` the
thickness-weighted differences `o_k * (U_k - U_0)` over the wet layers `k >= 1` that the
draft reaches (with the last wet layer ending at `B`), minus `max(D - B, 0) * U_0` for zero
water speed below the cell floor, all divided by `D`. Because the normal speed is zero at a
closed side in every layer, no flow crosses land, and in a uniform column down to `D` the
anomaly is exactly zero. For layers covered whole by the draft, `o_k * U_k` carries the
side transport `e3_side * u` identically across the side from both cells. Where the bottom
steps up at a side between a deeper cell and a shallower cell, and the keel lies inside the
layer in which that side is thinner than the deeper cell, the weight `e3_side / e3_cell` is
smaller on the deep side than on the shallow side, so the draft-mean current jumps across
that side just as the 3-D ocean step's own velocity does in that layer. Temperature and
salinity averaged over the draft on C-grid meshes take the containing cell's own column
without horizontal interpolation, holding the lowest wet layer below `B` and applying the
side-melt quadratic in each layer before averaging; a dry cell has no valid value. Where the
layers move with the sea surface ([nemo/moving_layers.md](../nemo/moving_layers.md)), the draft
covers the layers in their thickness at that instant.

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
carries icebergs of every length. [§3.1](../iceberg.md) says when a limit helps.

### 2.4 Melt and erosion

The rates use the ocean and the wind at the start of the step, the size of the iceberg
at the start of the step, and the ice concentration at its end. `decay: false` switches
all three processes off. [§3.1](../iceberg.md) shows how to choose the laws and the strength of each process.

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
- `T_b` is the temperature at the keel (`basal_level: keel`, the default), or that of the top
  layer (`surface`). At the keel it is linear between the middles of the layers, on C-grids
  those of the containing cell (there `numerics.sample_interp: nearest` gives the value of the
  layer the keel lies in).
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
With [`modules.tides`](../tides.md) the current holds the tide: the iceberg drifts with it, and the tide flows past
one that is aground. Then leave the tides out of this speed. The grounding knows no water level of the tide.
The speed enters the melt at the base alone, not the drift, the sides or the waves. An example:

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

The losses are taken in the order of Marsh et al. (2015): first the base from the
thickness, then the sides from length and width, then the erosion from length and
width, and last, after grounding is settled, any fragments lost by breakup (§10).
Each process gets its own part of the lost mass.

The masses are whole multiples of a smallest amount, the quantum `mass_quantum_kg`
(1000 kg by default). The volume `berg_v0` and the released quanta `berg_q0` remain
fixed at their release values for the entire life of the iceberg, so every melt or
breakup step computes the remaining quanta by rounding the ratio of current volume to
`berg_v0` times `berg_q0`. Rounding errors therefore never accumulate across steps.
The sum of the present mass, the three melted masses, and the mass broken off as
fragments equals the released mass exactly, for every iceberg at every record:

    berg_q0 = berg_mass / mass_quantum_kg + berg_melt_basal + berg_melt_side + berg_melt_erosion + berg_calved

`berg_q0`, the three `berg_melt_*` variables, and `berg_calved` count quanta. Without
a breakup scheme (`breakup: none`), `berg_calved` is zero and is not written to the
output. `berg_dmelt` counts meltwater only; mass broken off as fragments is not in
`berg_dmelt`. The iceberg ends as `RETIRED` / `MELTED` when no more than half a
quantum is left.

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

After melt and capsize the module compares the new draft with the depth of the water at
the end of the step (`draft > bed + elevation`). An iceberg with a larger draft is aground
and rests. It floats again as soon as its draft is no longer larger than the water depth,
because it became thinner, capsized, or the sea surface rose (Rackow et al., 2017). An
output without a sea-surface elevation counts as elevation 0. An iceberg that is released
over water that is too shallow drifts for one step before it rests. `grounding: false`
switches the test off.

What the bed and elevation are depends on the mesh:

- **FESOM2, FESOM 1.4, HEALPix, FVCOM and FESOM-C.** The water depth is the bed at the nearest node plus the
  sea-surface elevation there.
- **C-grid meshes.** In 3-D, and in 2-D
  whenever the mesh file carries vertical levels (MITgcm grids always have levels; a 3-D
  NEMO `mesh_mask` or `domain_cfg` used in 2-D also has levels), the bed is the floor of
  the containing cell, partial bottom cells included, with either value of
  `mesh.nemo_partial_cells`. With a surface-only NEMO mesh file
  that holds a bathymetry variable, the bed is the depth of the nearest node (without a
  bathymetry variable, `grounding: true` is refused). The elevation is 0 m where the layers
  are at rest (on MITgcm unless `mesh.moving_layers: rstar` is set), and `berg_water_depth` then
  equals the bed depth alone (`kelp info` prints this). In a 3-D run whose layers move
  with the sea surface (NEMO, Oceananigans, MOM6, MITgcm, always on ROMS and CROCO: [nemo/moving_layers.md](../nemo/moving_layers.md)), the elevation is
  that of the containing cell at the end of the step, `(J - 1) * H0` with the stretch `J` and
  the depth at rest `H0`.

**Coarse bed and bottom steps.** Because the bed is constant per cell on a C-grid (or per
nearest node on FESOM2, FESOM 1.4, HEALPix, FVCOM and FESOM-C) rather than a smooth slope, the depth jumps at cell
sides (or halfway between nodes). An iceberg that passes over a bottom step into a
shallower cell grounds behind the side of that cell, at most one step's travel inside it.
On a coarse mesh, icebergs therefore ground at the sides of shallow cells, often with
their keel far below the new bed: an iceberg with a draft of 207 m stops on a bed of 99 m
with 108 m of its draft "in the ground" and must lose those 108 m before it floats again,
unless it capsizes. The resting time on a coarse mesh is thus largely a property of the
mesh. The variable `berg_water_depth` is the depth of the water that the test uses.
Compare it with `berg_draft`: where the draft is much larger, the resting time says little
about a real iceberg.

**NEMO `zps` mesh files without 3-D thicknesses.** A NEMO mesh file whose vertical
coordinate is partial steps (`VertCoord = "zps"` or `ln_zps`) without `e3t_0`, `e3u_0`, and
`e3v_0` is refused in a 3-D run (`full reference cells would misplace the floor and the
fluxes`). In a 2-D run it loads with full reference cells (the reader prints
`full reference cells (no e3t_0 / e3u_0 / e3v_0 in the mesh file)`), so the cell floor is
the bottom of the full reference layer, which is too deep. Give such a mesh file the 3-D
thicknesses `e3t_0`, `e3u_0`, and `e3v_0` before using grounding.

**HEALPix stores without a depth variable.** KELP then takes the lower interface of the
deepest level with data as the bed. Icebergs run aground on these steps. `kelp info`
says so, and the output has the attribute `iceberg_bed = "stepped"`.

**The bed from a map (`bed_map`).** When `bed_map` names a static map of `data.maps`
([configuration/data.md](../configuration/data.md) §5.3), the grounding test takes the bed
depth at the iceberg's geographic position from that map instead of the mesh: either the
bilinear value at the centre (`under: centre`) or the least depth among the centre value and
every finite map cell centre within half the step-start length `L / 2` (`under: footprint`,
the default). Land and shallow ground above 1 m count as water 1 m deep, because 0 m means
that the bed is unknown; `eta_nn` from the ocean model is added as usual. Wherever the map
has no value under the iceberg, the test falls back to the bed of the mesh and increments
`berg_n_no_map`. How to choose between `footprint` and `centre` (with a comparison against
observed Antarctic icebergs) and what relief file to use: [bed_map.md](bed_map.md) §15.

---

## 10. Breakup

Large tabular icebergs do not shrink by melting alone. Wave erosion undercuts the ice near
the waterline, leaving a submerged foot whose upward buoyancy bends the overhanging ice
until a slab fractures and breaks off. In KELP, breakup runs at the end of each time step
after melt, capsize, and grounding have been settled. The mass of the fragments leaves the
parent iceberg in whole quanta and is recorded in `berg_calved`. The fragments are not
tracked inside the same run; [§11](meltwater.md) describes how to turn `berg_calved` into a follow-up run
for the fragments and a third run for the meltwater.

Both schemes describe rectangular fragments of length `3 l` and width `l`, with the
thickness `H` of the parent iceberg at the end of the step. The flexural length scale
`l_w` and fragment width `l` follow from the flexural rigidity `B` of an elastic plate
floating on water of density `rho_water` (England, Wagner, & Eisenman, 2020, section
"Proposed model of iceberg breakup", https://doi.org/10.1126/sciadv.abd1273; Huth,
Adcroft, & Sergienko, 2022, Eqs. 13–14, https://doi.org/10.1029/2021MS002869):

    B   = E * H^3 / (12 * (1 - nu^2))
    l_w = (B / (g * rho_water))^(1/4)
    l   = (pi / (2 * sqrt(2))) * l_w

Here `g = 9.81` m s-2, Poisson's ratio is `nu = 0.3`, and `E` is the effective Young's
modulus (`breakup_youngs_modulus`, in Pa). With `rho_water = 1025` kg m-3 and `E = 1.0e+8`
Pa, an iceberg of thickness `H = 200` to `400` m produces fragments with `l` from `324.5`
to `545.8` m (`3 l` from `973.5` to `1637.3` m). With `E = 1.0e+7` Pa, `l` ranges from
`182.5` to `306.9` m (`3 l` from `547.5` to `920.7` m). An iceberg breaks only while its
length `L` exceeds `3 l`.

### 10.1 `breakup: england2020`

With `breakup: england2020` (England, Wagner, & Eisenman, 2020, section "Proposed model of
iceberg breakup", Eq. 4; https://doi.org/10.1126/sciadv.abd1273), the number `k` of
fragments lost in a time step of length `dt` (in days) is drawn from a Poisson
distribution with mean `lambda = r * dt`:

    P(k, dt) = (r * dt)^k * exp(-r * dt) / k!

`r` is `breakup_rate_per_day` (default `4.0` per day). The iceberg breaks only while it is
drifting, while `L > 3 l`, and where the sea-ice concentration is at most `0.5`. The drawn
number `k` is reduced if necessary so that the new length `L_1 = L - k * (3 * l^2 / W)`
remains strictly above `3 l`. The width `W` stays unchanged, and if `L_1` falls below `W`
the two horizontal sides exchange names so that `berg_length` always holds the longer
side.

England, Wagner, & Eisenman (2020) do not print a value for `E`; the default
`breakup_youngs_modulus: 1.0e+8` Pa reproduces their reported fragment widths of about
`320` to `550` m for thicknesses between `200` and `400` m. Both `r` and `E` are tuned
parameters calibrated in that article to large Antarctic icebergs.

The random draw uses the counter-based generator keyed by `seed` (default
`numerics.diffusion.seed`, which defaults to `0`), realization index, global particle
index, and global step. Shards, restarts, blocks, and different thread counts therefore
reproduce the same breakup sequence bit for bit.

### 10.2 `breakup: huth2022`

With `breakup: huth2022` (Huth, Adcroft, & Sergienko, 2022, Eqs. 12–16;
https://doi.org/10.1029/2021MS002869), breakup is deterministic and follows the area `A_f`
of the underwater foot of a single iceberg (`berg_foot`, in m^2, kept in restarts only).
Wave erosion lengthens the foot while submerged side melt shortens it. A fragment breaks
off whenever the foot area reaches `3 * l * l_f`, where `l_f` is the critical foot length
whose buoyant bending stress reaches the ice yield stress `sigma_y`
(`breakup_yield_stress`, Eq. 12):

    l_f = exp(pi / 4) * rho_water * H * sigma_y / (6 * rho_berg * l_w * g * (rho_water - rho_berg))
    dA_f / dt = dA_e / dt - dA_v / dt                                                (Eq. 15)

With the defaults recommended in section 5 of Huth, Adcroft, & Sergienko (2022)
(`breakup_youngs_modulus: 1.0e+7` Pa and `breakup_yield_stress: 2.5e+5` Pa) and default
densities, an iceberg of thickness `H = 250` m has `l = 215.7` m, `l_f = 82.6` m, and a
threshold foot area `3 * l * l_f = 53 475` m^2. Because wave erosion drives the foot,
`breakup: huth2022` requires `decay: true`.

**How eroded and melted mass become foot area.** Huth, Adcroft, & Sergienko (2022) write
Eq. 15 in terms of areas without printing how melted mass is converted to area. In KELP,
for each single iceberg, the volume eroded by waves in the step is divided by the
freeboard `H * (1 - r)` and the volume melted from the sides is divided by the draft
`H * r`, where `r = rho_berg / rho_water`. This is our reading of Eq. 15: the article
describes wave erosion as ice lost from the iceberg freeboard and side melt as melting
along the side below sea level, so the foot under the eroded freeboard stays attached to
the iceberg until a fragment breaks it off. The code published by the authors does the
same conversion with masses computed over the full thickness, and their recommended
Young's modulus (`1.0e+7` Pa) and yield stress (`2.5e+5` Pa) belong to this scaling.
Dividing the eroded volume by the full thickness `H` instead would make the foot grow
`1 / (1 - r)` — about `5.9` times — more slowly at default densities.

When `W > 3 l`, erosion and side melt around the whole perimeter change `A_f`, and each
calving event shrinks both `L` and `W` by (Eq. 16):

    ds = ((L + W) - sqrt((L + W)^2 - 12 * l^2)) / 2

If `k` events occur in one step, `12 * l^2` becomes `12 * k * l^2`, at most as many events
as bring `W` to `3 l` or just below it. When `W <= 3 l < L`, only the
foot along the two short ends contributes (a share `W / (L + W)` of the perimeter), and
only `L` shrinks, by `k * (3 * l^2 / W)`, staying strictly above `3 l`. Unlike
`england2020`, `huth2022` has no sea-ice concentration cutoff; sea ice enters only through
its wave-damping factor in the erosion rate.

```yaml
modules:
  iceberg:
    length_m:    {source: seed_column, column: 7}
    width_m:     {source: seed_column, column: 8}
    thickness_m: {source: seed_column, column: 9}
    scale:       {source: seed_column, column: 10}
    temp_var: temp
    salt_var: salt
    atmos_stream: atmos
    ice_stream: ice
    breakup: huth2022
    breakup_youngs_modulus: 1.0e+7     # Pa, default for huth2022
    breakup_yield_stress: 2.5e+5       # Pa, default for huth2022
```

### 10.3 Choosing a scheme, and KELP's conventions

- **When to choose `england2020`:** for multi-year simulations of large tabular icebergs
  where the goal is realistic open-water fragmentation lifetimes without tuning wave
  erosion. Keep in mind that `r` and `E` are tuned parameters.
- **When to choose `huth2022`:** when fragmentation should respond directly to wave
  erosion, water temperature, wind speed, and partial sea-ice cover rather than a fixed
  open-water rate. Keep in mind that `E` and `sigma_y` are tuned parameters belonging to
  the freeboard/draft foot scaling above.
- **Validation status:** breakup in KELP runs on real ocean forcing has not been compared
  with observed icebergs yet.

Six implementation details are KELP's own choices and are worth noting when interpreting
results:

1. **Ice concentration at the step end.** `england2020` tests the `0.5` concentration
   threshold against the sea-ice concentration at the end of the step, the same sample
   that wave erosion uses. Where no ice stream is configured, or where the concentration is
   missing, the water counts as open.
2. **No breakup while aground.** An iceberg that is aground at the start or end of a step
   does not break and does not grow a foot. In `huth2022`, the internal cumulative erosion
   and side-melt counters still advance while aground so that erosion during grounding does
   not accumulate for a later step.
3. **Equal bergs break alike.** When `berg_scale` is greater than 1, all icebergs
   represented by that particle lose the same number of fragments together.
4. **At most 32 fragments per step in `england2020`.** The draw gives a number from `0`
   to `32`. Preflight refuses any configuration whose mean `breakup_rate_per_day * dt /
   86400` exceeds `8` per step, where the probability of more than 32 events is about
   `3.2e-11`.
5. **Foot area from freeboard and draft in `huth2022`.** Eroded volume is divided by
   `H * (1 - r)` and side-melt volume by `H * r` (§10.2).
6. **The foot survives a capsize.** When an iceberg rolls over in `huth2022`, `berg_foot`
   is kept as it is.

---

## 14. References

- Bigg, G. R., Wadley, M. R., Stevens, D. P., & Johnson, J. A. (1997). Modelling the dynamics and thermodynamics of icebergs. *Cold Regions Science and Technology*, 26(2), 113–135. https://doi.org/10.1016/S0165-232X(97)00012-8
- Braakmann-Folgmann, A., Shepherd, A., & Ridout, A. (2021). Tracking changes in the area, thickness, and volume of the Thwaites tabular iceberg "B30" using satellite altimetry and imagery. *The Cryosphere*, 15, 3861–3876. https://doi.org/10.5194/tc-15-3861-2021
- Braakmann-Folgmann, A., Shepherd, A., Gerrish, L., Izzard, J., & Ridout, A. (2022). Observing the disintegration of the A68A iceberg from space. *Remote Sensing of Environment*, 270, 112855. https://doi.org/10.1016/j.rse.2021.112855
- Budge, J. S., & Long, D. G. (2018). A comprehensive database for Antarctic iceberg tracking using scatterometer data. *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*, 11(2), 434–442. https://doi.org/10.1109/JSTARS.2017.2784186
- Delandmeter, P., & van Sebille, E. (2019). The Parcels v2.0 Lagrangian framework: new field interpolation schemes. *Geoscientific Model Development*, 12(8), 3571–3584. https://doi.org/10.5194/gmd-12-3571-2019
- England, M. R., Wagner, T. J. W., & Eisenman, I. (2020). Modeling the breakup of tabular icebergs. *Science Advances*, 6(51), eabd1273. https://doi.org/10.1126/sciadv.abd1273
- Gladstone, R. M., Bigg, G. R., & Nicholls, K. W. (2001). Iceberg trajectory modeling and meltwater injection in the Southern Ocean. *Journal of Geophysical Research: Oceans*, 106(C9), 19903–19915. https://doi.org/10.1029/2000JC000347
- Huth, A., Adcroft, A., & Sergienko, O. (2022). Parameterizing tabular-iceberg decay in an ocean model. *Journal of Advances in Modeling Earth Systems*, 14, e2021MS002869. https://doi.org/10.1029/2021MS002869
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
