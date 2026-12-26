# On which axes `bolus_u` and `bolus_v` were written

> **Covers:** the key `data.eddy_velocity.axes`: which value fits which files, where the angles are, how a wrong choice shows.
> **Index of the guide:** [eddy_velocity.md](../eddy_velocity.md).
> **Code:** `src/kelp/core/config.py:_parse_axes`, `src/kelp/readers/fesom2.py:_turn_factors`, `src/kelp/readers/fesom2.py:open_eddy_velocity`.

**Do first:** ask the person who ran the model for `namelist.config` and `namelist.io`, and whether the files were
changed afterwards. Then take the value from the table in §1. There is no default, and KELP cannot find the answer in
the files.

## 1. Which value

| How the files came about | `axes` |
|---|---|
| FESOM2 wrote them itself, on a rotated grid with the angles 50, 15, -90 | `fesom2` |
| the same with other angles | `[alpha, beta, gamma]`, the three numbers in this order, in degrees |
| FESOM2 wrote them through XIOS. The source of 2026 turns this pair to east and north before it hands it over | `geographic` |
| somebody turned them to east and north afterwards | `geographic` |
| the model ran without a rotated grid, on a mesh in geographic coordinates | `geographic` |

- The angles are `alphaEuler`, `betaEuler` and `gammaEuler` in `namelist.config`. The defaults of the model are 50, 15
  and -90, so `fesom2` and `[50, 15, -90]` are the same run.
- The model runs on a rotated grid when `force_rotation = .true.` in `namelist.config`. With `.false.` the mesh it was
  given may have been rotated before. Ask.

## 2. Why the key exists

FESOM2 computes on a grid whose pole is moved to land. With `vec_autorotate = .true.` in `namelist.io` it turns its
currents `u`, `v` and `unod`, `vnod` to east and north before it writes them. In its own output files it does not do
this for `bolus_u`, `bolus_v`: they stay on the axes of the rotated grid. The attribute
`FESOM_autorotate_back_to_geo = 1` of the same file says otherwise, but it does not hold for this pair.

So the currents and the eddy part of one run can lie on different axes. KELP turns the eddy part to east and north
before it adds it to the current.

`mesh.rotation` is another thing: the frame in which KELP tracks near the pole
([coordinate_frame.md](../coordinate_frame.md)). It needs no change here, and it does not replace `axes`.

## 3. How a wrong choice shows

KELP reads two attributes of the files. With `axes: geographic`:

- `FESOM_force_rotation` is set, and the vectors of the file are said to be turned back. The run and `kelp info` go on
  with this warning:

  ```
  data.eddy_velocity: axes: geographic, but the model ran on a rotated grid (<file>: FESOM_force_rotation is set).
  FESOM2 turns u and v back to east and north before it writes them, but not this pair: use axes: fesom2, or the
  three angles of the model's namelist, unless the files were turned afterwards or written through XIOS
  ```

- `FESOM_autorotate_back_to_geo = 0` beside a rotated grid: refused with `axes: geographic, but <file> says that its
  vectors are on the rotated grid of the model`.

With `axes: fesom2` or three angles:

- `FESOM_force_rotation = 0`: the files say that the model ran without a rotated grid. The run and `kelp info` go on
  with this warning:

  ```
  data.eddy_velocity: axes [50, 15, -90], but the files say that the model ran without a rotated grid (<file>:
  FESOM_force_rotation = 0). Unless the mesh had been rotated before the run, the vectors are already east and north:
  use axes: geographic
  ```

  If the mesh had been rotated before the run (§1), the angles are right and the warning can be ignored.

**In every other case a wrong choice gives no message.** This holds for files without these attributes, for
`axes: fesom2` or angles on files of a rotated grid that were turned afterwards or written through XIOS, and for wrong
angles. The speeds in the line
`Eddy velocity:` are right in these cases, because a turn keeps the speed.

What happens then: the particles get the eddy part with the right speed in a wrong direction. With the angles 50, 15,
-90 the direction is off by up to 15° at the equator and up to 31° at 60° N and 60° S. At 85° N any direction is
possible. The error also breaks the balance with `bolus_w`, so the flow no longer closes.
