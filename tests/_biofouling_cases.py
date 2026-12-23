"""Expected values of the biofouling and regulated-sinking runs in the one-column case (not collected).

The numbers come from a replay that does not use the package: the published equations (Kooi et al. 2017 with the
encounter terms and forcing of Lobelle et al. 2021 and Fischer et al. 2022; Dietrich 1982 for the settling speed;
Richardson and Cullen 1995 for the regulated sinking), then ``z = z + w dt``, the clamp at the top interface and the
outcome at the bed.  Each value is the ``repr`` of a float64.

Every run has one particle released at 0 m in still water on ``column_files`` with the interfaces 0, 5, 15, 30, 60,
100 m and hourly records, Euler steps, no diffusion.  The base run of biofouling: ``r_pl`` 1e-3 m, ``rho_pl`` 920
kg m-3, ``a0`` 4.5e11 m-2, temperature 25 degC, salinity 35, algae 1 mmol m-3, primary production 0.8 mmol m-3 d-1
(growth 0.8 per day), the Dietrich law, ``dt`` 3600 s, 14 steps.  A run's docstring names what differs from it.

Biofouling rows are ``{step: (status, z, bf_a, bf_w)}`` and regulated-sinking rows ``{step: (rs_s, rs_w, z)}`` at the
END of the step (counted from 0): m, m-2, m s-1.
"""
from __future__ import annotations

BF1_RELEASE = (0.0010829321328319995, 1019.496062992126, 0.0)
"""The base run: total radius (m), total density (kg m-3) and settling speed (m s-1) at release."""

BF1_ROWS = {
    0: ("ALIVE", 0.0, 455068366138.3381, -0.004059910238454693),
    3: ("ALIVE", 0.0, 470618325863.3663, -0.0005988738554426735),
    4: ("ALIVE", 4.053035343674657, 475918764068.1805, 0.001125843151020738),
    9: ("ALIVE", 81.82062555590674, 503368650601.2561, 0.006117427362575901),
    10: ("SETTLED", 100.0, 509052046622.99084, 0.006908355568969016),
    13: ("SETTLED", 100.0, 509052046622.99084, 0.006908355568969016),
}
"""The base run, ``bed_outcome: to_settled``: sinks from step 4, bottom hit at step 10, then frozen."""

BF1_GEOMETRY_10 = (0.0010929106696634706, 1029.4977748568194)
"""The base run: total radius (m) and total density (kg m-3) at the end of step 10."""

BF1_ONSET_STEP = 4
"""The base run: the first step that ends with a positive (sinking) speed."""

BF1_BED_STEP = 10
"""The base run: the step that reaches the bed."""

BF1_LAYER_CROSS_STEPS = 10
"""The base run: steps that move more than half a layer (0-2 and 4-10); no invalid samples."""

BF1_NEUTRAL_A = 472330472514.333
"""The biofilm (m-2) that makes the base run's particle as dense as the water at 0 m."""

BF1_NO_HELD_RULE_A = 455079987884.47504
"""The base run at step 0 with the rising speed counted in the encounter at the surface (a wrong kernel)."""

BF1_FREE = {
    10: ("ALIVE", 100.0, 509052046622.99084, 0.006908355568969016),
    11: ("ALIVE", 100.0, 497904209195.91833, 0.0050567430977430565),
    13: ("ALIVE", 100.0, 476335574596.0573, 0.0005368046595593918),
    14: ("ALIVE", 91.3984827490275, 465904202044.7536, -0.0023893103474923625),
    15: ("ALIVE", 87.47715649374872, 471157085569.00256, -0.0010892572931329911),
    18: ("ALIVE", 100.0, 487265229972.2375, 0.003127150594797088),
    19: ("ALIVE", 100.0, 476594506607.83746, 0.0006157060824234171),
}
"""The base run with ``bed_outcome: clamp_alive``, 20 steps: on the bed the biofilm is only lost, the sphere rises in
step 14, fouls again in the water and is back on the bed at the end of step 18; steps 0-9 as the base run."""

BF1_FREE_LEAVES = 14
"""The run that stays alive on the bed: the first step that ends above it."""

BF1_FREE_LAYER_CROSS_STEPS = 10
"""The run that stays alive on the bed: steps that move more than half a layer."""

BF1_LOSS = 0.5314213562373095
"""Grazing and respiration at 25 degC, per day: ``0.39 + 0.1 * 2 ** 0.5``."""

BF2 = {
    8: ("ALIVE", 0.0, 45996557.19710178, -5.668904620618034e-11),
    9: ("ALIVE", 1.0486884081333718e-07, 51075454.384086795, 1.7478140135556197e-10),
    35: ("ALIVE", 4.5932765896379094e-05, 182615473.57779816, 5.260691323290849e-09),
}
"""A clean 0.1 um sphere: ``r_pl`` 1e-7, ``a0`` 0, ``dt`` 600 s between hourly records, 36 steps, ``clamp_alive``."""

BF2_ONSET_STEP = 9
"""The 0.1 um sphere: the first step that ends with a positive speed."""

BF2_GEOMETRY_9 = (1.0931956624259506e-07, 1029.778083066349)
"""The 0.1 um sphere: total radius (m) and total density (kg m-3) at the end of step 9."""

BF3 = {
    3: ("ALIVE", 0.0, 465376883350.1369, 0.0),
}
"""The base run, 6 steps, temperature NaN at record 3: step 2's biofilm kept, speed 0; then one step late."""

BF3_COUNTERS = (1, 0, 4)
"""Temperature NaN at record 3: steps with invalid T or S, with an invalid BGC sample, with a layer crossing."""

BF3B = {
    3: ("ALIVE", 0.0, 455185497474.5247, -0.004038131615574791),
}
"""The base run, 6 steps, algae NaN at record 3: decay only in step 3."""

BF3B_COUNTERS = (0, 1, 6)
"""Algae NaN at record 3: steps with invalid T or S, with an invalid BGC sample, with a layer crossing."""

BF6 = {
    0: ("ALIVE", 0.0, 460193779886.3061, -0.003067583800030958),
}
"""The base run at ``dt`` 7200 s, two sub-steps of 3600 s: the biofilm of step 1 of the base run."""

BF6_ONE_SUBSTEP = {
    0: ("ALIVE", 0.0, 460193769782.74097, -0.003067585846414696),
}
"""The base run at ``dt`` 7200 s with ``dt_ode`` 7200 s: one sub-step."""

BF7 = {
    0: ("ALIVE", 0.0, 455079992872.5335, -0.004060036690633711),
}
"""The base run released at 0.5 m, one step: below the top, so not held; clamped at the surface."""

BF7_HELD_A = 455068366138.3381
"""Released at 0.5 m with a top taken 1 m too deep: the particle is held (a wrong top)."""

BF7B = {
    0: ("ALIVE", 5.0, 455068366138.3381, -0.004082751932133392),
}
"""Interfaces 5, 10, 20, 35, 65, 105 m, released at the top, 5 m, one step: held."""

BF7B_TOP_ZERO_A = 455080037729.31616
"""Released at the top of 5 m with the top taken as 0: not held (a wrong top)."""

BF8 = {
    0: ("ALIVE", 0.0, 455068366138.3383, -0.003928197497371153),
    3: ("ALIVE", 0.0, 470618325863.36725, -0.00037265962750595205),
    4: ("ALIVE", 4.723631594192241, 475918764068.18176, 0.0013121198872756226),
    9: ("ALIVE", 84.75065167384598, 503370342976.60706, 0.006223781978178261),
    10: ("SETTLED", 100.0, 509054008478.7805, 0.00700896895457193),
}
"""The base run with ``data.ts_convention: teos10`` (salinity 35 read as Absolute Salinity)."""

BF8_LAYER_CROSS_STEPS = 10
"""The TEOS-10 run: steps that move more than half a layer."""

BF9 = {
    0: ("ALIVE", 0.0, 440149519431.5128, -0.006599925338793369),
    1: ("ALIVE", 0.0, 430514737288.514, -0.008067746659615346),
    2: ("ALIVE", 0.0, 421090930368.6832, -0.00941577356199308),
}
"""The base run with ``growth: none``, 3 steps: no growth of attached algae."""

BF9_LAYER_CROSS_STEPS = 3
"""The run without growth: steps that move more than half a layer."""

BF10 = {
    9: ("ALIVE", 81.82062555590674, 503368650601.2561, 0.006117427362575901),
    10: ("RETIRED", 100.0, 509052046622.99084, 0.006908355568969016),
    13: ("RETIRED", 100.0, 509052046622.99084, 0.006908355568969016),
}
"""The base run with ``bed_outcome: to_retired``: retired on the bed at step 10, frozen after."""

BF13_MUTANT = {
    0: ("ALIVE", 0.0, 458876429785.587, -0.0033310616477834456),
    3: ("ALIVE", 17.59574016948033, 486573081700.0973, 0.0034450863436542188),
    7: ("SETTLED", 100.0, 526169686449.45294, 0.009307625812332394),
}
"""Growth 1.0 per day: the algae (1.0) taken as the denominator in place of the listed 1.0 + 0.25 (a wrong run)."""

BF13_MUTANT_BED_STEP = 7
"""Growth 1.0 per day: the step that reaches the bed."""

BF13_MUTANT_LAYER_CROSS_STEPS = 8
"""Growth 1.0 per day: steps that move more than half a layer."""

BF13U_MUTANT = {
    0: ("ALIVE", 3.571757491369338, 475419447958.53345, 0.000992154858713705),
    3: ("SETTLED", 100.0, 560663572151.6848, 0.013602373065121506),
}
"""The denominator in mol m-3 converted with the factor of the algae: growth clipped at 1.85 per day (a wrong run)."""

BF13U_MUTANT_BED_STEP = 3
"""Growth clipped at 1.85 per day: the step that reaches the bed."""

BF13U_MUTANT_LAYER_CROSS_STEPS = 4
"""Growth clipped at 1.85 per day: steps that move more than half a layer."""

RS1 = {
    0: (0.03921056084767682, 4.992085293107003e-07, 0.0017971507055185212),
    23: (0.6171071140248883, 7.856687794298346e-06, 0.4069458588033992),
    47: (0.8533930378696502, 1.0864957658062676e-05, 1.2415803585436302),
}
"""``law: relax``, DIN 0, ``dt`` 3600 s, 48 steps."""

RS1L = {
    0: (0.010300894917781378, 1.3114565288842034e-07, 0.0004721243503983132),
    23: (0.02545222974750799, 3.2404459169281007e-07, 0.018498831837201343),
    47: (0.06385412157906883, 8.12957566400182e-07, 0.0654492626361275),
}
"""``law: logistic``, DIN 0, ``dt`` 3600 s, 48 steps."""

RS2 = {
    46: (0.1709749238922137, 2.1767640773314246e-06, 0.10824702787114532),
    47: (0.17626637942221451, 2.2441321454217126e-06, 0.1122864657329044),
    48: (0.19257739795148465, 2.451795575771217e-06, 0.11669969776929259),
    95: (0.6845982567422444, 8.71595002796839e-06, 0.6356280770737839),
}
"""``relax``, ``dt`` 1800 s, DIN 5 at records 0-23 and 0 from record 24: step 47 reads 2.5, the blend at its start."""

RS3 = {
    9: (0.329679953964361, 4.19731422871293e-06, 0.08807985193319821),
    10: (0.329679953964361, 4.19731422871293e-06, 0.10319018315656477),
    11: (0.3559635789168589, 4.531943713061862e-06, 0.11950518052358747),
    23: (0.6014809589154861, 7.657743689896235e-06, 0.3937721139672917),
}
"""``relax``, ``dt`` 3600 s, DIN 0 but NaN at record 10: the index held in step 10."""

RS3_INVALID_DIN_STEPS = 1
"""DIN NaN at record 10: steps with an invalid DIN sample."""
